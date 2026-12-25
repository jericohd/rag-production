from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded

from api.deps import check_health
from api.middleware.body_limit import BodyLimitMiddleware
from api.middleware.rate_limit import limiter
from api.middleware.security import InjectionDetectionMiddleware
from api.routes import ingest, query, query_stream
from api.schemas import HealthResponse
from config import settings
from observability.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not settings.api_keys:
        logger.warning("sin_api_keys", detalle="API_KEYS está vacío: toda petición recibirá 401")
    # Arma el buscador antes de recibir tráfico. Si algo falta, arranca y /health lo dice con 503.
    logger.info("rag_api_startup", checks=await run_in_threadpool(check_health))
    yield
    logger.info("rag_api_shutdown")


app = FastAPI(
    title="RAG Production API",
    description="Production-ready RAG pipeline — agentstoproduction.com",
    version="2.0.0",
    lifespan=lifespan,
)

# ── Middleware (el último agregado corre primero: tamaño → inyección → rutas) ──
app.state.limiter = limiter
app.add_middleware(InjectionDetectionMiddleware)
app.add_middleware(BodyLimitMiddleware)


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={"detail": "Rate limit exceeded. Please slow down."},
        headers={"Retry-After": "60"},
    )


# ── Routes ──────────────────────────────────────────────────────────────────
app.include_router(query.router, prefix="/v1", tags=["query"])
app.include_router(query_stream.router, prefix="/v1", tags=["query"])
app.include_router(ingest.router, prefix="/v1", tags=["ingest"])


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health(checks: dict[str, bool] = Depends(check_health)) -> JSONResponse:
    sano = all(checks.values())
    return JSONResponse({"status": "ok" if sano else "error", "checks": checks}, status_code=200 if sano else 503)
