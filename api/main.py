from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded

from api.middleware.rate_limit import limiter
from api.middleware.security import InjectionDetectionMiddleware
from api.routes import ingest, query, query_stream
from api.schemas import HealthResponse
from observability.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("rag_api_startup")
    yield
    logger.info("rag_api_shutdown")


app = FastAPI(
    title="RAG Production API",
    description="Production-ready RAG pipeline — agentstoproduction.com",
    version="2.0.0",
    lifespan=lifespan,
)

# ── Middleware (order matters: rate limit → injection detection → routes) ──
app.state.limiter = limiter
app.add_middleware(InjectionDetectionMiddleware)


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
async def health() -> HealthResponse:
    return HealthResponse()
