"""Límite de uso por persona (no por IP: detrás de un proxy todas comparten una)."""

from fastapi import Request
from slowapi import Limiter

from config import settings


def _usuario(request: Request) -> str:
    return request.state.usuario  # lo pone api.deps.get_identity antes de que corra la ruta


# Con Redis el conteo se comparte entre procesos; si Redis cae, cada proceso cuenta por su lado.
limiter = Limiter(
    key_func=_usuario,
    storage_uri=settings.redis_url or "memory://",
    storage_options={"socket_timeout": 1, "socket_connect_timeout": 1} if settings.redis_url else {},
    in_memory_fallback_enabled=bool(settings.redis_url),
    swallow_errors=True,  # mientras cambia a memoria, no contestar 500 a quien sí tiene derecho
)

QUERY_LIMIT = "60/minute"
INGEST_LIMIT = "20/minute"
