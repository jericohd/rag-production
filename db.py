"""Una sola piscina de conexiones; se reconecta sola si Postgres se reinicia."""

from functools import lru_cache

from sqlalchemy import Engine, create_engine

from config import settings


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return create_engine(settings.postgres_url, pool_pre_ping=True, pool_size=10, max_overflow=30)
