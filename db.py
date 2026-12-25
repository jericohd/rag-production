"""Una sola piscina de conexiones; se reconecta sola si Postgres se reinicia."""

from functools import lru_cache

from sqlalchemy import Engine, create_engine

from config import settings


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return create_engine(
        settings.postgres_url,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=30,
        pool_timeout=10,
        connect_args={"connect_timeout": 5, "options": "-c statement_timeout=15000"},
        hide_parameters=True,  # los errores de SQL no llevan textos de clientes al registro
    )
