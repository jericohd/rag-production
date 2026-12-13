from __future__ import annotations

import functools
import threading
from typing import Any, Callable

from config import settings
from observability.logger import get_logger, measure_ms

logger = get_logger(__name__)

_TRACE_OUTPUT_MAX_LEN = 1000

_client = None
_client_lock = threading.Lock()


def get_langfuse_client():
    global _client
    if _client is not None:
        return _client
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return None
    with _client_lock:
        if _client is not None:
            return _client
        try:
            from langfuse import Langfuse

            _client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
        except Exception as exc:
            logger.warning("langfuse_init_failed", error=str(exc))
    return _client


def observe(name: str | None = None) -> Callable:
    """Decorator that wraps a function in a Langfuse trace.

    Captures: input args, output, latency_ms, token usage (if returned as dict
    with a 'usage' key), and any exception.
    """

    def decorator(func: Callable) -> Callable:
        trace_name = name or func.__name__

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            client = get_langfuse_client()
            trace = client.trace(name=trace_name) if client else None
            try:
                with measure_ms() as t:
                    result = func(*args, **kwargs)
                if trace:
                    usage = result.get("usage") if isinstance(result, dict) else None
                    trace.update(
                        output=str(result)[:_TRACE_OUTPUT_MAX_LEN],
                        metadata={"latency_ms": t["ms"]},
                        usage=usage,
                    )
                return result
            except Exception as exc:
                if trace:
                    trace.update(metadata={"error": str(exc)})
                raise

        return wrapper

    return decorator
