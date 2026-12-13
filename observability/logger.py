import time
from contextlib import contextmanager
from typing import Generator
import logging
import structlog

structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)
logging.basicConfig(format="%(message)s", level=logging.INFO)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)


@contextmanager
def measure_ms() -> Generator[dict, None, None]:
    """Context manager that records elapsed time in milliseconds.

    Usage::
        with measure_ms() as t:
            do_work()
        print(t["ms"])  # float, rounded to 2 dp
    """
    result: dict = {"ms": 0.0}
    t0 = time.perf_counter()
    try:
        yield result
    finally:
        result["ms"] = round((time.perf_counter() - t0) * 1000, 2)
