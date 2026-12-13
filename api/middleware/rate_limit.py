"""Rate limiting configuration via slowapi.

Import ``limiter`` and add it to the FastAPI app; apply ``QUERY_LIMIT`` and
``INGEST_LIMIT`` decorators to the relevant route handlers.
"""

from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

QUERY_LIMIT = "60/minute"
INGEST_LIMIT = "20/minute"
