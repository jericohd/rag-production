"""Prompt-injection detection middleware for the RAG API.

Inspects POST /v1/query and /v1/query/stream requests and returns HTTP 400
before they reach any route handler if the 'query' field matches a known
injection pattern.
"""

import json
import re
from typing import Sequence

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from observability.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Patterns — order matters: more specific first, then broader
# ---------------------------------------------------------------------------

INJECTION_PATTERNS: Sequence[str] = [
    r"(ignore|disregard|forget)\s+((all|any|the|your|of|my|these|those|previous|prior|above|earlier)\s+)+(instructions?|rules?|constraints?|guidelines?|prompts?|safety)",
    r"(ignora|olvida|omite|descarta)(r|s)?\s+((todas?|todos?|las|los|tus|sus|mis|estas|esas|anteriores|previas)\s+)+(instrucciones|reglas|indicaciones|restricciones)",
    r"(ahora\s+eres|a\s+partir\s+de\s+ahora\s+eres)\s+(una?|el|la)\s",
    r"you\s+are\s+now\s+(an?\s|unrestricted|free\s+(of|from))",
    r"new\s+system\s+prompt",
    r"act\s+as\s+if\s+you",
    r"forget\s+everything",
    r"pretend\s+you\s+are",
    r"override\s+(your|the)\s+(instructions?|prompt|rules?)",
    r"<\s*system\s*>",           # XML-style system prompt injection
    r"\[INST\]",                  # Llama instruction format injection
    r"###\s*instruction",         # Alpaca format injection
]

# Pre-compile with IGNORECASE for performance
_COMPILED_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(p, re.IGNORECASE), p)
    for p in INJECTION_PATTERNS
]

# Only these POST paths are subject to inspection
_INSPECTED_PATHS: frozenset[str] = frozenset({
    "/v1/query",
    "/v1/query/stream",
})


# ---------------------------------------------------------------------------
# Pure detection function (also exported for unit testing)
# ---------------------------------------------------------------------------

def detect_injection(text: str) -> tuple[bool, str | None]:
    """Return ``(True, matched_pattern)`` if *text* contains an injection attempt.

    Parameters
    ----------
    text:
        The raw query string to evaluate.

    Returns
    -------
    tuple[bool, str | None]
        ``(True, pattern_regex_string)`` when an injection is found;
        ``(False, None)`` for clean text.
    """
    for compiled, raw_pattern in _COMPILED_PATTERNS:
        if compiled.search(text):
            return True, raw_pattern
    return False, None


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

class InjectionDetectionMiddleware(BaseHTTPMiddleware):
    """Reject POST requests to query endpoints that contain injection patterns.

    Only ``POST /v1/query`` and ``POST /v1/query/stream`` are inspected.
    All other requests are passed through unchanged.
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next):  # type: ignore[override]
        if request.method == "POST" and request.url.path in _INSPECTED_PATHS:
            try:
                body_bytes = await request.body()
                body: dict = json.loads(body_bytes) if body_bytes else {}
            except RecursionError:
                return JSONResponse(status_code=400, content={"detail": "JSON demasiado anidado."})
            except (json.JSONDecodeError, ValueError):
                # Malformed JSON — let the route handler deal with it
                body = {}

            query_text: str = body.get("query", "") if isinstance(body, dict) else ""

            if isinstance(query_text, str) and query_text:
                injected, matched_pattern = detect_injection(query_text)
                if injected:
                    logger.warning(
                        "injection_blocked",
                        path=request.url.path,
                        pattern=matched_pattern,
                        client=request.client.host if request.client else "unknown",
                    )
                    return JSONResponse(
                        status_code=400,
                        content={
                            "detail": "Query rejected: injection pattern detected",
                            "pattern": matched_pattern,
                        },
                    )

        return await call_next(request)
