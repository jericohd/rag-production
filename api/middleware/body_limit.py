"""Rechaza cuerpos grandes antes de leerlos. Pedir Content-Length basta: el servidor corta ahí."""

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

MAX_BYTES = 1_000_000


class BodyLimitMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] in ("POST", "PUT", "PATCH"):
            largo = dict(scope["headers"]).get(b"content-length", b"")
            if not largo.isdigit():
                return await JSONResponse({"detail": "Falta Content-Length."}, 411)(scope, receive, send)
            if int(largo) > MAX_BYTES:
                return await JSONResponse({"detail": "Documento demasiado grande."}, 413)(scope, receive, send)
        await self.app(scope, receive, send)
