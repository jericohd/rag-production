"""Respuestas repetidas en Redis. Sólo acierta con la misma pregunta, salvo mayúsculas, espacios y signos de los extremos.

Antes comparaba por parecido y confundía «modelo A» con «modelo B» (0.977) y «cubre» con «no cubre»
(0.983): una respuesta equivocada cuesta más que volver a preguntar. Si Redis falla, no hay caché y ya.
"""

import hashlib
import json

import redis

from observability.logger import get_logger

logger = get_logger(__name__)


class AnswerCache:
    def __init__(self, redis_url: str, ttl_seconds: int = 3600) -> None:
        self._ttl = ttl_seconds
        self._redis = redis.Redis.from_url(redis_url, socket_timeout=1, socket_connect_timeout=1)

    def get(self, query: str, space: str) -> dict | None:
        try:
            crudo = self._redis.get(_key(query, space))
            return json.loads(crudo) if crudo else None
        except (redis.RedisError, ValueError) as exc:
            logger.warning("cache_unavailable", error=type(exc).__name__)
            return None

    def set(self, query: str, space: str, response: dict) -> None:
        try:
            self._redis.set(_key(query, space), json.dumps(response), ex=self._ttl)
        except redis.RedisError as exc:
            logger.warning("cache_unavailable", error=type(exc).__name__)


def _key(query: str, space: str) -> str:
    """`space` = empresa + huella de sus documentos: si algo cambia, lo viejo ya no se encuentra."""
    igual = " ".join(query.casefold().split()).strip("¿?¡!. ")  # los símbolos de en medio importan: C++ no es C#
    return "rag_cache:" + hashlib.sha256(json.dumps([space, igual]).encode()).hexdigest()
