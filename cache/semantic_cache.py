"""Redis-backed semantic cache for RAG query responses.

Cache lookup embeds the incoming query and computes cosine similarity against
all previously stored query embeddings.  A hit is returned when the best match
exceeds *similarity_threshold* (default 0.95).  All Redis errors are caught and
handled gracefully — a cache failure never propagates to the caller.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import redis

from observability.logger import get_logger

logger = get_logger(__name__)

# Prefix applied to every key written to Redis so multiple apps can share one
# Redis instance without key collisions.
_KEY_PREFIX = "rag_cache:"


@dataclass
class CacheResult:
    hit: bool
    response: dict | None  # cached QueryResponse as dict, or None on miss
    similarity: float      # 0.0 if miss


class SemanticCache:
    """Embed-and-compare semantic cache backed by Redis.

    Each entry is stored as a Redis hash with two fields:
    - ``embedding``  — JSON-serialised list[float]
    - ``response``   — JSON-serialised QueryResponse dict

    Keys are namespaced with :data:`_KEY_PREFIX` and expire after *ttl_seconds*.
    """

    def __init__(
        self,
        embeddings: Any,  # LangChain Embeddings instance
        redis_url: str = "redis://localhost:6379",
        similarity_threshold: float = 0.95,
        ttl_seconds: int = 3600,
    ) -> None:
        self._embeddings = embeddings
        self._threshold = similarity_threshold
        self._ttl = ttl_seconds
        self._logger = logger
        self._redis: redis.Redis = redis.Redis.from_url(redis_url, decode_responses=False)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, query: str) -> CacheResult:
        """Return a :class:`CacheResult` for *query*.

        Steps:
        1. Embed the query.
        2. Fetch all cached (key, embedding, response) triples from Redis.
        3. Compute cosine similarity against each stored embedding.
        4. Return the best match if it is above *similarity_threshold*.
        5. Return a miss result on any Redis error — never raise.
        """
        try:
            query_vec = np.array(self._embeddings.embed_query(query), dtype=np.float64)
            keys: list[bytes] = self._redis.keys(f"{_KEY_PREFIX}*")

            if not keys:
                return CacheResult(hit=False, response=None, similarity=0.0)

            best_sim = 0.0
            best_response: dict | None = None

            for key in keys:
                try:
                    fields = self._redis.hgetall(key)
                    if b"embedding" not in fields or b"response" not in fields:
                        continue
                    stored_vec = np.array(
                        json.loads(fields[b"embedding"]), dtype=np.float64
                    )
                    sim = _cosine_similarity(query_vec, stored_vec)
                    if sim > best_sim:
                        best_sim = sim
                        best_response = json.loads(fields[b"response"])
                except Exception as inner_exc:  # noqa: BLE001
                    self._logger.warning(
                        "semantic_cache_key_read_error",
                        key=key,
                        error=str(inner_exc),
                    )
                    continue

            if best_sim >= self._threshold and best_response is not None:
                self._logger.info(
                    "semantic_cache_hit",
                    similarity=round(best_sim, 4),
                )
                return CacheResult(hit=True, response=best_response, similarity=best_sim)

            self._logger.info(
                "semantic_cache_miss",
                best_similarity=round(best_sim, 4),
            )
            return CacheResult(hit=False, response=None, similarity=best_sim)

        except redis.RedisError as exc:
            self._logger.warning("semantic_cache_unavailable_get", error=str(exc))
            return CacheResult(hit=False, response=None, similarity=0.0)

    def set(self, query: str, response: dict) -> None:
        """Persist *response* under an embedding-keyed Redis hash.

        If Redis is unavailable a warning is logged and the call returns
        silently — cache writes must never block the main request path.
        """
        try:
            embedding = self._embeddings.embed_query(query)
            key = _make_key(query)
            self._redis.hset(
                key,
                mapping={
                    "embedding": json.dumps(embedding),
                    "response": json.dumps(response),
                },
            )
            self._redis.expire(key, self._ttl)
            self._logger.info("semantic_cache_set", key=key)
        except redis.RedisError as exc:
            self._logger.warning("semantic_cache_unavailable_set", error=str(exc))

    def invalidate(self, pattern: str = "*") -> int:
        """Delete all cache keys matching *pattern*.

        Returns the number of keys deleted.  Raises if Redis is unavailable
        (caller should decide how to handle invalidation failures).
        """
        full_pattern = f"{_KEY_PREFIX}{pattern}"
        keys: list[bytes] = self._redis.keys(full_pattern)
        if not keys:
            return 0
        deleted: int = self._redis.delete(*keys)
        self._logger.info(
            "semantic_cache_invalidated",
            pattern=full_pattern,
            count=deleted,
        )
        return deleted


# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in [−1, 1].  Returns 0.0 for zero-norm vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _make_key(query: str) -> str:
    """Deterministic Redis key derived from the query text."""
    digest = hashlib.sha256(query.encode()).hexdigest()[:16]
    return f"{_KEY_PREFIX}{digest}"
