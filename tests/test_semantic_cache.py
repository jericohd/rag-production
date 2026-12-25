"""Tests for cache/semantic_cache.py.

All Redis and embedding calls are mocked — no real connections required.
"""

import json
from unittest.mock import MagicMock, patch, call

import numpy as np
import pytest
import redis

from cache.semantic_cache import CacheResult, SemanticCache


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_embeddings(vectors: list[list[float]]) -> MagicMock:
    """Return a mock LangChain Embeddings object.

    embed_documents returns *vectors* in order.
    embed_query returns the first vector (reused for simplicity unless
    overridden per test).
    """
    mock = MagicMock()
    mock.embed_documents.return_value = vectors
    mock.embed_query.return_value = vectors[0] if vectors else [0.0]
    return mock


def _unit_vec(dim: int = 4, idx: int = 0) -> list[float]:
    """Return a simple unit-like vector. idx shifts which component is dominant."""
    v = [0.0] * dim
    v[idx % dim] = 1.0
    return v


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_redis():
    """Patched Redis client with a realistic key store."""
    client = MagicMock()
    client.ping.return_value = True
    return client


@pytest.fixture
def cache(mock_redis):
    """SemanticCache with mocked Redis and embeddings."""
    embeddings = _make_embeddings([[1.0, 0.0, 0.0, 0.0]])
    with patch("cache.semantic_cache.redis.Redis.from_url", return_value=mock_redis):
        sc = SemanticCache(
            embeddings=embeddings,
            redis_url="redis://localhost:6379",
            similarity_threshold=0.95,
            ttl_seconds=3600,
        )
    return sc, mock_redis, embeddings


# ---------------------------------------------------------------------------
# get() — cache hit
# ---------------------------------------------------------------------------

def test_get_returns_hit_when_similarity_above_threshold(cache):
    sc, mock_redis, embeddings = cache

    stored_vec = [1.0, 0.0, 0.0, 0.0]          # identical → cosine sim = 1.0
    stored_response = {"answer": "hello", "sources": [], "fallback": False,
                       "latency_ms": 10.0, "docs_pre_rerank": 3}

    # Simulate one key in Redis
    mock_redis.scan_iter.return_value = [b"rag_cache:abc123"]
    mock_redis.hgetall.return_value = {
        b"embedding": json.dumps(stored_vec).encode(),
        b"response": json.dumps(stored_response).encode(),
        b"numbers": b"[]",
    }

    embeddings.embed_query.return_value = [1.0, 0.0, 0.0, 0.0]

    result = sc.get("What is RAG?", "acme")

    assert result.hit is True
    assert result.response == stored_response
    assert result.similarity >= 0.95


# ---------------------------------------------------------------------------
# get() — cache miss (low similarity)
# ---------------------------------------------------------------------------

def test_get_returns_miss_when_similarity_below_threshold(cache):
    sc, mock_redis, embeddings = cache

    stored_vec = [1.0, 0.0, 0.0, 0.0]
    stored_response = {"answer": "irrelevant", "sources": [], "fallback": False,
                       "latency_ms": 5.0, "docs_pre_rerank": 0}

    mock_redis.scan_iter.return_value = [b"rag_cache:xyz789"]
    mock_redis.hgetall.return_value = {
        b"embedding": json.dumps(stored_vec).encode(),
        b"response": json.dumps(stored_response).encode(),
        b"numbers": b"[]",
    }

    # Orthogonal vector → cosine similarity = 0.0
    embeddings.embed_query.return_value = [0.0, 1.0, 0.0, 0.0]

    result = sc.get("completely unrelated query", "acme")

    assert result.hit is False
    assert result.response is None
    assert result.similarity < 0.95


# ---------------------------------------------------------------------------
# get() — empty cache
# ---------------------------------------------------------------------------

def test_get_returns_miss_when_cache_empty(cache):
    sc, mock_redis, embeddings = cache

    mock_redis.scan_iter.return_value = []

    result = sc.get("any query", "acme")

    assert result.hit is False
    assert result.response is None
    assert result.similarity == 0.0


# ---------------------------------------------------------------------------
# set() — stores embedding and response
# ---------------------------------------------------------------------------

def test_set_stores_embedding_and_response(cache):
    sc, mock_redis, embeddings = cache

    embeddings.embed_query.return_value = [1.0, 0.0, 0.0, 0.0]
    response = {"answer": "stored", "sources": [], "fallback": False,
                "latency_ms": 8.0, "docs_pre_rerank": 2}

    sc.set("What is RAG?", response, "acme")

    # hset must have been called once
    assert mock_redis.hset.called


def test_set_applies_ttl(cache):
    sc, mock_redis, embeddings = cache

    embeddings.embed_query.return_value = [1.0, 0.0, 0.0, 0.0]
    response = {"answer": "ttl test", "sources": [], "fallback": False,
                "latency_ms": 1.0, "docs_pre_rerank": 1}

    sc.set("TTL query", response, "acme")

    # expire must have been called with the configured TTL
    assert mock_redis.expire.called
    expire_args = mock_redis.expire.call_args
    assert expire_args[0][1] == 3600


# ---------------------------------------------------------------------------
# Redis unavailable — get() returns miss, never raises
# ---------------------------------------------------------------------------

def test_get_returns_miss_on_redis_connection_error():
    embeddings = _make_embeddings([[1.0, 0.0, 0.0, 0.0]])
    broken_redis = MagicMock()
    broken_redis.scan_iter.side_effect = redis.ConnectionError("down")

    with patch("cache.semantic_cache.redis.Redis.from_url", return_value=broken_redis):
        sc = SemanticCache(embeddings=embeddings)

    result = sc.get("any query", "acme")

    assert result.hit is False
    assert result.response is None
    assert result.similarity == 0.0


# ---------------------------------------------------------------------------
# Redis unavailable — set() logs warning, never raises
# ---------------------------------------------------------------------------

def test_set_logs_warning_on_redis_connection_error():
    embeddings = _make_embeddings([[1.0, 0.0, 0.0, 0.0]])
    embeddings.embed_query.return_value = [1.0, 0.0, 0.0, 0.0]
    broken_redis = MagicMock()
    broken_redis.hset.side_effect = redis.ConnectionError("down")

    with patch("cache.semantic_cache.redis.Redis.from_url", return_value=broken_redis):
        sc = SemanticCache(embeddings=embeddings)

    # Must not raise
    with patch.object(sc._logger, "warning") as mock_warn:
        sc.set("query", {"answer": "x"}, "acme")
        assert mock_warn.called


def test_same_words_other_number_is_not_a_hit(cache):
    sc, mock_redis, _ = cache
    mock_redis.scan_iter.return_value = [b"k"]
    mock_redis.hgetall.return_value = {
        b"embedding": json.dumps([1.0, 0.0, 0.0, 0.0]).encode(), b"response": b'{"answer": "x"}', b"numbers": b'["12"]',
    }
    assert sc.get("garantía de 12 meses", "acme").hit is True
    assert sc.get("garantía de 24 meses", "acme").hit is False


def test_spaces_never_share_keys():
    from cache.semantic_cache import _make_key
    assert len({_make_key("q", s) for s in ("acme|1", "acme|2", "otra|1", "*")}) == 4
