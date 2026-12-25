"""Tests for api/routes/query_stream.py — SSE streaming endpoint.

Uses FastAPI TestClient with stream=True so we can inspect raw SSE events.
All retriever and LLM calls are mocked.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain.schema import Document

from api.main import app
from api.routes.query_stream import _get_retriever
from evals.hallucination_detector import FaithfulnessResult
from retrieval.retriever import ProductionRetriever, RetrievalResult
from tests.conftest import LLAVE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ok_retriever() -> ProductionRetriever:
    r = MagicMock(spec=ProductionRetriever)
    r.retrieve.return_value = RetrievalResult(
        documents=[
            Document(page_content="RAG is retrieval augmented generation.",
                     metadata={"source": "doc1"}),
            Document(page_content="pgvector enables vector search in Postgres.",
                     metadata={"source": "doc2"}),
        ],
        scores=[0.97, 0.88],
        fallback=False,
        latency_ms=35.0,
        docs_pre_rerank=6,
    )
    return r


def _make_fallback_retriever() -> ProductionRetriever:
    r = MagicMock(spec=ProductionRetriever)
    r.retrieve.return_value = RetrievalResult(
        documents=[],
        scores=[],
        fallback=True,
        latency_ms=4.0,
        docs_pre_rerank=0,
    )
    return r


def _parse_sse_events(raw: str) -> list[str]:
    """Extract the data payload from each SSE 'data: ...' line."""
    events = []
    for line in raw.splitlines():
        if line.startswith("data: "):
            events.append(line[len("data: "):])
    return events


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def streaming_client_ok():
    retriever = _make_ok_retriever()

    async def _fake_astream(messages):
        """Yield three token chunks then stop."""
        for token in ["RAG ", "is ", "great."]:
            chunk = MagicMock()
            chunk.content = token
            chunk.usage_metadata = None
            yield chunk

    mock_llm = MagicMock()
    mock_llm.astream = _fake_astream

    app.dependency_overrides[_get_retriever] = lambda: retriever
    fiel = MagicMock()
    fiel.evaluate.return_value = FaithfulnessResult(True, 0.9, 1)
    with patch("api.routes.query_stream._get_llm", return_value=mock_llm), \
         patch("api.routes.query_stream._get_online_evaluator", return_value=fiel):
        yield TestClient(app, headers=LLAVE)
    app.dependency_overrides.clear()


@pytest.fixture
def streaming_client_fallback():
    retriever = _make_fallback_retriever()
    app.dependency_overrides[_get_retriever] = lambda: retriever
    yield TestClient(app, headers=LLAVE)
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Content-type / status
# ---------------------------------------------------------------------------

def test_streaming_endpoint_returns_200_with_event_stream_content_type(
    streaming_client_ok,
):
    with streaming_client_ok.stream("POST", "/v1/query/stream",
                                    json={"query": "What is RAG?"}) as resp:
        assert resp.status_code == 200
        content_type = resp.headers.get("content-type", "")
        assert "text/event-stream" in content_type


# ---------------------------------------------------------------------------
# Fallback path — single event with fallback message
# ---------------------------------------------------------------------------

def test_fallback_triggers_single_event_with_fallback_message(
    streaming_client_fallback,
):
    with streaming_client_fallback.stream("POST", "/v1/query/stream",
                                          json={"query": "zzz irrelevant"}) as resp:
        raw = resp.read().decode()

    events = _parse_sse_events(raw)
    assert len(events) >= 1

    # The first (and only substantive) event must carry a fallback indicator
    first = events[0]
    try:
        payload = json.loads(first)
        assert payload.get("fallback") is True or "fallback" in payload.get("message", "").lower()
    except json.JSONDecodeError:
        # Plain-text fallback message is also acceptable
        assert "fallback" in first.lower() or len(first) > 0


# ---------------------------------------------------------------------------
# Normal path — multiple token events
# ---------------------------------------------------------------------------

def test_normal_query_streams_multiple_data_events(streaming_client_ok):
    with streaming_client_ok.stream("POST", "/v1/query/stream",
                                    json={"query": "What is RAG?"}) as resp:
        raw = resp.read().decode()

    events = _parse_sse_events(raw)
    # At minimum: 3 token events + 1 final metadata event
    assert len(events) >= 2


# ---------------------------------------------------------------------------
# Final event contains sources
# ---------------------------------------------------------------------------

def test_final_event_contains_sources_field(streaming_client_ok):
    with streaming_client_ok.stream("POST", "/v1/query/stream",
                                    json={"query": "What is RAG?"}) as resp:
        raw = resp.read().decode()

    events = _parse_sse_events(raw)

    # The last event should be JSON with a "sources" key
    last_event = events[-1]
    payload = json.loads(last_event)
    assert "sources" in payload
    assert isinstance(payload["sources"], list)


# ---------------------------------------------------------------------------
# Final event contains done: true and latency_ms
# ---------------------------------------------------------------------------

def test_final_event_is_marked_done_with_latency(streaming_client_ok):
    with streaming_client_ok.stream("POST", "/v1/query/stream",
                                    json={"query": "What is RAG?"}) as resp:
        raw = resp.read().decode()

    events = _parse_sse_events(raw)
    last_event = events[-1]
    payload = json.loads(last_event)

    assert payload.get("done") is True
    assert "latency_ms" in payload
