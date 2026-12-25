from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain.schema import Document

from api.deps import check_health
from api.main import app
from api.routes.query import _get_retriever
from evals.hallucination_detector import FaithfulnessResult
from retrieval.retriever import ProductionRetriever, RetrievalResult
from tests.conftest import LLAVE

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ok_retriever() -> ProductionRetriever:
    r = MagicMock(spec=ProductionRetriever)
    r.retrieve.return_value = RetrievalResult(
        documents=[Document(page_content="RAG is great.", metadata={"source": "doc1"})],
        scores=[0.95],
        fallback=False,
        latency_ms=42.0,
        docs_pre_rerank=5,
    )
    return r


def _make_fallback_retriever() -> ProductionRetriever:
    r = MagicMock(spec=ProductionRetriever)
    r.retrieve.return_value = RetrievalResult(
        documents=[],
        scores=[],
        fallback=True,
        latency_ms=5.0,
        docs_pre_rerank=0,
    )
    return r


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client_ok():
    retriever = _make_ok_retriever()

    fiel = MagicMock()
    fiel.evaluate.return_value = FaithfulnessResult(True, 0.9, 1)
    with patch("api.routes.query._get_online_evaluator", return_value=fiel), \
         patch("api.routes.query._get_llm") as mock_llm:
        llm_instance = MagicMock()
        llm_instance.invoke.return_value = MagicMock(content="RAG is great.", usage_metadata={"input_tokens": 50, "output_tokens": 5})
        mock_llm.return_value = llm_instance
        app.dependency_overrides[_get_retriever] = lambda: retriever
        yield TestClient(app, headers=LLAVE)
    app.dependency_overrides.clear()


@pytest.fixture
def client_fallback():
    retriever = _make_fallback_retriever()
    app.dependency_overrides[_get_retriever] = lambda: retriever
    yield TestClient(app, headers=LLAVE)
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def test_health(client_ok):
    app.dependency_overrides[check_health] = lambda: {"database": True}
    resp = client_ok.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Query — happy path
# ---------------------------------------------------------------------------

def test_query_returns_200(client_ok):
    resp = client_ok.post("/v1/query", json={"query": "What is RAG?"})
    assert resp.status_code == 200


def test_query_response_shape(client_ok):
    resp = client_ok.post("/v1/query", json={"query": "What is RAG?"})
    body = resp.json()
    assert "answer" in body
    assert "sources" in body
    assert "fallback" in body
    assert "latency_ms" in body


def test_query_fallback_false_when_docs_found(client_ok):
    resp = client_ok.post("/v1/query", json={"query": "What is RAG?"})
    assert resp.json()["fallback"] is False


# ---------------------------------------------------------------------------
# Query — fallback path (0 results)
# ---------------------------------------------------------------------------

def test_query_fallback_true_when_no_docs(client_fallback):
    resp = client_fallback.post("/v1/query", json={"query": "zzzzz irrelevant"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is True
    assert body["sources"] == []
    assert len(body["answer"]) > 0  # Fallback message must be present


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------

def test_query_empty_string_rejected(client_ok):
    resp = client_ok.post("/v1/query", json={"query": ""})
    assert resp.status_code == 422


def test_query_missing_field_rejected(client_ok):
    resp = client_ok.post("/v1/query", json={})
    assert resp.status_code == 422


def test_query_too_long_rejected(client_ok):
    resp = client_ok.post("/v1/query", json={"query": "x" * 2001})
    assert resp.status_code == 422
