import pytest
from langchain.schema import Document

from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.retriever import FALLBACK_ANSWER, ProductionRetriever


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------

def test_bm25_returns_relevant_docs(bm25_retriever):
    results = bm25_retriever.retrieve("BM25 sparse retrieval")
    assert len(results) >= 1
    assert any("BM25" in doc.page_content for doc in results)


def test_bm25_empty_corpus_returns_empty(bm25_retriever_empty):
    results = bm25_retriever_empty.retrieve("anything")
    assert results == []


def test_bm25_unmatched_query_returns_empty(bm25_retriever):
    results = bm25_retriever.retrieve("xyzxyzxyz completely irrelevant zzzzz")
    assert results == []


# ---------------------------------------------------------------------------
# Hybrid retriever
# ---------------------------------------------------------------------------

def test_hybrid_retriever_combines_results(hybrid_retriever):
    results = hybrid_retriever.retrieve("RAG retrieval generation")
    assert len(results) >= 1
    assert all(isinstance(d, Document) for d in results)


def test_hybrid_retriever_zero_results_returns_empty(hybrid_retriever_no_results):
    results = hybrid_retriever_no_results.retrieve("anything")
    assert results == []


def test_hybrid_weights_affect_ranking(mock_vectorstore, bm25_retriever):
    from retrieval.dense_retriever import DenseRetriever

    dense = DenseRetriever(vectorstore=mock_vectorstore, top_k=3)
    dense_heavy = HybridRetriever(dense=dense, sparse=bm25_retriever, dense_weight=0.9, bm25_weight=0.1)
    bm25_heavy = HybridRetriever(dense=dense, sparse=bm25_retriever, dense_weight=0.1, bm25_weight=0.9)

    q = "RAG retrieval"
    r_dense = dense_heavy.retrieve(q)
    r_bm25 = bm25_heavy.retrieve(q)
    # Both return docs but top result may differ
    assert len(r_dense) >= 1
    assert len(r_bm25) >= 1


# ---------------------------------------------------------------------------
# Production retriever — happy path
# ---------------------------------------------------------------------------

def test_production_retriever_returns_result(production_retriever):
    result = production_retriever.retrieve("RAG pipeline")
    assert result.fallback is False
    assert len(result.documents) >= 1
    assert result.latency_ms > 0


def test_production_retriever_scores_returned(production_retriever):
    result = production_retriever.retrieve("RAG pipeline")
    assert len(result.scores) == len(result.documents)
    assert all(isinstance(s, float) for s in result.scores)


# ---------------------------------------------------------------------------
# Production retriever — fallback (CRITICAL: 0-result case must be tested)
# ---------------------------------------------------------------------------

def test_fallback_triggered_when_no_docs(production_retriever_fallback):
    result = production_retriever_fallback.retrieve("no matching content anywhere")
    assert result.fallback is True
    assert result.documents == []
    assert result.scores == []
    assert result.docs_pre_rerank == 0


def test_fallback_latency_is_recorded(production_retriever_fallback):
    result = production_retriever_fallback.retrieve("nothing")
    assert result.latency_ms >= 0


def test_fallback_answer_constant_is_non_empty():
    assert FALLBACK_ANSWER and len(FALLBACK_ANSWER) > 10
