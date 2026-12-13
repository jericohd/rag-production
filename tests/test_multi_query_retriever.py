"""Tests for MultiQueryRetriever.

All tests mock the LLM and HybridRetriever — no real API calls are made.
"""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pytest
from langchain.schema import Document

from retrieval.multi_query_retriever import MultiQueryRetriever


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

DOC_A = Document(page_content="RAG combines retrieval with generation.", metadata={"source": "a"})
DOC_B = Document(page_content="Dense retrieval uses embeddings.", metadata={"source": "b"})
DOC_C = Document(page_content="BM25 is a sparse ranking function.", metadata={"source": "c"})
DOC_D = Document(page_content="Cross-encoders rerank candidates.", metadata={"source": "d"})
DOC_E = Document(page_content="Langfuse tracks LLM traces.", metadata={"source": "e"})


def _make_llm_mock(reformulations: list[str]) -> MagicMock:
    llm = MagicMock()
    response = MagicMock()
    response.content = "\n".join(reformulations)
    llm.invoke.return_value = response
    return llm


def _make_hybrid_mock(side_effect=None, return_value=None) -> MagicMock:
    retriever = MagicMock()
    if side_effect is not None:
        retriever.retrieve.side_effect = side_effect
    else:
        retriever.retrieve.return_value = return_value or [DOC_A, DOC_B]
    return retriever


# ---------------------------------------------------------------------------
# Test: generates exactly n_queries reformulations
# ---------------------------------------------------------------------------

def test_generates_exactly_n_queries_reformulations():
    """LLM is called once and exactly n_queries reformulations are produced."""
    n = 3
    reformulations = [f"reformulation {i}" for i in range(n)]
    llm = _make_llm_mock(reformulations)
    hybrid = _make_hybrid_mock()

    retriever = MultiQueryRetriever(base_retriever=hybrid, llm=llm, n_queries=n)
    retriever.retrieve("original query")

    llm.invoke.assert_called_once()
    # The prompt must request exactly n_queries reformulations
    prompt_text = str(llm.invoke.call_args[0][0])
    assert str(n) in prompt_text


# ---------------------------------------------------------------------------
# Test: original query also included in retrieval
# ---------------------------------------------------------------------------

def test_original_query_included_in_retrieval():
    """The original query is always retrieved alongside the reformulations."""
    original_query = "What is retrieval augmented generation?"
    reformulations = ["How does RAG work?", "Explain RAG architecture"]
    llm = _make_llm_mock(reformulations)

    seen_queries: list[str] = []

    def track_retrieve(q: str) -> list[Document]:
        seen_queries.append(q)
        return [DOC_A]

    hybrid = MagicMock()
    hybrid.retrieve.side_effect = track_retrieve

    retriever = MultiQueryRetriever(base_retriever=hybrid, llm=llm, n_queries=2)
    retriever.retrieve(original_query)

    assert original_query in seen_queries


# ---------------------------------------------------------------------------
# Test: results are deduplicated — same doc from multiple queries counted once
# ---------------------------------------------------------------------------

def test_results_are_deduplicated():
    """A document appearing in multiple query results appears only once in output."""
    # All queries return the same document
    llm = _make_llm_mock(["rephrase 1", "rephrase 2"])
    hybrid = _make_hybrid_mock(return_value=[DOC_A, DOC_B])

    retriever = MultiQueryRetriever(base_retriever=hybrid, llm=llm, n_queries=2)
    results = retriever.retrieve("some query")

    # Check uniqueness by page_content
    seen_contents = [doc.page_content for doc in results]
    assert len(seen_contents) == len(set(seen_contents)), "Duplicate documents found in results"


# ---------------------------------------------------------------------------
# Test: deduplicated docs have boosted RRF score
# ---------------------------------------------------------------------------

def test_duplicate_doc_has_boosted_score():
    """A document appearing in multiple result lists gets a higher RRF score than unique ones."""
    # DOC_A appears in every query's result; DOC_B only in the first
    call_count = 0

    def varying_retrieve(q: str) -> list[Document]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return [DOC_A, DOC_B]
        return [DOC_A, DOC_C]

    llm = _make_llm_mock(["rephrase 1"])
    hybrid = MagicMock()
    hybrid.retrieve.side_effect = varying_retrieve

    retriever = MultiQueryRetriever(base_retriever=hybrid, llm=llm, n_queries=1)
    results = retriever.retrieve("query")

    contents = [doc.page_content for doc in results]
    assert DOC_A.page_content in contents
    # DOC_A (in both lists) should rank first
    assert contents[0] == DOC_A.page_content


# ---------------------------------------------------------------------------
# Test: LLM returns empty list → falls back to single query retrieval
# ---------------------------------------------------------------------------

def test_empty_llm_response_falls_back_to_original_query():
    """If the LLM returns no reformulations, retrieval is still run on the original query."""
    llm = _make_llm_mock([])  # empty reformulations
    hybrid = _make_hybrid_mock(return_value=[DOC_A])

    retriever = MultiQueryRetriever(base_retriever=hybrid, llm=llm, n_queries=3)
    results = retriever.retrieve("original only")

    # Must have called retrieve at least once (for the original query)
    hybrid.retrieve.assert_called()
    assert len(results) >= 1


# ---------------------------------------------------------------------------
# Test: parallel execution via ThreadPoolExecutor
# ---------------------------------------------------------------------------

def test_parallel_execution_uses_thread_pool_executor():
    """Retrieval must be performed in parallel using ThreadPoolExecutor."""
    llm = _make_llm_mock(["q1", "q2"])
    hybrid = _make_hybrid_mock(return_value=[DOC_A])

    with patch("retrieval.multi_query_retriever.ThreadPoolExecutor") as mock_executor_cls:
        mock_executor = MagicMock()
        mock_executor.__enter__ = MagicMock(return_value=mock_executor)
        mock_executor.__exit__ = MagicMock(return_value=False)

        mock_future = MagicMock()
        mock_future.result.return_value = [DOC_A]
        mock_executor.submit.return_value = mock_future
        mock_executor_cls.return_value = mock_executor

        retriever = MultiQueryRetriever(base_retriever=hybrid, llm=llm, n_queries=2)
        retriever.retrieve("test query")

        mock_executor_cls.assert_called()


# ---------------------------------------------------------------------------
# Test: n_queries default value
# ---------------------------------------------------------------------------

def test_default_n_queries_is_three():
    llm = _make_llm_mock(["r1", "r2", "r3"])
    hybrid = _make_hybrid_mock(return_value=[DOC_A])
    retriever = MultiQueryRetriever(base_retriever=hybrid, llm=llm)
    assert retriever.n_queries == 3


# ---------------------------------------------------------------------------
# Test: output is a flat list of Documents (not tuples)
# ---------------------------------------------------------------------------

def test_retrieve_returns_list_of_documents():
    llm = _make_llm_mock(["rephrase 1"])
    hybrid = _make_hybrid_mock(return_value=[DOC_A, DOC_B])

    retriever = MultiQueryRetriever(base_retriever=hybrid, llm=llm, n_queries=1)
    results = retriever.retrieve("query")

    assert isinstance(results, list)
    for item in results:
        assert isinstance(item, Document), f"Expected Document, got {type(item)}"
