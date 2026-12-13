"""Tests for HyDERetriever.

All tests mock the LLM and DenseRetriever — no real API calls are made.
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain.schema import Document

from retrieval.hyde_retriever import HyDERetriever


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_DOCS_WITH_SCORES: list[tuple[Document, float]] = [
    (Document(page_content="HyDE generates hypothetical answers.", metadata={"source": "a"}), 0.91),
    (Document(page_content="Dense retrieval uses vector similarity.", metadata={"source": "b"}), 0.82),
]


@pytest.fixture
def mock_dense_retriever():
    retriever = MagicMock()
    retriever.retrieve.return_value = SAMPLE_DOCS_WITH_SCORES
    return retriever


@pytest.fixture
def mock_llm():
    """ChatOpenAI mock that returns a hypothesis string via .invoke()."""
    llm = MagicMock()
    response = MagicMock()
    response.content = "A hypothetical answer about the topic."
    llm.invoke.return_value = response
    return llm


@pytest.fixture
def hyde_retriever(mock_dense_retriever, mock_llm):
    return HyDERetriever(dense=mock_dense_retriever, llm=mock_llm)


# ---------------------------------------------------------------------------
# Test: hypothesis is passed to dense retriever, not the raw query
# ---------------------------------------------------------------------------

def test_hypothesis_passed_to_dense_not_query(mock_dense_retriever, mock_llm):
    """The dense retriever must receive the hypothesis, never the raw query."""
    hypothesis = "This is a precise hypothetical answer."
    mock_llm.invoke.return_value.content = hypothesis

    retriever = HyDERetriever(dense=mock_dense_retriever, llm=mock_llm)
    raw_query = "What is the capital of France?"
    retriever.retrieve(raw_query)

    called_with = mock_dense_retriever.retrieve.call_args[0][0]
    assert called_with == hypothesis
    assert called_with != raw_query


# ---------------------------------------------------------------------------
# Test: LLM failure raises clearly — no silent fallback to raw query
# ---------------------------------------------------------------------------

def test_llm_failure_raises_exception(mock_dense_retriever, mock_llm):
    """If the LLM raises, HyDERetriever must propagate the exception — no swallowing."""
    mock_llm.invoke.side_effect = RuntimeError("LLM timeout")

    retriever = HyDERetriever(dense=mock_dense_retriever, llm=mock_llm)
    with pytest.raises(RuntimeError, match="LLM timeout"):
        retriever.retrieve("some query")

    # Dense retriever must NOT have been called (no silent fallback)
    mock_dense_retriever.retrieve.assert_not_called()


# ---------------------------------------------------------------------------
# Test: empty hypothesis still calls dense retriever
# ---------------------------------------------------------------------------

def test_empty_hypothesis_still_calls_dense(mock_dense_retriever, mock_llm):
    """Even if the LLM returns an empty string, dense retrieval is still attempted."""
    mock_llm.invoke.return_value.content = ""

    retriever = HyDERetriever(dense=mock_dense_retriever, llm=mock_llm)
    retriever.retrieve("any query")

    mock_dense_retriever.retrieve.assert_called_once_with("")


# ---------------------------------------------------------------------------
# Test: retrieve returns list of (Document, float) tuples
# ---------------------------------------------------------------------------

def test_retrieve_returns_list_of_doc_score_tuples(hyde_retriever):
    results = hyde_retriever.retrieve("What is RAG?")

    assert isinstance(results, list)
    assert len(results) > 0
    for item in results:
        assert isinstance(item, tuple), f"Expected tuple, got {type(item)}"
        assert len(item) == 2
        doc, score = item
        assert isinstance(doc, Document)
        assert isinstance(score, float)


# ---------------------------------------------------------------------------
# Test: LLM is invoked with a prompt that includes the original query
# ---------------------------------------------------------------------------

def test_llm_invoked_with_query_context(mock_dense_retriever, mock_llm):
    """The prompt sent to the LLM must reference the original query."""
    query = "Explain vector databases"
    retriever = HyDERetriever(dense=mock_dense_retriever, llm=mock_llm)
    retriever.retrieve(query)

    call_args = mock_llm.invoke.call_args
    # The prompt is passed as the first positional argument (a list of messages or a string)
    prompt_arg = call_args[0][0]
    prompt_text = str(prompt_arg)
    assert query in prompt_text


# ---------------------------------------------------------------------------
# Test: retrieve propagates whatever the dense retriever returns
# ---------------------------------------------------------------------------

def test_retrieve_returns_dense_results_unchanged(mock_dense_retriever, mock_llm):
    """HyDERetriever is a thin wrapper — it must forward dense results exactly."""
    retriever = HyDERetriever(dense=mock_dense_retriever, llm=mock_llm)
    results = retriever.retrieve("some query")
    assert results == SAMPLE_DOCS_WITH_SCORES
