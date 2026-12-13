from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from langchain.schema import Document

from retrieval.reranker import CrossEncoderReranker

DOCS = [
    Document(page_content="RAG combines retrieval with generation."),
    Document(page_content="BM25 is a sparse retrieval algorithm."),
    Document(page_content="Cross-encoders rerank candidate documents."),
]


@pytest.fixture
def reranker_with_mock_model():
    with patch("retrieval.reranker.CrossEncoder") as MockCE:
        instance = MockCE.return_value
        # Scores: doc[2] is most relevant, doc[0] second
        instance.predict.return_value = np.array([0.6, 0.3, 0.9])
        r = CrossEncoderReranker(top_k=2)
        yield r, instance


def test_reranker_returns_top_k(reranker_with_mock_model):
    reranker, _ = reranker_with_mock_model
    results = reranker.rerank("cross-encoder reranking", DOCS)
    assert len(results) == 2


def test_reranker_orders_by_score_descending(reranker_with_mock_model):
    reranker, _ = reranker_with_mock_model
    results = reranker.rerank("cross-encoder reranking", DOCS)
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_reranker_top_result_is_highest_scored(reranker_with_mock_model):
    reranker, _ = reranker_with_mock_model
    results = reranker.rerank("cross-encoder reranking", DOCS)
    top_doc, top_score = results[0]
    assert "cross-encoder" in top_doc.page_content.lower()
    assert top_score == pytest.approx(0.9)


def test_reranker_empty_input_returns_empty(reranker_with_mock_model):
    reranker, model = reranker_with_mock_model
    results = reranker.rerank("any query", [])
    assert results == []
    model.predict.assert_not_called()


def test_reranker_single_doc(reranker_with_mock_model):
    reranker, model = reranker_with_mock_model
    model.predict.return_value = np.array([0.75])
    results = reranker.rerank("query", [DOCS[0]])
    assert len(results) == 1
    assert results[0][1] == pytest.approx(0.75)
