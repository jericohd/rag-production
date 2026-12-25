import json
import os

# Antes de importar la app: la configuración se lee una sola vez. Las pruebas nunca usan tu .env.
os.environ.update({
    "OPENAI_API_KEY": "test",
    "POSTGRES_URL": os.environ.get("TEST_POSTGRES_URL", "postgresql+psycopg://u:p@localhost:1/test"),
    "COLLECTION_NAME": "pruebas",
    "REDIS_URL": "",  # test_e2e.py la enciende; las demás no deben tocar servicios
    "LANGFUSE_PUBLIC_KEY": "",
    "LANGFUSE_SECRET_KEY": "",
    "API_KEYS": json.dumps({
        "llave-de-prueba-ana-acme-0001": {"user": "ana", "tenant": "acme", "ingest": True},
        "llave-de-prueba-leo-acme-0002": {"user": "leo", "tenant": "acme"},
        "llave-de-prueba-eva-otra-0003": {"user": "eva", "tenant": "otra", "ingest": True},
    }),
})
LLAVE = {"X-API-Key": "llave-de-prueba-ana-acme-0001"}
LLAVE_LECTURA = {"X-API-Key": "llave-de-prueba-leo-acme-0002"}
LLAVE_OTRA = {"X-API-Key": "llave-de-prueba-eva-otra-0003"}

from unittest.mock import MagicMock, patch

import pytest
from langchain.schema import Document

from ingestion.chunker import DocumentChunker
from retrieval.bm25_retriever import BM25Retriever
from retrieval.dense_retriever import DenseRetriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import CrossEncoderReranker
from retrieval.retriever import ProductionRetriever

# ---------------------------------------------------------------------------
# Shared documents
# ---------------------------------------------------------------------------

SAMPLE_DOCS = [
    Document(page_content="RAG combines retrieval with generation.", metadata={"source": "doc1"}),
    Document(page_content="BM25 is a sparse retrieval algorithm.", metadata={"source": "doc2"}),
    Document(page_content="Cross-encoders rerank candidate documents.", metadata={"source": "doc3"}),
    Document(page_content="Langfuse provides LLM observability.", metadata={"source": "doc4"}),
    Document(page_content="RAGAS evaluates faithfulness and relevancy.", metadata={"source": "doc5"}),
]


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------

@pytest.fixture
def chunker():
    return DocumentChunker(chunk_size=100, chunk_overlap=10)


# ---------------------------------------------------------------------------
# Retrievers
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_vectorstore():
    vs = MagicMock()
    vs.similarity_search_with_score.return_value = [
        (SAMPLE_DOCS[0], 0.92),
        (SAMPLE_DOCS[1], 0.81),
        (SAMPLE_DOCS[2], 0.75),
    ]
    return vs


@pytest.fixture
def mock_empty_vectorstore():
    vs = MagicMock()
    vs.similarity_search_with_score.return_value = []
    return vs


@pytest.fixture
def dense_retriever(mock_vectorstore):
    return DenseRetriever(vectorstore=mock_vectorstore, top_k=3)


@pytest.fixture
def dense_retriever_empty(mock_empty_vectorstore):
    return DenseRetriever(vectorstore=mock_empty_vectorstore, top_k=3)


@pytest.fixture
def bm25_retriever():
    return BM25Retriever(documents=SAMPLE_DOCS, top_k=3)


@pytest.fixture
def bm25_retriever_empty():
    return BM25Retriever(documents=[], top_k=3)


@pytest.fixture
def hybrid_retriever(dense_retriever, bm25_retriever):
    return HybridRetriever(dense=dense_retriever, sparse=bm25_retriever)


@pytest.fixture
def hybrid_retriever_no_results(dense_retriever_empty, bm25_retriever_empty):
    return HybridRetriever(dense=dense_retriever_empty, sparse=bm25_retriever_empty)


# ---------------------------------------------------------------------------
# Reranker (mocked to avoid downloading models in CI)
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_reranker():
    reranker = MagicMock(spec=CrossEncoderReranker)
    reranker.rerank.return_value = [
        (SAMPLE_DOCS[0], 0.95),
        (SAMPLE_DOCS[2], 0.88),
    ]
    reranker.top_k = 2
    return reranker


@pytest.fixture
def mock_reranker_empty():
    reranker = MagicMock(spec=CrossEncoderReranker)
    reranker.rerank.return_value = []
    reranker.top_k = 2
    return reranker


# ---------------------------------------------------------------------------
# Production retriever
# ---------------------------------------------------------------------------

@pytest.fixture
def production_retriever(hybrid_retriever, mock_reranker):
    return ProductionRetriever(hybrid=hybrid_retriever, reranker=mock_reranker)


@pytest.fixture
def production_retriever_fallback(hybrid_retriever_no_results, mock_reranker_empty):
    return ProductionRetriever(
        hybrid=hybrid_retriever_no_results, reranker=mock_reranker_empty
    )


@pytest.fixture(autouse=True)
def limites_en_cero():
    from api.middleware.rate_limit import limiter
    limiter.reset()
