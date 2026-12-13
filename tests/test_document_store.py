"""Tests for ingestion/document_store.py.

The DB connection is fully mocked — no real Postgres/pgvector required.
"""

from unittest.mock import MagicMock, patch, call

import pytest
from langchain.schema import Document

from ingestion.document_store import DocumentStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_embedder():
    """Mock EmbeddingPipeline whose ingest() returns predictable IDs."""
    embedder = MagicMock()
    embedder.ingest.side_effect = lambda docs: [f"chunk-{i}" for i in range(len(docs))]
    return embedder


@pytest.fixture
def mock_conn():
    """Mock psycopg connection with cursor context manager support."""
    conn = MagicMock()
    cur = MagicMock()
    # Support `with conn.cursor() as cur:`
    conn.cursor.return_value.__enter__ = MagicMock(return_value=cur)
    conn.cursor.return_value.__exit__ = MagicMock(return_value=False)
    return conn, cur


@pytest.fixture
def store(mock_embedder, mock_conn):
    conn, cur = mock_conn
    with patch("ingestion.document_store.psycopg.connect", return_value=conn), \
         patch("ingestion.document_store.EmbeddingPipeline", return_value=mock_embedder):
        ds = DocumentStore(connection_string="postgresql://fake/db")
    # Expose internals for assertion
    ds._conn = conn
    ds._cur = cur
    return ds, mock_embedder, conn, cur


# ---------------------------------------------------------------------------
# upsert()
# ---------------------------------------------------------------------------

def test_upsert_calls_delete_then_ingest(store):
    ds, embedder, conn, cur = store

    # delete() checks rowcount; set it to simulate 2 deleted rows
    cur.rowcount = 2

    ids = ds.upsert("doc-1", "Some content about RAG systems.")

    # delete SQL must have been executed before ingest
    assert cur.execute.called
    delete_call = cur.execute.call_args_list[0]
    sql_str = delete_call[0][0].lower() if delete_call[0] else ""
    assert "delete" in sql_str or "doc_id" in str(delete_call)

    # ingest must have been called
    assert embedder.ingest.called


def test_upsert_returns_non_empty_list_of_ids(store):
    ds, embedder, conn, cur = store
    cur.rowcount = 0

    ids = ds.upsert("doc-2", "Content with enough text to produce at least one chunk.")

    assert isinstance(ids, list)
    assert len(ids) > 0


def test_upsert_includes_doc_id_in_metadata(store):
    ds, embedder, conn, cur = store
    cur.rowcount = 0

    ds.upsert("doc-meta", "Sample content for metadata test.")

    # Verify ingest received documents whose metadata carries doc_id
    call_args = embedder.ingest.call_args[0][0]
    assert isinstance(call_args, list)
    assert len(call_args) > 0
    for doc in call_args:
        assert doc.metadata.get("doc_id") == "doc-meta"


# ---------------------------------------------------------------------------
# delete()
# ---------------------------------------------------------------------------

def test_delete_removes_chunks_by_doc_id_and_returns_count(store):
    ds, _, conn, cur = store
    cur.rowcount = 5

    count = ds.delete("doc-to-delete")

    assert count == 5
    assert cur.execute.called


def test_delete_on_nonexistent_doc_id_returns_zero(store):
    ds, _, conn, cur = store
    cur.rowcount = 0

    count = ds.delete("ghost-doc")

    assert count == 0


# ---------------------------------------------------------------------------
# exists()
# ---------------------------------------------------------------------------

def test_exists_returns_false_before_upsert(store):
    ds, embedder, conn, cur = store

    # Simulate no rows found
    cur.fetchone.return_value = (0,)

    assert ds.exists("new-doc") is False


def test_exists_returns_true_after_upsert(store):
    ds, embedder, conn, cur = store

    # First call: delete returns 0 (fresh doc), ingest returns IDs
    cur.rowcount = 0

    ds.upsert("existing-doc", "Content that will be indexed.")

    # Now simulate exists check finding 1 row
    cur.fetchone.return_value = (1,)

    assert ds.exists("existing-doc") is True


# ---------------------------------------------------------------------------
# list_docs()
# ---------------------------------------------------------------------------

def test_list_docs_returns_all_distinct_doc_ids(store):
    ds, _, conn, cur = store

    cur.fetchall.return_value = [("doc-a",), ("doc-b",), ("doc-c",)]

    docs = ds.list_docs()

    assert set(docs) == {"doc-a", "doc-b", "doc-c"}
    assert cur.execute.called


def test_list_docs_returns_empty_when_no_documents(store):
    ds, _, conn, cur = store

    cur.fetchall.return_value = []

    docs = ds.list_docs()

    assert docs == []
