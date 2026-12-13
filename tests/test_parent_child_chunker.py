"""Tests for ParentChildChunker.

No LLM or API calls — pure in-process chunking logic.
"""

import pytest
from langchain.schema import Document

from ingestion.parent_child_chunker import ParentChildChunker


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

LONG_TEXT = (
    "The quick brown fox jumps over the lazy dog. " * 50  # ~2250 chars
)

SAMPLE_DOC = Document(
    page_content=LONG_TEXT,
    metadata={"source": "test_source", "author": "tester"},
)

SHORT_DOC = Document(
    page_content="Short document content.",
    metadata={"source": "short"},
)


@pytest.fixture
def chunker():
    return ParentChildChunker(child_chunk_size=128, parent_chunk_size=512, overlap=20)


@pytest.fixture
def chunked(chunker):
    child_chunks, parent_chunks = chunker.chunk([SAMPLE_DOC])
    return child_chunks, parent_chunks


# ---------------------------------------------------------------------------
# Test: child chunks are smaller than parent chunks (on average)
# ---------------------------------------------------------------------------

def test_child_chunks_smaller_than_parent_chunks(chunked):
    child_chunks, parent_chunks = chunked
    assert len(child_chunks) > 0
    assert len(parent_chunks) > 0

    avg_child_len = sum(len(c.page_content) for c in child_chunks) / len(child_chunks)
    avg_parent_len = sum(len(p.page_content) for p in parent_chunks) / len(parent_chunks)
    assert avg_child_len < avg_parent_len, (
        f"Average child ({avg_child_len:.0f} chars) should be smaller than "
        f"average parent ({avg_parent_len:.0f} chars)"
    )


def test_child_count_exceeds_parent_count(chunked):
    """More child chunks than parent chunks for a long document."""
    child_chunks, parent_chunks = chunked
    assert len(child_chunks) >= len(parent_chunks)


# ---------------------------------------------------------------------------
# Test: every child has a valid parent_id in metadata
# ---------------------------------------------------------------------------

def test_every_child_has_parent_id_in_metadata(chunked):
    child_chunks, parent_chunks = chunked
    parent_ids = {p.metadata["parent_id"] for p in parent_chunks}

    for child in child_chunks:
        assert "parent_id" in child.metadata, "Child chunk missing parent_id"
        assert child.metadata["parent_id"] in parent_ids, (
            f"Child parent_id '{child.metadata['parent_id']}' not found among parent chunks"
        )


def test_parent_chunks_have_parent_id_in_metadata(chunked):
    _, parent_chunks = chunked
    for parent in parent_chunks:
        assert "parent_id" in parent.metadata


# ---------------------------------------------------------------------------
# Test: get_parent returns correct parent for a child
# ---------------------------------------------------------------------------

def test_get_parent_returns_correct_parent(chunker, chunked):
    child_chunks, parent_chunks = chunked
    child = child_chunks[0]
    parent = chunker.get_parent(child, parent_chunks)

    assert parent is not None
    assert parent.metadata["parent_id"] == child.metadata["parent_id"]


def test_get_parent_content_contains_child_content_approximately(chunker, chunked):
    """The parent's text should be longer (it's the larger chunk context)."""
    child_chunks, parent_chunks = chunked
    child = child_chunks[0]
    parent = chunker.get_parent(child, parent_chunks)

    assert parent is not None
    assert len(parent.page_content) >= len(child.page_content)


# ---------------------------------------------------------------------------
# Test: get_parent returns None for unknown parent_id
# ---------------------------------------------------------------------------

def test_get_parent_returns_none_for_unknown_parent_id(chunker, chunked):
    _, parent_chunks = chunked
    orphan_child = Document(
        page_content="orphan",
        metadata={"parent_id": "nonexistent-uuid-0000"},
    )
    result = chunker.get_parent(orphan_child, parent_chunks)
    assert result is None


def test_get_parent_returns_none_when_child_has_no_parent_id(chunker, chunked):
    _, parent_chunks = chunked
    child_without_id = Document(page_content="no parent id here", metadata={})
    result = chunker.get_parent(child_without_id, parent_chunks)
    assert result is None


# ---------------------------------------------------------------------------
# Test: empty document list → empty result
# ---------------------------------------------------------------------------

def test_empty_document_list_returns_empty_tuples(chunker):
    child_chunks, parent_chunks = chunker.chunk([])
    assert child_chunks == []
    assert parent_chunks == []


# ---------------------------------------------------------------------------
# Test: metadata from original document preserved in both child and parent
# ---------------------------------------------------------------------------

def test_original_metadata_preserved_in_child_chunks(chunked):
    child_chunks, _ = chunked
    for child in child_chunks:
        assert child.metadata.get("source") == "test_source"
        assert child.metadata.get("author") == "tester"


def test_original_metadata_preserved_in_parent_chunks(chunked):
    _, parent_chunks = chunked
    for parent in parent_chunks:
        assert parent.metadata.get("source") == "test_source"
        assert parent.metadata.get("author") == "tester"


# ---------------------------------------------------------------------------
# Test: multiple documents produce independent parent_id namespaces
# ---------------------------------------------------------------------------

def test_multiple_documents_produce_unique_parent_ids(chunker):
    doc1 = Document(page_content="Alpha content " * 40, metadata={"source": "doc1"})
    doc2 = Document(page_content="Beta content " * 40, metadata={"source": "doc2"})

    child_chunks, parent_chunks = chunker.chunk([doc1, doc2])
    all_parent_ids = [p.metadata["parent_id"] for p in parent_chunks]

    # All parent_ids must be unique
    assert len(all_parent_ids) == len(set(all_parent_ids))


# ---------------------------------------------------------------------------
# Test: short document that fits in a single chunk
# ---------------------------------------------------------------------------

def test_short_document_produces_at_least_one_child_and_one_parent(chunker):
    child_chunks, parent_chunks = chunker.chunk([SHORT_DOC])
    assert len(child_chunks) >= 1
    assert len(parent_chunks) >= 1


def test_short_document_child_parent_id_links_correctly(chunker):
    child_chunks, parent_chunks = chunker.chunk([SHORT_DOC])
    child = child_chunks[0]
    parent = chunker.get_parent(child, parent_chunks)
    assert parent is not None
