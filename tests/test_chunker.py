import pytest
from langchain.schema import Document

from ingestion.chunker import DocumentChunker


def test_chunk_returns_documents(chunker):
    docs = [Document(page_content="word " * 100, metadata={"source": "x"})]
    result = chunker.chunk(docs)
    assert len(result) >= 1
    assert all(isinstance(d, Document) for d in result)


def test_chunk_respects_max_size(chunker):
    docs = [Document(page_content="word " * 200, metadata={})]
    result = chunker.chunk(docs)
    for chunk in result:
        assert len(chunk.page_content) <= chunker.chunk_size + 20  # small tolerance


def test_chunk_overlap_is_applied():
    chunker = DocumentChunker(chunk_size=50, chunk_overlap=20)
    text = "abcdefghij " * 20
    docs = [Document(page_content=text, metadata={})]
    result = chunker.chunk(docs)
    assert len(result) > 1


def test_chunk_empty_document_list(chunker):
    result = chunker.chunk([])
    assert result == []


def test_chunk_text_empty_string(chunker):
    result = chunker.chunk_text("")
    assert result == []


def test_chunk_text_whitespace_only(chunker):
    result = chunker.chunk_text("   \n\t  ")
    assert result == []


def test_chunk_text_preserves_metadata(chunker):
    result = chunker.chunk_text("some content here " * 10, metadata={"source": "test"})
    assert all(c.metadata.get("source") == "test" for c in result)


def test_custom_chunk_size_overrides_config():
    small = DocumentChunker(chunk_size=50, chunk_overlap=5)
    large = DocumentChunker(chunk_size=500, chunk_overlap=50)
    text = "word " * 200
    docs = [Document(page_content=text, metadata={})]
    assert len(small.chunk(docs)) > len(large.chunk(docs))
