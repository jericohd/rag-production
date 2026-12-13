"""Parent-child chunking strategy for improved RAG retrieval precision.

Small child chunks (default 128 chars) are indexed for precise dense retrieval.
Each child carries a ``parent_id`` metadata key that links to the larger parent
chunk (default 512 chars), which is fetched at generation time to supply the
LLM with richer context.

Both child and parent chunks preserve all metadata from the original document.
"""

import uuid
from typing import Optional

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from config import settings
from observability.logger import get_logger, measure_ms

logger = get_logger(__name__)


class ParentChildChunker:
    """Split documents into linked parent/child chunk pairs.

    Args:
        child_chunk_size:  Target character length for child chunks (default 128).
        parent_chunk_size: Target character length for parent chunks (default 512).
        overlap:           Character overlap applied to both splitters (default 20).
    """

    def __init__(
        self,
        child_chunk_size: int = 128,
        parent_chunk_size: int = 512,
        overlap: int = 20,
    ) -> None:
        self.child_chunk_size = child_chunk_size
        self.parent_chunk_size = parent_chunk_size
        self.overlap = overlap

        self._parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=overlap,
            length_function=len,
        )
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=overlap,
            length_function=len,
        )

    def chunk(
        self, documents: list[Document]
    ) -> tuple[list[Document], list[Document]]:
        """Split *documents* into linked child and parent chunk pairs.

        Each parent chunk receives a unique ``parent_id`` (UUID4) in its
        metadata. Every child chunk produced from that parent carries the same
        ``parent_id``, forming a lookup link. All original document metadata is
        copied into both child and parent chunks.

        Args:
            documents: Source documents to chunk.

        Returns:
            A ``(child_chunks, parent_chunks)`` tuple. Both lists are empty when
            *documents* is empty.
        """
        if not documents:
            return [], []

        all_child_chunks: list[Document] = []
        all_parent_chunks: list[Document] = []

        with measure_ms() as t:
            for doc in documents:
                parent_splits = self._parent_splitter.split_documents([doc])

                for parent_split in parent_splits:
                    parent_id = str(uuid.uuid4())

                    # Build parent chunk with parent_id injected into metadata
                    parent_metadata = {**parent_split.metadata, "parent_id": parent_id}
                    parent_chunk = Document(
                        page_content=parent_split.page_content,
                        metadata=parent_metadata,
                    )
                    all_parent_chunks.append(parent_chunk)

                    # Build child chunks from this parent's text, not the full doc,
                    # so child boundaries stay within parent boundaries.
                    child_source = Document(
                        page_content=parent_split.page_content,
                        metadata=parent_split.metadata,
                    )
                    child_splits = self._child_splitter.split_documents([child_source])

                    for child_split in child_splits:
                        child_metadata = {
                            **child_split.metadata,
                            "parent_id": parent_id,
                        }
                        child_chunk = Document(
                            page_content=child_split.page_content,
                            metadata=child_metadata,
                        )
                        all_child_chunks.append(child_chunk)

        logger.info(
            "parent_child_chunked",
            n_source_docs=len(documents),
            n_parent_chunks=len(all_parent_chunks),
            n_child_chunks=len(all_child_chunks),
            latency_ms=t["ms"],
        )

        return all_child_chunks, all_parent_chunks

    def get_parent(
        self, child: Document, parent_chunks: list[Document]
    ) -> Optional[Document]:
        """Look up the parent chunk for a given child chunk.

        Args:
            child:         A child chunk with a ``parent_id`` in its metadata.
            parent_chunks: The list of parent chunks returned by :meth:`chunk`.

        Returns:
            The matching :class:`~langchain.schema.Document` parent, or ``None``
            if *child* has no ``parent_id`` or no match is found.
        """
        parent_id = child.metadata.get("parent_id")
        if not parent_id:
            return None

        for parent in parent_chunks:
            if parent.metadata.get("parent_id") == parent_id:
                return parent

        return None
