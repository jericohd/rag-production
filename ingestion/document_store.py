"""Document versioning store — upsert and delete individual documents.

Each document is split into chunks and stored with its ``doc_id`` in the
LangChain metadata dict.  Versioning is implemented as a delete-then-reingest
pattern so callers never have to manage stale chunk IDs.

Raw SQL via psycopg is used to query the pgvector table directly for
``delete``, ``exists``, and ``list_docs`` operations that are not exposed by
the LangChain PGVector abstraction.
"""

from __future__ import annotations

from typing import Any

import psycopg

from config import settings
from ingestion.chunker import DocumentChunker
from ingestion.embedder import EmbeddingPipeline
from observability.logger import get_logger

logger = get_logger(__name__)

# The column name used by langchain-postgres to store JSON metadata.
_METADATA_COL = "cmetadata"
# The LangChain collection table (langchain_pg_embedding by default).
_TABLE = "langchain_pg_embedding"


class DocumentStore:
    """Versioned document store built on top of pgvector.

    Args:
        connection_string: libpq-style DSN.  Defaults to
            ``settings.postgres_url`` when *None*.
    """

    def __init__(self, connection_string: str | None = None) -> None:
        self._dsn = connection_string or settings.postgres_url
        self._conn: psycopg.Connection = psycopg.connect(self._dsn)
        self._chunker = DocumentChunker()
        self._embedder = EmbeddingPipeline()
        self._logger = logger

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def upsert(
        self,
        doc_id: str,
        content: str,
        metadata: dict | None = None,
    ) -> list[str]:
        """Replace all chunks for *doc_id* with freshly-ingested ones.

        Steps:
        1. Delete existing chunks for *doc_id* (idempotent if none exist).
        2. Chunk, embed, and store *content* with ``doc_id`` injected into
           each chunk's metadata.

        Returns:
            List of new chunk UUIDs assigned by the vector store.
        """
        self.delete(doc_id)

        base_meta = dict(metadata or {})
        base_meta["doc_id"] = doc_id

        chunks = self._chunker.chunk_text(content, metadata=base_meta)
        if not chunks:
            self._logger.warning("document_store_upsert_no_chunks", doc_id=doc_id)
            return []

        ids = self._embedder.ingest(chunks)
        self._logger.info(
            "document_store_upserted",
            doc_id=doc_id,
            chunks=len(chunks),
        )
        return ids

    def delete(self, doc_id: str) -> int:
        """Remove all chunks whose metadata contains ``doc_id``.

        Returns:
            Number of rows deleted (0 if *doc_id* was never indexed).
        """
        with self._conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {_TABLE} WHERE {_METADATA_COL}->>'doc_id' = %s",
                (doc_id,),
            )
            count: int = cur.rowcount
        self._conn.commit()
        self._logger.info("document_store_deleted", doc_id=doc_id, count=count)
        return count

    def list_docs(self) -> list[str]:
        """Return the distinct ``doc_id`` values currently indexed."""
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT DISTINCT {_METADATA_COL}->>'doc_id' AS doc_id "
                f"FROM {_TABLE} "
                f"WHERE {_METADATA_COL}->>'doc_id' IS NOT NULL"
            )
            rows = cur.fetchall()
        return [row[0] for row in rows]

    def exists(self, doc_id: str) -> bool:
        """Return ``True`` if at least one chunk for *doc_id* is indexed."""
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT COUNT(*) FROM {_TABLE} "
                f"WHERE {_METADATA_COL}->>'doc_id' = %s",
                (doc_id,),
            )
            row = cur.fetchone()
        return (row[0] if row else 0) > 0
