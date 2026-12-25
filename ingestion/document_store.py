"""Documentos con versión, separados por empresa (tenant).

Subir otra vez el mismo ``doc_id`` lo reemplaza: primero se guarda la versión nueva y sólo
entonces se retira la anterior. Si el proveedor de embeddings falla, el documento viejo sigue.
"""

from __future__ import annotations

import time

from langchain.schema import Document
from sqlalchemy import text

from config import settings
from db import get_engine
from ingestion.chunker import DocumentChunker
from ingestion.embedder import EmbeddingPipeline
from observability.logger import get_logger

logger = get_logger(__name__)

_MIOS = """
    collection_id = (SELECT uuid FROM langchain_pg_collection WHERE name = :col)
    AND cmetadata->>'tenant' = :tenant
"""
_DOC = _MIOS + " AND cmetadata->>'doc_id' = :doc_id"


class DocumentStore:
    def __init__(self, embedder: EmbeddingPipeline | None = None, engine=None) -> None:
        self._embedder = embedder or EmbeddingPipeline()
        self._engine = engine or get_engine()
        self._chunker = DocumentChunker()

    def upsert(self, tenant: str, doc_id: str, content: str, metadata: dict | None = None) -> list[str]:
        # tenant, doc_id y version van al final: quien sube no puede cambiarlos desde metadata.
        meta = {**(metadata or {}), "tenant": tenant, "doc_id": doc_id, "version": time.time_ns()}
        chunks = self._chunker.chunk_text(content, metadata=meta)
        if not chunks:
            return []
        ids = self._embedder.ingest(chunks)
        # Borra todo lo que no sea la versión más nueva. Con dos subidas a la vez, la última en
        # terminar deja sólo una versión.
        with self._engine.begin() as c:
            c.execute(
                text(
                    f"DELETE FROM langchain_pg_embedding WHERE {_DOC} AND "
                    f"COALESCE((cmetadata->>'version')::bigint, 0) < (SELECT "
                    f"MAX(COALESCE((cmetadata->>'version')::bigint, 0)) FROM langchain_pg_embedding WHERE {_DOC})"
                ),
                self._params(tenant, doc_id),
            )
        logger.info("document_upserted", tenant=tenant, doc_id=doc_id, chunks=len(chunks))
        return ids

    def delete(self, tenant: str, doc_id: str) -> int:
        with self._engine.begin() as c:
            n = c.execute(
                text(f"DELETE FROM langchain_pg_embedding WHERE {_DOC}"), self._params(tenant, doc_id)
            ).rowcount
        logger.info("document_deleted", tenant=tenant, doc_id=doc_id, chunks=n)
        return n

    def marker(self, tenant: str) -> tuple:
        """Cambia cada vez que la empresa sube, reemplaza o borra algo."""
        with self._engine.connect() as c:
            return tuple(
                c.execute(
                    text(
                        "SELECT COUNT(*), COALESCE(MAX(xmin::text::bigint), 0) "
                        f"FROM langchain_pg_embedding WHERE {_MIOS}"
                    ),
                    self._params(tenant),
                ).one()
            )

    def load(self, tenant: str) -> list[Document]:
        with self._engine.connect() as c:
            filas = c.execute(
                text(f"SELECT document, cmetadata FROM langchain_pg_embedding WHERE {_MIOS} ORDER BY id"),
                self._params(tenant),
            )
            return [Document(page_content=d, metadata=m) for d, m in filas]

    @staticmethod
    def _params(tenant: str, doc_id: str | None = None) -> dict:
        p = {"col": settings.collection_name, "tenant": tenant}
        return p if doc_id is None else {**p, "doc_id": doc_id}
