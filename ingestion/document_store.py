"""Documentos con versión, separados por empresa (tenant).

Subir otra vez el mismo ``doc_id`` lo reemplaza en una sola transacción: o queda la versión nueva
completa, o sigue la anterior. Nunca ninguna, nunca las dos.
"""

from __future__ import annotations

import json
import uuid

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
_COL = "(SELECT uuid FROM langchain_pg_collection WHERE name = :col)"
_DOC = _MIOS + " AND cmetadata->>'doc_id' = :doc_id"


class DocumentStore:
    def __init__(self, embedder: EmbeddingPipeline | None = None, engine=None) -> None:
        self._embedder = embedder or EmbeddingPipeline()
        self._engine = engine or get_engine()
        self._chunker = DocumentChunker()
        with self._engine.begin() as c:
            c.execute(text("SELECT pg_advisory_xact_lock(7263002)"))  # varios procesos arrancando a la vez
            c.execute(text("CREATE TABLE IF NOT EXISTS rag_cambios "
                           "(col text, tenant text, n bigint NOT NULL, PRIMARY KEY (col, tenant))"))

    def upsert(self, tenant: str, doc_id: str, content: str, metadata: dict | None = None) -> list[str]:
        # tenant y doc_id van al final: quien sube no puede cambiarlos desde metadata.
        meta = {**(metadata or {}), "tenant": tenant, "doc_id": doc_id}
        textos = [c.page_content for c in self._chunker.chunk_text(content)]
        if not textos:
            return []
        vectores = self._embedder.embeddings.embed_documents(textos)  # lo lento y falible, antes de tocar la base
        filas = [
            {"id": str(uuid.uuid4()), "col": settings.collection_name, "e": json.dumps(v), "d": t, "m": json.dumps(meta)}
            for t, v in zip(textos, vectores, strict=True)
        ]
        with self._engine.begin() as c:
            self._formarse(c, tenant, doc_id)
            c.execute(text(f"DELETE FROM langchain_pg_embedding WHERE {_DOC}"), self._params(tenant, doc_id))
            c.execute(
                text(
                    "INSERT INTO langchain_pg_embedding (id, collection_id, embedding, document, cmetadata) "
                    f"VALUES (:id, {_COL}, CAST(:e AS vector), :d, CAST(:m AS jsonb))"
                ),
                filas,
            )
            self._marcar_cambio(c, tenant)
        logger.info("document_upserted", tenant=tenant, doc_id=doc_id, chunks=len(filas))
        return [f["id"] for f in filas]

    def delete(self, tenant: str, doc_id: str) -> int:
        with self._engine.begin() as c:
            self._formarse(c, tenant, doc_id)
            n = c.execute(
                text(f"DELETE FROM langchain_pg_embedding WHERE {_DOC}"), self._params(tenant, doc_id)
            ).rowcount
            if n:
                self._marcar_cambio(c, tenant)
        logger.info("document_deleted", tenant=tenant, doc_id=doc_id, chunks=n)
        return n

    def marker(self, tenant: str) -> int:
        """Número que sólo sube cuando la empresa cambia sus documentos: lo guardado con uno viejo nunca vuelve a servir."""
        with self._engine.connect() as c:
            return c.execute(text("SELECT n FROM rag_cambios WHERE col = :col AND tenant = :tenant"),
                             self._params(tenant)).scalar() or 0

    def _marcar_cambio(self, c, tenant: str) -> None:
        # Va al final de la transacción para no detener a otras subidas de la misma empresa mientras tanto.
        c.execute(text("INSERT INTO rag_cambios VALUES (:col, :tenant, 1) "
                       "ON CONFLICT (col, tenant) DO UPDATE SET n = rag_cambios.n + 1"), self._params(tenant))

    def load(self, tenant: str) -> list[Document]:
        with self._engine.connect() as c:
            filas = c.execute(
                text(f"SELECT document, cmetadata FROM langchain_pg_embedding WHERE {_MIOS} ORDER BY id"),
                self._params(tenant),
            )
            return [Document(page_content=d, metadata=m) for d, m in filas]

    @staticmethod
    def _formarse(c, tenant: str, doc_id: str) -> None:
        """Un candado por documento: subir y borrar a la vez se forman, y gana el último."""
        c.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"), {"k": json.dumps([tenant, doc_id])})

    @staticmethod
    def _params(tenant: str, doc_id: str | None = None) -> dict:
        p = {"col": settings.collection_name, "tenant": tenant}
        return p if doc_id is None else {**p, "doc_id": doc_id}
