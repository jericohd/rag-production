import re
import threading

from langchain.schema import Document
from rank_bm25 import BM25Okapi

from config import settings


class BM25Retriever:
    def __init__(self, documents: list[Document], top_k: int | None = None):
        self.documents = documents
        self.top_k = top_k or settings.top_k
        tokenized = [self._tokenize(doc.page_content) for doc in documents]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def retrieve(self, query: str, tenant: str | None = None) -> list[Document]:
        if not self._bm25 or not self.documents:
            return []
        scores = self._bm25.get_scores(self._tokenize(query))
        ranked = sorted(
            zip(self.documents, scores), key=lambda x: x[1], reverse=True
        )
        return [doc for doc, score in ranked[: self.top_k] if score > 0]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())


class StoreBM25Retriever:
    """BM25 sobre lo que hay en la base, un índice por empresa.

    ponytail: el índice vive en memoria y se rehace cuando cambia el marcador de la base (sirve con
    varios procesos). Con más de ~100 mil fragmentos por empresa, pasar a un índice de texto en Postgres.
    """

    def __init__(self, store, top_k: int | None = None):
        self._store = store
        self._top_k = top_k
        self._indices: dict[str, tuple[tuple, BM25Retriever]] = {}
        self._lock = threading.Lock()

    def retrieve(self, query: str, tenant: str) -> list[Document]:
        marca = self._store.marker(tenant)
        guardado = self._indices.get(tenant)
        if guardado is None or guardado[0] != marca:
            with self._lock:
                guardado = self._indices.get(tenant)
                if guardado is None or guardado[0] != marca:
                    guardado = (marca, BM25Retriever(self._store.load(tenant), self._top_k))
                    self._indices[tenant] = guardado
        return guardado[1].retrieve(query)
