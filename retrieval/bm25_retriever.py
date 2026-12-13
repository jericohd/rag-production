from langchain.schema import Document
from rank_bm25 import BM25Okapi

from config import settings


class BM25Retriever:
    def __init__(self, documents: list[Document], top_k: int | None = None):
        self.documents = documents
        self.top_k = top_k or settings.top_k
        tokenized = [self._tokenize(doc.page_content) for doc in documents]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def retrieve(self, query: str) -> list[Document]:
        if not self._bm25 or not self.documents:
            return []
        scores = self._bm25.get_scores(self._tokenize(query))
        ranked = sorted(
            zip(self.documents, scores), key=lambda x: x[1], reverse=True
        )
        return [doc for doc, score in ranked[: self.top_k] if score > 0]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return text.lower().split()
