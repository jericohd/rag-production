from sentence_transformers import CrossEncoder
from langchain.schema import Document

from config import settings


class CrossEncoderReranker:
    def __init__(self, model: str | None = None, top_k: int | None = None):
        self._model = CrossEncoder(model or settings.reranker_model)
        self.top_k = top_k or settings.top_k_rerank

    def rerank(self, query: str, documents: list[Document]) -> list[tuple[Document, float]]:
        if not documents:
            return []
        pairs = [(query, doc.page_content) for doc in documents]
        scores = self._model.predict(pairs)
        scored = sorted(zip(documents, scores.tolist()), key=lambda x: x[1], reverse=True)
        return scored[: self.top_k]
