from langchain_postgres import PGVector
from langchain.schema import Document

from config import settings


class DenseRetriever:
    def __init__(self, vectorstore: PGVector, top_k: int | None = None):
        self.vectorstore = vectorstore
        self.top_k = top_k or settings.top_k

    def retrieve(self, query: str) -> list[tuple[Document, float]]:
        return self.vectorstore.similarity_search_with_score(query, k=self.top_k)
