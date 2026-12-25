from concurrent.futures import ThreadPoolExecutor

from langchain.schema import Document

from config import settings
from retrieval.dense_retriever import DenseRetriever
from retrieval.bm25_retriever import BM25Retriever


class HybridRetriever:
    """Reciprocal Rank Fusion over dense (pgvector) + sparse (BM25) results.

    Dense and BM25 retrieval run concurrently via a thread pool.
    """

    def __init__(
        self,
        dense: DenseRetriever,
        sparse: BM25Retriever,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
    ):
        self.dense = dense
        self.sparse = sparse
        self.dense_weight = dense_weight if dense_weight is not None else settings.dense_weight
        self.bm25_weight = bm25_weight if bm25_weight is not None else settings.bm25_weight

    def retrieve(self, query: str, tenant: str | None = None) -> list[Document]:
        with ThreadPoolExecutor(max_workers=2) as pool:
            dense_fut = pool.submit(self.dense.retrieve, query, tenant)
            sparse_fut = pool.submit(self.sparse.retrieve, query, tenant)
            dense_results = dense_fut.result()
            sparse_results = sparse_fut.result()

        scores: dict[str, dict] = {}

        for rank, (doc, _) in enumerate(dense_results):
            key = doc.page_content
            if key not in scores:
                scores[key] = {"doc": doc, "score": 0.0}
            scores[key]["score"] += self.dense_weight / (rank + 1)

        for rank, doc in enumerate(sparse_results):
            key = doc.page_content
            if key not in scores:
                scores[key] = {"doc": doc, "score": 0.0}
            scores[key]["score"] += self.bm25_weight / (rank + 1)

        ranked = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
        return [item["doc"] for item in ranked]
