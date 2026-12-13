from dataclasses import dataclass

from langchain.schema import Document

from observability.langfuse_client import get_langfuse_client
from observability.logger import get_logger, measure_ms
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import CrossEncoderReranker

logger = get_logger(__name__)

FALLBACK_ANSWER = (
    "No relevant documents found for your query. "
    "Please rephrase or provide additional context."
)


@dataclass
class RetrievalResult:
    documents: list[Document]
    scores: list[float]
    fallback: bool
    latency_ms: float
    docs_pre_rerank: int


class ProductionRetriever:
    def __init__(self, hybrid: HybridRetriever, reranker: CrossEncoderReranker):
        self.hybrid = hybrid
        self.reranker = reranker

    def retrieve(self, query: str, trace_id: str | None = None) -> RetrievalResult:
        with measure_ms() as t:
            candidates = self.hybrid.retrieve(query)

            if not candidates:
                logger.info("retrieval_fallback", query=query, latency_ms=t["ms"])
                self._trace(trace_id, query, [], 0, t["ms"], fallback=True)
                return RetrievalResult(
                    documents=[],
                    scores=[],
                    fallback=True,
                    latency_ms=t["ms"],
                    docs_pre_rerank=0,
                )

            reranked = self.reranker.rerank(query, candidates)

        docs = [doc for doc, _ in reranked]
        scores = [score for _, score in reranked]

        logger.info(
            "retrieval_ok",
            query=query,
            docs_retrieved=len(candidates),
            docs_after_rerank=len(docs),
            top_score=round(scores[0], 4) if scores else 0,
            latency_ms=t["ms"],
        )
        self._trace(trace_id, query, scores, len(candidates), t["ms"], fallback=False)

        return RetrievalResult(
            documents=docs,
            scores=scores,
            fallback=False,
            latency_ms=t["ms"],
            docs_pre_rerank=len(candidates),
        )

    def _trace(
        self,
        trace_id: str | None,
        query: str,
        scores: list[float],
        docs_pre_rerank: int,
        latency_ms: float,
        fallback: bool,
    ) -> None:
        client = get_langfuse_client()
        if client is None or trace_id is None:
            return
        top_score = scores[0] if scores else 0.0
        client.score(trace_id=trace_id, name="retrieval_score", value=top_score)
        client.span(
            trace_id=trace_id,
            name="retrieval",
            input={"query": query},
            output={
                "fallback": fallback,
                "docs_pre_rerank": docs_pre_rerank,
                "docs_returned": len(scores),
                "top_score": top_score,
                "latency_ms": latency_ms,
            },
        )
