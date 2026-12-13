"""MultiQueryRetriever — parallel multi-query retrieval with RRF merge.

Generates N reformulations of the user's query via an LLM, retrieves
documents for each reformulation (plus the original query) in parallel
using a ThreadPoolExecutor, then merges all result lists with Reciprocal
Rank Fusion (RRF) and deduplicates.
"""

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Sequence

from langchain.schema import Document
from langchain.schema.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import settings
from observability.logger import get_logger, measure_ms
from retrieval.hybrid_retriever import HybridRetriever

logger = get_logger(__name__)

_RRF_K = 60  # standard RRF constant

_SYSTEM_PROMPT = (
    "You are an expert at reformulating search queries. "
    "Given a question, produce exactly {n} alternative phrasings of the question "
    "that preserve its meaning but use different wording. "
    "Output one reformulation per line, with no bullet points, numbers, or extra text."
)


class MultiQueryRetriever:
    """Retrieve documents for multiple query reformulations, merged via RRF.

    Args:
        base_retriever: HybridRetriever used for each query variant.
        llm:            ChatOpenAI instance used to generate reformulations.
        n_queries:      Number of reformulations to generate (default 3).
    """

    def __init__(
        self,
        base_retriever: HybridRetriever,
        llm: ChatOpenAI,
        n_queries: int = 3,
    ) -> None:
        self.base_retriever = base_retriever
        self.llm = llm
        self.n_queries = n_queries

    def retrieve(self, query: str) -> list[Document]:
        """Retrieve and merge documents for the query and its reformulations.

        Steps:
            1. Generate ``n_queries`` reformulations via the LLM.
            2. Retrieve in parallel for each reformulation *and* the original.
            3. Merge all result lists with Reciprocal Rank Fusion.
            4. Return deduplicated documents ordered by fused score.

        Args:
            query: The user's original natural-language question.

        Returns:
            A deduplicated list of :class:`~langchain.schema.Document` objects
            ordered by descending RRF score.
        """
        with measure_ms() as t_gen:
            reformulations = self._generate_reformulations(query)

        logger.info(
            "multi_query_reformulations_generated",
            query=query,
            n_reformulations=len(reformulations),
            latency_ms=t_gen["ms"],
        )

        all_queries: list[str] = [query] + reformulations

        with measure_ms() as t_ret:
            all_result_lists = self._retrieve_parallel(all_queries)

        logger.info(
            "multi_query_retrieved",
            n_queries=len(all_queries),
            latency_ms=t_ret["ms"],
        )

        merged = self._reciprocal_rank_fusion(all_result_lists)

        logger.info(
            "multi_query_merged",
            n_docs=len(merged),
        )

        return merged

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _generate_reformulations(self, query: str) -> list[str]:
        """Ask the LLM for ``n_queries`` alternative phrasings of *query*.

        Returns an empty list if the LLM response is blank or on parse failure,
        triggering graceful fallback to single-query retrieval in ``retrieve``.
        """
        system = _SYSTEM_PROMPT.format(n=self.n_queries)
        messages = [
            SystemMessage(content=system),
            HumanMessage(content=query),
        ]
        response = self.llm.invoke(messages)
        raw: str = response.content.strip()
        if not raw:
            return []
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        return lines[: self.n_queries]

    def _retrieve_parallel(self, queries: list[str]) -> list[list[Document]]:
        """Run ``base_retriever.retrieve`` for each query concurrently.

        Uses :class:`~concurrent.futures.ThreadPoolExecutor` so I/O-bound
        retrieval calls overlap in time.
        """
        results: list[list[Document]] = []
        with ThreadPoolExecutor(max_workers=len(queries)) as executor:
            futures: list[Future[list[Document]]] = [
                executor.submit(self.base_retriever.retrieve, q) for q in queries
            ]
            for future in futures:
                try:
                    results.append(future.result())
                except Exception as exc:  # noqa: BLE001
                    logger.warning("multi_query_retrieve_failed", error=str(exc))
                    results.append([])
        return results

    @staticmethod
    def _reciprocal_rank_fusion(
        result_lists: Sequence[list[Document]],
    ) -> list[Document]:
        """Merge ranked lists with Reciprocal Rank Fusion and deduplicate.

        Documents are keyed by ``page_content`` so the same document appearing
        in multiple lists accumulates score across all appearances.

        Args:
            result_lists: One list of Documents per query, each already ranked.

        Returns:
            A single deduplicated list ordered by descending RRF score.
        """
        scores: dict[str, float] = {}
        doc_by_key: dict[str, Document] = {}

        for result_list in result_lists:
            for rank, doc in enumerate(result_list):
                key = doc.page_content
                if key not in doc_by_key:
                    doc_by_key[key] = doc
                    scores[key] = 0.0
                scores[key] += 1.0 / (_RRF_K + rank + 1)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [doc_by_key[key] for key, _ in ranked]
