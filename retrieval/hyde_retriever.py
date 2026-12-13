"""HyDE (Hypothetical Document Embeddings) retriever.

Instead of embedding the raw query, the LLM generates a short hypothetical
answer and that answer is embedded for dense retrieval. The hypothesis text
sits closer to document embeddings in the vector space than a raw question.
"""

from langchain.schema import Document
from langchain_openai import ChatOpenAI
from langchain.schema.messages import HumanMessage, SystemMessage

from config import settings
from observability.logger import get_logger, measure_ms
from retrieval.dense_retriever import DenseRetriever

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "Write a concise, factual answer (at most 100 tokens) to the question below. "
    "Answer as if you were writing a passage from a reference document."
)


class HyDERetriever:
    """Retriever that embeds a hypothetical answer rather than the raw query.

    Args:
        dense: Underlying dense retriever backed by a vector store.
        llm:   ChatOpenAI instance used to generate the hypothesis.
    """

    def __init__(self, dense: DenseRetriever, llm: ChatOpenAI) -> None:
        self.dense = dense
        self.llm = llm

    def retrieve(self, query: str) -> list[tuple[Document, float]]:
        """Retrieve documents relevant to *query* via a hypothetical answer.

        Steps:
            1. Ask the LLM to generate a short hypothetical answer (≤ 100 tokens).
            2. Embed the hypothesis (not the raw query).
            3. Return dense results ranked by similarity to the hypothesis.

        Args:
            query: The user's natural-language question.

        Returns:
            A list of ``(Document, score)`` tuples ordered by similarity.

        Raises:
            Any exception raised by the LLM is propagated immediately —
            there is no silent fallback to raw-query retrieval.
        """
        with measure_ms() as t:
            hypothesis = self._generate_hypothesis(query)

        logger.info(
            "hyde_hypothesis_generated",
            query=query,
            hypothesis_len=len(hypothesis),
            latency_ms=t["ms"],
        )

        with measure_ms() as t2:
            results = self.dense.retrieve(hypothesis)

        logger.info(
            "hyde_dense_retrieved",
            hypothesis_len=len(hypothesis),
            n_results=len(results),
            latency_ms=t2["ms"],
        )

        return results

    def _generate_hypothesis(self, query: str) -> str:
        """Call the LLM to generate a hypothetical answer for *query*.

        Raises:
            Whatever the underlying LLM call raises — callers must handle errors.
        """
        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=query),
        ]
        response = self.llm.invoke(messages)
        return response.content
