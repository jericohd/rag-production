"""Per-query cost estimation using tiktoken for local token counting.

No OpenAI API calls are made.  Token counts are derived from tiktoken
encodings, and USD costs are calculated from the static pricing table below.

Pricing reference: OpenAI pricing page, 2025 (per 1 million tokens).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import tiktoken

from config import settings
from observability.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Pricing table (per 1 million tokens, USD)
# ---------------------------------------------------------------------------

PRICES_PER_1M: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
}

# Fallback tiktoken encoding when the model name is unknown to tiktoken
_FALLBACK_ENCODING = "cl100k_base"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class QueryCost:
    """Aggregated cost for a single RAG query."""

    embedding_tokens: int
    prompt_tokens: int
    completion_tokens: int
    total_usd: float
    breakdown: dict[str, float] = field(default_factory=dict)
    # {"embedding_usd": float, "llm_usd": float}


# ---------------------------------------------------------------------------
# CostTracker
# ---------------------------------------------------------------------------

class CostTracker:
    """Estimate per-query token usage and USD cost without API calls.

    Args:
        llm_model:       OpenAI chat model name (defaults to ``settings.llm_model``).
        embedding_model: OpenAI embedding model name (defaults to
                         ``settings.embedding_model``).
    """

    def __init__(
        self,
        llm_model: str | None = None,
        embedding_model: str | None = None,
    ) -> None:
        self._llm_model = llm_model or settings.llm_model
        self._embedding_model = embedding_model or settings.embedding_model
        logger.debug(
            "cost_tracker_init",
            llm_model=self._llm_model,
            embedding_model=self._embedding_model,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def count_tokens(self, text: str, model: str | None = None) -> int:
        """Return the number of tokens in *text* using tiktoken.

        Falls back to ``cl100k_base`` when the model name is not recognised by
        tiktoken so that unknown future models do not crash production.

        Args:
            text:  The string to tokenize.
            model: Override the model whose encoding to use.  Defaults to
                   the LLM model supplied at construction time.

        Returns:
            Token count as a non-negative integer.
        """
        if not text:
            return 0

        target_model = model or self._llm_model
        enc = self._get_encoding(target_model)
        return len(enc.encode(text))

    def calculate(
        self,
        query: str,
        contexts: list[str],
        answer: str,
        completion_tokens: int | None = None,
    ) -> QueryCost:
        """Estimate the cost of one RAG query round-trip.

        Token breakdown:

        * **embedding_tokens** — query + all context passages (what you would
          pass to the embedding endpoint).
        * **prompt_tokens** — query + all context passages joined as the LLM
          prompt (approximation; actual prompt may include a system message).
        * **completion_tokens** — taken from the LLM response metadata when
          provided; otherwise estimated from *answer*.

        Args:
            query:             The user query string.
            contexts:          Retrieved document passages.
            answer:            The LLM-generated answer.
            completion_tokens: Exact completion token count from the LLM
                               response object, if available.

        Returns:
            :class:`QueryCost` with a USD breakdown.
        """
        # --- Token counting -------------------------------------------------
        context_text = " ".join(contexts)

        embedding_tokens = self.count_tokens(
            query + " " + context_text, model=self._embedding_model
        )
        prompt_tokens = self.count_tokens(query + " " + context_text)
        comp_tokens = (
            completion_tokens
            if completion_tokens is not None
            else self.count_tokens(answer)
        )

        # --- Cost calculation -----------------------------------------------
        embedding_usd = self._token_cost(
            tokens=embedding_tokens,
            model=self._embedding_model,
            direction="input",
        )
        llm_input_usd = self._token_cost(
            tokens=prompt_tokens,
            model=self._llm_model,
            direction="input",
        )
        llm_output_usd = self._token_cost(
            tokens=comp_tokens,
            model=self._llm_model,
            direction="output",
        )
        llm_usd = llm_input_usd + llm_output_usd
        total_usd = embedding_usd + llm_usd

        cost = QueryCost(
            embedding_tokens=embedding_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=comp_tokens,
            total_usd=total_usd,
            breakdown={"embedding_usd": embedding_usd, "llm_usd": llm_usd},
        )

        logger.info(
            "query_cost_calculated",
            llm_model=self._llm_model,
            embedding_model=self._embedding_model,
            embedding_tokens=embedding_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=comp_tokens,
            total_usd=round(total_usd, 8),
        )

        return cost

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_encoding(model: str) -> tiktoken.Encoding:
        """Return a tiktoken Encoding for *model*, falling back gracefully."""
        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:
            logger.debug(
                "tiktoken_fallback_encoding",
                model=model,
                fallback=_FALLBACK_ENCODING,
            )
            return tiktoken.get_encoding(_FALLBACK_ENCODING)

    @staticmethod
    def _token_cost(tokens: int, model: str, direction: str) -> float:
        """Convert a token count to USD using the pricing table.

        Unknown models produce a cost of 0.0 so that a missing entry never
        crashes the caller — it just silently under-reports cost.

        Args:
            tokens:    Number of tokens consumed.
            model:     Model identifier key in :data:`PRICES_PER_1M`.
            direction: ``"input"`` or ``"output"``.

        Returns:
            USD cost as a float.
        """
        price_entry = PRICES_PER_1M.get(model)
        if price_entry is None:
            logger.debug("cost_tracker_unknown_model", model=model, direction=direction)
            return 0.0
        price_per_1m = price_entry.get(direction, 0.0)
        return (tokens / 1_000_000) * price_per_1m
