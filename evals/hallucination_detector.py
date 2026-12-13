"""Lightweight, local hallucination detection via NLI cross-encoder.

Uses ``cross-encoder/nli-deberta-v3-small`` (sentence-transformers) to check
whether a generated answer is *entailed* by the retrieved contexts.

No OpenAI API calls are made; inference runs entirely on the local machine.

NLI label convention (as used by the model):
    index 0 → contradiction
    index 1 → neutral
    index 2 → entailment
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sentence_transformers import CrossEncoder

from config import settings  # noqa: F401 — available for future config hooks
from observability.logger import get_logger, measure_ms

logger = get_logger(__name__)

_ENTAILMENT_IDX = 2  # position of the entailment class in NLI logits


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


@dataclass
class FaithfulnessResult:
    """Result of a faithfulness check for a single (answer, contexts) pair."""

    is_faithful: bool
    score: float          # 0.0–1.0, highest entailment score across contexts
    checked_contexts: int


class HallucinationDetector:
    """Check whether a RAG answer is faithful to the retrieved contexts.

    Args:
        model:     HuggingFace model identifier for the NLI cross-encoder.
        threshold: Minimum entailment probability for ``is_faithful=True``.
    """

    def __init__(
        self,
        model: str = "cross-encoder/nli-deberta-v3-small",
        threshold: float = 0.5,
    ) -> None:
        self._threshold = threshold
        logger.info("hallucination_detector_loading", model=model, threshold=threshold)
        self._model = CrossEncoder(model)
        logger.info("hallucination_detector_ready", model=model)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check(self, answer: str, contexts: list[str]) -> FaithfulnessResult:
        """Evaluate whether *answer* is entailed by at least one context.

        For each context the cross-encoder produces three NLI logits
        (contradiction / neutral / entailment).  We apply softmax and take the
        probability of the *entailment* class.  The final score is the **max**
        across all contexts.

        Args:
            answer:   The LLM-generated answer to evaluate.
            contexts: Retrieved document passages used to produce the answer.

        Returns:
            :class:`FaithfulnessResult` with ``is_faithful``, ``score``, and
            the number of contexts that were checked.
        """
        if not contexts:
            logger.debug("hallucination_check_skipped", reason="no_contexts")
            return FaithfulnessResult(is_faithful=False, score=0.0, checked_contexts=0)

        max_entailment: float = 0.0

        with measure_ms() as t:
            for context in contexts:
                # CrossEncoder expects a list of (text_a, text_b) pairs.
                # We treat (context, answer) as premise→hypothesis.
                logits: np.ndarray = self._model.predict([(context, answer)])

                # logits shape: (1, 3) — squeeze to (3,)
                logits_1d = np.asarray(logits).reshape(-1)
                probs = _softmax(logits_1d.reshape(1, -1)).reshape(-1)
                entailment_prob = float(probs[_ENTAILMENT_IDX])
                max_entailment = max(max_entailment, entailment_prob)

        is_faithful = max_entailment >= self._threshold

        logger.info(
            "hallucination_check_complete",
            is_faithful=is_faithful,
            score=round(max_entailment, 4),
            checked_contexts=len(contexts),
            latency_ms=t["ms"],
        )

        return FaithfulnessResult(
            is_faithful=is_faithful,
            score=max_entailment,
            checked_contexts=len(contexts),
        )
