"""Async, non-blocking per-query faithfulness scoring.

``OnlineEvaluator.evaluate_async`` fires a daemon thread after the HTTP
response has been sent so that model inference never adds latency to the
request path.  All exceptions inside the background thread are caught and
logged — they must never crash the caller.

Langfuse scores are sent when a ``trace_id`` is provided and a Langfuse
client is configured.
"""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from evals.hallucination_detector import FaithfulnessResult, HallucinationDetector
from observability.langfuse_client import get_langfuse_client
from observability.logger import get_logger

if TYPE_CHECKING:
    pass  # kept for future type-only imports

logger = get_logger(__name__)

_LANGFUSE_SCORE_NAME = "faithfulness"


class OnlineEvaluator:
    """Fire-and-forget faithfulness evaluator for production query paths.

    Args:
        detector: A :class:`~evals.hallucination_detector.HallucinationDetector`
                  instance used to perform the NLI check.
    """

    def __init__(self, detector: HallucinationDetector) -> None:
        self._detector = detector

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate_async(
        self,
        query: str,
        answer: str,
        contexts: list[str],
        trace_id: str | None = None,
    ) -> None:
        """Schedule a faithfulness check in a background daemon thread.

        Returns immediately — the caller's request latency is unaffected.
        Any exception raised inside the thread is swallowed and logged so
        that production traffic is never disrupted.

        Args:
            query:    The original user query (logged for observability).
            answer:   The LLM-generated answer to evaluate.
            contexts: Retrieved passages that were used to produce *answer*.
            trace_id: Optional Langfuse trace identifier.  When provided,
                      the faithfulness score is recorded as a Langfuse score
                      linked to this trace.
        """
        thread = threading.Thread(
            target=self._run,
            args=(query, answer, contexts, trace_id),
            daemon=True,
            name=f"online-eval-{trace_id or 'no-trace'}",
        )
        thread.start()
        logger.debug(
            "online_eval_dispatched",
            trace_id=trace_id,
            thread=thread.name,
        )

    def evaluate_sync(
        self,
        query: str,
        answer: str,
        contexts: list[str],
    ) -> FaithfulnessResult:
        """Synchronous faithfulness check — intended for testing and scripts.

        Args:
            query:    The original user query (logged for observability).
            answer:   The LLM-generated answer to evaluate.
            contexts: Retrieved passages that were used to produce *answer*.

        Returns:
            :class:`~evals.hallucination_detector.FaithfulnessResult`
        """
        logger.debug("online_eval_sync_start", query=query[:120])
        result = self._detector.check(answer=answer, contexts=contexts)
        logger.info(
            "online_eval_sync_complete",
            query=query[:120],
            is_faithful=result.is_faithful,
            score=round(result.score, 4),
        )
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _run(
        self,
        query: str,
        answer: str,
        contexts: list[str],
        trace_id: str | None,
    ) -> None:
        """Target function executed inside the daemon thread."""
        try:
            result = self._detector.check(answer=answer, contexts=contexts)

            logger.info(
                "online_eval_complete",
                trace_id=trace_id,
                query=query[:120],
                is_faithful=result.is_faithful,
                score=round(result.score, 4),
                checked_contexts=result.checked_contexts,
            )

            if trace_id is not None:
                self._send_langfuse_score(trace_id=trace_id, score=result.score)

        except Exception as exc:  # noqa: BLE001 — swallow intentionally
            logger.warning(
                "online_eval_error",
                trace_id=trace_id,
                error=str(exc),
                exc_info=True,
            )

    def _send_langfuse_score(self, trace_id: str, score: float) -> None:
        """Push the faithfulness score to Langfuse; silently skips if unavailable."""
        client = get_langfuse_client()
        if client is None:
            logger.debug("langfuse_score_skipped", reason="client_unavailable", trace_id=trace_id)
            return
        try:
            client.score(
                trace_id=trace_id,
                name=_LANGFUSE_SCORE_NAME,
                value=score,
            )
            logger.debug(
                "langfuse_score_sent",
                trace_id=trace_id,
                score=round(score, 4),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "langfuse_score_failed",
                trace_id=trace_id,
                error=str(exc),
            )
