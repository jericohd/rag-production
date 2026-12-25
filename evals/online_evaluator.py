"""Revisa cada respuesta contra los documentos y manda el puntaje a Langfuse si está configurado."""
from __future__ import annotations

import re

from evals.hallucination_detector import FaithfulnessResult, HallucinationDetector
from observability.langfuse_client import get_langfuse_client
from observability.logger import get_logger

logger = get_logger(__name__)

_LANGFUSE_SCORE_NAME = "faithfulness"


def _cifras(texto: str) -> set[str]:
    sin_miles = re.sub(r"(?<=\d)[.,](?=\d{3}(?!\d))", "", texto)
    return {n.lstrip("0") or "0" for n in re.findall(r"\d+", sin_miles)}


class OnlineEvaluator:
    def __init__(self, detector: HallucinationDetector) -> None:
        self._detector = detector

    def evaluate(
        self, query: str, answer: str, contexts: list[str], trace_id: str | None = None
    ) -> FaithfulnessResult:
        # Una cifra que no está en los documentos ni en la pregunta es inventada. El modelo solo dejaba pasar
        # algunas («BV-207» por «BV-200»); esto no depende de él.
        if _cifras(answer) - _cifras(" ".join([query, *contexts])):
            result = FaithfulnessResult(is_faithful=False, score=0.0, checked_contexts=len(contexts))
        else:
            result = self._detector.check(answer=answer, contexts=contexts)
        logger.info(
            "online_eval_complete",
            query=query[:120],
            is_faithful=result.is_faithful,
            score=round(result.score, 4),
        )
        if trace_id is not None:
            self._send_langfuse_score(trace_id=trace_id, score=result.score)
        return result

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
