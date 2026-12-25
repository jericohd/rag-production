"""Revisa cada respuesta contra los documentos y manda el puntaje a Langfuse si está configurado."""
from __future__ import annotations

import re

from evals.hallucination_detector import FaithfulnessResult, HallucinationDetector
from observability.langfuse_client import get_langfuse_client
from observability.logger import get_logger

logger = get_logger(__name__)

_LANGFUSE_SCORE_NAME = "faithfulness"


_PALABRAS = dict(zip(
    "un una uno dos tres cuatro cinco seis siete ocho nueve diez once doce quince veinte treinta cuarenta cincuenta "
    "sesenta cien enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre "
    "one two three four five six seven eight nine ten eleven twelve".split(),
    [1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20, 30, 40, 50, 60, 100, *range(1, 13), *range(1, 13)],
))


def _cifras(texto: str) -> set[float]:
    """Números del texto: 1,200 = 1.200 = 1 200 = 1,200.00; 50 mil = 50000; 08 = 8."""
    t = re.sub(r"(?m)^\s*\d+[.)]\s", "", texto)  # numeración de una lista
    t = re.sub(r"(?<=\d)[., ](?=\d{3}(?!\d))", "", t).replace(",", ".")
    return {float(n) * (1000 if mil else 1) for n, mil in re.findall(r"(\d+(?:\.\d+)?)(\s*mil\b)?", t)}


def _permitidas(texto: str) -> set[float]:
    n = _cifras(texto) | {float(_PALABRAS[p]) for p in re.findall(r"[a-z]+", texto.lower()) if p in _PALABRAS}
    return n | {x - 12 for x in n if 13 <= x <= 23}  # 18:00 = 6 p. m.


class OnlineEvaluator:
    def __init__(self, detector: HallucinationDetector) -> None:
        self._detector = detector

    def evaluate(
        self, query: str, answer: str, contexts: list[str], trace_id: str | None = None
    ) -> FaithfulnessResult:
        # Una cifra que no está en los documentos ni en la pregunta es inventada. El modelo solo dejaba pasar
        # algunas («BV-207» por «BV-200»); esto no depende de él.
        if _cifras(answer) - _permitidas("\n".join([query, *contexts])):
            result = FaithfulnessResult(is_faithful=False, score=0.0, checked_contexts=len(contexts))
        else:
            result = self._detector.check(answer=answer, contexts=contexts, question=query)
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
