from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from evals.dataset import Caso
from evals.ragas_evals import EvalReport, EvalSample, run_ragas_eval
from evals.run_eval import calificar

MUESTRAS = [EvalSample("q", "a", ["c"], "g")] * 2


# ---------------------------------------------------------------------------
# EvalReport thresholds
# ---------------------------------------------------------------------------

def test_eval_report_passes_when_all_above_threshold():
    report = EvalReport(faithfulness=0.8, answer_relevancy=0.75, context_recall=0.7, num_samples=2)
    assert report.passed() is True


def test_eval_report_fails_low_faithfulness():
    report = EvalReport(faithfulness=0.5, answer_relevancy=0.8, context_recall=0.7, num_samples=2)
    assert report.passed() is False


def test_eval_report_fails_low_relevancy():
    report = EvalReport(faithfulness=0.8, answer_relevancy=0.5, context_recall=0.7, num_samples=2)
    assert report.passed() is False


def test_eval_report_fails_low_recall():
    report = EvalReport(faithfulness=0.8, answer_relevancy=0.8, context_recall=0.4, num_samples=2)
    assert report.passed() is False


def test_eval_report_custom_thresholds():
    report = EvalReport(faithfulness=0.6, answer_relevancy=0.6, context_recall=0.5, num_samples=1)
    assert report.passed(faithfulness_threshold=0.5, relevancy_threshold=0.5, recall_threshold=0.4)


def _r(answer="", fallback=False, doc="d"):
    return {"answer": answer, "fallback": fallback, "sources": [{"metadata": {"doc_id": doc}}], "faithfulness_score": 1}


def test_calificar_distingue_bien_mal_e_invento():
    casos = [Caso("p", "d", ("24 meses",)), Caso("sin dato", None)]
    assert calificar(casos, [_r("Son 24 meses"), _r(fallback=True)])["aprueba"] is True
    assert calificar(casos, [_r("Son 12 meses"), _r(fallback=True)])["notas"]["contesta_bien"] == 0
    assert calificar(casos, [_r("24 meses", doc="otro"), _r(fallback=True)])["notas"]["encuentra"] == 0
    assert calificar(casos, [_r("24 meses"), _r("inventado")])["notas"]["admite_no_saber"] == 0


# ---------------------------------------------------------------------------
# run_ragas_eval — mocked to avoid OpenAI calls in CI
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_ragas_evaluate():
    mock_result = MagicMock()
    mock_result.to_pandas.return_value = pd.DataFrame({
        "faithfulness": [0.85, 0.90],
        "answer_relevancy": [0.78, 0.82],
        "context_recall": [0.72, 0.68],
    })
    return mock_result


def test_run_ragas_eval_returns_report(mock_ragas_evaluate):
    with patch("evals.ragas_evals.evaluate", return_value=mock_ragas_evaluate):
        report = run_ragas_eval(MUESTRAS)
    assert isinstance(report, EvalReport)
    assert report.num_samples == len(MUESTRAS)


def test_run_ragas_eval_aggregates_metrics(mock_ragas_evaluate):
    with patch("evals.ragas_evals.evaluate", return_value=mock_ragas_evaluate):
        report = run_ragas_eval(MUESTRAS)
    assert report.faithfulness == pytest.approx(0.875)
    assert report.answer_relevancy == pytest.approx(0.800)
    assert report.context_recall == pytest.approx(0.700)


def test_run_ragas_eval_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        run_ragas_eval([])
