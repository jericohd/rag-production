from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from evals.eval_dataset import GOLDEN_SAMPLES
from evals.ragas_evals import EvalReport, EvalSample, run_ragas_eval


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


# ---------------------------------------------------------------------------
# Golden dataset integrity
# ---------------------------------------------------------------------------

def test_golden_samples_non_empty():
    assert len(GOLDEN_SAMPLES) >= 1


def test_golden_samples_have_required_fields():
    for s in GOLDEN_SAMPLES:
        assert s.question
        assert s.answer
        assert s.contexts
        assert s.ground_truth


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
        report = run_ragas_eval(GOLDEN_SAMPLES)
    assert isinstance(report, EvalReport)
    assert report.num_samples == len(GOLDEN_SAMPLES)


def test_run_ragas_eval_aggregates_metrics(mock_ragas_evaluate):
    with patch("evals.ragas_evals.evaluate", return_value=mock_ragas_evaluate):
        report = run_ragas_eval(GOLDEN_SAMPLES)
    assert report.faithfulness == pytest.approx(0.875)
    assert report.answer_relevancy == pytest.approx(0.800)
    assert report.context_recall == pytest.approx(0.700)


def test_run_ragas_eval_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        run_ragas_eval([])
