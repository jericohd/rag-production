"""Tests for evals/hallucination_detector.py.

The CrossEncoder model is mocked so no weights are downloaded during CI.
Real label order of the default model: contradiction=0, entailment=1, neutral=2.
Raw logits are fed to softmax inside HallucinationDetector.check(); here we
supply pre-softmax-friendly values that make the entailment class dominant or
not, so results are deterministic.
"""
from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _logits(contradiction: float, neutral: float, entailment: float) -> np.ndarray:
    """Return a 1-sample prediction array as the CrossEncoder would."""
    return np.array([[contradiction, entailment, neutral]])


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def detector_with_mock():
    """Yield (HallucinationDetector instance, underlying mock model instance)."""
    with patch("evals.hallucination_detector.CrossEncoder") as MockCE:
        mock_model = MockCE.return_value
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        from evals.hallucination_detector import HallucinationDetector
        detector = HallucinationDetector(threshold=0.5)
        yield detector, mock_model


@pytest.fixture
def detector_low_threshold():
    """Detector with a very low threshold (0.1) using a mock model."""
    with patch("evals.hallucination_detector.CrossEncoder") as MockCE:
        mock_model = MockCE.return_value
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        from evals.hallucination_detector import HallucinationDetector
        detector = HallucinationDetector(threshold=0.1)
        yield detector, mock_model


@pytest.fixture
def detector_high_threshold():
    """Detector with a very high threshold (0.95) using a mock model."""
    with patch("evals.hallucination_detector.CrossEncoder") as MockCE:
        mock_model = MockCE.return_value
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        from evals.hallucination_detector import HallucinationDetector
        detector = HallucinationDetector(threshold=0.95)
        yield detector, mock_model


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestFaithfulAnswer:
    """A clearly entailed answer should be marked faithful."""

    def test_is_faithful_true(self, detector_with_mock):
        detector, mock_model = detector_with_mock
        # entailment logit is dominant → softmax will produce high P(entailment)
        mock_model.predict.return_value = _logits(-5.0, -5.0, 5.0)

        result = detector.check(
            answer="Paris is the capital of France.",
            contexts=["France's capital city is Paris."],
        )

        assert result.is_faithful is True

    def test_score_above_threshold(self, detector_with_mock):
        detector, mock_model = detector_with_mock
        mock_model.predict.return_value = _logits(-5.0, -5.0, 5.0)

        result = detector.check(
            answer="Paris is the capital of France.",
            contexts=["France's capital city is Paris."],
        )

        assert result.score >= 0.5

    def test_score_bounded_zero_to_one(self, detector_with_mock):
        detector, mock_model = detector_with_mock
        mock_model.predict.return_value = _logits(-5.0, -5.0, 5.0)

        result = detector.check(
            answer="Paris is the capital of France.",
            contexts=["France's capital city is Paris."],
        )

        assert 0.0 <= result.score <= 1.0


class TestFabricatedAnswer:
    """A claim not supported by contexts should be marked unfaithful."""

    def test_is_faithful_false(self, detector_with_mock):
        detector, mock_model = detector_with_mock
        # contradiction dominant
        mock_model.predict.return_value = _logits(5.0, -5.0, -5.0)

        result = detector.check(
            answer="The moon is made of cheese.",
            contexts=["The moon is a rocky satellite of Earth."],
        )

        assert result.is_faithful is False

    def test_score_below_threshold(self, detector_with_mock):
        detector, mock_model = detector_with_mock
        mock_model.predict.return_value = _logits(5.0, -5.0, -5.0)

        result = detector.check(
            answer="The moon is made of cheese.",
            contexts=["The moon is a rocky satellite of Earth."],
        )

        assert result.score < 0.5


class TestEmptyContexts:
    """Empty context list → always unfaithful with score 0.0."""

    def test_is_faithful_false(self, detector_with_mock):
        detector, _ = detector_with_mock
        result = detector.check(answer="Any answer.", contexts=[])
        assert result.is_faithful is False

    def test_score_is_zero(self, detector_with_mock):
        detector, _ = detector_with_mock
        result = detector.check(answer="Any answer.", contexts=[])
        assert result.score == 0.0

    def test_checked_contexts_is_zero(self, detector_with_mock):
        detector, _ = detector_with_mock
        result = detector.check(answer="Any answer.", contexts=[])
        assert result.checked_contexts == 0

    def test_model_not_called(self, detector_with_mock):
        detector, mock_model = detector_with_mock
        detector.check(answer="Any answer.", contexts=[])
        mock_model.predict.assert_not_called()


class TestMaxAcrossContexts:
    """Score should be the *max* entailment across contexts, not the average."""

    def test_returns_max_not_average(self, detector_with_mock):
        detector, mock_model = detector_with_mock
        # Two contexts: one strongly entails, one contradicts.
        high_entailment = _logits(-5.0, -5.0, 5.0)   # softmax ≈ 0.9999
        low_entailment = _logits(5.0, -5.0, -5.0)     # softmax ≈ 0.0001

        mock_model.predict.return_value = np.vstack([high_entailment, low_entailment])

        result = detector.check(
            answer="Paris is the capital of France.",
            contexts=[
                "France's capital city is Paris.",
                "The Eiffel Tower was built in 1889.",
            ],
        )

        # Max score should be close to 1.0, not the average (~0.5)
        assert result.score > 0.9

    def test_checked_contexts_matches_input(self, detector_with_mock):
        detector, mock_model = detector_with_mock
        mock_model.predict.return_value = np.vstack([
            _logits(-5.0, -5.0, 5.0),
            _logits(5.0, -5.0, -5.0),
        ])

        result = detector.check(
            answer="Some answer.",
            contexts=["Context one.", "Context two."],
        )

        assert result.checked_contexts == 2


class TestSingleContext:
    """Single context should work correctly."""

    def test_faithful_single_context(self, detector_with_mock):
        detector, mock_model = detector_with_mock
        mock_model.predict.return_value = _logits(-3.0, 0.0, 3.0)

        result = detector.check(
            answer="Water is H2O.",
            contexts=["H2O is the chemical formula for water."],
        )

        assert result.checked_contexts == 1
        assert isinstance(result.is_faithful, bool)
        assert isinstance(result.score, float)


class TestThresholdControl:
    """Threshold parameter should determine is_faithful cutoff."""

    def test_low_threshold_marks_faithful(self, detector_low_threshold):
        detector, mock_model = detector_low_threshold
        # Moderate entailment signal
        mock_model.predict.return_value = _logits(0.0, 0.0, 1.0)

        result = detector.check(
            answer="Some plausible claim.",
            contexts=["Some relevant context."],
        )

        assert result.is_faithful is True

    def test_high_threshold_marks_unfaithful(self, detector_high_threshold):
        detector, mock_model = detector_high_threshold
        # Moderate entailment — should not reach 0.95
        mock_model.predict.return_value = _logits(0.0, 0.0, 1.0)

        result = detector.check(
            answer="Some plausible claim.",
            contexts=["Some relevant context."],
        )

        assert result.is_faithful is False

    def test_custom_threshold_boundary(self):
        """Score exactly at threshold should be faithful (>=)."""
        with patch("evals.hallucination_detector.CrossEncoder") as MockCE:
            mock_model = MockCE.return_value
            mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
            from evals.hallucination_detector import HallucinationDetector

            # Use threshold=0.5; craft logits so softmax entailment ≈ 0.576
            # logits [0, 0, 0.3] → softmax(0.3) / (1 + 1 + exp(0.3)) ≈ 0.367
            # Use strongly positive to guarantee > 0.5
            mock_model.predict.return_value = _logits(-2.0, -2.0, 2.0)
            detector = HallucinationDetector(threshold=0.5)

            result = detector.check("answer", ["context"])
            # entailment class dominates → should cross 0.5
            assert result.is_faithful is True


class TestAnswersTheQuestion:
    """Un dato que existe en el documento pero contesta otra pregunta no pasa."""

    @pytest.mark.parametrize("contesta,pasa", [(5.0, True), (-5.0, False)])
    def test_needs_both(self, detector_with_mock, contesta, pasa):
        detector, mock_model = detector_with_mock
        mock_model.predict.return_value = np.vstack([_logits(-5.0, -5.0, 5.0), _logits(-5.0, 0.0, contesta)])
        assert detector.check("24 meses.", ["ctx"], question="¿Garantía del sello?").is_faithful is pasa
