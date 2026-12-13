"""Tests for evals/online_evaluator.py.

All external dependencies (HallucinationDetector, Langfuse) are mocked so
tests run instantly without model downloads or network calls.
"""
from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest

from evals.hallucination_detector import FaithfulnessResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_faithful_result(score: float = 0.85, is_faithful: bool = True) -> FaithfulnessResult:
    return FaithfulnessResult(
        is_faithful=is_faithful,
        score=score,
        checked_contexts=2,
    )


def _make_detector(result: FaithfulnessResult | None = None) -> MagicMock:
    detector = MagicMock()
    detector.check.return_value = result or _make_faithful_result()
    return detector


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def evaluator():
    from evals.online_evaluator import OnlineEvaluator
    detector = _make_detector()
    return OnlineEvaluator(detector=detector), detector


@pytest.fixture
def evaluator_raising():
    """OnlineEvaluator whose detector always raises."""
    from evals.online_evaluator import OnlineEvaluator
    detector = MagicMock()
    detector.check.side_effect = RuntimeError("model exploded")
    return OnlineEvaluator(detector=detector)


# ---------------------------------------------------------------------------
# evaluate_async tests
# ---------------------------------------------------------------------------

class TestEvaluateAsync:
    def test_returns_immediately(self, evaluator):
        ev, detector = evaluator
        start = time.perf_counter()
        ev.evaluate_async(
            query="What is RAG?",
            answer="RAG stands for retrieval-augmented generation.",
            contexts=["RAG combines retrieval with generation."],
        )
        elapsed = time.perf_counter() - start
        # Should return in well under 1 second — not block on model inference
        assert elapsed < 1.0

    def test_returns_none(self, evaluator):
        ev, _ = evaluator
        result = ev.evaluate_async(
            query="query",
            answer="answer",
            contexts=["context"],
        )
        assert result is None

    def test_exception_does_not_propagate(self, evaluator_raising):
        """Errors inside the background thread must never reach the caller."""
        # Should complete without raising
        evaluator_raising.evaluate_async(
            query="query",
            answer="answer that causes error",
            contexts=["context"],
        )
        # Give the daemon thread a moment to run (and fail silently)
        time.sleep(0.1)

    def test_background_thread_eventually_calls_detector(self, evaluator):
        ev, detector = evaluator
        ev.evaluate_async(
            query="What is RAG?",
            answer="RAG is retrieval-augmented generation.",
            contexts=["RAG combines retrieval with generation."],
        )
        # Wait briefly for the daemon thread to finish
        time.sleep(0.2)
        detector.check.assert_called_once()

    def test_multiple_async_calls_non_blocking(self, evaluator):
        """Firing multiple evaluate_async calls in quick succession should not block."""
        ev, detector = evaluator
        start = time.perf_counter()
        for _ in range(5):
            ev.evaluate_async(
                query="query",
                answer="answer",
                contexts=["context"],
            )
        elapsed = time.perf_counter() - start
        assert elapsed < 1.0


class TestEvaluateAsyncWithLangfuse:
    """Score should be sent to Langfuse when trace_id is provided."""

    def test_langfuse_score_sent_when_trace_id_provided(self, evaluator):
        ev, detector = evaluator
        mock_lf = MagicMock()
        mock_lf.score.return_value = None

        with patch(
            "evals.online_evaluator.get_langfuse_client",
            return_value=mock_lf,
        ):
            ev.evaluate_async(
                query="What is RAG?",
                answer="RAG is retrieval-augmented generation.",
                contexts=["RAG combines retrieval with generation."],
                trace_id="trace-abc-123",
            )
            time.sleep(0.2)

        mock_lf.score.assert_called_once()
        call_kwargs = mock_lf.score.call_args
        # trace_id should be passed
        assert "trace-abc-123" in str(call_kwargs)

    def test_langfuse_not_called_without_trace_id(self, evaluator):
        ev, detector = evaluator
        mock_lf = MagicMock()

        with patch(
            "evals.online_evaluator.get_langfuse_client",
            return_value=mock_lf,
        ):
            ev.evaluate_async(
                query="query",
                answer="answer",
                contexts=["context"],
                trace_id=None,
            )
            time.sleep(0.2)

        mock_lf.score.assert_not_called()

    def test_langfuse_unavailable_does_not_crash(self, evaluator):
        """If Langfuse client is None, no exception should propagate."""
        ev, detector = evaluator
        with patch(
            "evals.online_evaluator.get_langfuse_client",
            return_value=None,
        ):
            ev.evaluate_async(
                query="query",
                answer="answer",
                contexts=["context"],
                trace_id="some-trace",
            )
            time.sleep(0.2)
        # No assertion needed — reaching here means no crash


# ---------------------------------------------------------------------------
# evaluate_sync tests
# ---------------------------------------------------------------------------

class TestEvaluateSync:
    def test_returns_faithfulness_result(self, evaluator):
        ev, detector = evaluator
        result = ev.evaluate_sync(
            query="What is RAG?",
            answer="RAG is retrieval-augmented generation.",
            contexts=["RAG combines retrieval with generation."],
        )
        assert isinstance(result, FaithfulnessResult)

    def test_delegates_to_detector(self, evaluator):
        ev, detector = evaluator
        ev.evaluate_sync(
            query="query",
            answer="answer",
            contexts=["context one", "context two"],
        )
        detector.check.assert_called_once_with(
            answer="answer",
            contexts=["context one", "context two"],
        )

    def test_returns_correct_score(self, evaluator):
        ev, detector = evaluator
        expected = _make_faithful_result(score=0.77, is_faithful=True)
        detector.check.return_value = expected

        result = ev.evaluate_sync(
            query="query",
            answer="answer",
            contexts=["context"],
        )

        assert result.score == pytest.approx(0.77)
        assert result.is_faithful is True

    def test_unfaithful_result_propagated(self, evaluator):
        ev, detector = evaluator
        unfaithful = _make_faithful_result(score=0.1, is_faithful=False)
        detector.check.return_value = unfaithful

        result = ev.evaluate_sync(
            query="query",
            answer="fabricated answer",
            contexts=["unrelated context"],
        )

        assert result.is_faithful is False
        assert result.score == pytest.approx(0.1)
