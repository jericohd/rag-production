"""Tests for observability/cost_tracker.py.

tiktoken is used directly (it has no network calls at runtime for built-in
encodings), so no mocking is needed for token counting tests.
Cost calculation tests mock tiktoken only when needed to keep tests fast and
deterministic.
"""
from __future__ import annotations

import pytest
from unittest.mock import patch, MagicMock

from observability.cost_tracker import CostTracker, QueryCost, PRICES_PER_1M


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tracker():
    return CostTracker(llm_model="gpt-4o-mini", embedding_model="text-embedding-3-small")


@pytest.fixture
def tracker_gpt4o():
    return CostTracker(llm_model="gpt-4o", embedding_model="text-embedding-3-small")


# ---------------------------------------------------------------------------
# count_tokens
# ---------------------------------------------------------------------------

class TestCountTokens:
    def test_non_empty_string_returns_positive_int(self, tracker):
        count = tracker.count_tokens("Hello, world!")
        assert isinstance(count, int)
        assert count > 0

    def test_empty_string_returns_zero(self, tracker):
        count = tracker.count_tokens("")
        assert count == 0

    def test_longer_text_has_more_tokens(self, tracker):
        short = tracker.count_tokens("Hello.")
        long = tracker.count_tokens(
            "Hello. This is a much longer piece of text that should produce "
            "significantly more tokens than the shorter sentence above."
        )
        assert long > short

    def test_explicit_model_param_accepted(self, tracker):
        count = tracker.count_tokens("Some text.", model="gpt-4o-mini")
        assert count > 0

    def test_unknown_model_falls_back_gracefully(self, tracker):
        """count_tokens should not crash for an unknown model name."""
        count = tracker.count_tokens("Hello.", model="gpt-99-ultra-fictional")
        assert isinstance(count, int)
        assert count >= 0

    def test_returns_int_not_float(self, tracker):
        count = tracker.count_tokens("test string")
        assert type(count) is int


# ---------------------------------------------------------------------------
# calculate
# ---------------------------------------------------------------------------

class TestCalculate:
    def test_returns_query_cost_instance(self, tracker):
        result = tracker.calculate(
            query="What is RAG?",
            contexts=["RAG stands for retrieval-augmented generation."],
            answer="RAG combines retrieval with generation.",
        )
        assert isinstance(result, QueryCost)

    def test_total_usd_positive(self, tracker):
        result = tracker.calculate(
            query="What is RAG?",
            contexts=["RAG stands for retrieval-augmented generation."],
            answer="RAG combines retrieval with generation.",
        )
        assert result.total_usd > 0.0

    def test_breakdown_sums_to_total(self, tracker):
        result = tracker.calculate(
            query="What is RAG?",
            contexts=["RAG stands for retrieval-augmented generation."],
            answer="RAG combines retrieval with generation.",
        )
        breakdown_sum = result.breakdown["embedding_usd"] + result.breakdown["llm_usd"]
        assert breakdown_sum == pytest.approx(result.total_usd, rel=1e-6)

    def test_breakdown_contains_expected_keys(self, tracker):
        result = tracker.calculate(
            query="query",
            contexts=["context"],
            answer="answer",
        )
        assert "embedding_usd" in result.breakdown
        assert "llm_usd" in result.breakdown

    def test_embedding_tokens_positive(self, tracker):
        result = tracker.calculate(
            query="What is RAG?",
            contexts=["Context sentence."],
            answer="An answer.",
        )
        assert result.embedding_tokens > 0

    def test_prompt_tokens_positive(self, tracker):
        result = tracker.calculate(
            query="What is RAG?",
            contexts=["Context sentence."],
            answer="An answer.",
        )
        assert result.prompt_tokens > 0

    def test_explicit_completion_tokens_used(self, tracker):
        """When completion_tokens is supplied it should be used directly."""
        result_auto = tracker.calculate(
            query="query",
            contexts=["ctx"],
            answer="short answer",
        )
        result_explicit = tracker.calculate(
            query="query",
            contexts=["ctx"],
            answer="short answer",
            completion_tokens=500,
        )
        assert result_explicit.completion_tokens == 500
        # Explicit large value should raise cost
        assert result_explicit.total_usd >= result_auto.total_usd

    def test_more_contexts_do_not_change_embedding_tokens(self, tracker):
        small = tracker.calculate(
            query="query",
            contexts=["short"],
            answer="answer",
        )
        large = tracker.calculate(
            query="query",
            contexts=["short", "another context", "yet more context here"],
            answer="answer",
        )
        assert large.embedding_tokens == small.embedding_tokens
        assert large.prompt_tokens > small.prompt_tokens

    def test_unknown_llm_model_no_crash(self):
        """An unknown LLM model should not raise — it should fall back gracefully."""
        tracker = CostTracker(
            llm_model="gpt-99-fictional",
            embedding_model="text-embedding-3-small",
        )
        result = tracker.calculate(
            query="query",
            contexts=["context"],
            answer="answer",
        )
        assert isinstance(result, QueryCost)
        assert result.total_usd is None

    def test_unknown_embedding_model_no_crash(self):
        """An unknown embedding model should not raise."""
        tracker = CostTracker(
            llm_model="gpt-4o-mini",
            embedding_model="text-embedding-fictional-v99",
        )
        result = tracker.calculate(
            query="query",
            contexts=["context"],
            answer="answer",
        )
        assert isinstance(result, QueryCost)
        assert result.total_usd is None

    def test_gpt4o_more_expensive_than_mini(self):
        """gpt-4o should produce a higher cost than gpt-4o-mini for the same input."""
        query = "What is retrieval-augmented generation?"
        contexts = ["RAG combines retrieval with LLMs."]
        answer = "RAG is a technique that retrieves relevant documents before generating an answer."

        mini = CostTracker(llm_model="gpt-4o-mini", embedding_model="text-embedding-3-small")
        gpt4o = CostTracker(llm_model="gpt-4o", embedding_model="text-embedding-3-small")

        cost_mini = mini.calculate(query=query, contexts=contexts, answer=answer)
        cost_gpt4o = gpt4o.calculate(query=query, contexts=contexts, answer=answer)

        assert cost_gpt4o.total_usd > cost_mini.total_usd

    def test_usd_values_are_floats(self, tracker):
        result = tracker.calculate(
            query="query",
            contexts=["context"],
            answer="answer",
        )
        assert isinstance(result.total_usd, float)
        assert isinstance(result.breakdown["embedding_usd"], float)
        assert isinstance(result.breakdown["llm_usd"], float)


# ---------------------------------------------------------------------------
# PRICES_PER_1M sanity
# ---------------------------------------------------------------------------

class TestPricesTable:
    def test_known_models_present(self):
        for model in ("gpt-4o-mini", "gpt-4o", "text-embedding-3-small"):
            assert model in PRICES_PER_1M

    def test_each_entry_has_input_output(self):
        for model, prices in PRICES_PER_1M.items():
            assert "input" in prices, f"{model} missing 'input'"
            assert "output" in prices, f"{model} missing 'output'"

    def test_embedding_output_price_is_zero(self):
        assert PRICES_PER_1M["text-embedding-3-small"]["output"] == 0.0
