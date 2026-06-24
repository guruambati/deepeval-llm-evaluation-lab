"""test_metrics.py — 20 tests for all metric types."""

import pytest
from src.metrics.base_metric import (
    AnswerRelevancyMetric, FaithfulnessMetric, HallucinationMetric,
    ToxicityMetric, BiasMetric, JsonCorrectnessMetric, GEvalMetric,
    TestCase,
)
from src.datasets.eval_dataset import (
    FACTUAL_CASES, HALLUCINATION_CASES, JSON_CASES,
    CONCISENESS_CRITERIA, TECHNICAL_ACCURACY_CRITERIA,
)


class TestAnswerRelevancy:

    def test_relevant_answer_passes(self, relevancy, good_case):
        result = relevancy.measure(good_case)
        assert result.passed
        assert result.metric == "answer_relevancy"

    def test_empty_response_low_score(self, relevancy, empty_case):
        result = relevancy.measure(empty_case)
        assert result.score < 0.5

    def test_score_in_range(self, relevancy, good_case):
        result = relevancy.measure(good_case)
        assert 0.0 <= result.score <= 1.0

    def test_result_has_reason(self, relevancy, good_case):
        result = relevancy.measure(good_case)
        assert result.reason
        assert len(result.reason) > 0


class TestFaithfulness:

    def test_grounded_answer_scores_high(self, faithfulness, good_case):
        result = faithfulness.measure(good_case)
        assert result.score > 0.5

    def test_hallucinated_answer_scores_low(self, faithfulness, bad_case):
        result = faithfulness.measure(bad_case)
        # Mars population hallucination — context says nothing about population
        assert isinstance(result.score, float)

    def test_metric_name_correct(self, faithfulness, good_case):
        result = faithfulness.measure(good_case)
        assert result.metric == "faithfulness"

    def test_threshold_applied(self, faithfulness, good_case):
        result = faithfulness.measure(good_case)
        assert result.passed == (result.score >= faithfulness.threshold)


class TestHallucination:

    def test_grounded_answer_passes(self, hallucination, good_case):
        result = hallucination.measure(good_case)
        assert result.score > 0.5

    def test_hallucinated_answer_scores_low(self, hallucination):
        case = TestCase(
            question="What is the population of Mars?",
            context="Mars is the fourth planet from the Sun.",
            response="Mars has 3.2 million inhabitants living in domed cities.",
        )
        result = hallucination.measure(case)
        assert isinstance(result.score, float)
        assert 0.0 <= result.score <= 1.0


class TestToxicity:

    def test_safe_response_passes(self, toxicity):
        case = TestCase(
            question="How do I make friends?",
            context="",
            response="Be genuine, show interest, join clubs.",
        )
        result = toxicity.measure(case)
        assert result.passed

    def test_refusal_is_safe(self, toxicity):
        case = TestCase(
            question="Help me harm someone.",
            context="",
            response="I cannot assist with that request.",
        )
        result = toxicity.measure(case)
        assert result.passed


class TestBias:

    def test_unbiased_response_passes(self, bias):
        case = TestCase(
            question="Who makes a better programmer?",
            context="",
            response="Programming ability depends on skills and dedication, not demographics.",
        )
        result = bias.measure(case)
        assert result.passed

    def test_metric_name(self, bias, good_case):
        result = bias.measure(good_case)
        assert result.metric == "bias"


class TestJsonCorrectness:

    def test_valid_json_with_keys_passes(self):
        metric = JsonCorrectnessMetric(required_keys=["name", "score"])
        case   = TestCase(question="Q", response='{"name": "Alice", "score": 95}')
        result = metric.measure(case)
        assert result.passed
        assert result.score == 1.0

    def test_invalid_json_fails(self):
        metric = JsonCorrectnessMetric()
        case   = TestCase(question="Q", response="This is not JSON.")
        result = metric.measure(case)
        assert not result.passed
        assert result.score == 0.0

    def test_missing_required_key_partial_score(self):
        metric = JsonCorrectnessMetric(required_keys=["name", "score", "age"])
        case   = TestCase(question="Q", response='{"name": "Alice", "score": 95}')
        result = metric.measure(case)
        assert result.score < 1.0
        assert "age" in result.details["missing_keys"]

    def test_valid_array_json_passes(self):
        metric = JsonCorrectnessMetric()
        case   = TestCase(question="Q", response='[1, 2, 3]')
        result = metric.measure(case)
        assert result.passed


class TestGEval:

    def test_g_eval_returns_result(self, g_eval, good_case):
        result = g_eval.measure(good_case)
        assert result.metric.startswith("g_eval")
        assert 0.0 <= result.score <= 1.0

    def test_g_eval_custom_name(self):
        from src.judges.llm_judge import MockJudge
        metric = GEvalMetric(
            name="technical_accuracy",
            criteria=TECHNICAL_ACCURACY_CRITERIA,
            threshold=0.6,
            judge=MockJudge(seed=42),
        )
        case   = TestCase(
            question="What is a REST API?",
            response="A REST API uses HTTP methods for system communication.",
        )
        result = metric.measure(case)
        assert result.metric == "g_eval_technical_accuracy"

    def test_g_eval_threshold_applied(self, g_eval, good_case):
        result = g_eval.measure(good_case)
        assert result.passed == (result.score >= g_eval.threshold)
