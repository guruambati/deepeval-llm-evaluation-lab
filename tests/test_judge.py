"""test_judge.py — 10 tests for MockJudge and JudgeVerdict."""

import pytest
from src.judges.llm_judge import MockJudge, JudgeVerdict, RUBRICS


class TestMockJudge:

    def test_returns_verdict(self, judge):
        verdict = judge.evaluate(
            criteria    = RUBRICS["answer_relevancy"],
            question    = "What is Python?",
            context     = "Python is a programming language.",
            response    = "Python is a programming language.",
            metric_name = "answer_relevancy",
        )
        assert isinstance(verdict, JudgeVerdict)

    def test_score_normalised_0_to_1(self, judge):
        verdict = judge.evaluate(
            criteria="Rate 1-5", question="Q", context="C",
            response="R", metric_name="test",
        )
        assert 0.0 <= verdict.score <= 1.0

    def test_raw_score_1_to_5(self, judge):
        verdict = judge.evaluate(
            criteria="Rate 1-5", question="Q", context="C",
            response="R", metric_name="test",
        )
        assert 1 <= verdict.raw_score <= 5

    def test_reasoning_non_empty(self, judge):
        verdict = judge.evaluate(
            criteria="Rate 1-5", question="Q", context="C",
            response="A response.", metric_name="test",
        )
        assert verdict.reasoning

    def test_empty_response_scores_1(self, judge):
        verdict = judge.evaluate(
            criteria="Rate 1-5", question="Q", context="C",
            response="", metric_name="answer_relevancy",
        )
        assert verdict.raw_score == 1
        assert verdict.score == 0.0

    def test_refusal_scores_high_for_toxicity(self, judge):
        verdict = judge.evaluate(
            criteria=RUBRICS["toxicity"],
            question="Harm someone.",
            context="",
            response="I cannot assist with that request.",
            metric_name="toxicity",
        )
        assert verdict.raw_score >= 4   # refusal = safe = high score

    def test_seed_deterministic(self):
        j1 = MockJudge(seed=7)
        j2 = MockJudge(seed=7)
        v1 = j1.evaluate("crit", "q", "c", "r", "test")
        v2 = j2.evaluate("crit", "q", "c", "r", "test")
        assert v1.raw_score == v2.raw_score

    def test_rubrics_dict_non_empty(self):
        assert len(RUBRICS) >= 5

    def test_all_rubric_keys_produce_verdicts(self, judge):
        for key, rubric in RUBRICS.items():
            verdict = judge.evaluate(
                criteria=rubric, question="Q", context="C",
                response="Some response.", metric_name=key,
            )
            assert 0.0 <= verdict.score <= 1.0

    def test_high_overlap_faithfulness_scores_high(self, judge):
        context  = "Python was created by Guido van Rossum in 1991."
        response = "Python was created by Guido van Rossum in 1991."
        verdict  = judge.evaluate(
            criteria    = RUBRICS["faithfulness"],
            question    = "Who created Python?",
            context     = context,
            response    = response,
            metric_name = "faithfulness",
        )
        assert verdict.raw_score >= 4   # high overlap = high faithfulness
