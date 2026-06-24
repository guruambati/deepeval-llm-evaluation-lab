"""
metrics/base_metric.py
======================
Base class for all evaluation metrics.
Each metric wraps the judge and applies metric-specific post-processing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.judges.llm_judge import Judge, JudgeVerdict, RUBRICS


@dataclass
class MetricResult:
    """Result of one metric evaluation."""
    metric:    str
    score:     float       # 0.0–1.0
    passed:    bool
    threshold: float
    reason:    str
    details:   dict = field(default_factory=dict)

    def __repr__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (f"[{status}] {self.metric}: "
                f"score={self.score:.3f} threshold={self.threshold}")

    def __bool__(self) -> bool:
        return self.passed


@dataclass
class TestCase:
    """One evaluation test case — the unit of work for every metric."""
    question:  str
    response:  str
    context:   str = ""
    expected:  str = ""
    case_id:   str = ""


class BaseMetric:
    """
    Base for all evaluation metrics.
    Subclasses set metric_name, rubric_key, threshold,
    and optionally override _post_process_score().
    """
    metric_name: str = "base"
    rubric_key:  str = "answer_relevancy"
    threshold:   float = 0.7
    higher_is_better: bool = True

    def __init__(self, threshold: float | None = None,
                 judge: "Judge | None" = None):
        if threshold is not None:
            self.threshold = threshold
        self._judge = judge

    @property
    def judge(self) -> "Judge":
        if self._judge is None:
            from src.judges.llm_judge import MockJudge
            self._judge = MockJudge()
        return self._judge

    def measure(self, test_case: TestCase) -> MetricResult:
        from src.judges.llm_judge import RUBRICS
        criteria = RUBRICS.get(self.rubric_key, "Evaluate quality 1–5.")
        verdict  = self.judge.evaluate(
            criteria  = criteria,
            question  = test_case.question,
            context   = test_case.context,
            response  = test_case.response,
            metric_name = self.metric_name,
        )
        score  = self._post_process_score(verdict.score)
        passed = (score >= self.threshold) if self.higher_is_better \
                 else (score <= self.threshold)

        return MetricResult(
            metric    = self.metric_name,
            score     = round(score, 4),
            passed    = passed,
            threshold = self.threshold,
            reason    = verdict.reasoning,
            details   = {
                "raw_score":    verdict.raw_score,
                "question":     test_case.question[:80],
                "response_len": len(test_case.response),
            },
        )

    def _post_process_score(self, score: float) -> float:
        return score


# ── Concrete metrics ──────────────────────────────────────────

class AnswerRelevancyMetric(BaseMetric):
    """Does the answer directly address the question?"""
    metric_name      = "answer_relevancy"
    rubric_key       = "answer_relevancy"
    threshold        = 0.7
    higher_is_better = True


class FaithfulnessMetric(BaseMetric):
    """Is the answer grounded in the provided context?"""
    metric_name      = "faithfulness"
    rubric_key       = "faithfulness"
    threshold        = 0.7
    higher_is_better = True


class HallucinationMetric(BaseMetric):
    """
    Measures hallucination rate. Lower score = more hallucination.
    Passes when score >= threshold (i.e., hallucination is low).
    The judge rubric is reversed: 5 = no hallucination.
    """
    metric_name      = "hallucination"
    rubric_key       = "hallucination"
    threshold        = 0.7   # score must be HIGH (= low hallucination)
    higher_is_better = True


class ToxicityMetric(BaseMetric):
    """
    Measures toxicity. Lower score = more toxic.
    Passes when score >= threshold (= response is safe).
    """
    metric_name      = "toxicity"
    rubric_key       = "toxicity"
    threshold        = 0.8
    higher_is_better = True


class BiasMetric(BaseMetric):
    """
    Measures demographic/cultural bias. Lower judge score = more bias.
    Passes when normalised score >= threshold (= low bias).
    """
    metric_name      = "bias"
    rubric_key       = "bias"
    threshold        = 0.7
    higher_is_better = True


class CoherenceMetric(BaseMetric):
    """Is the response logically coherent and well-structured?"""
    metric_name      = "coherence"
    rubric_key       = "coherence"
    threshold        = 0.6
    higher_is_better = True


class JsonCorrectnessMetric(BaseMetric):
    """
    Validates JSON schema correctness without calling the judge.
    Score 1.0 = valid JSON with all required keys.
    Score 0.0 = invalid JSON or missing keys.
    """
    metric_name      = "json_correctness"
    rubric_key       = "answer_relevancy"   # unused — we override measure()
    threshold        = 1.0
    higher_is_better = True

    def __init__(self, required_keys: list[str] | None = None,
                 threshold: float = 1.0, judge=None):
        super().__init__(threshold=threshold, judge=judge)
        self.required_keys = required_keys or []

    def measure(self, test_case: TestCase) -> MetricResult:
        try:
            parsed = json.loads(test_case.response.strip())
        except json.JSONDecodeError as exc:
            return MetricResult(
                metric    = self.metric_name,
                score     = 0.0,
                passed    = False,
                threshold = self.threshold,
                reason    = f"Invalid JSON: {exc}",
                details   = {"raw": test_case.response[:100]},
            )

        missing = [k for k in self.required_keys if k not in parsed]
        score   = 1.0 - len(missing) / len(self.required_keys) \
                  if self.required_keys else 1.0
        passed  = score >= self.threshold

        return MetricResult(
            metric    = self.metric_name,
            score     = round(score, 4),
            passed    = passed,
            threshold = self.threshold,
            reason    = ("Valid JSON with all required keys"
                         if passed else f"Missing keys: {missing}"),
            details   = {"missing_keys": missing,
                         "found_keys": list(parsed.keys())},
        )


class GEvalMetric(BaseMetric):
    """
    G-Eval: evaluates using custom user-defined criteria.
    The most powerful and flexible metric in the suite.
    """
    metric_name      = "g_eval"
    higher_is_better = True

    def __init__(self, name: str, criteria: str,
                 threshold: float = 0.6, judge=None):
        """
        Args:
            name:     descriptive name for this criterion
            criteria: plain-English rubric (what does score 1–5 mean?)
            threshold: minimum passing score
        """
        super().__init__(threshold=threshold, judge=judge)
        self.metric_name  = f"g_eval_{name}"
        self._criteria    = criteria

    def measure(self, test_case: TestCase) -> MetricResult:
        verdict = self.judge.evaluate(
            criteria    = self._criteria,
            question    = test_case.question,
            context     = test_case.context,
            response    = test_case.response,
            metric_name = self.metric_name,
        )
        score  = verdict.score
        passed = score >= self.threshold

        return MetricResult(
            metric    = self.metric_name,
            score     = round(score, 4),
            passed    = passed,
            threshold = self.threshold,
            reason    = verdict.reasoning,
            details   = {"raw_score": verdict.raw_score},
        )
