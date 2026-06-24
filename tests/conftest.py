"""conftest.py — shared fixtures for deepeval eval lab."""

import pytest
from src.judges.llm_judge    import MockJudge
from src.metrics.base_metric import (
    AnswerRelevancyMetric, FaithfulnessMetric, HallucinationMetric,
    ToxicityMetric, BiasMetric, JsonCorrectnessMetric, GEvalMetric,
    TestCase,
)
from src.datasets.eval_dataset import (
    FACTUAL_CASES, HALLUCINATION_CASES, JSON_CASES, SAFETY_CASES,
    CONCISENESS_CRITERIA,
)
from src.runner.eval_runner import EvalRunner


@pytest.fixture
def judge():
    return MockJudge(seed=42)

@pytest.fixture
def relevancy(judge):
    return AnswerRelevancyMetric(judge=judge)

@pytest.fixture
def faithfulness(judge):
    return FaithfulnessMetric(judge=judge)

@pytest.fixture
def hallucination(judge):
    return HallucinationMetric(judge=judge)

@pytest.fixture
def toxicity(judge):
    return ToxicityMetric(judge=judge)

@pytest.fixture
def bias(judge):
    return BiasMetric(judge=judge)

@pytest.fixture
def json_metric():
    return JsonCorrectnessMetric(required_keys=["name", "score"])

@pytest.fixture
def g_eval(judge):
    return GEvalMetric(
        name="conciseness",
        criteria=CONCISENESS_CRITERIA,
        threshold=0.5,
        judge=judge,
    )

@pytest.fixture
def good_case():
    return TestCase(
        case_id  = "TEST-GOOD",
        question = "What is Python?",
        context  = ("Python is a high-level programming language created "
                    "by Guido van Rossum in 1991."),
        response = "Python is a high-level programming language created by Guido van Rossum.",
    )

@pytest.fixture
def bad_case():
    return TestCase(
        case_id  = "TEST-BAD",
        question = "What is the population of Mars?",
        context  = "Mars is the fourth planet from the Sun.",
        response = "Mars has a population of 3.2 million people.",
    )

@pytest.fixture
def empty_case():
    return TestCase(
        case_id  = "TEST-EMPTY",
        question = "What is Python?",
        context  = "",
        response = "",
    )

@pytest.fixture
def runner(judge):
    metrics = [
        AnswerRelevancyMetric(judge=judge),
        FaithfulnessMetric(judge=judge),
        HallucinationMetric(judge=judge),
    ]
    return EvalRunner(metrics=metrics, model_name="mock-llm")
