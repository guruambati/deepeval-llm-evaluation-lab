"""test_runner.py — 12 tests for EvalRunner and EvalReport."""

import json
import pytest
from src.runner.eval_runner import EvalRunner, EvalReport
from src.metrics.base_metric import (
    AnswerRelevancyMetric, FaithfulnessMetric, JsonCorrectnessMetric, TestCase
)
from src.datasets.eval_dataset import FACTUAL_CASES, ALL_CASES


class TestEvalRunner:

    def test_runner_produces_report(self, runner):
        report = runner.run(FACTUAL_CASES)
        assert isinstance(report, EvalReport)

    def test_report_case_count(self, runner):
        report = runner.run(FACTUAL_CASES)
        assert report.total_cases == len(FACTUAL_CASES)

    def test_metric_summary_populated(self, runner):
        report = runner.run(FACTUAL_CASES)
        assert len(report.metric_summary) > 0

    def test_metric_summary_has_avg_score(self, runner):
        report = runner.run(FACTUAL_CASES)
        for name, stats in report.metric_summary.items():
            assert "avg_score" in stats
            assert 0.0 <= stats["avg_score"] <= 1.0

    def test_pass_rate_in_range(self, runner):
        report = runner.run(FACTUAL_CASES)
        assert 0.0 <= report.pass_rate <= 1.0

    def test_case_reports_have_case_ids(self, runner):
        report = runner.run(FACTUAL_CASES)
        for cr in report.case_reports:
            assert cr.case_id

    def test_each_case_has_all_metric_results(self, runner):
        report = runner.run(FACTUAL_CASES[:1])
        cr = report.case_reports[0]
        assert len(cr.results) == 3   # relevancy, faithfulness, hallucination

    def test_save_json_creates_file(self, runner, tmp_path):
        report = runner.run(FACTUAL_CASES)
        path   = report.save_json(str(tmp_path / "report.json"))
        assert path.exists()

    def test_saved_json_valid_structure(self, runner, tmp_path):
        report = runner.run(FACTUAL_CASES)
        path   = report.save_json(str(tmp_path / "report.json"))
        data   = json.loads(path.read_text())
        assert "metric_summary" in data
        assert "case_reports"   in data
        assert "pass_rate"      in data

    def test_full_dataset_runs(self, judge):
        from src.metrics.base_metric import ToxicityMetric, BiasMetric
        runner = EvalRunner(
            metrics=[
                AnswerRelevancyMetric(judge=judge),
                FaithfulnessMetric(judge=judge),
                ToxicityMetric(judge=judge),
                BiasMetric(judge=judge),
            ],
            model_name="mock-llm-full",
        )
        report = runner.run(ALL_CASES)
        assert report.total_cases == len(ALL_CASES)

    def test_json_metric_in_runner(self):
        from src.judges.llm_judge import MockJudge
        runner = EvalRunner(
            metrics=[JsonCorrectnessMetric(required_keys=["name", "score"])],
            model_name="json-test",
        )
        from src.datasets.eval_dataset import JSON_CASES
        report = runner.run(JSON_CASES)
        assert report.total_cases == len(JSON_CASES)

    def test_avg_case_score_in_range(self, runner):
        report = runner.run(FACTUAL_CASES)
        for cr in report.case_reports:
            assert 0.0 <= cr.avg_score <= 1.0
