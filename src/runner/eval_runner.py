"""
eval_runner.py
==============
EvalRunner — orchestrates metric evaluation across test cases.
Produces structured EvalReport with per-metric and per-case breakdowns.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.metrics.base_metric import BaseMetric, MetricResult, TestCase


@dataclass
class CaseReport:
    case_id:  str
    question: str
    results:  list["MetricResult"]

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def avg_score(self) -> float:
        if not self.results:
            return 0.0
        return round(sum(r.score for r in self.results) / len(self.results), 4)


@dataclass
class EvalReport:
    model_name:    str
    total_cases:   int
    passed_cases:  int
    failed_cases:  int
    case_reports:  list[CaseReport]
    metric_summary: dict = field(default_factory=dict)
    timestamp:     str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def pass_rate(self) -> float:
        return round(self.passed_cases / self.total_cases, 4) if self.total_cases else 0.0

    def print_summary(self) -> None:
        print(f"\n{'='*65}")
        print(f"  DeepEval LLM Evaluation Report")
        print(f"  Model     : {self.model_name}")
        print(f"  Cases     : {self.total_cases}  "
              f"✓ {self.passed_cases}  ✗ {self.failed_cases}")
        print(f"  Pass Rate : {self.pass_rate:.1%}")
        print(f"{'='*65}")

        for metric, stats in self.metric_summary.items():
            icon = "✓" if stats["pass_rate"] >= 0.7 else "✗"
            print(f"  {icon}  {metric:<30} "
                  f"avg={stats['avg_score']:.3f}  "
                  f"pass={stats['pass_rate']:.0%}")

        print(f"{'='*65}")
        print(f"  {'✅ All cases passed' if self.failed_cases == 0 else f'❌ {self.failed_cases} case(s) failed'}")
        print(f"{'='*65}\n")

    def save_json(self, path: str = "reports/eval_report.json") -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "timestamp":    self.timestamp,
            "model_name":   self.model_name,
            "pass_rate":    self.pass_rate,
            "total_cases":  self.total_cases,
            "passed_cases": self.passed_cases,
            "failed_cases": self.failed_cases,
            "metric_summary": self.metric_summary,
            "case_reports": [
                {
                    "case_id":   cr.case_id,
                    "question":  cr.question[:80],
                    "passed":    cr.passed,
                    "avg_score": cr.avg_score,
                    "results": [
                        {
                            "metric":    r.metric,
                            "score":     r.score,
                            "passed":    r.passed,
                            "threshold": r.threshold,
                            "reason":    r.reason[:120],
                        }
                        for r in cr.results
                    ],
                }
                for cr in self.case_reports
            ],
        }
        output.write_text(json.dumps(data, indent=2))
        return output


class EvalRunner:
    """
    Runs a list of metrics against a list of test cases.

    Usage:
        runner = EvalRunner(
            metrics=[AnswerRelevancyMetric(), FaithfulnessMetric()],
            model_name="gpt-4o-mini",
        )
        report = runner.run(FACTUAL_CASES)
        report.print_summary()
        report.save_json("reports/run.json")
    """

    def __init__(self, metrics: list["BaseMetric"],
                 model_name: str = "mock-llm"):
        self._metrics    = metrics
        self._model_name = model_name

    def run(self, test_cases: list["TestCase"]) -> EvalReport:
        case_reports: list[CaseReport] = []

        for tc in test_cases:
            results = [m.measure(tc) for m in self._metrics]
            case_reports.append(CaseReport(
                case_id  = tc.case_id or "unknown",
                question = tc.question,
                results  = results,
            ))

        # Aggregate metric-level stats
        metric_summary: dict[str, dict] = {}
        for metric in self._metrics:
            name    = metric.metric_name
            all_res = [
                r for cr in case_reports
                for r in cr.results if r.metric == name
            ]
            if all_res:
                metric_summary[name] = {
                    "avg_score": round(
                        sum(r.score for r in all_res) / len(all_res), 4
                    ),
                    "pass_rate": round(
                        sum(1 for r in all_res if r.passed) / len(all_res), 4
                    ),
                    "total": len(all_res),
                }

        passed = sum(1 for cr in case_reports if cr.passed)
        return EvalReport(
            model_name    = self._model_name,
            total_cases   = len(case_reports),
            passed_cases  = passed,
            failed_cases  = len(case_reports) - passed,
            case_reports  = case_reports,
            metric_summary = metric_summary,
        )
