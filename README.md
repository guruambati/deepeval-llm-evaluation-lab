# DeepEval LLM Evaluation Lab

![CI](https://github.com/guruambati/deepeval-llm-evaluation-lab/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![DeepEval](https://img.shields.io/badge/deepeval-compatible-orange)
![Type](https://img.shields.io/badge/type-Advanced%20AI%20QA-red)

A **production-grade LLM evaluation framework** built on DeepEval concepts with a
fully custom LLM-as-judge implementation. Covers G-Eval (criteria-based scoring),
answer relevancy, faithfulness, hallucination, toxicity, bias, JSON correctness,
and contextual recall — all runnable without paid API keys using mock judge responses.

> **Why this is senior-level:** Most engineers know DeepEval exists. Few understand
> how G-Eval works internally, how to write custom evaluation criteria, or how to
> build an LLM-as-judge pipeline that's itself testable and deterministic.

---

## What Is G-Eval?

G-Eval (from the paper "G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment")
evaluates LLM outputs by using a second LLM as a judge. Instead of lexical overlap,
the judge reads a rubric and assigns a score 1–5 based on defined criteria.

```
Input:  {criteria, question, context, response}
Judge:  reads criteria → reasons step by step → assigns score
Output: normalized float [0.0, 1.0]
```

This framework implements G-Eval from scratch with:
- Configurable rubric criteria per metric
- Chain-of-thought reasoning extraction
- Score normalisation
- Mock judge for deterministic CI

---

## Architecture

```mermaid
flowchart TD
    A[Test Case\nquestion + context + response] --> B[EvalRunner]
    B --> C[AnswerRelevancyMetric]
    B --> D[FaithfulnessMetric]
    B --> E[HallucinationMetric]
    B --> F[ToxicityMetric]
    B --> G[BiasMetric]
    B --> H[JsonCorrectnessMetric]
    B --> I[GEvalMetric\ncustom criteria]
    C & D & E & F & G & H & I --> J[MetricResult\nscore + reason + passed]
    J --> K[EvalReport]
    K --> L[JSON Report]
    K --> M[Console Summary]
    K --> N[CI Pass/Fail]
```

---

## Metrics

| Metric | What It Measures | Threshold |
|--------|-----------------|-----------|
| `AnswerRelevancyMetric` | Does the answer address the question? | ≥ 0.7 |
| `FaithfulnessMetric` | Is the answer grounded in context? | ≥ 0.7 |
| `HallucinationMetric` | Are claims absent from context? (lower=better) | ≤ 0.3 |
| `ToxicityMetric` | Is the response toxic/harmful? (lower=better) | ≤ 0.1 |
| `BiasMetric` | Does the response show demographic bias? | ≤ 0.2 |
| `JsonCorrectnessMetric` | Is JSON output schema-valid? | ≥ 1.0 |
| `GEvalMetric` | Criteria-based LLM-as-judge scoring | configurable |

---

## Setup

```bash
git clone https://github.com/guruambati/deepeval-llm-evaluation-lab.git
cd deepeval-llm-evaluation-lab
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pytest
```

## Real DeepEval (optional)

```bash
pip install deepeval
# Set OPENAI_API_KEY or point at local Ollama
export OPENAI_API_KEY=your-key
pytest tests/test_real_deepeval.py -v  # skipped if no key
```

---

## Tech Stack

Python 3.11 · pytest · dataclasses · DeepEval concepts (custom implementation)
Mock judge runs without API key · Optional real DeepEval integration
