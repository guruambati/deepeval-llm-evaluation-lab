# Interview Notes — DeepEval LLM Evaluation Lab

## What I Built

A production-grade LLM evaluation framework implementing G-Eval (LLM-as-judge)
from scratch plus seven metric types: AnswerRelevancy, Faithfulness, Hallucination,
Toxicity, Bias, JsonCorrectness, and custom GEval criteria. All backed by a
deterministic MockJudge for CI and an optional OpenAiJudge for real evaluation.

## What Is G-Eval and Why Does It Matter?

> "G-Eval is a paper from Microsoft Research that showed you can use GPT-4 as a
> judge to evaluate NLG outputs — and it correlates better with human judgement
> than lexical metrics like BLEU or ROUGE.
>
> The key insight: instead of asking 'does this response match a reference string?',
> you ask a second LLM: 'here is a rubric, here is a response — score it 1 to 5'.
> The judge reads the rubric, reasons step by step, then gives a score.
>
> This framework implements that pattern from scratch. The judge receives criteria
> in natural language, the question, the context, and the response — and returns
> a score plus chain-of-thought reasoning. I can run it against MockJudge in CI
> for deterministic tests, or swap in a real OpenAI judge for production evaluation."

## Why This Is Senior-Level Work

1. **Understanding of the metric internals** — most engineers know DeepEval exists.
   Very few can explain what G-Eval actually does, why faithfulness is different from
   hallucination, or why reversed metrics (toxicity, bias) score high when the
   response is safe rather than harmful.

2. **Testable evaluation pipeline** — the judge itself is tested. MockJudge is
   deterministic and seeded. Every metric has explicit tests. The eval pipeline
   is CI-integrated. Most teams treat evaluation as a one-off script, not as
   tested production code.

3. **Custom criteria (GEvalMetric)** — writing effective G-Eval criteria is a
   skill. A rubric that says "rate 1-5" is useless. A rubric that defines exactly
   what distinguishes a 3 from a 4 from a 5 produces meaningful scores.

## What I Would Add Next

1. **Real DeepEval integration** — `pip install deepeval`, run the same golden
   dataset through the actual library, compare scores side by side
2. **Confidence intervals** — run each test case 3 times and report mean ± std
3. **Multi-model comparison** — run same cases against GPT-4o, Claude, Gemini
   and produce a comparison table
4. **Eval eval** — meta-evaluate the judge itself: does MockJudge agree with
   human ratings on a calibration set?
