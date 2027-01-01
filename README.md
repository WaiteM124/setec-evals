# setec-evals

Acceptance testing and sign-off for AI proofs of concept, with optional Langfuse publishing.

[![CI](https://github.com/WaiteM124/setec-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/WaiteM124/setec-evals/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-green.svg)](LICENSE)

## What is this?

setec-evals provides statistical tools for evaluating AI system quality with honest uncertainty:

- **Wilson score intervals** — confidence intervals that work well with small samples and extreme proportions
- **Exact McNemar tests** — paired comparison of two model versions on the same cases
- **Sample-size planning** — how many cases you need for a given precision
- **Acceptance gates** — statistical and hard gates with pass/fail/inconclusive verdicts
- **Summary reports** — text and Markdown output for documentation and PRs

The core package uses only the Python standard library. Langfuse integration is an optional extra.

## Installation

setec-evals is not yet published on PyPI; a release is planned. Install directly from GitHub:

```bash
pip install "setec-evals @ git+https://github.com/WaiteM124/setec-evals.git"
```

For Langfuse publishing support:

```bash
pip install "setec-evals[langfuse] @ git+https://github.com/WaiteM124/setec-evals.git"
```

## Quick start

Here's a five-minute example using synthetic data:

```python
from setec_evals import (
    wilson_interval,
    minimum_sample_size,
    compare_runs,
    evaluate_acceptance,
    render_markdown_report,
    CaseResult,
    Criterion,
    GateConfig,
)

# 1. Calculate a Wilson interval for 85/100 correct
low, high = wilson_interval(85, 100)
print(f"Rate: 85% (95% CI: {low:.1%} - {high:.1%})")
# Output: Rate: 85% (95% CI: 76.7% - 90.7%)

# 2. Plan sample size: how many cases for ±3 percentage points?
n = minimum_sample_size(0.03, p=0.85)
print(f"Need {n} cases for ±3pp precision at 85% accuracy")
# Output: Need 545 cases for ±3pp precision at 85% accuracy

# 3. Compare two runs on the same cases
run_a = [CaseResult(f"case_{i}", {"accuracy": i < 80}) for i in range(100)]
run_b = [CaseResult(f"case_{i}", {"accuracy": i < 90}) for i in range(100)]
comparison = compare_runs(run_a, run_b)
print(f"Fixed: {comparison['metrics']['accuracy']['fixed']}, "
      f"Broken: {comparison['metrics']['accuracy']['broken']}, "
      f"Verdict: {comparison['metrics']['accuracy']['verdict']}")
# Output: Fixed: 10, Broken: 0, Verdict: better

# 4. Evaluate against acceptance criteria
cases = [CaseResult(f"case_{i}", {"accuracy": i < 92}) for i in range(100)]
config = GateConfig(
    criteria=[
        Criterion(id="accuracy-gate", metric="accuracy", threshold=0.85, minimum_n=50),
    ]
)
result = evaluate_acceptance(cases, config)
print(f"Overall: {result.overall}")
print(render_markdown_report(result))
```

## Statistics explained

### Wilson score interval

A confidence interval for a proportion (e.g., accuracy). Unlike the simpler "plus or minus" interval you might remember from statistics class, Wilson intervals:

- Never go below 0% or above 100%
- Work well with small samples (even 10 cases)
- Handle extreme proportions (99% or 1%) correctly

**When to use:** Whenever you report a success rate. The interval shows how much uncertainty remains given your sample size.

```python
from setec_evals import wilson_interval, proportion_summary

# 45 correct out of 50 cases
low, high = wilson_interval(45, 50)
print(f"90% rate, 95% CI: {low:.1%} - {high:.1%}")
# Output: 90% rate, 95% CI: 78.6% - 95.7%

# Get a full summary with rate, n, and bounds
summary = proportion_summary(45, 50)
# {'successes': 45, 'n': 50, 'rate': 0.9, 'ci_low': 0.786..., 'ci_high': 0.957..., 'level': 0.95}
```

### McNemar's exact test

Compares two model versions on the **same** test cases. It counts:

- **Fixed:** Cases wrong in version A, correct in version B
- **Broken:** Cases correct in version A, wrong in version B

The test asks: "Is the difference between fixed and broken cases larger than we'd expect by chance?"

**When to use:** When comparing a new prompt, model, or configuration against a baseline on paired cases.

```python
from setec_evals import mcnemar_exact_p, paired_verdict

# 8 cases fixed by the new version, 2 broken
p_value = mcnemar_exact_p(8, 2)
verdict = paired_verdict(8, 2)
print(f"p={p_value:.4f}, verdict: {verdict}")
# Output: p=0.1094, verdict: not distinguishable at this sample size
```

### Sample-size planning

Before running an expensive evaluation, estimate how many cases you need.

**Rule of thumb at 90% expected accuracy:**

| Precision | Cases needed |
|-----------|-------------:|
| ±5 percentage points | 139 |
| ±3 percentage points | 385 |
| ±2 percentage points | 865 |

```python
from setec_evals import minimum_sample_size, minimum_sample_size_for_gate, sample_size_table

# How many cases for ±5pp precision at 90% accuracy?
n = minimum_sample_size(0.05, p=0.9)
print(f"Need {n} cases")  # 139

# How many cases to clear an 85% gate if true accuracy is 92%?
n = minimum_sample_size_for_gate(threshold=0.85, expected_accuracy=0.92)
print(f"Need {n} cases to clear the gate")  # 58

# Get a planning table
table = sample_size_table(margins=(0.05, 0.03, 0.02), p=0.9)
for row in table:
    print(f"±{row['margin']:.0%}: {row['n']} cases")
```

### Acceptance gates

Gates decide whether a system is ready for the next stage. Two types:

**Statistical gate:** Passes when the Wilson interval's lower bound is at or above the threshold. This means you're confident the true rate meets the bar.

**Hard gate:** Passes when the point estimate meets the threshold. Use for metrics that must be perfect (e.g., no security violations).

```python
from setec_evals import Criterion, GateConfig, CaseResult, evaluate_acceptance

cases = [
    CaseResult("invoice_001", {"accuracy": True, "no_pii_leak": True}),
    CaseResult("invoice_002", {"accuracy": True, "no_pii_leak": True}),
    CaseResult("invoice_003", {"accuracy": False, "no_pii_leak": True}),
    # ... more cases
]

config = GateConfig(
    criteria=[
        # Statistical gate: 85% accuracy with 95% confidence
        Criterion(id="accuracy", metric="accuracy", threshold=0.85, minimum_n=50),
        # Hard gate: must be 100% (point estimate)
        Criterion(id="security", metric="no_pii_leak", threshold=1.0, 
                  minimum_n=10, hard_gate=True),
    ],
    stop_rule="Stop and do not promote when any criterion fails.",
)

result = evaluate_acceptance(cases, config)
# result.overall is "pass", "fail", or "inconclusive"
```

**Verdicts:**

- **pass** — The gate is cleared with statistical confidence (or point estimate for hard gates)
- **fail** — The system does not meet the threshold
- **inconclusive** — Not enough data to decide; collect more cases

### Subset metrics

Metrics that don't apply to every case use their own denominator:

```python
cases = [
    CaseResult("case_1", {"common": True, "rare_edge_case": True}),
    CaseResult("case_2", {"common": True}),  # No rare_edge_case outcome
    CaseResult("case_3", {"common": False, "rare_edge_case": False}),
]
```

The `common` metric is judged on 3 cases; `rare_edge_case` is judged on 2.

### Gold-set exposure tracking

A Wilson interval assumes test cases are independent of the system under test. When a team fixes failures by reading a gold set's cases and reruns on the same set, the set has effectively become training data and the interval is optimistic.

**Example:** A team runs 73 cases and sees 5 failures. They fix the prompts based on those failures, then rerun on 71 cases (two removed) and see 0 failures. The Wilson upper bound on error rate is about 5.1%. But when the same fixes are tested on a fresh 60-case holdout, 1 failure appears — upper bound about 8.9%. The interval from the exposed set understates uncertainty.

setec-evals tracks gold-set exposure with a file-based ledger:

```python
from setec_evals import (
    CaseResult,
    Criterion,
    GateConfig,
    gold_set_fingerprint,
    record_exposure,
    load_exposure_info,
    evaluate_acceptance,
    render_text_report,
)

# Gold set cases
cases = [CaseResult(f"case_{i}", {"accuracy": i < 95}) for i in range(100)]

# Compute a deterministic fingerprint
fp = gold_set_fingerprint(cases)

# Record that fixes were made based on this gold set
record_exposure("exposure_ledger.json", fp, note="Fixed prompt for edge cases")

# Later, load exposure info before evaluation
exposure_info = load_exposure_info("exposure_ledger.json", fp)

# Evaluate with exposure info
config = GateConfig(criteria=[
    Criterion(id="accuracy", metric="accuracy", threshold=0.90, minimum_n=50)
])
result = evaluate_acceptance(cases, config, exposure_info=exposure_info)

# Reports show a warning when exposure > 0
print(render_text_report(result))
# Output includes:
#   Overall verdict: PASS (fresh holdout required)
#   WARNING: Gold set used for 1 fix cycle: interval likely optimistic;
#            confirm on a fresh holdout.
```

When `exposure_count > 0` and the verdict would otherwise be pass, `AcceptanceResult.fresh_holdout_required` is set to `True`. The pass is qualified — confirm on a fresh holdout before promoting the system.

McNemar comparisons carry the same caveat: if run B was built from run A's failures on the same gold set, the comparison may be optimistic.

### Where to sample next

When a gate verdict is inconclusive, the Wilson interval spans the threshold—the sample is too small to decide. The `suggest_next_samples` function calculates how many additional samples are needed to reach a decisive verdict, ranked by effort required.

```python
from setec_evals import suggest_next_samples

# Per-subset counts: {subset_name: (successes, n)}
counts = {
    "accuracy": (90, 100),      # 90% rate, inconclusive at 85% threshold
    "safety": (98, 100),        # 98% rate, decisive pass
    "relevance": (17, 20),      # 85% rate exactly at threshold
    "latency": (14, 20),        # 70% rate with small n, inconclusive
    "completeness": (60, 100),  # 60% rate, decisive fail
}

suggestions = suggest_next_samples(counts, threshold=0.85)
for s in suggestions:
    if s.current_verdict == "inconclusive":
        print(f"{s.subset}: {s.direction}, need {s.extra_needed} more")
# Output:
#   latency: fail, need 2 more
#   accuracy: pass, need 124 more
#   relevance: unreachable, need None more
```

The output for the example above:

| Subset | Current | Rate | Wilson CI | Extra needed | Direction |
|--------|--------:|-----:|-----------|-------------:|-----------|
| latency | 14/20 | 70.0% | 0.481-0.855 | 2 | → fail |
| accuracy | 90/100 | 90.0% | 0.826-0.945 | 124 | → pass |
| relevance | 17/20 | 85.0% | 0.640-0.948 | — | unreachable |
| completeness | 60/100 | 60.0% | 0.502-0.691 | — | decisive fail |
| safety | 98/100 | 98.0% | 0.930-0.994 | — | decisive pass |

**Key features:**

- **Smoothed rate estimation:** Uses Laplace (add-one) smoothing when projecting future outcomes, so a zero-failure subset (e.g. 10/10) is not treated as perfect. The smoothed rate 11/12 ≈ 91.7% is used for planning, not the observed 100%.
- **Direction prediction:** Reports whether additional samples would likely lead to a decisive pass (lower bound clears threshold) or decisive fail (upper bound falls below threshold).
- **At-threshold detection:** When the observed rate is at or within `at_threshold_tolerance` (default 0.01) of the threshold, or the required samples exceed `max_extra` (default 10000), the subset is marked "unreachable" with a note to collect a larger fresh sample or revisit whether the threshold is appropriate.
- **Ranking:** Inconclusive subsets are ranked by `extra_needed` ascending. Optional `weights` parameter allows ranking by production traffic share (extra_needed / weight).
- **Budget allocation:** Optional `budget` parameter enables greedy allocation of a labelling budget across subsets.

**Important caveat:** Collect FRESH cases; do not reuse spent holdout data. Rerunning on the same cases after making fixes optimistically biases the interval—the same warning that applies to gold-set exposure tracking.

The text and Markdown reports include a "Where to sample next" section automatically when any verdict is inconclusive. Langfuse publishing adds sample suggestions to the overall score's metadata and comment (no additional numeric scores are created).

## Langfuse publishing

Publish evaluation results to [Langfuse](https://langfuse.com/) for dashboards and tracking:

```python
from langfuse import Langfuse
from setec_evals import CaseResult, Criterion, GateConfig, evaluate_acceptance
from setec_evals.langfuse import publish_acceptance_scores, publish_wilson_scores

# Initialise Langfuse client (credentials from environment)
client = Langfuse()

# Run your evaluation
cases = [CaseResult(f"case_{i}", {"accuracy": i < 92}) for i in range(100)]
config = GateConfig(criteria=[
    Criterion(id="accuracy", metric="accuracy", threshold=0.85, minimum_n=50)
])
result = evaluate_acceptance(cases, config)

# Publish to a dataset run
publish_acceptance_scores(client, result, dataset_run_id="your-run-id")

# Or publish Wilson interval scores
publish_wilson_scores(
    client, cases, ["accuracy"],
    dataset_run_id="your-run-id",
    metadata={"model": "gpt-4", "prompt_version": "v3"},
)

client.flush()
```

### Loading secrets with Proton Pass

For secure credential management, use `pass-cli` to load secrets from Proton Pass:

```bash
# Create .env.pass with secret references (gitignored)
echo 'LANGFUSE_PUBLIC_KEY=pass://vault-id/langfuse/public-key' > .env.pass
echo 'LANGFUSE_SECRET_KEY=pass://vault-id/langfuse/secret-key' >> .env.pass
echo 'LANGFUSE_HOST=https://your-langfuse.example.com' >> .env.pass

# Run your script with secrets injected
pass-cli run --env-file .env.pass -- python your_eval_script.py
```

## API reference

### Core statistics

| Function | Description |
|----------|-------------|
| `wilson_interval(successes, n)` | 95% Wilson score interval |
| `proportion_summary(successes, n)` | Rate, n, and Wilson bounds as a dict |
| `mcnemar_exact_p(fixed, broken)` | Two-sided exact McNemar p-value |
| `paired_verdict(fixed, broken)` | "better", "worse", or "not distinguishable..." |
| `paired_counts(first, second)` | Count fixed/broken/both_right/both_wrong |
| `compare_metric(first, second)` | Full paired comparison for one metric |
| `minimum_sample_size(margin, p)` | Cases needed for given precision |
| `minimum_sample_size_for_gate(threshold, expected)` | Cases needed to clear a gate |
| `sample_size_table(margins, p)` | Planning table for multiple precisions |

### Exposure tracking

| Function/Class | Description |
|----------------|-------------|
| `gold_set_fingerprint(cases)` | SHA-256 fingerprint of a gold set |
| `ExposureInfo` | Exposure data: fingerprint, count, entries |
| `record_exposure(ledger_path, fingerprint)` | Record a fix/tuning cycle |
| `get_exposure_count(ledger_path, fingerprint)` | Read exposure count for a fingerprint |
| `load_exposure_info(ledger_path, fingerprint)` | Load full exposure info |
| `exposure_caveat(count)` | Generate warning message for exposed sets |

### Gates

| Class/Function | Description |
|----------------|-------------|
| `Criterion` | One acceptance criterion (metric, threshold, type) |
| `GateConfig` | Collection of criteria with stop rule |
| `CaseResult` | Single case with outcomes per metric |
| `AcceptanceResult` | Evaluation result with verdicts |
| `SampleSuggestion` | Suggestion for where to sample next |
| `judge_criterion(...)` | Verdict for one criterion |
| `evaluate_acceptance(cases, config)` | Evaluate all criteria |
| `suggest_next_samples(counts, threshold)` | Suggest where to sample next when inconclusive |

### Comparison

| Function | Description |
|----------|-------------|
| `compare_runs(run_a, run_b)` | Paired comparison of two runs |

### Reports

| Function | Description |
|----------|-------------|
| `render_text_report(result)` | Plain text summary |
| `render_markdown_report(result)` | Markdown with tables and emoji |

### Langfuse (optional)

| Function | Description |
|----------|-------------|
| `publish_acceptance_scores(client, result, ...)` | Publish gate verdicts |
| `publish_case_scores(client, cases, ...)` | Publish per-case scores |
| `publish_wilson_scores(client, cases, metrics, ...)` | Publish Wilson intervals |

## Licence

MIT — see [LICENSE](LICENSE).
