# Confidence score per switch

`throttle eval` gives each workload type a verdict. `throttle confidence` asks
a narrower question for each switch you might make: how sure are we that the
candidate is not worse, and is that sure enough to move?

It reads saved eval runs only. It makes no model calls and no network calls.

## Run it

```bash
throttle shadow --candidate qwen --url http://gpu:8000/v1 --model Qwen/Qwen2.5-7B-Instruct
throttle eval --candidate qwen --judge-model gpt-6-sol --judge-key-env OPENAI_API_KEY
throttle confidence --candidate qwen
```

Flags:

| Flag | Meaning |
| --- | --- |
| `--candidate LABEL` | the label you used with `throttle shadow` and `throttle eval` (required) |
| `--threshold X` | the largest quality drop you accept, in mean item score (default 0.05) |
| `--eval RUN_ID\|latest` | a `throttle eval` or `throttle jobs eval` run id; default is the latest of each |
| `--json` | print the JSON document |
| `--dir DIR` | data directory (default `~/.throttle/own` or `$THROTTLE_OWN_DIR`) |

Exit codes: `0` at least one switch is recommended, `3` none is, `2` usage
error (bad flag, no eval run found).

Example output (from the offline test fixtures, not a real customer):

```
type extraction: NOT RECOMMENDED
  n 40, quality delta -0.12 (judge, win +1 / tie 0 / loss -1), 95% CI [-0.23, -0.03]
  checks: json_valid 88% vs API 100% (worse); truncated 100% vs API 100%
  judge: 0 win / 35 tie / 0 unsure / 5 loss, eval verdict INCONCLUSIVE
  refused: quality could be worse than the API model by more than 0.05: the 95% CI [-0.23, -0.03] goes below -0.05; json_valid: candidate passes 88% vs the API model's 100%
```

## What a switch is

* Each workload type in the latest `throttle eval` run.
* Each job in the latest `throttle jobs eval` run, when you have one.

## What it reports

All numbers are MEASURED on the captured requests that were shadowed. They say
nothing about traffic that was never captured.

**n.** The items the score rests on: judged items with a judge, eval set items
without one.

**Quality delta.** The mean item score.

* With a judge: +1 when the candidate wins in both orders, -1 when it loses in
  both, 0 for a tie or when the judge changed its answer after the swap.
* Without a judge: for each item, the candidate's pass/fail minus the API
  model's, averaged over the checks that apply to that item.

**95% CI.** A paired percentile bootstrap of that mean, 2000 resamples. The
seed is the first 32 bits of the eval set's sha256, so the same eval set always
gives the same interval. With a judge it is the same interval `throttle eval`
saved as `net_ci`.

**Deterministic checks.** `json_valid`, `schema_valid`, `tool_calls_valid`,
`truncated`, `exact_match`, each as the candidate's pass rate next to the API
model's. When the output contract module (`throttle.own.contract`) is
installed, the contract is one more check: it is learned from the API model's
answers and every answer is checked against it. The checks are always shown
next to the judge. A good judge score never hides a failing check.

## When it refuses

`recommend` is false, and the reason is printed, when any of these hold:

1. Fewer items than the eval's `--min-n` (default 30).
2. No interval: fewer than 2 items, or no judge and no per-item check results.
3. The CI's low end is below `-threshold`. At 95% the candidate could be worse
   than the API model by more than you accept.
4. A deterministic check is worse: the candidate's pass rate is more than
   `threshold` below the API model's, or their Wilson 95% CIs do not overlap.
5. The output contract check is worse by the same rule.
6. The judge cannot be trusted on this sample: it failed on more than 20% of
   items, or changed its answer after the swap on more than 30%.
7. The candidate gave no answer (timeout or connect error, not retried) on more
   than 10% of items. Those could be losses.

Every reason that applies is listed, not just the first.

## Without a judge

The saved eval document keeps counts, not items. To get per-item check
results, `throttle confidence` rebuilds the eval set from the frozen id list
(`evals/evalset-*.json`) and the capture and shadow files. If those files are
gone, or the rebuilt ids do not match the saved sha256, it refuses and says so.
If you appended new shadow answers for the same requests after the eval, the
rebuild uses the newest answer; rerun `throttle eval` first.

## Opt-in hooks in other commands

`throttle eval --confidence` writes a `confidence` block into each type of the
eval document, using `--margin` as the threshold and `--min-n` as the minimum.
Without the flag the document is unchanged.

`throttle report --quality-threshold X` scores every type. A MOVE that the
score refuses becomes NEEDS MORE DATA, with the reason first, and drops out of
the movable spend. Each row gets a `confidence` block. Without the flag the
report is unchanged.

## JSON

One switch (`Confidence.to_json()`):

```json
{
  "schema": "throttle.own.confidence/1",
  "n": 40, "quality_delta": -0.125, "ci95": [-0.225, -0.025],
  "method": "paired_bootstrap", "threshold": 0.05, "min_n": 30,
  "basis": "judge", "seed": 61634938, "resamples": 2000,
  "deterministic": {
    "json_valid": {"incumbent": 1.0, "candidate": 0.875, "n": 40, "worse": true},
    "truncated": {"incumbent": 1.0, "candidate": 1.0, "n": 40, "worse": false}
  },
  "judge": {"verdict": "INCONCLUSIVE", "judged": 40, "wins": 0, "ties": 35,
            "order_disagree": 0, "losses": 5, "judge_errors": 0, "net_ci": [-0.225, -0.025]},
  "recommend": false,
  "refusal": "quality could be worse ... ; json_valid: ...",
  "refusals": ["...", "..."]
}
```

`throttle confidence --json` wraps the switches:

```json
{"schema": "throttle.own.confidence-report/1", "candidate": "qwen", "candidate_model": "...",
 "threshold": 0.05, "eval_run_id": "...", "job_eval_run_id": "..." , "label": "MEASURED",
 "switches": [{"kind": "type" | "job", "name": "...", "verdict": "...", "items_rebuilt": true, "...": "..."}],
 "recommended": ["type extraction"]}
```

## Python

```python
from throttle.own import confidence

c = confidence.assess(eval_doc["types"]["extraction"], threshold=0.05)
c.recommend, c.refusal, c.to_json()
confidence.bootstrap_delta([1, 0, 0, -1], seed=7)   # (point, low, high)
```
