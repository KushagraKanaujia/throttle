# Drift watch

You approved a switch because a candidate model did as well as the API model
on your real traffic. That result is only true for the models that ran that
day. Models change under the same name:

- an API provider ships a new snapshot or changes its backend
  (new response `model`, new OpenAI `system_fingerprint`),
- a provider sets a shutdown date for a model you use,
- your server gets a new vLLM / SGLang / LMDeploy build, a different
  quantization or a shorter `max_model_len`,
- someone re-pulls an Ollama tag and gets new weights (new digest).

Drift watch freezes the items you approved the switch on and reruns them,
then tells you if anything got worse.

## 1. Save a replay set

```bash
throttle eval --candidate qwen2.5-72b@vllm --judge-model gpt-6-sol --judge-key-env OPENAI_API_KEY
throttle drift save nightly --candidate qwen2.5-72b@vllm \
  --candidate-url http://gpu-box:8000/v1 --candidate-target vllm
```

`save` reads the newest `throttle eval` run for that label (or `--eval-run
RUN_ID`) and writes `~/.throttle/own/replaysets/nightly.json` with:

- per workload type: the exchange ids, the eval set sha256, and that eval's
  result (verdict, check pass-rate CIs, candidate errors, judge counts),
- the judge, margin and min_n used, so the rerun is judged the same way,
- the models seen: for each API model your app asked for, every response
  `model` and `system_fingerprint` in capture; for the candidate, its entry
  in the server's `/v1/models` list (when you pass `--candidate-url`).

`--types a,b` saves only some types. `--force` replaces an existing set.
The file stores ids, not prompts; the prompts stay in your capture folder.

## 2. Check for model changes

```bash
throttle drift check-models nightly
```

This makes no model calls. It compares what it sees now with what the last
`drift run` saw (or the save, before the first run):

| Source | What it reads | Network |
| --- | --- | --- |
| Capture | response `model` and `system_fingerprint` of the API calls your app made since | none |
| Candidate server | `GET /v1/models` (all six targets); Ollama also `GET /api/tags` for the digest | only with a saved or passed `--candidate-url` |
| API model list | `GET /v1/models` at OpenAI or Anthropic | only with `--baseline-key-env VAR` |
| `deprecations.json` | bundled shutdown dates | none |

`--no-network` skips both server calls.

A **change** (new response model, new fingerprint, changed server entry) is
printed and marks `"changed": true`. It is not an alert: it is the reason to
rerun. An **alert** is `model_missing` (the server no longer lists the model)
or `model_deprecated` (the model has a shutdown date). `check-models` never
moves the snapshot forward; only a completed `drift run` does, so you can run
`check-models` as often as you like.

Note: OpenAI says `system_fingerprint` changes when they change backend
configuration. Expect it to change now and then even when answers do not.
Throttle treats each new value as a change and reruns once (with
`--if-changed`); values it has seen before do not count again.

## 3. Rerun and compare

```bash
throttle drift run nightly --judge-model gpt-6-sol --judge-key-env OPENAI_API_KEY
throttle drift run nightly --if-changed --no-judge   # checks only, only after a change
```

`run`:

1. sends each saved item to the candidate again (`throttle shadow`'s
   `shadow_one` with its one retry on transport errors), under a new shadow
   label for this run, so earlier answers are never reused,
2. evaluates those items with `throttle eval`'s code, the saved margin and
   min_n, and the judge you pass,
3. compares each type with the saved result and writes
   `~/.throttle/own/drift/nightly/<run_id>.json`.

The candidate URL and model default to the saved ones; `--candidate-url`,
`--candidate-model` and `--candidate-target` override them. The candidate can
be any of the six targets: OpenAI, Anthropic (through its OpenAI-compatible
endpoint), vLLM, SGLang, Ollama or LMDeploy.

With `--baseline-url URL --baseline-model M`, the API model is asked the same
items again (this costs API calls) and judged against its own captured
answers. Its response `model` and fingerprint are recorded. If it is now WORSE
than its own old answers, you get a `baseline_drift` alert: your saved
reference may be out of date and it is time for a fresh eval.

### Alerts

| Alert | When |
| --- | --- |
| `verdict_drop` | The verdict fell to WORSE. Or, with a judge on both runs, it was BETTER / NO MATERIAL DIFFERENCE and is now anything else (INCONCLUSIVE, INSUFFICIENT DATA, WORSE). BETTER to NO MATERIAL DIFFERENCE is not an alert. |
| `check_drop` | A deterministic check (json_valid, schema_valid, exact_match, tool_calls_valid, truncated): the candidate's pass-rate 95% CI (Wilson) now lies entirely below the saved one. |
| `errors_up` | Candidate errors plus transport exclusions on the same items rose by more than `--error-slack` (default 0). |
| `type_missing` | The rerun got no results for a saved type. |
| `contract_break` | Only when `throttle.own.contract` is installed: the new answers break the API model's output contract in a way the saved answers did not. Breaks that already existed at save time do not alert again. |
| `baseline_drift` | With `--baseline-url`: the API model is WORSE than its own captured answers. |
| `model_missing` | The server (or, with `--baseline-key-env`, the provider) no longer lists the model. |
| `model_deprecated` | A model you use has a shutdown date in `deprecations.json`. |

If you saved with a judge and rerun with `--no-judge`, only a fall to WORSE
(which the checks can show) is compared; the output says so.

Exit codes: **0** no alerts, **8** at least one alert, **2** usage error
(missing replay set, missing flag, unset environment variable).

### `--if-changed`

`drift run --if-changed` runs the same model check as `check-models` first.
With no change since the last completed run, it skips the rerun and makes no
model calls. Deprecation and `model_missing` alerts are still reported (and
still exit 8). After a real run, what it saw becomes the new snapshot.

## Webhook (optional)

```bash
export DRIFT_SLACK_WEBHOOK=https://hooks.slack.com/services/...
throttle drift run nightly --no-judge --webhook-url-env DRIFT_SLACK_WEBHOOK
```

Off by default. When set and there is at least one alert, Throttle POSTs
`{"text": "..."}` (the Slack incoming-webhook shape; most chat tools accept
it) to the URL in that variable. The text has the replay set name, the
candidate label and the alert messages; no prompts or answers. No alert, no
POST. A failed POST prints a warning and does not change the exit code.
Throttle sends nothing anywhere else.

## Schedule it

[examples/drift-workflow.yml](../examples/drift-workflow.yml) is a GitHub
Actions workflow with a daily cron and a manual "full run" button. It runs on
a self-hosted runner, because your capture folder holds real prompts and the
runner needs to reach your model server. Plain cron works the same way:

```
17 6 * * *  throttle drift run nightly --if-changed --no-judge --webhook-url-env DRIFT_SLACK_WEBHOOK
```

## deprecations.json

`src/throttle/own/deprecations.json` lists chat and text models with a
shutdown date: 107 rows (OpenAI and Anthropic), every one checked by hand
against the provider's official deprecation page on 2026-12-09. Each row has
the provider, model id, shutdown date (OpenAI "Shutdown date", Anthropic
"Retirement date"), the date it was announced, the provider's suggested
replacement, the `source` URL of the page it came from, and the `checked`
date.

Rows include models that are already shut down. Throttle compares the date
with today: a past date alerts as "already shut down on ...", a future one as
"shuts down on ... (N days left)". Both alert (exit 8).

Matching is by exact model id: the requested model, and the newest response
`model` seen for it (so a dated snapshot behind an alias is caught too).
Self-hosted candidates are not matched. Not listed: models with no announced
date (for example `claude-mythos-preview`), and OpenAI shutdowns on or before
2024-01-04. Audio, realtime, image, embedding and moderation models are left
out.

Providers change these pages. Check the `checked` date before you rely on a
row. Dates are for the provider's own API, not Azure, Bedrock or Vertex.

## JSON

`--json` prints a document with schema `throttle.own.drift/1`. The fields are
listed at the top of `src/throttle/own/drift.py`. Main keys: `command`
(`run` or `check-models`), `alerts` (each with `kind` and `message`),
`regression`, `exit_code`, `models.changes`, and for `run` the per-type
`saved` and `now` eval blocks.

## Python

```python
from throttle.own import drift

path = drift.save_replay_set(root, "nightly", "qwen2.5-72b@vllm", types=None)
doc = drift.run_drift(root, "nightly", candidate_url="http://gpu-box:8000/v1",
                      judge_config=None)          # checks only
doc = drift.check_models(root, "nightly")
```

## Limits

- Everything here is tested with mock servers. It has not been run against
  live provider APIs or real GPU servers in this release.
- Each run writes a new shadow file (`shadow/<label>@drift-...jsonl`). Delete
  old ones if the folder grows.
- The candidate and `--baseline-url` must speak OpenAI chat completions, like
  `throttle shadow`. For Anthropic that is its OpenAI-compatible endpoint.
- A changed fingerprint does not mean answers changed. The rerun tells you.
- A verdict can move between runs from sampling and judge noise alone. The
  alert rules use the same 95% intervals as `throttle eval`, but a small set
  will flap more than a large one.
