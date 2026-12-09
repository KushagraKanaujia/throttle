# Throttle v0.9.0 plan

Base: `origin/main` at `4358f1d` (v0.8.1). Baseline suite: 1401 passed, 8 skipped
(`tests/`, excluding the live-Ollama integration file).

## 1. Current architecture

Throttle is one Python package (`src/throttle`, PyPI `throttle-pro`, CLI
`throttle`) plus two composite GitHub Actions.

```
                     your app
                        │  OPENAI_BASE_URL / ANTHROPIC_BASE_URL
                        ▼
  throttle capture ── pass-through proxy (own/capture.py) ──► OpenAI / Anthropic
        │   writes redacted Exchange JSONL   (own/records.py, own/redact.py)
        │   with --route: own/route.py serves approved kinds from the owned model,
        │   falls back per request (route.check_answer) and writes a ledger
        ▼
  ~/.throttle/own/  ($THROTTLE_OWN_DIR, --dir)
    capture/YYYY-MM.jsonl   Exchange      (request, response, Usage, job, workload_type)
    shadow/<label>.jsonl    ShadowResult  (candidate answer, Usage, latency)
    evals/<run>.json        eval doc      (schema throttle.own.eval/*, per type: checks, wins/ties/losses, CIs, verdict)
    evals/evalset-*.json    frozen eval sets (ids + sha256), reused by refresh
    jobs/registry.json      JobEntry per code call site; jobs/lessons/
    routes.json, ledger/    route approvals and realized-savings ledger
```

Stages (own/cli.py `STAGES`, each module exposes `add_parser` + `handle`):

| Stage | Module | Role |
| --- | --- | --- |
| scan | own/scan.py, own/scan_cost.py | static AST scan of SDK calls -> `CallSite`, list-price cost |
| capture | own/capture.py | proxy, stream assembly, redaction, job tagging |
| workloads | own/workloads.py | rule classifier -> kind of work, spend per kind |
| shadow | own/shadow.py | replay captured requests to a candidate URL (`shadow_one`, `run_backfill`) |
| eval | own/evaluate.py, own/judge.py | deterministic checks (`run_checks`) + pairwise judge both orders; `decide()` verdict |
| report | own/report.py, own/report_page.py, own/candidate_cost.py | MOVE / KEEP / NEEDS FINETUNE / NEEDS MORE DATA per kind |
| route | own/route.py | approve/revoke, Router with fallback, `savings_statement` |
| refresh | own/refresh.py | rerun frozen eval sets on a new model |
| jobs / pr-check / pr-comment | own/jobs.py, own/prcheck.py, own/github.py | per-call-site jobs, PR diff + sticky comment |

Shared helpers: `throttle/statistics.py` (Wilson, t, paired bootstrap 95% CI),
`own/pricing.py` + `own/prices.json` (dated list prices), `records.Normalized`
(provider-independent view: messages, tools, response_format, json_schema,
output_text, output_tool_calls, finish_reason, tool_choice).

The older serving-measurement side (`check.py`, `gate.py`, `fit.py`,
`autotune.py`, `server_metrics.py`, `proxy.py`) measures $/M tokens of a
self-hosted server with calibrated noise. Root `action.yml` wraps `throttle
check`; `.github/actions/throttle-pr/action.yml` wraps `pr-check` + `pr-comment`.

CI: `.github/workflows/ci.yml` (offline-guarded pytest on 3.11 to 3.14, wheel
parity), `release.yml` (build + PyPI trusted publishing on release).

## 2. Rules every feature branch follows

1. **Tests first.** Write the failing tests, then the code. Tests are offline:
   use `httpx.MockTransport` / injected `transport=` like existing modules. CI
   runs under `ci/offline_guard`, so any real socket fails the suite.
2. **All existing tests stay green.** Run `python -m pytest tests -q
   --deselect tests/test_proxy_integration.py` before committing.
3. **No public CLI behaviour change without a flag.** New commands are fine.
   Existing commands get new opt-in flags only; default output, exit codes and
   JSON schemas of existing commands stay byte-identical (`tests/test_machine_output_golden.py`
   guards some of this). New JSON keys in an existing document are allowed
   only behind the flag or under a new top-level key that old readers ignore.
4. **Every provider and stack equally.** Anything that touches a model goes
   through OpenAI, Anthropic, vLLM, SGLang, Ollama and LMDeploy. Use
   `throttle.own.stacks` (`PROVIDERS`, `STACKS`, `TARGETS`, `STACK_INFO`) for
   the list; tests are parametrized over all of `TARGETS` where relevant.
5. **Honest numbers.** Keep the label system (MEASURED, LIST PRICE, ASSUMED,
   ESTIMATE, DEMO, UNTESTED). Missing usage is excluded, never estimated.
6. **No telemetry, no hosted service.** Nothing phones home.
7. **Files you own** (section 4). Touch shared files only where listed.
   `own/cli.py` already has your command name registered; do not edit it.
   In README.md, edit only between your `<!-- Fn:start -->` and
   `<!-- Fn:end -->` markers (section "Proof before you switch (v0.9)"); put
   long docs in `docs/<feature>.md` and link it. Do not edit CHANGELOG.md,
   pyproject.toml version, or RELEASE_NOTES.md (the lead does at release).
   Bundled data files go in `src/throttle/own/*.json` (already in package-data).
8. **Commits.** Small commits, imperative subject, ending with
   `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Do not push and
   do not open PRs; the lead pushes and opens PRs one at a time (GitHub
   rate/abuse limits). Leave `PR.md` (PR title on line 1, then the body) in the
   worktree root, untracked.

## 3. Shared interfaces

These are the contracts between features. A feature that provides one must
keep this exact signature; a feature that consumes one that is not merged yet
codes against the signature and adds a guarded import (`try: from . import
contract` ... `except ImportError`) so each branch merges on its own.

```python
# own/stacks.py  (lead, in this commit)
PROVIDERS, STACKS, TARGETS: tuple[str, ...]
STACK_INFO: Mapping[str, StackInfo]; stack_info(name) -> StackInfo

# own/contract.py  (F1)
infer_contract(outputs: Iterable[records.Normalized | ShadowResult-like]) -> Contract
    # Contract.to_json() -> {"schema": "throttle.own.contract/1", "kind": "json"|"text"|"tool_calls"|"mixed",
    #   "fields": {path: {"types": [...], "required": bool}}, "tools": {name: {arg_path: {...}}}, "n": int}
diff_contract(baseline: Contract, candidate: Contract) -> ContractDiff
    # ContractDiff.breaking: list[Change]; Change(path, kind in {"missing_field","new_field","type_changed",
    #   "tool_missing","tool_added","tool_arg_changed","shape_changed"}, before, after)
contract_check(norm, output_text, tool_calls, baseline: Contract) -> bool | None   # per-item deterministic check

# own/confidence.py  (F2)
assess(type_eval: Mapping, *, threshold: float = 0.05, contract_ok: bool | None = None) -> Confidence
    # Confidence.to_json() -> {"schema": "throttle.own.confidence/1", "n", "quality_delta",
    #   "ci95": [low, high], "method": "paired_bootstrap", "threshold", "deterministic": {...},
    #   "judge": {...} | None, "recommend": bool, "refusal": str | None}
bootstrap_delta(scores: Sequence[float], *, seed: int, resamples: int = 2000) -> (point, low, high)

# own/toolhealth.py  (F3)
run_suite(target: str, url: str, model: str, *, api_key_env=None, transport=None) -> HealthReport
    # HealthReport.to_json() -> {"schema": "throttle.own.toolcheck/1", "target", "ok": bool,
    #   "cases": [...], "problems": [{"code", "detail", "fix"}]}
preflight(url, model, target) -> HealthReport   # used by shadow --toolcheck and adapt

# own/drift.py  (F4)
save_replay_set(root, name, candidate, *, types=None) -> Path        # ~/.throttle/own/replaysets/<name>.json
run_drift(root, name, *, transport=None) -> dict                     # schema throttle.own.drift/1, alerts list

# own/selfhost.py  (F5)
recommend(trace: WorkloadTrace, *, gpus=None, prices=None) -> list[Plan]   # one Plan per (stack, gpu, count)

# own/savings_report.py  (F6)
build_savings_report(root, *, month=None, job=None, eval_ref="latest") -> dict   # schema throttle.own.savings/1
render_markdown(doc) -> str

# own/logreplay.py  (F7)
import_logs(path, *, fmt="auto", redact="mask", root=None) -> ImportResult   # writes Exchange records

# own/adapt.py  (F8)
FIXES: Mapping[str, Fix]; adapt_candidate(root, candidate, *, types, transport=None) -> dict  # schema throttle.own.adapt/1
```

## 4. Where each feature plugs in

| # | Feature | Branch | New files | Existing files it may touch |
| --- | --- | --- | --- | --- |
| F1 | Output contract check + CI gate | `feat/v09-contract-gate` | own/contract.py, docs/contract.md, tests/test_own_contract.py | own/prcheck.py (opt-in `--contract-gate`), .github/actions/throttle-pr/action.yml (opt-in input `contract-gate`), scripts used by that action |
| F2 | Confidence score per switch | `feat/v09-confidence` | own/confidence.py, docs/confidence.md, tests/test_own_confidence.py | own/evaluate.py (additive `confidence` block only behind `--confidence`), own/report.py (opt-in `--quality-threshold`) |
| F3 | Tool call health check | `feat/v09-toolcheck` | own/toolhealth.py, docs/toolcheck.md, tests/test_own_toolhealth.py | own/shadow.py (opt-in `--toolcheck` preflight) |
| F4 | Drift watch | `feat/v09-drift` | own/drift.py, own/deprecations.json, docs/drift.md, examples/drift-workflow.yml, tests/test_own_drift.py | none (reads refresh/evaluate/shadow via import) |
| F5 | Self hosting pack | `feat/v09-selfhost` | own/selfhost.py, own/gpus.json, docs/selfhost.md, tests/test_own_selfhost.py | none (imports fit.py math read-only) |
| F6 | Verified savings report | `feat/v09-savings-report` | own/savings_report.py, docs/savings-report.md, tests/test_own_savings_report.py | none (reads ledger, capture, evals) |
| F7 | Trust kit | `feat/v09-trust-kit` | own/logreplay.py, docs/trust.md, tests/test_own_logreplay.py, tests/test_no_telemetry.py | .github/workflows/release.yml, SECURITY.md |
| F8 | Prompt adaptation | `feat/v09-adapt` | own/adapt.py, docs/adapt.md, tests/test_own_adapt.py | none (calls shadow.shadow_one and evaluate.run_eval) |

Details per feature:

- **F1.** Contract inferred from baseline (API) answers in capture, per job or
  workload type: JSON fields, types, required-ness (present in every baseline
  sample), enum-like small value sets optional; tool call shape = tool names +
  argument field paths/types. Candidate contract from shadow answers. `throttle
  contract --candidate LABEL [--job J | --type T] [--json]` prints the diff;
  exit 0 compatible, 6 breaking. `pr-check --contract-gate` adds a contract
  column and exits non-zero on a breaking diff for any job the PR would move;
  the throttle-pr action gets input `contract-gate: true|false` (default false).
- **F2.** Per switch (type or job): n, quality delta = mean(item score) where
  score = win +1 / tie 0 / loss -1 from the judge, or deterministic pass-rate
  delta when no judge; 95% paired bootstrap CI (seeded from evalset sha);
  deterministic check rates shown next to the judge; `recommend` false when the
  CI crosses `-threshold`. `throttle confidence --candidate LABEL` reads the
  latest eval; `eval --confidence` writes the block; `report --quality-threshold X`
  refuses MOVE when the CI crosses it (shown as NEEDS MORE DATA with the reason).
- **F3.** `throttle toolcheck --target {openai,anthropic,vllm,sglang,ollama,lmdeploy}
  --url --model`: standard cases (single call, forced `tool_choice`, parallel
  calls, nested object args, enum arg, no-tool-needed, multi-turn with tool
  result, streaming tool call deltas). Classifies problems with stack-specific
  fixes (missing `--enable-auto-tool-choice`, wrong/missing `--tool-call-parser`,
  tool call text leaked into `content`, arguments not JSON, Ollama model lacks
  tools template, Anthropic `tool_use` block shape). `shadow --toolcheck` runs it
  first and refuses to shadow tool workloads on a failing target.
- **F4.** `throttle drift save NAME --candidate LABEL` freezes the replay set;
  `throttle drift run NAME` replays to the baseline provider and the candidate,
  re-evaluates, compares to the saved baseline result, alerts on regressions
  (verdict drop, check pass-rate CI below previous, contract break if F1 present);
  `throttle drift check-models` compares provider model versions
  (`/v1/models` + bundled `deprecations.json` with dates and sources) and flags
  deprecated/changed models. Alerts: exit code, JSON, optional `--webhook-url-env`
  (Slack-compatible POST; off by default). Schedule via an example GH workflow (cron).
- **F5.** `throttle selfhost --trace FILE|--from-capture [--type T]`:
  real token counts (in/out per request, concurrency, peak rps) from capture or
  a trace file; for each stack, GPU type/count (reuse fit.py memory math) and a
  serving config (vLLM/SGLang/LMDeploy flags, Ollama env/Modelfile params);
  cost per 1M tokens = GPU $/h × count ÷ (throughput tokens/h) using measured
  `throttle check` throughput when present (MEASURED), else labelled ESTIMATE
  with the assumption printed. Output text + `--json`.
- **F6.** `throttle savings-report [--month YYYY-MM] [--job J] --format json|md
  [--out FILE]`: per job and per month, baseline cost (what the API would have
  charged at list price for the real tokens) vs actual cost (API calls that
  stayed + owned model cost from real tokens / GPU hours), net savings, and the
  quality change from the latest eval (and F2 CI when present) in the same row.
  Missing usage excluded and counted.
- **F7.** `throttle replay-logs FILE` imports existing logs (OpenAI/Anthropic
  request+response JSONL, OpenAI Batch output, LiteLLM, Langfuse/Helicone
  exports where a clean mapping exists) into capture records, offline, with
  redaction, so the whole loop runs without a proxy in the live path. Add a test
  that importing and running every stage makes no socket at import time and no
  network without explicit flags (no telemetry). Release workflow: SBOM
  (CycloneDX) attached to the release, artifact attestations / Sigstore signatures
  for wheel + sdist, every action pinned by SHA. SECURITY.md documents verifying.
- **F8.** `throttle adapt --candidate LABEL [--type T] --url --model`: for each
  type that is WORSE or fails a check, try a fixed, ordered list of prompt fixes
  chosen from the failure (JSON-only instruction + schema echo, tool-use
  instruction, strip/translate unsupported params, system-prompt merge for
  models without system role, stop-sequence fix, length cap), re-shadow those
  items under label `LABEL+adapt-<fix>`, re-eval, and report which fix (if any)
  turns the verdict to BETTER / NO MATERIAL DIFFERENCE. Fixes are recorded with
  the route so the router can apply them (approval still needs a passing eval on
  the adapted prompt). Never rewrites user content, only wrapper/system text.

## 5. Merge order

Least coupled first; consumers of a shared interface after its provider.

1. PLAN (`release/v0.9.0-plan`): this file, `own/stacks.py`, registry lines, README slots.
2. F7 trust kit (release workflow, independent)
3. F1 contract (provides `contract`)
4. F2 confidence (provides `confidence`, may use `contract`)
5. F3 toolcheck (provides `toolhealth`)
6. F6 savings report (may use `confidence`)
7. F5 selfhost
8. F4 drift (uses contract, confidence)
9. F8 adapt (uses toolhealth, confidence)
10. Lead: CHANGELOG, version 0.9.0, RELEASE_NOTES.md.
