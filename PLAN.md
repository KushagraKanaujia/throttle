# Throttle v0.9.0 plan (open core)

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

## 2. Open core boundary

| Tier | Where | Ships | License |
| --- | --- | --- | --- |
| FREE | this public repo, package `throttle` (PyPI `throttle-pro`) | replay (capture, shadow), scoring (eval, judge, checks), switch (jobs approve), per-request fallback, CI gate, output contract, confidence score, drift watch, tool call health check | MIT today; FSL-1.1-Apache-2.0 proposed in a separate PR (not merged, needs contributor consent) |
| PAID | private repo `throttle-enterprise`, package `throttle_enterprise` | distillation, GPU orchestration, verified savings, trust kit, dashboard | proprietary |

Rules:

- `throttle_enterprise` imports `throttle`. `throttle` never imports
  `throttle_enterprise`, by name or by string. Tested on both sides
  (`tests/test_own_plugins.py` here, `tests/test_boundary.py` there).
- The only seam is the `throttle.commands` entry point group. `own/cli.py`
  loads any installed module declared there that exposes `add_parser` and
  `handle`. Built-in commands win a name clash. Free code has no knowledge of
  what is paid.
- Paid code lives in a separate private repo, not a directory of this repo:
  anything committed to a public repo is public, whatever the wheel excludes.
- Free code must stay useful alone: the full loop (scan, capture, shadow,
  eval, report, jobs approve, fallback, pr-check, drift) works with no paid
  package installed.

## 3. Removals (v0.9.0)

| Removal | Branch | Scope |
| --- | --- | --- |
| R1 Semantic cache | `chore/remove-semantic-cache` | Delete `cache.py`, the proxy's cache tiers and `--enable-cache*` flags, cache benchmarks, their tests and docs, the CI step that checks `--enable-cache`. No flag left behind. `embeddings.py` stays only if `workloads --embed` (prompt clustering, not a cache) still uses it; otherwise it goes too. |
| R2 Per-request routing | `chore/remove-per-request-routing` | Delete the legacy proxy's per-model backend routing and Throttle's workload-type routes (`route approve --type`, canary sampling, per-request classification to pick a model). Keep the job-level switch (`jobs approve`) and per-request fallback to OpenAI/Anthropic on failure, which is the product. Keep the savings ledger. |
| R3 Hardcoded $49.99 / $99.99 | site repo `throttle-landing` | None in this repo (checked with grep). Present in the site: `index.html`, `pricing.html`, `api/assessment.js`, `scripts/test-assessment.js`. |

## 4. Rules every feature branch follows

1. **Tests first.** Write failing tests, then code. Tests are offline
   (`httpx.MockTransport`, injected `transport=`). CI's offline guard fails any
   real socket.
2. **All tests stay green.** Free: `python -m pytest tests -q --deselect
   tests/test_proxy_integration.py`. Paid: its own suite plus the free suite
   still green.
3. **No public CLI behaviour change without a flag**, except the explicit
   removals in section 3. New commands are fine; existing commands get opt-in
   flags only.
4. **All four self-hosted stacks equally**, plus OpenAI and Anthropic. Use
   `throttle.own.stacks` (`PROVIDERS`, `STACKS`, `TARGETS`, `STACK_INFO`) and
   parametrize tests over it.
5. **Honest numbers.** Keep the labels (MEASURED, LIST PRICE, ASSUMED,
   ESTIMATE, DEMO, UNTESTED, OPERATOR-REPORTED). Missing usage is excluded,
   never estimated.
6. **No telemetry.** Nothing phones home, free or paid.
7. **Ownership.** `own/cli.py` (free) and `pyproject.toml` entry points
   (paid) already register every new command; don't edit them. Docs: free
   features fill only their `<!-- Fn:start -->` slot in README.md plus
   `docs/<feature>.md`; paid features fill their `<!-- En:start -->` slot in
   ENTERPRISE.md. Don't edit CHANGELOG.md, versions or RELEASE_NOTES.md.
8. **Commits** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
   Agents don't push or open PRs; the lead does, one at a time. Agents leave
   `PR.md` (title on line 1, then body) untracked in the worktree.

## 5. Shared interfaces

A provider keeps the exact signature. A consumer whose provider is not merged
yet codes against it with a guarded import, so each branch merges alone.

```python
# FREE ---------------------------------------------------------------------
# own/stacks.py  (lead)
PROVIDERS, STACKS, TARGETS: tuple[str, ...]; STACK_INFO; stack_info(name)

# own/contract.py  (F1)
infer_contract(outputs) -> Contract          # to_json(): schema throttle.own.contract/1
diff_contract(baseline, candidate) -> ContractDiff   # .breaking: list[Change]
contract_check(norm, output_text, tool_calls, baseline) -> bool | None

# own/confidence.py  (F2)
assess(type_eval, *, threshold=0.05, contract_ok=None) -> Confidence   # schema throttle.own.confidence/1, .recommend, .refusal
bootstrap_delta(scores, *, seed, resamples=2000) -> (point, low, high)

# own/toolhealth.py  (F3)
run_suite(target, url, model, *, api_key_env=None, transport=None) -> HealthReport   # schema throttle.own.toolcheck/1
preflight(url, model, target) -> HealthReport

# own/drift.py  (F4)
save_replay_set(root, name, candidate, *, types=None) -> Path
run_drift(root, name, *, transport=None) -> dict    # schema throttle.own.drift/1

# PAID (throttle_enterprise) -------------------------------------------------
distill.build_training_set(root, job_or_type) -> Path       # E5, from saved failures + logged traffic
distill.run(...) -> dict                                    # schema throttle_enterprise.distill/1
orchestrate.recommend(trace, *, gpus=None, prices=None) -> list[Plan]   # E6
savings.build_savings_report(root, *, month=None, job=None, invoices=None) -> dict  # E7, schema throttle_enterprise.savings/1
savings.render_markdown(doc) -> str
trust.logreplay.import_logs(path, *, fmt="auto", redact="mask", root=None) -> ImportResult   # E8
trust.audit.append_event(root, event) ; trust.sso.Authenticator protocol                    # E8
dashboard.create_app(root) -> FastAPI                        # E9, reads free + paid JSON docs
```

## 6. Where each feature plugs in

| # | Feature | Tier / repo | Branch | New files | Existing files it may touch |
| --- | --- | --- | --- | --- | --- |
| F1 | Output contract check + CI gate | free | `feat/v09-contract-gate` | own/contract.py, docs/contract.md | own/prcheck.py (`--contract-gate`), throttle-pr action input `contract-gate` |
| F2 | Confidence score | free | `feat/v09-confidence` | own/confidence.py, docs/confidence.md | own/evaluate.py (`--confidence`), own/report.py (`--quality-threshold`) |
| F3 | Tool call health check | free | `feat/v09-toolcheck` | own/toolhealth.py, docs/toolcheck.md | own/shadow.py (`--toolcheck`) |
| F4 | Drift watch | free | `feat/v09-drift` | own/drift.py, own/deprecations.json, docs/drift.md, examples/drift-workflow.yml | none |
| E5 | Distillation on saved failures | paid | `feat/distill` | throttle_enterprise/distill/ | none in free repo |
| E6 | GPU orchestration | paid | `feat/orchestrate` | throttle_enterprise/orchestrate.py, gpus.json | none (imports `throttle.fit`) |
| E7 | Verified savings | paid | `feat/savings` | throttle_enterprise/savings.py, invoice importers | none (reads route ledger, capture, evals) |
| E8 | Trust kit | paid | `feat/trust` | throttle_enterprise/trust/ (logreplay, audit, sso, install), release workflow of the enterprise repo | free repo: none (its release signing/SBOM is a separate free PR if you want it; see decisions) |
| E9 | Dashboard | paid | `feat/dashboard` | throttle_enterprise/dashboard/ | none |

Dropped from the earlier plan: prompt adaptation (not in the v0.9.0 scope).

## 7. Merge order

Free repo:
1. this PLAN branch (stacks, plugin seam, slots)
2. R1 remove semantic cache
3. R2 remove per-request routing
4. F1 contract, 5. F2 confidence, 6. F3 toolcheck, 7. F4 drift
8. lead: CHANGELOG, version 0.9.0, RELEASE_NOTES.md, release
9. licensing PR: held; needs the maintainer's decision and contributor consent

Paid repo (after free 0.9.0 is on PyPI): E8 trust, E6 orchestrate, E7 savings, E5 distill, E9 dashboard.
