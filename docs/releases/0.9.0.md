# Throttle v0.9.0 release notes

All PRs below are merged into `main` with CI green on each, except the licence
PR (#101), which stays a draft. Nothing is published to PyPI and there is no tag.

v0.9.0 makes Throttle open core. The free package (`throttle-pro`) proves
which cheaper model can do a job, switches the job, falls back on failure and
watches for drift. A separate paid package (`throttle-enterprise`, private)
adds distillation, GPU orchestration, verified savings, a trust kit and a
dashboard. Paid code imports free code, never the reverse.

Every new feature was tested offline against fake servers for OpenAI,
Anthropic, vLLM, SGLang, Ollama and LMDeploy. None of it has run on a
customer's production traffic, a real GPU, or a live provider API yet.

## Free (throttle-pro 0.9.0, public repo)

### New

- **Output contract check and CI gate** (#103). `throttle contract
  --candidate LABEL` infers the shape of the API model's answers (JSON fields,
  types, required fields, tool names and argument types). It compares that
  shape with the candidate's answers, per job and per kind of work.
  `pr-check --contract-gate` (opt-in) fails the pull request with exit 6 when
  a job that would move breaks its contract: a removed or renamed field, a
  changed type, a missing tool. Add `--strict` to fail on any change, new
  fields too. In the throttle-pr action: `contract-gate: "true"`, and
  `contract-strict: "true"` for strict mode (default `"false"`).
- **Confidence score per switch** (#102). `throttle confidence --candidate
  LABEL` reports for each switch: the sample size, the quality delta with a
  seeded 95% paired bootstrap interval, and the deterministic checks shown
  beside the judge. It refuses to recommend a switch when the interval
  crosses the threshold, the sample is too small, or a check got worse. Two
  opt-in flags use it: `eval --confidence` and `report --quality-threshold X`.
- **Tool call health check** (#104). `throttle toolcheck --target
  {openai,anthropic,vllm,sglang,ollama,lmdeploy} --url --model` runs a fixed
  tool-calling suite: single, forced, none, parallel, nested and enum
  arguments, no tool needed, multi-turn, and streaming. It names parser and
  config problems with a fix for that stack, for example a missing
  `--enable-auto-tool-choice` or a wrong `--tool-call-parser`. `shadow
  --toolcheck` (opt-in) runs it first. Every parser name it suggests was
  checked against the vLLM, SGLang and LMDeploy registries (source URLs in
  the code).
- **Drift watch** (#105). `throttle drift save | run | check-models` freezes
  the replay set a switch was approved on. It reruns that set on a schedule,
  or only when a model version changed (`--if-changed`), and alerts on
  regressions and on deprecated models: exit 8, JSON, and an optional webhook.
  The bundled deprecation list has 107 rows, each with the official OpenAI or
  Anthropic source URL and the date it was checked (2026-12-09). An example
  GitHub Actions cron workflow is included.
- **Request dedup** (#108). Concurrent identical non-streaming requests from
  the same caller share one backend call. It is reliability, not caching:
  nothing is stored after the call ends. On by default; `throttle proxy
  --no-dedup` turns it off. `/health` reports `deduplicated_requests`.
- **Signed releases** (#109). The release workflow builds a CycloneDX SBOM
  and Sigstore build provenance attestations, and uploads both to the GitHub
  release. Every action is pinned to a full commit SHA. `SECURITY.md` says
  how to verify a release.
- **Add-on seam** (#100). Installed packages can add commands through the
  `throttle.commands` entry point group. Throttle never imports an add-on by
  name.

### Changed

- `throttle contract` and `throttle toolcheck` save each run by default to
  `<data dir>/results/<command>/<UTC time>-<label>.json` (mode 0600), so the
  dashboard can read them. `--out PATH` writes elsewhere; `--no-save` skips.
- `throttle demo` no longer adds calls after the report. It captures 900
  synthetic requests up front (was 600) and switches only a job whose own
  eval passed. With seed 7: one job switches, two stay (INCONCLUSIVE), one is
  refused (WORSE).

### Removed (breaking)

- **Semantic cache** (#106). Removed: `cache.py`, the proxy's cache tiers, and
  12 cache flags (`--enable-cache*`, `--cache-*`) on `proxy`, `plan`, `smoke`,
  `benchmark` and `golden`. Passing one now exits 2. `workloads --embed`
  still clusters prompts and keeps the `embeddings` extra.
- **Per-request routing** (#107). Removed: `route approve`, `route list`,
  `route revoke --type`, `routes.json`, canary sampling, `jobs approve
  --canary`, and the legacy proxy's per-model backend routing. The only way
  traffic reaches your model is now a switched job (`jobs approve`).
  Per-request fallback to OpenAI or Anthropic on failure stays, and so do the
  `x-throttle-served-by` header, the ledger and `route savings`, with
  unchanged numbers. Jobs approved with `--canary` are not served until they
  are approved again; startup warns about this.

### Upgrade notes

- Remove `--enable-cache` and `--cache-*` from scripts.
- Re-approve workload-type routes as jobs: `throttle jobs sync`, `throttle
  jobs eval`, `throttle jobs approve`.
- Re-approve any job you approved with `--canary`.
- If you use `pr-check --contract-gate` and want the old fail-on-any-change
  behaviour, add `--strict`.

## Paid (throttle-enterprise 0.9.0, private repo)

The PRs are in KushagraKanaujia/throttle-enterprise. Install with
`pip install throttle-pro throttle-enterprise`. The new commands then show up
in `throttle --help`. CI (#6) runs the suite on Python 3.11 to 3.13 against
the free repo's `main`.

- **Trust kit** (#1). `throttle replay-logs` imports existing OpenAI,
  Anthropic, Batch, LiteLLM and Langfuse logs, so the loop runs with nothing
  in the live request path. Also included: a hash-chained audit log (`throttle
  audit list | verify | sync`), SSO hooks (an OIDC JWT verifier against a
  JWKS, or reverse-proxy header trust), an air-gapped install (wheelhouse,
  Dockerfile, k8s manifest), a test that both packages make no network calls
  on their own, and a release workflow with a CycloneDX SBOM and build
  provenance attestations.
- **GPU orchestration** (#2). `throttle gpu-plan` builds a workload trace from
  real token counts. For each of vLLM, SGLang, Ollama and LMDeploy it gives a
  GPU type and count, a serving config, and $/1M tokens at full load and at
  your real load. It recommends a plan only when the model has a passing eval
  and a positive confidence score; otherwise the plan is marked NOT VERIFIED.
  GPU specs carry NVIDIA or AMD source URLs (A10G removed: no official page).
  GPU prices are examples marked ASSUMED.
- **Verified savings** (#3). `throttle verified-savings` shows, per job and
  per month, the baseline cost against the actual cost from real token usage,
  with the quality change next to it. It reconciles against OpenAI and
  Anthropic cost exports (INVOICED). It adds a `billing` block for
  share-of-savings billing, with input hashes so it can be reproduced, and
  exports JSON and Markdown. Its totals match `route savings`.
- **Distillation** (#4). `throttle distill plan | dataset | train | eval |
  package` builds a training set from your own traffic and saved failures,
  with a frozen holdout. It writes training configs for Unsloth, TRL or
  Axolotl, evaluates the result with the contract check and the confidence
  score, and packages it for vLLM, SGLang, LMDeploy or Ollama. Training and
  serving were tested with mocks only.
- **Dashboard** (#5). `throttle dashboard` is a read-only local web UI over
  features 1 to 8, with no build step and no CDN. It runs on loopback by
  default and can use header or OIDC auth.

`gpu-plan`, `distill plan` and `verified-savings` save their results by
default, like the free commands.

## Tests

- Free: CI green on every PR at merge time (offline suite on Python 3.11 to
  3.14, wheel and source parity, live Ollama integration, both GitHub
  Actions).
- Paid: CI green on every PR at merge time (Python 3.11 to 3.13, against the
  free repo's `main`).
- No live provider API, GPU or customer traffic was used.

## Known gaps

- Training (`distill train`) and GPU serving have only run against mocks.
- Artifact attestations in the private enterprise repo need GitHub
  Enterprise Cloud.
- `actions/attest-build-provenance` is pinned to v2.4.0; v4 is out and is a
  separate upgrade.
- The licence is unchanged (MIT). Moving to FSL-1.1-ALv2 is a separate draft
  PR (#101). It is not merged and waits on contributor consent.
- Site: the pricing copy change and the regenerated demo report are in
  throttle-landing PR #39, not deployed.
