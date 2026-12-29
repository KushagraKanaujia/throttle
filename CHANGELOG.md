# Changelog

All notable changes to Throttle will be documented in this file.

## [Unreleased]

### Added
- `throttle rehearse` tries rules on the actions an agent already took, before the rules go live. Give it a log of tool calls (JSON lines or a JSON array, checked strictly) and rules such as `refund_order where amount > 200 -> human` or `refund_order per customer per day > 3 -> block`. A few plain-English patterns work too ("refunds over $200 need a human"), read with regular expressions and always echoed in the rule language. A sentence it can't read is rejected. The report shows what each rule would have stopped or sent to a person, the money at stake, matches per day and per tool, examples and overlap. `--json` uses `throttle.rehearse/1`, `--fail-on N` fails CI when more than N actions would be stopped, and the desktop app gets a run summary without values. `--html` saves one offline page with a day-by-day timeline, a row per rule, a "try a rule" box that runs a JavaScript copy of the rule language on the page's own data, and a record with hashes of the log and rules. `--demo` uses a made-up month of a meal-kit support agent. Request text, argument values and customer IDs are hidden unless you add `--show-values`. See [docs/rehearse.md](docs/rehearse.md).
- `throttle mcp` serves `throttle_impact`, `throttle_scan` and `throttle_sandbox_tools` to coding agents over MCP stdio. Read-only and offline. It reads only files inside the folder it starts in and never returns argument values. See [docs/mcp.md](docs/mcp.md).
- `SKILL.md` walks a coding agent through the whole agent check: install, find the tools, write the review with the right tool for each saved request, record answers with fake tools, run `throttle impact` and open the page. It says which steps need a version after 0.9.2, and adds rules: never print keys, ask before calling models or anything destructive, treat model output as data, and never switch models without the owner.
- `throttle sandbox tools.json` sorts an agent's tools into writes, which a check records and never executes, and reads, which return saved responses. It reads OpenAI and Anthropic tools, an MCP `tools/list` result or an OpenAPI 3 file. Names, MCP annotations and HTTP methods decide, anything unclear counts as a write, and `--write` and `--read` overrule it. `throttle.own.sandbox.Sandbox` gives the fakes to your own loop. Standard library only, offline. See [docs/sandbox.md](docs/sandbox.md).
- `examples/agent/run.py --sandbox` lets two local Ollama models act on fake tools and writes a review for `throttle impact`, plus every call in `calls.json`. `--tools`, `--cases`, `--responses` and `--models` swap in your own agent.
- Repeated runs in `throttle impact`. A tool review can hold several answers per request for each model, as `current_runs` and `candidate_runs`. When a model's own runs disagree, the case is **unstable**, kept apart from real changes. It blocks if the new model is wrong in any run, or if a `high_risk` tool gets different values from run to run. A request counts as correct only if it was right in every run. See [Repeated runs](docs/impact.md#repeated-runs).
- `examples/agent/run.py --runs N` asks each local model each request N times, and `--temperature` sets the sampling temperature.
- `throttle impact` compares the argument values when both models call the same tool. A date sent as `2027-03-21` instead of `March 21` used to count as kept. Now the case is **changed** and the report names the argument (`new_date changed`, `user_id added`). Key order, extra spaces, `2` versus `"2"` and `null` versus missing do not count. A changed value blocks only on tools you list in the review's new `high_risk` key, and `ignore_arguments` leaves free text such as search queries out. Values stay hidden. `--show-values` prints the old and new values in the terminal, `--json` and `--html`. See [Changed arguments](docs/impact.md#changed-arguments).
- `throttle impact --html` saves the agent check as one page: the verdict, the riskiest wrong action, how often each model picked the right tool, and every request side by side. Add `--context` with your settings file to show the request text and tool descriptions. Argument values are shown only with `--show-values`.
- `throttle scan --html` saves the scan as one page to open in a browser or send to a teammate: a shutdown calendar with the days left, the settings the new model rejects, what each call costs with cheaper models to test, and the commands to prove a switch. Fonts and logo are built in, so nothing loads from the internet.

### Changed
- In a tool review, the listed `arguments` now match through the same harmless differences: `" B-512"` matches `"B-512"` and `"2"` matches `2`. They used to need an exact match.
- Tool review reports have two more counts, `changed` and `unstable`, and each case has `changed_arguments` and `high_risk`. Routing reports are unchanged.

## [0.9.2] - 2026-12-19

See the [0.9.2 release notes](docs/releases/0.9.2.md).

### Added
- If the Throttle desktop app is on your computer, finished checks show up in it. Without the app, and in CI, nothing is saved. Set `THROTTLE_APP=off` to stop it.
- `throttle scan` lists the lines that name an OpenAI or Anthropic model with a shutdown date, in any common language and in config files, with the date and the provider's replacement. It shows the path, the line number and the model name, never the line itself.
- `throttle scan --check` fails a build when app code names a model that is shut down or shuts down within 60 days (`--within N` changes that). In GitHub Actions it marks the first ten lines on the pull request.
- Shutdown dates for OpenAI's speech, audio, realtime, image, video and transcription models, such as `tts-1` (January 6, 2027) and `whisper-1` (February 26, 2027). The list now has 164 models.
- `throttle scan` lists the settings your replacement model rejects, with the line and the fix. For example, `gpt-6-luna` refuses tools on Chat Completions unless `reasoning_effort` is `none`, and `claude-sonnet-5-5` refuses `temperature`. Pick a model yourself with `--to`. It reads your code, needs no API key and calls no model.

### Changed
- The docs and `throttle scan` suggest `gpt-6-sol` as the judge. They used to suggest `gpt-4.1`, which shuts down on January 14, 2027.

### Fixed
- `throttle eval`, `firstlook` and `toolcheck` no longer send a temperature to Claude 5.5 models, which refuse it. Judges from the GPT-5.6 and GPT-6 families get low reasoning effort and room to finish.
- Shutdown warnings now cover `gpt-4o`, `gpt-4o-mini`, `gpt-4.1` and `gpt-4.1-mini`, which OpenAI shuts down on January 14, 2027. Only the dated names were listed before.
- `throttle scan` no longer suggests a model that has a published shutdown date.

## [0.9.1] - 2026-12-19

See the [0.9.1 release notes](docs/releases/0.9.1.md).

### Changed
- **License.** Throttle moves from MIT to the PolyForm Free Trial License 1.0.0: up to 31 days to try it, then a paid license. 0.9.0 and earlier stay under MIT. See [NOTICE](NOTICE).

### Added
- `throttle impact` shows where a new model calls the wrong tool, sends a wrong argument, or calls nothing, offline. It also tests label and routing table changes together.
- `throttle impact --demo` replays a recorded run of 20 requests on two local models.
- [Six starter reviews](examples/pilots/README.md) for support, IT access, orders, freight, bookings and invoices.

### Fixed
- Check the recorded model, endpoint and evaluation thresholds before approving a job. Legacy evidence without an endpoint produces a warning.
- Separate simulated job approvals and their serving costs from workload projections in the offline demo.
- `throttle scan` keeps going when a JavaScript or TypeScript file has an unclosed bracket. One such file used to stop the whole scan.
- `throttle contract` returns 2 when a paired job or type has no usable candidate answers and no other group breaks.

## [0.9.0] - 2026-12-10

Open core: the paid add-ons move to the private `throttle-enterprise` package. See the [0.9.0 release notes](docs/releases/0.9.0.md).

### Added
- `throttle contract` and `pr-check --contract-gate [--strict]`: output contract check and CI gate (fails on breaking changes by default; `--strict` fails on any change); throttle-pr action inputs `contract-gate`, `contract-strict` (#103).
- `throttle confidence`, `eval --confidence`, `report --quality-threshold`: confidence score per switch with a 95% bootstrap interval (#102).
- `throttle toolcheck` and `shadow --toolcheck`: tool call health check for OpenAI, Anthropic, vLLM, SGLang, Ollama and LMDeploy (#104).
- `throttle drift save|run|check-models`: drift watch with a sourced deprecation list (107 rows) and an example cron workflow (#105).
- `throttle.dedup`: in-flight request dedup in the proxy, on by default, `--no-dedup` to turn off (#108).
- Release workflow: CycloneDX SBOM and Sigstore build provenance; every action pinned by SHA (#109).
- `throttle.commands` entry point group for add-on commands; `throttle.own.stacks` (#100).

### Changed
- `contract` and `toolcheck` save results by default under `results/<command>/` (`--out`, `--no-save`).
- `throttle demo` captures 900 requests up front and adds no calls after the report.

### Removed
- Semantic cache: `cache.py`, proxy cache tiers, and the `--enable-cache*` / `--cache-*` flags on `proxy`, `plan`, `smoke`, `benchmark`, `golden` (#106).
- Per-request routing: `route approve`, `route list`, `route revoke --type`, `routes.json`, canary sampling, `jobs approve --canary`, and the legacy proxy's per-model backend routing. `jobs approve`, fallback and `route savings` stay (#107).

## [0.8.1] - 2026-11-24

### Changed
- `throttle scan`: when a model has no cheaper tier in its own family, the
  next step down skips older versions that a newer one beats on price, so
  `claude-fable-5-2` suggests `claude-opus-5-5`, not `claude-opus-5`.
- `throttle scan`: clearer note when every call found is in tests or examples,
  and the runtime-model hint suggests a current model (`claude-sonnet-5-5`).
- README opens with the problem Throttle solves.

### Added
- Prices for `claude-fable-5-2` and `claude-mythos-5-2` ($8 in, $40 out,
  $0.20 cached input per 1M tokens), so `throttle scan` prices them and offers
  Fable 5.2 as a cheaper step from Fable 5.1.
- `throttle fit`: the fewest GPUs your model needs at your context length
  and number of chats at once, per GPU type, before you rent anything.
  Offline, no GPU, no keys. Memory math only (weights plus the KV cache for
  every chat at the full context, with vLLM/SGLang's tensor parallel limits
  and the KV copies when cards outnumber KV heads), labelled ESTIMATE, and it
  never predicts speed. `--price NAME=$/HOUR` adds the monthly cost of each
  option; `--current h100=4` says if fewer cards look like enough and what
  that would save if a measurement agrees. It ends with the `throttle
  autotune` (or, for llama.cpp, `throttle check`) command that measures the
  shortlist. 11 built-in models, 12 built-in GPUs, `--config config.json`
  for any other model, `--gpu name=GB` for any other card, `--json`.

## [0.8.0] - 2026-11-12

### Added
- `throttle scan [PATH]`: the first run, offline, with no API key, no
  network and no traffic, and it writes nothing. It finds the direct OpenAI
  and Anthropic SDK calls it can read (Python, JavaScript, TypeScript),
  prices each at list price per 1,000 calls (or per month with
  `--calls-per-day N`), and names up to two cheaper models to test: one tier
  down from the same provider, then the other provider's model at a similar
  price. Every dollar figure is labelled ESTIMATE (list price x an ASSUMED
  1,000 tokens in and 300 out per call; `--tokens-in`/`--tokens-out` change
  it, and a literal `max_tokens` in the code caps the output). Every cheaper
  model is labelled UNTESTED. A model set at runtime is priced from a literal
  default next to it (`os.getenv("MODEL", "gpt-4o")`, `?? "gpt-4o"`, a
  parameter default), labelled "(default)", or from `--model NAME`, labelled
  "(--model)"; otherwise it is listed, not priced. Tests, specs, examples,
  evals and benchmarks are left out of the totals (`--all` puts them back).
  The table shows the priced calls, most expensive first, up to 15. It ends
  with the `capture`, `shadow`, `eval` and `report` commands that test the
  first pick on real traffic (a Claude pick uses Anthropic's
  OpenAI-compatible endpoint). `--json` prints schema `throttle.own.scan/1`.
  Listed first in `throttle --help` and the welcome screen. Not in 0.7.0:
  the README install block gains `throttle scan .` with the 0.8.0 release.

### Changed
- The code scanner (`throttle jobs scan`, `pr-check`) no longer walks into
  `node_modules`, virtualenvs and the other skipped folders before skipping
  their files, and skips a file without any AI call word before parsing it,
  so it is much faster on large repos.
- The code scanner now also finds `client.messages.create(**params)` in a
  file that imports `anthropic` (and `anthropic.messages.create(params)` in
  JS/TS), calls through `with_raw_response` / `with_streaming_response`, and
  reads the model and prompt from a `**params` dict literal defined in the
  same function or module. A job found this way is new to `jobs scan` and
  `pr-check`, and a job whose model or prompt is now read from such a dict
  gets a new approval key, so it needs a new eval before it can move.
- `streamText(x)` and the other AI SDK names are no longer taken for an AI
  call when the argument is not an options object (for example a local
  `streamText(part.text)` helper).

## [0.7.0] - 2026-11-10

Stop renting your AI. First release of the loop on PyPI: `pip install "throttle-pro==0.7.0"`.
Includes the security, trust and per-token pricing work below.

### Added
- `throttle report` can price a cheaper model per token, with no GPU:
  `--candidate-model` (list price from the bundled table, labelled LIST PRICE)
  or `--candidate-price-in`/`--candidate-price-out` (labelled ASSUMED). Cost
  comes from the candidate's own measured tokens, with a 95% CI.
- README "Security model and data flow" section.

### Security
- Proxy cache and in-flight dedup are kept apart per caller (keyed on a salted
  hash of the auth headers). Calls with no key are never cached. When bound to
  loopback, only localhost Host headers are answered.
- `capture` refuses browser requests (any Origin), non-localhost Host names
  and non-JSON POSTs. With `--route`, only calls that carry a key reach your
  model. Invalid `X-Throttle-Job` tags are dropped.
- Pull request comments escape every PR-derived string, so a model name or tag
  cannot add links, images or @mentions.
- Redaction also catches private key blocks, AWS secrets, Slack/Discord/Stripe
  tokens and webhooks, URL passwords and labelled secrets.
- Captured data is written owner-only (0700 folders, 0600 files).
- Judge prompts wrap each answer in random per-call markers so answer text
  cannot steer the verdict.
- The GitHub Action installs only from a tag or full SHA; workflows pin every
  action by SHA; release publishes only from main or a v* tag.

### Changed (breaking for scripts that read the JSON)
- `throttle route savings --json` now writes schema
  `throttle.own.savings/2`. Renamed keys: `billable` is now `has_savings`,
  `by_type.*.billable_avoided_usd` is now `by_type.*.approved_avoided_usd`,
  and `forced.billable` is now `forced.counted_in_net`. New key:
  `period_hours_label`. Throttle is a flat monthly plan, not a share of
  savings, so "billable" was the wrong word.
- Eval JSON (`throttle.own.eval/1`): `tie_rate_ci` now counts ties only (both
  judge orders said TIE). Judge-unsure items (the judge flipped when the
  answers were swapped) get their own `order_disagree_rate_ci`. An older eval
  file has no `order_disagree_rate_ci`; `throttle report` recomputes its tie
  interval from the counts.

### Fixed
- Judge unsure is never counted as "same". The eval table, report page, demo
  JSON, `throttle report` reasons, `throttle jobs eval`, the `refresh` table
  (now win/tie/unsure/loss) and the pull request comment all show it as its
  own count.
- The `throttle report` terminal table shows your model's $/mo at the high end
  of its 95% CI, the same number as report.html.
- The report page's "Not ready" tile counts only jobs that need a fine-tune or
  more data. Jobs that stay on the API have their own tile.
- Subcommand help says "a cheaper model" or "the candidate model", which can be
  closed or open, to match the top-level help.

### Loop (first tagged 2026-11-03, never published to PyPI)

Throttle now tests your app's OpenAI and Anthropic calls
against cheaper models on your own traffic, moves the ones that pass after you
approve, and falls back to the API on any error or broken answer. This release
adds that loop and Throttle for GitHub, and removes what the new product does
not need: the credit plans and every login and metering path are gone.

### Added
Throttle for GitHub: a teammate that watches AI changes.
- `throttle jobs scan` finds every OpenAI and Anthropic call in Python
  (stdlib `ast`) and JavaScript/TypeScript (a small tokenizer), with a stable
  job id per call site and its prompt as a template.
- `throttle pr-check --base REF --head REF` lists the AI jobs a pull request
  adds, changes, moves or removes, with API cost from matching captured
  traffic, the newest job-level eval, and what happens next, as Markdown and
  JSON. New jobs can get a labelled first look on made-up inputs.
- `throttle pr-comment` and `.github/actions/throttle-pr` post one sticky
  comment per pull request from the customer's own CI.
- `throttle jobs sync/eval/approve/undo/pin/unpin/list/log/lessons`: routing
  follows the code. Removed jobs are retired; a moved job whose prompt changes
  goes back to testing; `capture --route` never serves a changed prompt.
- `X-Throttle-Job` header (`throttle.own.tag`) tags captured calls; without
  it calls are matched to jobs by prompt template.
- Lessons stub: fallbacks and judged losses per job are saved as JSONL for a
  later fine-tune loop.
- Safety: a move is tied to the exact version of the call (prompt, model,
  tools, JSON mode, call settings); a job whose prompt cannot be read is never
  moved; pr-comment edits only its own bot comment; first looks are capped per
  pull request and never write lessons.

The own-your-intelligence loop. Each stage is its own command, and all data
stays local under `~/.throttle/own` (or `$THROTTLE_OWN_DIR`, or `--dir`).
- `throttle capture`: a local pass-through proxy for the OpenAI and Anthropic
  APIs (`/v1/chat/completions`, `/v1/messages`) with true streaming
  pass-through and pattern redaction (`--redact off|mask|hash|metadata`).
  Nothing is cached. `throttle capture stats` summarizes what was captured.
- `throttle workloads`: types each captured call as classification,
  extraction, summarization, agent, code or chat, and shows requests, tokens
  and list-price spend per type from a dated, sourced price table. Calls
  without usage are excluded and counted, never estimated. `--embed` adds
  similarity clusters.
- `throttle shadow`: replays a per-type sample of captured requests on your own
  OpenAI-compatible model. Answers are stored for eval and never served.
- `throttle eval`: automatic checks plus a pairwise LLM judge run in both
  orders, with Wilson and paired-bootstrap 95% CIs, and a verdict per type:
  BETTER, NO MATERIAL DIFFERENCE, WORSE, INCONCLUSIVE or INSUFFICIENT DATA.
- `throttle report`: MOVE, KEEP ON API, NEEDS FINETUNE or NEEDS MORE DATA per
  type, as report.json and a self-contained report.html. Owned cost and
  savings appear only with a measured `throttle check` of the candidate.
- `throttle route approve|list|revoke|savings` and `throttle capture --route`:
  serve approved types from your own model, with fallback to the API on any
  doubtful answer, and a realized-savings statement from an append-only
  ledger. Forced routes are never billable.
- `throttle refresh`: reruns the saved eval sets on a new open model and says
  UPGRADE, STAY or NEEDS MORE DATA per type. `--watch-hf` checks Hugging Face
  for newer models.
- `throttle demo`: the whole loop offline on synthetic traffic, writing a
  report.html where every number is labelled DEMO.

### Changed
- README, `throttle --help`, the no-argument welcome screen and the console
  docs are rewritten around the loop. The console has a new "The loop"
  section with one page per stage.

### Removed
- Throttle Cloud and the credit plans: `throttle login`, `logout`, `whoami`
  and `upgrade`, the `cloud` and `upgrade` modules, the vendored QR-code
  generator, `throttle check --push/--project`, the post-verdict upgrade
  nudge, and the console's Cloud page (`/api/upgrade`, `/api/qr.svg`).
- Cloud metering in `throttle autotune` and the Cloud call in `throttle gate`.
  Both now run fully locally and free, with no login. `gate --no-cloud` is
  still accepted (and ignored) so existing CI workflows keep working;
  `autotune.json` no longer has a `cloud_url` field.
- The GuideLLM backend: `--backend guidellm` and its flags on
  `plan`/`smoke`/`benchmark`/`golden`, and the `guidellm` extra. Reports keep
  the `guidellm_validation_gaps_acknowledged` field (always false) so the
  schema is unchanged.
- The `max_num_seqs` research tools: `throttle diagnose` and
  `throttle experimental-tuning`, with their bottleneck analyzer and safety
  validator, and `validation/experimental-tuning-vllm-docs/`.
- The simulator commands: the old `throttle demo`, the hidden
  `throttle validate-sim`, and the `simulator` and `workload` modules.
- The old `throttle report` (a Chart.js HTML page comparing two `measure`
  files).
- `throttle cost` and `throttle measure`: `throttle check` measures \$/M tokens
  against a live endpoint with 95% CIs, calibration and verdicts, which covers
  both. `throttle compare` no longer reads `measure` JSON files.
- Stale docs: `docs/internal/`, `docs/cloud.md`, `docs/V1_SPEC.md`,
  `docs/USER_TESTING.md`, `QUICKSTART.md`, and the console docs pages for the
  removed commands. The README "70% cheaper" sample output (from mock
  endpoints) is gone.

### Serving tools (first drafted 2026-10-26, never published to PyPI)

Throttle cuts what your LLM inference costs on your own GPUs: whether a
cheaper model, engine or config still gives good answers on your work
(`compare`), what cold starts cost you (`coldstart`), and which config is
verifiably cheaper (`check`, `autotune`).

### Added
- `throttle compare --baseline URL --candidate URL --eval-set FILE.jsonl`: should
  you switch models? Runs your own prompts against two OpenAI-compatible
  endpoints `--runs` times each (alternating), and reports throughput, TTFT
  p50/p95 (streamed), $/M output tokens, $ per passing answer, pass rate on
  your checks (`json`, `exact`, `contains:`, `regex:`), JSON and tool-call
  error rates, and drift from the baseline, each with its min..max over the
  runs. Overlapping ranges are called within noise. Ends with one verdict line
  (SWITCH / DON'T SWITCH / within noise) and writes manifest.json,
  outputs.jsonl and result.json. Saved-report `throttle compare A B` is
  unchanged.
- `throttle coldstart --cmd "..." --url URL --model M`: launches the server,
  times until /health or /v1/models answers and until the first streamed
  token, kills the whole process group, repeats `--runs` times. Repeat
  `--cmd` with `--label` to compare engines.
- `throttle autotune` (free during early access): give a launch-command template with
  `{placeholders}`, a search space (`--space tp=1,2 seqs=64,128,256` or a
  YAML/JSON file) and your per-GPU price. For each trial Throttle restarts the
  server, waits until it answers, and measures it exactly like `throttle
  check` against a baseline measured 3 times (calibrated noise bound). Only a
  calibrated CHEAPER counts: beyond the noise bound, 95% intervals apart, no
  OUTPUT CHANGED. Greedy coordinate search with early stopping, at most
  `--max-trials` candidates (default 8). Each trial pays for its GPU count
  (`tp` / `tensor_parallel_size` / `--gpus-param`). Prints the best config, $/M
  before and after, the projected monthly saving at `--monthly-tokens` (and
  the conservative `throttle savings` figure), and a ready-to-paste launch
  command; `--json` writes every trial. **Early access:** without `throttle
  login` it runs fully locally and free (no metering, nothing uploaded) and
  prints one line saying so. Logged in, each trial is metered before it runs
  (`POST /autotune/trials`, $1.00 of credits), out of credits (402) stops
  cleanly with the best config so far, and the result is saved to Throttle
  Cloud; if the cloud is unreachable it warns and carries on locally. Refuses to start if something already
  answers at the health URL. `--dry-run` simulates the server (no GPU, no
  login, nothing charged, every number labelled SIMULATED) and runs a
  built-in demo space when no `--launch` / `--space` is given.
- `throttle gate --baseline A --candidate B`: CI cost gate on two `throttle
  check --json` files or check ids. Exit 1 on MORE EXPENSIVE or OUTPUT
  CHANGED, 0 otherwise (NOT CALIBRATED passes with a warning), 2 on usage
  errors; `--max-increase PCT`. Logged in, it is also recorded in Throttle
  Cloud (`POST /ci/gate`, $0.10); `--no-cloud` keeps it local, and an
  unreachable cloud is a warning, never a failure. Copy-paste
  GitHub Actions workflow in docs/ci-gate.md.
- `throttle login` (prompt or `--key`; verified with `GET /me`; saved to
  `~/.config/throttle/credentials` with mode 600), `throttle logout`,
  `throttle whoami` (plan and credits). `THROTTLE_API_KEY` overrides the saved
  key; `THROTTLE_CLOUD_URL` points at another server (https only, except
  localhost).
- `throttle check --push` (or `push: true` in `~/.throttle/config.yaml`;
  `--no-push` overrides): uploads the check to Throttle Cloud and prints its
  link and the credits left. `--project NAME` files it under a project. The
  upload is an allow-list: numbers, model, config fingerprint (secrets masked,
  hosts and paths removed), engine and GPU; never prompts, responses,
  endpoint URLs or keys (the endpoint is sent as a truncated SHA-256). Every
  field is listed in docs/cloud.md. A failed upload is a warning; the check's
  exit code is unchanged.
- Every Throttle Cloud POST carries an `Idempotency-Key`, so a retry never
  charges twice. 401 / 402 / 403 / 422 / offline each get a plain message,
  and every local feature keeps working.

### Changed
- `throttle upgrade`, the post-verdict nudge, the first-run screen, `--help`,
  the console's Cloud page and the README now point to Throttle Cloud: start
  free with $10 of credits, plans at https://www.throttle-pro.com/pricing, and
  the Enterprise pilot (kush@throttle-pro.com). The "free for 3 months" pilot
  copy is retired. The QR code encodes the pricing page.
- README leads with what Throttle saves: `compare` (cost per passing answer
  on your own eval set) and `coldstart` first, with example output taken from
  the repo's own test fixtures; OUTPUT CHANGED is described as the
  length/token-cap warning it is; Autotune is free during early access and
  `gate` judges locally without a login.

### Fixed
- Flaky CI test `test_real_launcher_starts_measures_and_stops_each_server`
  (#74): the fake server's 40 ms vs 13 ms gap was inside the calibrated noise
  bound on a busy runner, so Autotune (correctly) found NO WINNER. The test
  now uses a 250 ms baseline, a 10x speedup and one warmup request. No change
  to Throttle itself.

## [0.6.2] - 2026-10-11

### Changed
- `throttle check` calibrates itself: when there is no recent noise measurement for this endpoint, config and workload, the first check runs up to 3 times back to back (each recorded as its own check, all within `--max-elapsed-seconds`) and ends with "Calibrated (noise bound X%). Now change one setting and run the same command again for a verdict." A fresh install reaches a calibrated baseline in one command and a verdict in two. `--no-calibrate` keeps the single run. It never calibrates after a config change, with `--against`, `--no-save` or `--fail-if-costlier`, or when `CI` / `GITHUB_ACTIONS` is set; the repeats fit under `--max-requests` and `--max-total-requested-tokens` in total; a failed or timed-out repeat stops calibration and keeps the checks already saved. `--json` adds a `calibration` object (with `first_comparison`), and each calibration check records `calibration_group`. Statistics are unchanged.
- Calibration runs print one plain line ("Baseline 2 of 3 recorded; unchanged server, yet -54.1% vs the last check: this is the noise Throttle is measuring.") instead of degrees of freedom; the full reason stays in `--json`.
- The printed 95% CI lower bound is floored at $0 (the record and `--json` keep the raw value). A plain hint says when the machine is too noisy for a verdict (noise bound above 50% or block times varying more than 5x).
- `--workload agent`: the first agent check of an endpoint is its own baseline, never a NO WINNER against a default-workload check; block 1 warns when the run is on pace to pass the time limit and names the flag to raise it.
- The no-arguments screen, `--help`, `throttle cost` and the README show one path: run once to calibrate, change one setting, run again. README no longer promises a verdict in 2 minutes.
- Contact address is kush@throttle-pro.com everywhere.

## [0.6.1] - 2026-10-07

### Fixed
- PyPI project page: project links (homepage, source, docs, changelog, issues) and README links that pointed at relative paths now resolve.
- Docs: GitHub Action examples pin v0.6.0 and mention OUTPUT CHANGED; the quickstart notebook installs 0.6.0; issue templates list OUTPUT CHANGED and link to the pilot page.

## [0.6.0] - 2026-10-07

### Added
- `throttle savings`: a conservative, auditable verified-savings statement for a
  baseline -> candidate change. Refuses unless re-judging the two recorded
  checks gives a calibrated CHEAPER on the same model and workload. Uses the
  conservative bound min(baseline CI low - candidate CI high, (1 - run-to-run
  noise bound) x baseline mean - candidate mean) x production tokens, with
  both terms shown and the point estimate labelled. Tokens are `--tokens`
  (REPORTED BY OPERATOR) or a vLLM generation-token counter delta since
  `throttle savings snapshot` (MEASURED; a counter reset, or a snapshot taken
  before the candidate check, is refused). `--json` emits a
  `savings_statement` record (version 2).
- `throttle check --workload agent`: measures multi-turn agent traffic. Each
  session is a seeded synthetic conversation: a shared system prompt and tool
  schema, then sequential turns that resend the conversation plus a scripted
  assistant turn and a synthetic tool result. The live reply is measured but
  never fed back, so every run sends the same prompts. Sessions run
  concurrently. Options: `--turns` (6), `--sessions-concurrency`
  (`--concurrency`), `--system-prompt-tokens` (~1500), `--tool-output-tokens`
  (~300), `--assistant-turn-tokens` (~150). A per-run tag in the system prompt
  stops one run's prefix cache helping the next. The record adds
  `workload.workload_shape` with the measured prompt and completion tokens per
  turn, and the cached prompt tokens per turn when the server reports them. The shape is part of the workload identity, so
  agent and default checks are never compared. Default checks and their
  records are unchanged.

### Changed
- Throttle Pilot terms: the pilot is now 3 months, free, for a small group of
  teams running agents on their own GPUs. We set Throttle up on your stack,
  find the config changes that lower your cost per token, and prove each one.
  After the pilot, pricing is based on the savings we verify together
  (conservative end of the 95% interval). Updated in `throttle upgrade`, the
  post-verdict nudge (same once-a-day rules), the first-run screen, the
  console Pilot page and `/api/upgrade`, and the README. The earlier 2-week
  terms are retired from public copy, and the retired-strings test now
  rejects them.
- Human CLI output is restyled; machine-readable output is not. `throttle check`
  opens with a one-line header (Throttle, version, endpoint, model), prints
  compact block progress lines and ends with a **verdict panel**: $/M with its
  95% CI, the coloured verdict and its reason, the delta vs the baseline in $/M
  and %, the projected monthly $ when computed, the saved check id and one
  next step (e.g. `throttle savings --baseline X --candidate Y --tokens N`, or
  how many unchanged checks calibrate noise). Every earlier line (MEASURED /
  ASSUMED / PROJECTED labels, CI method, noise bound, warnings) is still
  printed above the panel. `throttle savings` puts the statement in a panel
  with the conservative $ figure as the headline and the point estimate dim.
  `--json`, `--share`, record formats, exit codes and verdicts are unchanged,
  and a golden test pins them byte for byte.
- New `throttle.style` module (plain ANSI, no new dependencies): colour only on
  a TTY with `NO_COLOR` unset and `TERM` not `dumb`; `FORCE_COLOR` forces it;
  box-drawing panels with an ASCII fallback when the output encoding is not
  UTF-8; width follows the terminal, 60 to 80 columns.
- `throttle` with no arguments shows a short first-run screen: what Throttle is,
  three steps (start Ollama or point at vLLM / SGLang, `throttle check`,
  `throttle check --workload agent`) and the pilot line. The full 3-command
  guide stays in `throttle --help`.
- The Throttle Pilot replaces the Pro plan and the Cost Audit everywhere a user
  sees an offer: `throttle upgrade`, the post-verdict nudge text, the console
  Upgrade page (now **Pilot**) and its `/api/upgrade` copy, the bundled docs
  (`more/pilot` replaces `more/pro` and `more/cost-audit`) and the README. We
  find savings on your agent workload and prove them: free for 2 weeks, then 20%
  of verified monthly savings (conservative end of the 95% interval), $500/month
  floor, cancel anytime, at most 5 design partners per round. Contact:
  https://throttle-pro.com, kush@throttle-pro.com (subject "Throttle pilot").
  The QR code now encodes https://throttle-pro.com. `throttle upgrade --audit`
  is a hidden alias that prints the same page. The nudge rules are unchanged
  (once per 24 h; off with `THROTTLE_NO_NUDGE`, in CI, and with `--json`,
  `--share` and `--fail-if-costlier`).

### Fixed (pre-release review)
- A per-GPU price rise no longer hides as a saving. `check` and `savings`
  scale the candidate by `max(1, baseline per-GPU rate / candidate per-GPU
  rate)`: a typed price cut is still never a saving, but a pricier GPU type
  (or a total rate for more GPUs typed without `--gpus`) always counts as real
  cost. Before, 1 GPU at $4/hr and $1.40/M against $2/hr and $1.00/M was
  called CHEAPER and billed. Same-throughput rate rises are now MORE
  EXPENSIVE, not NO WINNER.
- The GPU count is part of the flattened config fingerprint (`gpu_count`,
  listed only when not 1, so older records flatten as before): a GPU count
  change shows as a config change and gets its own calibration group.
  `--config gpus=VALUE` must be a whole number (e.g. `2xH100` is rejected with
  a hint instead of silently counting as 1 GPU).
- `throttle savings` refuses a MEASURED token window that starts before the
  candidate check was taken.
- `throttle savings` conservative figure now also subtracts run-to-run noise
  (the smaller of the CI term and the noise term); `savings_statement` record
  version 2 adds `ci_term_dollars_per_million`,
  `noise_term_dollars_per_million` and `noise_bound_percent`.
- `throttle upgrade` draws the QR code only on a stream that can encode it;
  otherwise it prints the URL line only.
- Panels: a styled row wider than the panel is wrapped as plain text instead
  of overflowing; a terminal narrower than 60 columns gets panels without the
  frame. The first-run screen's first step is shortened to fit 60 columns.
- The post-verdict Pilot nudge prints only when stdout is a TTY, never into a
  pipe or a log.

## [0.5.1] - 2026-09-29

### Added
- `throttle upgrade` (and `--audit`): what Throttle Pro and the $500 Cost Audit
  include, the link, and a QR code drawn in the terminal. Generated offline with
  the vendored qrcodegen library (MIT, `throttle/_vendor/`).
- Console **Upgrade** page with the same plans and locally generated QR codes.
- After a calibrated CHEAPER or MORE EXPENSIVE verdict, `throttle check` prints
  one line suggesting `throttle upgrade`, at most once per 24 hours. Off with
  `THROTTLE_NO_NUDGE=1`, in CI, and with `--json`, `--share` or
  `--fail-if-costlier`. No telemetry.

## [0.5.0] - 2026-09-27

### Added
- `notebooks/throttle-quickstart.ipynb`: measure $/M tokens on a free Colab or
  Kaggle T4 (Ollama or vLLM), change one setting and get a verdict.
- README "Try it in 2 minutes" section (Colab, local Ollama, `throttle demo`).
- `throttle check` prints the `--share-id` command for the check it just saved.
- `throttle ui`: the Throttle Console, a local web app over your check history
  (quickstart progress, checks with 95% CI bars and verdicts, compare with the
  noise band, endpoint trends, CI setup, share commands, bundled docs and
  search). Binds 127.0.0.1, refuses non-loopback Host headers, strict CSP, no
  network requests. Verdicts reuse `throttle check`'s comparison code.
- `throttle.check.judge_recorded()`: re-judges a recorded check the way it was
  judged when it ran (shared by `--share-id` and the console).

### Changed
- GitHub Action renamed to "Throttle LLM cost check" with a Marketplace-length
  description. Inputs, outputs and behavior are unchanged.

## [0.4.2] - 2026-09-25

0.4.1 was never published to PyPI; 0.4.2 is the first release that ships everything listed under 0.4.1 below, plus these fixes.

### Fixed
- A request rejected because its prompt plus `max_tokens` exceeds the
  model's context window (vLLM's HTTP 400 when `--max-model-len` is too
  small) now stops `validate-sim`, `measure`, `cost` and `check` with an
  error that names the limit, the request and its size, quotes the server,
  and says how to fit it, instead of "Request 86 failed with status 400"
  (#22). vLLM, SGLang, TGI, llama.cpp and OpenAI wordings are recognised.
- When one request fails, `validate-sim`, `measure` and `check` stop sending
  and let requests already in flight finish. They used to leave those
  requests running, and `asyncio.run` cancelled them mid-connect at shutdown,
  which printed an anyio traceback ("ValueError: second argument (exceptions)
  must be a non-empty sequence") or leaked sockets (#22).

## [0.4.1] - 2026-09-24

### Changed
- `throttle check` is cold-cache by default. It used to resend identical
  prompts every block and every run, so a server with prefix caching (vLLM V1
  `--enable-prefix-caching`, on by default; SGLang RadixAttention; Ollama KV
  reuse) served warm prefixes and $/M looked cheaper than real traffic. Now
  the first user message of every measured (and warm-up) request starts with
  a unique tag, `[run <id> req <n>] `, from a random per-check run id stored
  in the record with the tag format and a sha256 of the exact prompts sent.
  `--warm-cache` resends identical prompts on purpose. The header prints the
  mode. The run id is 6 decimal digits, so the tag costs the same number of
  prompt tokens in every run (9 with `llama3.2:3b`), and those tokens are not
  counted: a cold check sends each distinct base prompt once untagged
  (unmeasured, 1 output token) and input and total $/M use those token
  counts. Blocks record the tag tokens left out (`tag_input_tokens`).
- The prompt cache mode is part of a check's workload identity: a cold and a
  warm check are NO WINNER ("the prompt cache mode changed") and never share
  a calibration group. Checks recorded by 0.4.0 count as warm, so the first
  0.4.1 check against them is NO WINNER; record three cold checks of the
  unchanged config to recalibrate. `prompts_sha256` is still the canonical
  hash of the prompt file, the same hash `smoke`, `benchmark` and `golden`
  record.
- `cost` and `measure` tag their prompts the same way by default and accept
  `--warm-cache`. `measure` records `prompt_cache_mode` and the run id in its
  JSON, and `throttle compare` refuses to rank measure files with different
  modes (files without the field count as warm).
- `smoke`, `benchmark` and `golden` traffic is unchanged: they resend a fixed
  prompt set whose sha256 their reports and golden decisions are built on.
  `--cache-policy` help now says so and explains which value to declare.
- A comparison of different workloads now prints the baseline's age, and
  "What changed in the config" lists the workload fields that differ (e.g.
  `workload.prompt_cache_mode: cold -> warm`), as the `--share` summary does.
- With `--fail-if-costlier`, a check whose baseline ran a different workload
  (NO WINNER, "the workload differs") now exits 5 with a warning instead of 0:
  the gate judged nothing. **Upgrade note:** the first 0.4.1 check against a
  0.4.0 history is such a check (0.4.0 checks count as warm-cache, 0.4.1 is
  cold by default), so a CI gate reports 5 until three cold checks of the
  unchanged config rebuild the baseline. The GitHub Action applies its
  `not-calibrated` policy (warn by default) to it.
- `throttle compare` checks the cache mode of every measure file, not of
  every label, so two files that share a label are still refused when one is
  cold and the other warm.

### Added
- `throttle check --share`: prints a sanitized markdown summary (engine,
  model, GPU, ASSUMED GPU rate, workload and cache mode, $/M before and after
  with CIs, verdict, noise-floor status, Throttle version, what changed) with
  no URLs, hostnames, IPs, local paths or keys, and config values that look
  like secrets masked (also removed: `user:password@host` in any form,
  IPv4-mapped IPv6 addresses, dotted hostnames with any suffix, `host:port`
  with a 2 to 5 digit port, and `token=...`-style pairs or payment-style
  tokens inside labels and values). It also prints a link to a pre-filled GitHub issue
  (kept under 7,000 characters; a longer summary is cut with a note). Nothing
  is uploaded. `--history --share` shares the latest recorded check and
  `--share-id ID` a chosen one, without sending traffic. Checks now record
  the id of the baseline they were compared with, so a shared check is judged
  against the same baseline.
- `.github/ISSUE_TEMPLATE/share-results.yml`: a "Share your results" issue
  form (engine, GPU, model, verdict, summary, optional case-study consent),
  labelled `results`. The label must exist in the repository (GitHub drops
  unknown labels silently), and the form only works from the default branch.

## [0.4.0] - 2026-09-23

### Added
- `throttle check`: measures $/M tokens against a live endpoint in repeated
  blocks (95% Student-t CI across blocks), fingerprints the serving config
  (`/v1/models`, vLLM `/metrics` `*_info` labels, `--label`, `--config
  KEY=VALUE`, the ASSUMED GPU rate), saves each check to a local history
  (`~/.throttle/checks/`, `--history-dir`, `$THROTTLE_CHECK_HISTORY_DIR`) and
  compares it with the previous check of the same endpoint (or `--against
  ID`). Also `--history`, `--json`, `--monthly-tokens` (labelled PROJECTED),
  and pre-traffic caps on requests, tokens, concurrency, time and worst-case
  GPU spend.
- Run-to-run noise bound for `check` verdicts. A within-run CI cannot see
  drift between runs, so CHEAPER / MORE EXPENSIVE now needs a measured change
  larger than `t(0.975, df) x sqrt(2) x SD`, where SD is the pooled relative
  SD of $/M among earlier repeat checks (last 24 h, not counting the check
  being judged) of the baseline's config and of this check's config (same
  endpoint, fingerprint, workload and Throttle version), **and**
  non-overlapping CIs. Otherwise NO WINNER, naming every failed condition.
  With fewer than 2 df (e.g. under 3 earlier repeats of one config), or a
  baseline more than 24 h old, the verdict is NOT CALIBRATED and no monthly
  figure is projected. A hint is printed when two same-config checks have
  non-overlapping CIs.
- `check` judges only the MEASURED part of a change: when the ASSUMED GPU
  rate differs from the baseline's, the new check is put on the baseline's
  rate and the rate-driven part is printed separately. A Throttle upgrade is
  listed as a change; history lines without an `id` are skipped and counted.
- `check` exit codes: 4 for a calibrated MORE EXPENSIVE whose measured
  change is at or above `--fail-if-costlier PCT`; 5 for NOT CALIBRATED when `--fail-if-costlier` is
  set (0 without it).
- Running `throttle` with no arguments prints a three-step getting-started
  list (demo, cost, check).
- `cost` and `demo` print a blended $/M line (total cost / all tokens) next to
  the input and output figures, with a note that those two are not additive.
- Agent session profiling (opt-in). `throttle proxy --enable-session-tracking`
  records per-turn timing (TTFT, total latency, gap since the previous turn)
  and token counts for multi-turn agent sessions to `~/.throttle/sessions.db`.
  Prompt and completion text are never stored: turns keep content hashes and
  token counts, and sessions keep the client IP used for session grouping.
- `throttle sessions` lists recorded sessions (`--since`, `--limit`) and, given
  a session id, shows a per-session breakdown of where wall-clock time went
  plus rule-based findings with suggested configuration changes.

### Changed
- `--url` and `--endpoint-url` are accepted interchangeably, and
  `http://host:port`, `.../v1` or the full chat-completions route all work in
  `cost`, `measure`, `check`, `plan`, `smoke` and `benchmark`; `proxy` accepts
  `--url` for `--backend-url`.
- `--gpu-hourly-rate`, `--gpu-rate-per-hour` and `--total-hourly-price` are
  aliases. On `plan`/`smoke`/`benchmark`, an hourly price implies
  `--cost-model dedicated-hourly` (printed as inferred); `--gpu-hourly-rate`
  with `--gpus` > 1 is refused as ambiguous.
- `cost`, `measure` and `check` default `--model` to the server's only model
  from `/v1/models` and name it; with several models the error lists them.
- A localhost endpoint with no `OPENAI_API_KEY` set sends no Authorization
  header (and says so) instead of refusing; remote endpoints still need a key.
- Clearer errors: a non-200 from the chat route says whether the URL or the
  model is wrong (listing served models), usage errors name the subcommand
  that was run, and the unknown-cost refusal suggests `--gpu-hourly-rate`.
- The `plan` output calls the spend limit a ceiling, not an estimate.
- README and QUICKSTART now lead with $/M tokens and re-checking after each
  config change; caching is documented as one opt-in lever (off by default,
  semantic tier opt-in with its false-match risk). `throttle check` is
  documented with recorded local-Ollama output for each verdict (NO WINNER,
  MORE EXPENSIVE, CHEAPER, NOT CALIBRATED) and its exit codes. Install
  instructions point at source, since PyPI still has 0.3.0; 0.4.0 is the next
  PyPI release.
- Internal design notes, audit reports, and pilot/outreach material moved from
  the repository root into `docs/internal/`. The proxy guide now lives at
  `docs/PROXY_DEMO.md`.

### Fixed
- README commands that did not run as written: the `diagnose` example had no
  price and exited with a usage error, and the similarity-cache example used
  `https://...` placeholders (now a local `smoke` run). The agent-profiler
  steps now say that the proxy writes sessions to disk every 5 to 10 seconds,
  so `throttle sessions` run immediately after a request can show nothing.
- The README credited the semantic-cache false-match example ("Is it safe /
  dangerous to use eval in Python?") with a 0.9804 score that belongs to a
  different pair; the recorded score is 0.9874 (`data/negation_pairs.json`).

## [0.3.0] - 2026-08-22

### Removed
- Claude Code cost proxy extracted to separate repository: https://github.com/KushagraKanaujia/claude-cost-proxy
  - Removed `throttle-proxy`, `throttle-setup`, `throttle-summary` commands
  - Removed `aiohttp` dependency
  - Main throttle repo now focuses exclusively on vLLM optimization

### Added
- One-command, operator-mediated `throttle golden` orchestration for the
  B1/C1/B2/C2/B3/C3 counterbalanced protocol, including a zero-traffic dry run
  and sanitized partial-session evidence
- A workload-scoped Golden decision summary that is emitted only when every
  protocol and statistical eligibility gate passes
- Warning-strict Python 3.11-3.14 CI, process-wide offline-network guards, and
  clean-wheel/source-byte package verification
- Deterministic adversarial boundary coverage for Unicode spoofing, credentials,
  paths, digests, duplicate JSON keys, cyclic/deep structures, and payload
  non-reflection
- Isolated, bounded vLLM Prometheus metric collection and suggestion-only
  `max_num_seqs` bottleneck analysis components. The only presentation path is
  the explicit `experimental-tuning` subcommand; standard commands and saved
  run reports remain unchanged, and the analysis is decision-ineligible by
  construction. Its create-only supplementary envelope binds the detached
  safety projection to the sanitized smoke report by canonical SHA-256.
- An isolated safety-validation boundary that pins its own reviewed policy,
  independently replays and binds collector/analyzer evidence, and returns a
  detached, non-actionable projection. The artifact cannot self-authorize
  routing into another CLI/report path, apply configuration, or bypass Golden.
- A pinned, deterministic vLLM exposition compatibility fixture and connected
  loopback orchestration test. This is software evidence only, not a live GPU,
  performance, scheduler-saturation, or savings result.
- Opt-in similarity cache for bypassing inference on semantically similar
  prompts. Cache hits are excluded from GPU latency percentiles to preserve
  decision-grade measurements. Telemetry (`cache_enabled`, `cache_hits`,
  `cache_misses`, `cache_hit_rate`) flows through experimental tuning
  validation and saved-run comparison. Thread-safe implementation uses Jaccard
  similarity on tokenized prompts.

### Changed
- Golden now accepts any two canonical positive, distinct `max_num_seqs`
  values, preserves one declared closed-loop load at or above the larger value,
  and infers the treatment independently from all six saved reports. Historical
  1-versus-8 evidence remains valid. The exercise claim is explicitly limited
  to offered client demand, not direct server-scheduler saturation.
- Multi-load benchmark sweeps now warn before key resolution or traffic that
  their condition-major results are exploratory and cannot be decision-eligible
- Smoke sessions default to a 120-second ceiling, sustained benchmarks retain
  900 seconds, and Golden sessions use an explicit 5,400-second session ceiling
- Golden live preflight is platform-neutral across CUDA, Metal, ROCm, and CPU
  while preserving the stricter CUDA image/runtime requirements
- Saved and in-memory reports now share bounded depth, node, numeric, and string
  validation; Golden run fingerprints cover only validated evidence consumed by
  the decision gate

### Security
- Runtime and engine metadata reject normalized Unicode lookalikes,
  credential/userinfo shapes, URLs, absolute or traversal paths, and unsafe
  control characters without reflecting rejected values
- Report parsing rejects duplicate keys, non-finite or oversized numbers,
  non-JSON containers, cycles, and over-limit trees before comparison or Golden
  aggregation

## [0.2.1] - 2026-08-18

### Added
- Platform-aware accelerator provenance for CUDA, Metal, ROCm, and CPU runs
- Immutable software-environment pins for decision-grade direct-host benchmarks
- `--accelerator` and `--accelerator-fingerprint` aliases for existing GPU fields

### Changed
- Runtime manifest 1.1 supports non-CUDA comparisons while preserving manifest
  1.0 CUDA report compatibility and CUDA's existing image/driver requirements
- Generated and loaded runtime metadata now share one fail-closed sanitizer;
  manifest 1.1 legacy GPU aliases must reconcile with accelerator fields

## [0.2.0] - 2026-08-17

### Added
- Four explicit modes: plan, smoke, benchmark, and compare
- Decision-grade benchmark validation with strict statistical criteria
- Golden protocol for counterbalanced six-position testing
- GuideLLM 0.7.3 integration as optional cross-check backend
- Comprehensive cost models (unknown, dedicated-hourly, serverless-active-seconds, user-supplied)
- Hard safety limits for requests, tokens, time, errors, and spend
- Immutable runtime provenance tracking (model revision, image digest, engine flags)
- Native streaming protocol with TTFT, TPOT, and inter-chunk latency metrics
- Confidence intervals using Student-t for blocks and bootstrap for requests
- SLO goodput tracking with p95 E2E and TTFT thresholds
- Saved-run comparison with matched repeated blocks
- Privacy-first sanitized reports (no URLs, keys, or raw responses)

### Security
- Loopback-only plain HTTP, HTTPS required for non-loopback
- No proxy variable inheritance in native mode
- Isolated GuideLLM subprocess with cleaned environment
- Response byte size limits and completion validation
- Explicit acknowledgements for unknown cost and GuideLLM gaps

### Documentation
- Complete README with installation and usage examples
- Golden protocol specification
- Known gaps and validation documentation
- Operator pilot walkthrough
- User testing guide

## [0.1.0] - 2026-08-01

### Added
- Initial proof-of-concept release
- Basic smoke testing functionality
- Local validation artifacts
