# Output contract check and CI gate

`throttle contract` checks that your model answers in the same shape as the
API it would replace. Not the same words: the same shape. The fields your
code reads, their types, and the tool calls your code handles.

It is deterministic. It reads `capture/` and `shadow/` in your Throttle data
folder (`~/.throttle/own`, `$THROTTLE_OWN_DIR` or `--dir`) and calls no model.

## Quick start

```bash
# 1. capture real traffic (see the README), then shadow it to your model
throttle shadow --candidate-url http://gpu-box:8000/v1 --candidate-model qwen2.5-7b --label qwen@vllm

# 2. compare the shapes
throttle contract --candidate qwen@vllm
```

Example text output (made-up data, not a measurement):

```
Output contract: qwen@vllm vs the API's answers on the same 12 items

Job app/orders.py::extract: BREAKING. 6 items, API json, candidate json.
  6 of 6 answers break the API's contract on their own.
  BREAKS missing field: customer (the API always sent customer; the candidate left it out 6 times)
Job app/triage.py::triage: COMPATIBLE. 6 items, API text, candidate text.

Type classification: COMPATIBLE. 6 items, API text, candidate text.
Type extraction: BREAKING. 6 items, API json, candidate json.
  ...

Result: BREAKING in 2 groups. Exit 6.
```

## Flags

```
throttle contract --candidate LABEL [--job J] [--type T] [--strict] [--json] [--dir DIR] [--out PATH | --no-save]
```

| Flag | Meaning |
| --- | --- |
| `--candidate LABEL` | your model's label from `throttle shadow` (required) |
| `--job J` | only calls of this job (the `X-Throttle-Job` header or the matched call site) |
| `--type T` | only this workload type, e.g. `extraction` |
| `--strict` | new optional fields and new tools also count as breaking |
| `--json` | print the JSON document (schema `throttle.own.contract-check/1`) |
| `--dir DIR` | Throttle data folder |
| `--out PATH` | save the result document here instead of the default place |
| `--no-save` | do not save the result document |

**Saved results.** Every run that has something to compare saves its JSON
document (the same one `--json` prints, with `schema` and `ts`) to
`<dir>/results/contract/<UTC YYYYmmddTHHMMSSZ>-<candidate label>.json`,
one file per run, mode 0600. It prints `saved: <path>` on stderr, so
`--json` output on stdout stays pure JSON. A run with no data saves nothing.

Exit codes: `0` compatible, `6` breaking, `2` usage error or nothing to
compare (no shadow answers for the label, or none that pair with a captured
API answer under the filters, or any paired job or type has zero successful candidate answers and no other group breaks).

## What it compares

**The items.** Every captured call that the API answered (status 2xx, with
bodies, served by the API, not by your model) and that has a shadow answer
from the candidate. Both contracts are built from the same items. Calls
where your model failed (HTTP error, timeout, empty answer) are left out of
both and counted as `candidate_failed`: that is an availability problem, not
a shape problem, and `throttle eval` already counts it.

**Groups.** By job (`Exchange.job`; calls with no job are grouped as
`(no job)`) and by workload type. A call is in one job group and one type
group. The exit code is 6 when any group breaks.

**Shape of each answer.**

* `tool_calls`: the answer has at least one tool call.
* `json`: the text is a JSON object or array, bare or inside one Markdown
  ```` ``` ```` fence. A bare JSON string or number counts as text.
* `text`: anything else.

A group's `kind` is the one shape every answer had, or `mixed`.

**JSON fields.** Every path in the JSON: `customer.email`, `items[]` for the
elements of an array, `items[].sku` for a field of those elements, and `$`
for the root. Keys with `.`, `[`, `]` or `"` in them are written quoted
(`"a.b"`). For each path: the JSON types seen (`object`, `array`, `string`,
`integer`, `number`, `boolean`, `null`; `3.0` counts as an integer), how
often it was present (`seen`) and how often its parent object was present
(`of`). A field is **required** when it was present every time its parent
was. A field inside an optional object is judged only on the answers that
have that object.

**Tool calls.** The tools called and how often, the argument paths and types
of each tool (same rules as JSON fields, per call), whether arguments were a
JSON object, how many answers called a tool, the most calls in one answer,
and the tools the requests declared. Anthropic `tool_use` blocks and OpenAI
`tool_calls` are read through `records.normalize`, so both give the same
contract.

## What breaks

| Change | Kind | Breaking |
| --- | --- | --- |
| a required field is missing from some answers | `missing_field` | yes |
| a field has a type the API never sent (an integer where the API sent numbers is fine; `null` where the API never sent `null` is not) | `type_changed` | yes |
| a field the API never sent | `new_field` | only with `--strict` |
| text where the API sent JSON or tool calls, or the reverse | `shape_changed` | yes |
| JSON inside a fence where the API sent bare JSON | `shape_changed` | yes |
| several tool calls in one answer where the API always made one | `shape_changed` | yes |
| a tool the API called that the candidate never calls | `tool_missing` | yes |
| a tool argument missing, of another type, or arguments that are not a JSON object | `tool_arg_changed` | yes |
| a new tool argument | `tool_arg_changed` | only with `--strict` |
| a tool the API never called, declared in the request | `tool_added` | only with `--strict` |
| a tool the request never declared | `tool_added` | yes |

Child paths of a missing or retyped field are not listed again.

`items_failing` counts answers that break the API's contract on their own
(`contract_check`, below). One answer never calls every tool the API used
across many calls, so a tool missing from one answer is not counted there.

**Few items.** With under 5 paired items the output says so: a field the API
sent every time in 3 answers may still be optional. Shadow more calls.

## CI gate: `pr-check --contract-gate`

```bash
throttle pr-check --base origin/main --candidate qwen@vllm --contract-gate --markdown c.md --json c.json
```

Off by default; without the flag the comment, the JSON and the exit code are
unchanged. With it:

* each changed job gets a `contract` block in the JSON and an
  "Output contract" column and line in the comment,
* the document gets `contract_gate: {gated_actions, breaking_jobs, passed}`,
* the exit code is `6` when a **gated** job breaks its contract.

Add `--strict` to fail on any contract change: new optional fields,
new tool arguments and new declared tools fail too (`strict` in
`contract_gate`). It does nothing without `--contract-gate`.

Gated jobs are the ones your model serves or is ready to serve: the action
codes `move`, `measure` and `stays`. A job that stays on the API is shown
but never fails the check. The gate never changes the action.

The candidate is `--candidate`, else the candidate of the job's latest job
eval, else the label on the job's approved route. The calls are the job's
captured calls for the current version of the call (same model, tools and
JSON mode), else the old version's calls, labelled "old version". A job
with no shadow answers says "no shadow answers yet" and does not fail.

### GitHub Action

```yaml
- uses: KushagraKanaujia/throttle/.github/actions/throttle-pr@<release tag or commit SHA>
  with:
    data-dir: .throttle-data            # restored by an earlier step
    candidate: qwen@vllm
    contract-gate: "true"
    contract-strict: "false"            # the default: only breaking changes fail
```

`contract-strict` defaults to `"false"` and only matters when
`contract-gate` is `"true"`. Set it to `"true"` (it passes `--strict`) to
fail on any change to fields, types or tool calls, new fields included.

With `contract-gate: "true"` the action still writes and posts the comment,
sets the output `contract-breaking` (`true` or `false`), and then fails the
job in its last step when a contract breaks. Any other `pr-check` failure
stops the step right away, as before. On a GitHub-hosted runner the data
folder is empty unless an earlier step restores it; then every job shows
"no shadow answers yet" and the gate passes.

## Python API

```python
from throttle.own import contract, records

baseline = contract.infer_contract(records.normalize(e) for e in api_exchanges)
candidate = contract.infer_contract(shadow_results)        # records.ShadowResult
diff = contract.diff_contract(baseline, candidate)          # strict=False
diff.breaking        # list[Change(path, kind, before, after, breaking, detail)]
contract.contract_check(norm, output_text, tool_calls, baseline)   # True / False / None (no baseline)
baseline.to_json()   # {"schema": "throttle.own.contract/1", "kind", "n", "shapes", "fields", "tools", "tool_use", ...}
contract.Contract.from_json(doc)                           # round trip, e.g. for a saved baseline
```

## Limits

* The contract is learned from answers, not from your code. A field the API
  always sent is treated as required even if your code never reads it.
  Use `--strict` the other way round, to catch new fields too.
* Enum-like value sets (for example the labels of a classifier) are not
  part of the contract. A classifier that answers a new label is a quality
  question; `throttle eval` checks it with `exact_match`.
* When a request declares a JSON schema (`response_format: json_schema`),
  `throttle eval` validates answers against it (`schema_valid`). The
  contract check adds what the schema does not say: which optional fields
  the API actually always sends.
* Fenced JSON counts as JSON for fields, but a fence where the API sent none
  is a shape change.
