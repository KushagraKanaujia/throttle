# Test the tool your agent calls

A new model can return a valid tool call and still do the wrong thing. `throttle impact` compares each call with the one your team expects. It runs offline. It never calls a model or executes a tool.

```sh
throttle impact --demo                      # recorded run, 20 requests
throttle impact --example > review.json     # the same run as an editable file
throttle impact review.json                 # exits 1, because decisions are wrong
```

The `impact` command needs 0.9.1 or newer. Install it with `pip install throttle-pro`, or run it once with `uvx --from throttle-pro throttle impact --demo`.

## Write a tool review

One file covers one job, which is one place in your code that calls a model.

```json
{
  "job": "support_agent.py::act",
  "decision": "tool",
  "cases": [
    {
      "id": "R01",
      "expected": "skip_delivery",
      "arguments": {"delivery_id": "D-204"},
      "current": [{"name": "skip_delivery", "arguments": {"delivery_id": "D-204"}}],
      "candidate": [{"name": "cancel_subscription", "arguments": {"subscription_id": "S-88"}}]
    }
  ]
}
```

- `expected` is the tool the request should lead to. Decide it before you look at either model's answer. Use `no_tool` when the right move is to call nothing.
- `arguments` is optional. List only the values that must match, such as an ID. Leave out free text such as a search query. Arguments you do not list are not checked against a right answer, but they are still compared between the two models (see [Changed arguments](#changed-arguments)).
- `current` and `candidate` are lists of calls. Use `[]` when the model called nothing. Arguments can be an object or the JSON string a provider returns.

| The report says | It means |
| --- | --- |
| `cancel_subscription` | That tool was called instead |
| `skip_delivery(wrong delivery_id)` | Right tool, but a listed argument was missing or different |
| `skip_delivery(unreadable arguments)` | Right tool, but the arguments were not a JSON object |
| `no_tool` | No tool was called |
| `several_tools` | More than one call, so the case fails. Review one decision per case |

A **regression** was right and is now wrong. A **fix** was wrong and is now right. **Kept** is right both times, with the same argument values. **Changed** is the right tool both times, but some argument values differ. **Unresolved** is wrong with the new model and was already wrong before. One regression or unresolved case blocks, whatever the total score. A changed case blocks only when the tool is listed in `high_risk`.

Reports contain the job, case IDs, tool names and the names of mismatched or changed arguments. They never contain argument values or request text unless you add `--show-values`.

## Changed arguments

A new model can call the right tool with a different value. In one run, a request said "Move it to March 21". One model sent `"new_date": "March 21"` and another sent `"new_date": "2027-03-21"`. Both are sensible, but an app that reads only one format would break. Throttle 0.9.2 and earlier call this case kept. This section describes changes that are not released yet.

Now, when both models make one call to the same tool, `impact` compares every top-level argument, listed or not:

```text
H01  CHANGED  change_dates: new_date changed  (high-risk tool, so this blocks)
```

Each changed argument is `changed`, `added` (only the new model sent it) or `removed` (only the old model sent it). In `--json`, each case has `changed_arguments`, for example `[{"name": "new_date", "change": "changed"}]`, and `high_risk`.

Add these optional keys to a tool review:

```json
{
  "job": "hotel.py::act",
  "decision": "tool",
  "high_risk": ["change_dates", "cancel_booking"],
  "ignore_arguments": ["search_help.query", "reason"],
  "cases": []
}
```

- `high_risk` lists tools where a changed value blocks, such as anything that moves money, cancels, deletes or changes a booking. A changed value on any other tool is reported but still passes.
- `ignore_arguments` lists free-text arguments to leave out of the comparison. Write `tool.argument` for one tool, or just `argument` for every tool. A reworded search query or escalation reason is rarely worth a look.

### What counts as a change

These differences do not count:

- Key order, and arguments sent as a JSON string instead of an object.
- Spaces at the start or end of a string, and runs of spaces, tabs or line breaks inside it (`"12  Pine St "` equals `"12 Pine St"`).
- Unicode written in composed or decomposed form (`café`).
- A number written as a string: `2`, `2.0` and `"2"` are equal. Only plain JSON numbers count, so `"02134"` stays text and differs from `2134`.
- `null` and a missing argument.

These do count: any other text difference, including upper and lower case and date formats; `true` versus `"true"` or `1`; the order of items in a list; and an empty string versus a missing argument. Nested objects are compared the same way, and the report names the top-level argument. An argument name that is not a short identifier is reported as `(unusual name)`, so a model cannot put data in the report through a key.

The same rules decide whether a listed argument in `arguments` matches.

### Show the values

Values are hidden by default because they can hold customer data, and reports get pasted into CI logs and chat. To see them on your own machine:

```sh
throttle impact review.json --show-values
```

```text
H01  CHANGED  change_dates: new_date changed  (high-risk tool, so this blocks)
  new_date: "March 21" -> "2027-03-21"
```

With `--json`, each changed argument also gets `current` and `candidate`, and the report has `"values_shown": true`. With `--html`, the page shows the values too and says so. Without the flag, the page shows only the argument names. The Throttle desktop app never receives values, even with the flag.

## Repeated runs

One run can mislead. A model can pick the right tool once and the wrong one the next time, at the same settings. MCPMark, a public benchmark, reports that its best model passed 52.56% of tasks on one try but only 33.86% when it had to pass four tries in a row.

To catch this, give each model several answers per request. Use `current_runs` and `candidate_runs` in place of `current` and `candidate`. Each is a list of runs, and each run is a list of calls, like `current`:

```json
{
  "id": "HX4",
  "expected": "change_dates",
  "arguments": {"booking_id": "B-512"},
  "current_runs": [
    [{"name": "change_dates", "arguments": {"booking_id": "B-512", "new_date": "March 28"}}],
    [{"name": "change_dates", "arguments": {"booking_id": "B-512", "new_date": "March 28"}}],
    [{"name": "change_dates", "arguments": {"booking_id": "B-512", "new_date": "March 28"}}]
  ],
  "candidate_runs": [
    [{"name": "change_dates", "arguments": {"booking_id": "B-512", "new_date": "March 28"}}],
    [{"name": "change_dates", "arguments": {"booking_id": "B-512", "new_date": "2027-03-28"}}],
    [{"name": "change_dates", "arguments": {"booking_id": "B-512", "new_date": "March 28"}}]
  ]
}
```

You can mix the two forms, for example one saved `current` answer and three `candidate_runs`. Each side takes 1 to 100 runs. Runs work in tool reviews written by hand. Routing reviews and `--candidate` still take one answer per side.

When a model's own runs disagree, on the tool or on any compared argument value, the case is **unstable**. This is kept apart from a real change between the two models:

```text
HX4  UNSTABLE  runs disagree  (expected change_dates)  (this blocks)
  Current: change_dates in 3 of 3
  New: change_dates in 3 of 3, new_date varies
```

- An unstable case blocks when the new model is wrong in any of its runs, or when a `high_risk` tool gets different values from run to run.
- If only the current model disagrees with itself and the new model is right every time, it does not block.
- A request counts toward "correct" only if the model was right in every run.
- In `--json`, a case with more than one run has `runs`, with `runs`, `right`, `decisions` (each answer and how many runs gave it) and `varies` (argument names) for each model. The report shows the answer each model gave most often as `current` and `combined`.
- When every run of each model agrees, the case is classified as usual, and changed arguments are compared between the two models.

To record several runs from local models, see [examples/agent](../examples/agent/README.md#run-it-again).

## Test a label and a routing rule together

Some apps ask the model for a label, then use a table to choose what happens. `impact` can test a change to the label, a change to the table, and both at once. This example is [examples/support/routing.json](../examples/support/routing.json).

T-104 is a team lockout. Support marked it urgent. The old model said `lockout`, the new one said `access`. Both are valid labels.

| Saved output | Current rules | Proposed rules |
| --- | --- | --- |
| Current · lockout | urgent | urgent |
| Candidate · access | urgent | **standard** |

The new output works with the old rules. The new rules work with the old output. Only the combination fails. Each version gets four of five cases right overall because the replacement also fixes a billing ticket. The fix cannot cancel out the new error.

### Write a routing review

Add cases from a representative set, including rare and expensive mistakes. Assign the expected decision independently. Keep customer text out of the file. Use a fresh, opaque identifier per example.

```json
{
  "job": "support.py::triage",
  "field": "intent",
  "routes": {"lockout": "urgent", "access": "urgent"},
  "proposed_routes": {"lockout": "urgent", "access": "standard"},
  "cases": [
    {"id": "T-104", "expected": "urgent", "current": {"intent":"lockout"}, "candidate": {"intent":"access"}}
  ]
}
```

- `field` selects a top-level string in each saved JSON object. Extra output fields are ignored. Only the selected field is checked.
- `routes` maps labels to app decisions. Export the actual mapping your app uses. Omit `proposed_routes` if the rules are unchanged. Each table must cover both observed labels. For a direct comparison, map each label to itself.
- Identifiers and decisions use up to 160 characters. Start with an ASCII letter, digit or underscore. Remaining characters can also include `. / : @ + - #`. Use codes safe for logs. Reports include the job, field name, case IDs and decisions.
- A **regression** was correct and now fails. A **fix** was incorrect and now passes. **Kept** means both pass, even if the model text changed. **Unresolved** means both miss the expected decision.
- `fails_with` isolates whether the recorded output, rules, either change alone, or only the combination would fail. These are table lookups. They do not run your code, call a model, execute tools, predict new responses or prove why a model acted.

## Use saved Throttle captures

Replace each case with just `{"id": "CAPTURE_ID", "expected": "skip_delivery"}`, plus `arguments` if you need them. For a routing review, keep the tables. Use the actual exchange ID and job from your capture. Run a [shadow replay](workflow.md#3-shadow) first, under a fresh candidate label.

```sh
throttle impact labels.json --candidate trial-01 --dir ~/.throttle/own --json
```

For each listed ID, Throttle looks for one API capture for this job and one shadow answer for the exact label. Use one current model name, one candidate model name and one candidate endpoint digest per file. For older records with no digest, verify the target independently. A tool review reads the saved tool calls. A routing review needs plain JSON text answers, without Markdown fences or tool calls. Missing pairs, filtered answers, tool calls the server could not parse, multiple attempts, unusable replies and unknown routes stop the check. This tests the listed cases only. Verify the export, endpoints and revisions separately.

## Use the exit status in CI

A review file holds saved answers. If someone changes the model, prompt or tools and keeps the old file, the check still reads the old answers. Regenerate the file with every change, or replay in the same job on a trusted runner that holds your captures:

```sh
LABEL="pr-$GITHUB_SHA"
throttle shadow --candidate-url "$URL" --candidate-model "$MODEL" --label "$LABEL"
throttle impact expected-tools.json --candidate "$LABEL"
```

The replay samples up to 50 requests per type by default. If it skips a request you listed, `impact` exits 2 instead of passing.

After installing a reviewed checkout, run `throttle impact review.json --json` as its own step. Make that step required in your own CI if you want it to block merging. Use a trusted runner for private data. The command writes to stdout and stderr only.

| Exit | Meaning |
| --- | --- |
| 0 | Every proposed decision in a nonempty file matched. The demonstration and sample export also exit 0. |
| 1 | At least one regression or unresolved error. |
| 2 | Invalid input or incomplete pairing. Investigate before retrying. |

Machine output uses `throttle.impact/1`. Check `demo` is false on real runs. This is separate from the optional PR contract check and the statistical job evaluation. Passing a file never approves a model or switches traffic.
