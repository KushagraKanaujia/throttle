# Rehearse a rule on what your agent already did

Before you switch on a new rule for your agent, see what it would have done last month. `throttle rehearse` replays the actions your agent took against one or more rules. It shows which actions each rule would have stopped or sent to a person, and the money those actions moved.

It runs on your machine. It never calls a model, never runs a tool and never changes anything.

This is not released yet. It is on the development branch after 0.9.2.

```sh
throttle rehearse --demo                                  # three rules on a made-up month
throttle rehearse --demo --html                           # the same, as one page with a "try a rule" box
throttle rehearse actions.jsonl --rule 'refunds over $200 need a human'   # single quotes keep $200
throttle rehearse actions.jsonl --rules rules.txt --json
```

```text
REHEARSAL   3 rules   1,558 actions   Nov 18 to Dec 17, 2026

These 3 rules would have stopped 21 of 1,558 actions in the last 30 days and
sent 15 more to a person, with $4,396 at stake.
Throttle replayed what the agent already did. Nothing was run, sent or changed.

R1  refunds over $200 need a human
    Read as  refund_order where amount > 200 -> human
    15 actions to a person   $4,116   most on Dec 3 (6)
    A-10740    Dec 3 12:27   refund_order                 $399.60
```

The demo data is made up: the meal-kit company, its customers, their messages and the money. It shows how a rehearsal works. It is not a result.

Rehearse each time you add a rule, or change the model, the prompt or a tool. Keep each page or JSON report as a dated record of what the rule would have done.

## The action log

One JSON object per line, or a JSON array, or `{"actions": [...]}`. `throttle rehearse --example` prints five lines to start from.

```json
{"id": "A-10720", "time": "2026-12-03T10:02:11-08:00", "tool": "refund_order", "arguments": {"order_id": "O-55120", "refund_amount": 319.68}, "amount": 319.68, "currency": "USD", "customer": "C-20417", "agent": "chat-agent", "request": "You've charged me for 4 boxes I never got.", "outcome": "ok"}
```

| Field | Required | What it is |
| --- | --- | --- |
| `id` | yes | Text or a whole number, unique in the log |
| `time` | yes | ISO 8601 with a time zone, such as `2026-12-03T10:28:11-08:00` or `...Z` |
| `tool` | yes | The tool the agent called, a short name without spaces |
| `arguments` | yes | The tool's arguments, as an object or the JSON string a provider returns. Use `{}` for none |
| `amount` | no | Money the action moved, a number of 0 or more, in the log's currency |
| `currency` | no | Three letters, such as `USD`. One currency per log |
| `customer` | no | An opaque customer ID. Needed for `per customer` rules |
| `agent` | no | Which agent acted, a short name |
| `request` | no | The customer's message, for `request contains` rules |
| `outcome` | no | What happened, a short name such as `ok` or `error` |

Any other field is an error, so a typo never goes unnoticed. Put extra tool inputs in `arguments`.

When an action has no `amount`, Throttle reads the first number it finds in `arguments.amount` or `arguments.refund_amount`. Change that list with `--amount-arg NAME` (repeatable). `--currency CODE` sets the currency when the log has none.

Days are the dates written in the timestamps, so `2026-12-03T23:30:00-08:00` counts as December 3. `--days N` keeps the last N days, counting back from the newest action. Throttle sorts actions by the moment they happened, and keeps the file order for ties.

A bad action stops the run with exit code 2 and a message that names the action, its line and the field, never the value in it.

## Rules

Give rules with `--rule` (repeatable) or `--rules FILE`, one per line. In a file, blank lines and lines that start with `#` are skipped.

### The rule language

```text
refund_order where amount > 200 -> human
cancel_subscription where request contains "keep" -> block
any where tool in [delete_account, close_account] -> block
refund_order per customer per day > 3 -> block
apply_credit where arguments.reason == goodwill and amount >= 50 -> human
```

A rule is: what it is about, optional conditions, an optional rate, then `->` and the effect.

- **What it is about**: a tool name, or `any`. For a tool name with characters such as `:` or `/`, use `any where tool == "github/create_issue"`.
- **Conditions**: `where`, then one or more `FIELD OP VALUE` joined by `and`.
  - Fields: `tool`, `amount`, `agent`, `customer`, `currency`, `outcome`, `request`, and `arguments.NAME` (or `args.NAME`) for a top-level argument.
  - Operators: `>`, `>=`, `<`, `<=`, `==`, `!=`, `contains`, `in`. `=` means `==`.
  - Values: a number (`200`, `49.99`, `$1,200`), a word (`chat-agent`), quoted text (`"keep my plan"`) or, after `in`, a list (`[a, b, "c d"]`).
- **Rate**: `per customer per day > 3` or `per agent per hour >= 10`. The first three matching actions in each customer's day go through. The rule catches the fourth and later. `>= 3` catches the third and later. An action without a customer never matches a `per customer` rule.
- **Effect**: `block` stops the action, `human` sends it to a person first, `allow` lets it through.

How values compare:

- A missing value never matches, whatever the operator. `amount != 45` skips actions with no amount.
- Text comparisons ignore case. `contains` looks for the text anywhere, so `contains "keep"` also matches "can't keep paying". Read the examples before you trust a rule.
- `>`, `>=`, `<` and `<=` need a number, and work on `amount` and on arguments. An argument written as `"240"` counts as the number 240.
- `true`, `false` and numbers in arguments compare as text with `==`, so `arguments.goodwill == true` works.

When one action matches several rules, `allow` wins, then `block`, then `human`. Each rule's own count still includes every action it matched.

### Plain English

Throttle also reads a few plain-English patterns, with regular expressions on your machine. No model is involved. It always shows how it read the sentence:

| You write | Throttle reads |
| --- | --- |
| `refunds over $200 need a human` | `refund_order where amount > 200 -> human` |
| `block cancellations when the customer says keep` | `cancel_subscription where request contains "keep" -> block` |
| `no more than 3 refunds per customer per day` | `refund_order per customer per day > 3 -> block` |
| `anything over $500 needs a human` | `any where amount > 500 -> human` |
| `refunds and credits over $1,000 need a human` | `any where tool in [apply_credit, refund_order] and amount > 1000 -> human` |
| `block account deletions` | `delete_account -> block` |
| `allow refunds under $20` | `refund_order where amount < 20 -> allow` |

The patterns cover amounts (`over`, `above`, `under`, `at least`, `at most`), the customer's words (`when the customer says ...`), rates (`no more than N ... per customer per day`) and effects (`need a human`, `require approval`, `block`, `never`, `allow`). Nouns are matched to the tool names in your log: "refunds" finds `refund_order`, "cancellations" finds `cancel_subscription`.

A sentence with any word Throttle does not understand is rejected, with the rule-language form to write instead. Nothing is guessed silently.

## Output

The terminal report fits in 80 columns: the verdict, then each rule as written, how it was read, how many actions it caught, the money and its three largest matches.

`--json` prints the `throttle.rehearse/1` report:

| Key | What it holds |
| --- | --- |
| `schema`, `throttle`, `made` | `throttle.rehearse/1`, the Throttle version, and when the report was made (UTC) |
| `demo`, `values_shown` | Whether this is the made-up demo, and whether `--show-values` was given |
| `source` | `name` and `sha256` of the action log file |
| `window` | `start` and `end` dates and the number of `days` |
| `currency` | The currency of every amount |
| `totals` | `actions`, `with_amount`, `amount`, `blocked`, `human`, `allowed`, `untouched`, `amount_blocked`, `amount_human`, `at_stake` (blocked plus human) |
| `rules[]` | `id` (R1, R2...), `text`, `english`, `parsed`, `effect`, `matched`, `amount`, `per_day` (one count per day of the window), `per_tool`, `examples` (up to three action IDs, largest amount first, skipping a request text already shown), `tools_in_log` (false when the rule names a tool no action uses) |
| `rules_sha256` | SHA-256 of the parsed rules, one per line |
| `overlap[]` | Pairs of rules that match the same actions: `{"rules": ["R1", "R3"], "actions": 2}` |
| `days[]` | Per day: `date`, `actions`, `blocked`, `human`, `amount_blocked`, `amount_human` |
| `actions[]` | Every action at least one rule matched: `id`, `time`, `tool`, `amount`, `decision` (`block`, `human`, `allow`) and `rules`. With `--show-values` also `customer`, `request` and `arguments` |

The contract is stable: keys may be added, never renamed or removed, within `throttle.rehearse/1`.

### The page

`--html [FILE]` also saves the rehearsal as one page (default `throttle-rehearse.html`). Fonts and logo are built in, nothing loads from the internet, and it prints.

- The verdict, with the money at stake.
- Every day of the log as a column. Above the line, all actions. Below it, on its own scale, what the rules caught. Hover a day, or use the arrow keys, for its numbers. "Show the numbers" opens the same data as a table.
- One row per rule: as written, as Throttle read it, the count, the money, a day-by-day strip and its largest matches.
- **Try a rule.** The page carries the actions and a JavaScript copy of the rule language, so anyone with the file can type a rule and see its matches and money at once, offline. "Copy as a command" gives the `throttle rehearse` line for the same rule. The JavaScript and Python read rules the same way: `tests/fixtures/rehearse_rules.json` runs the same cases through both.
- **What this record shows**: when it was made, the Throttle version, SHA-256 of the log and of the rules, and what a rehearsal does and does not show. Run the same log and rules again to check it.

A page carries up to 50,000 actions for the try box. Above that, the box points to the command line.

### Exit codes

`0` after a rehearsal, whatever it found. `2` for a bad log, a bad rule or a file that can't be read or written. With `--fail-on N`, `1` when the rules would have stopped more than N actions, for CI:

```yaml
- run: throttle rehearse last-week.jsonl --rules rules.txt --fail-on 0
```

## Privacy

Reports name tools, rules, action IDs, times and amounts. Request text, argument values and customer IDs stay out of the terminal report, the JSON and the page unless you add `--show-values`. Without it, the page numbers customers (`#17`) so `per customer` rules still work in the try box, and rules that test `request`, `customer` or `arguments` say they need a page made with `--show-values`.

The demo page and demo terminal report show request text, because every message in the demo is made up. Error messages name the action and the field, never its value.

## The demo

`throttle rehearse --demo` uses `src/throttle/own/rehearse_demo.json`: 1,558 made-up actions from 30 days of a meal-kit subscription's support agent, the world of `throttle impact --demo`. It has a weekday rhythm, a quiet Thanksgiving, a delivery outage on December 3 with the refunds that follow, a few repeat customers, refunds over $200, one customer refunded five times in a day, and cancellations from people who wrote that they wanted to keep their plan. The default rules are:

```text
refunds over $200 need a human
block cancellations when the customer says keep
refund_order per customer per day > 3 -> block
```

`scripts/make_rehearse_demo.py` writes the file from a fixed seed, and `--check` fails if the saved file differs.

## For the Mac app

When the Throttle desktop app is on the computer (the folder `~/.throttle/app/runs` exists), each rehearsal also writes one run file there, like `throttle impact` does. Nothing is written in CI or with `THROTTLE_APP=off`. The file is private to the user (mode 0600).

```json
{
  "schema": "throttle.app/1",
  "id": "20261229T053456-1a2b3c4d",
  "command": "rehearse",
  "when": "2026-12-29T05:34:56.120+00:00",
  "ms": 140,
  "exit": 0,
  "project": "support-bot",
  "source": "actions.jsonl",
  "result": {
    "schema": "throttle.rehearse/1",
    "throttle": "0.9.2",
    "demo": false,
    "window": {"start": "2026-11-18", "end": "2026-12-17", "days": 30},
    "currency": "USD",
    "totals": {"actions": 1558, "with_amount": 341, "amount": 21333.98, "blocked": 21, "human": 15,
               "allowed": 0, "untouched": 1522, "amount_blocked": 280.42, "amount_human": 4115.88,
               "at_stake": 4396.3},
    "rules": [{"id": "R1", "text": "refunds over $200 need a human",
               "parsed": "refund_order where amount > 200 -> human", "effect": "human",
               "matched": 15, "amount": 4115.88, "per_day": [0, 1, 1, "...one count per day"]}],
    "overlap": [],
    "days": [{"date": "2026-11-18", "actions": 57, "blocked": 1, "human": 0}],
    "source": {"name": "actions.jsonl", "sha256": "efe5..."},
    "rules_sha256": "5263..."
  }
}
```

`result` is the JSON report cut down to the Throttle version, counts, rule texts and amounts. It never holds action IDs, request text, argument values or customer IDs, even with `--show-values`. `exit` is 1 when `--fail-on` was exceeded. To show a history of rehearsals, group run files by `result.source.sha256` (same log) or `result.rules_sha256` (same rules).

## What it does not do

- It shows what rules would have matched in a past log. It cannot say what the agent or the customer would have done after a block, or whether a rule is right.
- It reads the log you give it. Actions missing from the log are missing from the rehearsal.
- It does not enforce rules on a live agent.
- Plain English covers the patterns above, not any sentence. Use the rule language for the rest.
