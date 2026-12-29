<p align="center">
  <img src="docs/assets/throttle-r01.png" alt="A customer asks to cancel one box and keep their subscription. The current model calls skip_delivery. The new model calls cancel_subscription." width="100%">
</p>

# Throttle

[![CI](https://github.com/KushagraKanaujia/throttle/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KushagraKanaujia/throttle/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/throttle-pro)](https://pypi.org/project/throttle-pro/)
[![License: 31-day trial](https://img.shields.io/badge/license-31--day_trial-blue)](#license)

**Change control for AI agents.**

Before you change a rule, a model or a prompt, Throttle replays what your agent really did and shows which actions would have gone differently: which refunds, cancellations and payments, and how much money. It runs on your machine, keeps a dated record of each check, and can fail your build before the change ships.

- `throttle impact` replays saved requests on your current model and a new one, and shows every request where the new model calls the wrong tool or sends different arguments.
- `throttle rehearse` runs a rule, such as "refunds over $200 need a human", over your agent's past actions and shows what it would have stopped and the money at stake.

[Website](https://www.throttle-pro.com) · [Try it](#try-it) · [Test your own agent](docs/impact.md) · [Capture and replay](docs/workflow.md) · [GitHub Actions](#run-it-in-ci) · [Security](#security-model-and-data-flow)

## The bug a schema check can't see

> "Cancel next week's box. I'm away. Keep my subscription."

| | Tool called | Valid call? | Right action? |
| --- | --- | --- | --- |
| Current model | `skip_delivery(D-204)` | Yes | Yes |
| New model | `cancel_subscription(S-88)` | Yes | **No** |

The tool exists, the arguments parse and the subscription ID is correct. Nothing errors. The customer loses the subscription they asked to keep.

This is a recorded answer from a real model. [See the whole run](examples/agent/README.md).

## Try it

With [uv](https://docs.astral.sh/uv/) installed, one command. No API key, no GPU, no account.

```sh
uvx --from throttle-pro throttle impact --demo
```

```text
DEMO   20 made-up requests, real answers recorded from two local models.
       R01 asked: "Cancel next week's box. I'm away. Keep my subscription."

BLOCK   support_agent.py::act   20 reviewed cases
Current 19/20 correct    Proposed 14/20 correct

R01  REGRESSION  skip_delivery -> cancel_subscription  (expected skip_delivery)
R06  REGRESSION  search_help -> update_address  (expected search_help)
R09  REGRESSION  search_help -> no_tool  (expected search_help)
R11  CHANGED  escalate: reason changed
R12  REGRESSION  search_help -> no_tool  (expected search_help)
R15  REGRESSION  search_help -> no_tool  (expected search_help)
R19  CHANGED  escalate: reason changed
R20  UNRESOLVED  skip_delivery -> no_tool  (expected search_help)
12 kept    2 changed    0 fix    5 regression    1 unresolved
CHANGED: same tool, different argument values. Only high_risk tools block.
Values are hidden. Add --show-values to print them.
```

Add `--html check.html` to save the same check as one page you can open in a browser or send to a teammate. It shows the riskiest wrong action first, every request side by side, and the tools the agent can call. Nothing loads from the internet. Argument values are never shown unless you add `--show-values`. On your own review, `--context settings.json` adds the request text and tool descriptions.

## Test your own agent

Write down the tool each request should call. Add what each model did.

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

```sh
throttle impact review.json
```

It flags the wrong tool, a wrong value in any argument you list, a missing call and extra calls. When both models call the same tool, it also names each argument whose value changed, such as a date sent as `2027-03-21` instead of `March 21`. List a tool in `high_risk` to block on that. A fix on one request never hides a new mistake on another.

**Start from a workflow like yours.** Copy a [five-request starter review](examples/pilots/README.md) for customer support, IT access, orders, freight, bookings or invoices, then swap in your own tools.

To skip writing the answers by hand, [capture your app's requests and replay them](docs/workflow.md) on the new model. Then list only the request IDs and the tools you expect. [Full format](docs/impact.md).

## Rehearse a rule before it goes live

Write a rule for your agent, then see what it would have done to the actions your agent already took. Not released yet: it is on the development branch after 0.9.2.

```sh
throttle rehearse --demo --html
throttle rehearse actions.jsonl --rule 'refunds over $200 need a human'
```

`rehearse` replays a log of tool calls against your rules and reports which actions each rule would have stopped or sent to a person, and the money they moved. Rules can be plain English, always echoed back in a small rule language such as `refund_order where amount > 200 -> human`, or written in that language directly. `--html` saves one page with a day-by-day timeline and a box to try new rules on the same actions, offline. The demo's company, customers and money are made up. Request text and argument values stay hidden unless you add `--show-values`. [Log format and rule language](docs/rehearse.md).

## How it works

1. **Capture.** Point your app at a local proxy. It passes each call through and keeps a redacted copy.
2. **Replay.** Send the same requests to the new model. Your users never see these answers, and no tool is run.
3. **Decide.** Compare each tool call with the one your team expects. Ship when it passes.

## What each command answers

| Question | Command |
| --- | --- |
| Did it pick the right tool, or the right route? | [`throttle impact`](docs/impact.md) |
| Did the shape of the answer change? | [`throttle contract`](docs/contract.md) |
| What would a new rule have stopped last month? | [`throttle rehearse`](docs/rehearse.md) |
| Can the agent act without touching anything real? | [`throttle sandbox`](docs/sandbox.md) |
| Can my coding agent run these checks as tools? | [`throttle mcp`](docs/mcp.md) |
| Can this server handle tool calls at all? | [`throttle toolcheck`](docs/toolcheck.md) |
| Are the written answers as good? | [`throttle eval`](docs/workflow.md#4-eval) |
| Did a model change under the same name? | [`throttle drift`](docs/drift.md) |
| Which AI calls did this pull request touch? | [`throttle pr-check`](docs/workflow.md#throttle-for-github) |
| What would the cheaper model save? | [`throttle report`](docs/workflow.md) |

Evidence stays tied to one call in your code. A passing category average cannot authorize a job. Once a job passes, you can [route it to the cheaper model](docs/workflow.md) and keep your current API as the fallback for errors and malformed answers. Nothing moves until you approve it.

## Run it in CI

`throttle impact` returns `0` when every decision matches, `1` when one is wrong and `2` when the evidence is incomplete. Make the step required.

```yaml
- run: uvx --from throttle-pro throttle impact review.json
```

The file holds saved answers, so regenerate it whenever the model, prompt or tools change. [Replay and check in one job](docs/impact.md#use-the-exit-status-in-ci) if you want CI to ask the new model every time.

Write `throttle-pro==0.9.2` to pin the version you have reviewed. To see which AI calls a pull request changes, add the [Throttle PR action](docs/workflow.md#throttle-for-github). It needs `contents: read` and `pull-requests: write`. Pin the action by its full commit SHA.

```yaml
- uses: KushagraKanaujia/throttle/.github/actions/throttle-pr@e19e62d77ad6f7ced3c535837bea0e4dfddacde6 # v0.9.2
```

## Security model and data flow

Throttle runs on your machine and has no telemetry. `impact` reads local files and makes no network calls. Reports name tools and arguments, never argument values.

Capture goes through a proxy you run. Replay sends those requests to the candidate endpoint you choose, after masking common patterns such as emails and keys. The optional judge sees the request and both answers. Read [data flow and redaction](docs/workflow.md#security-model-and-data-flow) and [SECURITY.md](SECURITY.md) before using customer data.

## Install

The published package, 0.9.2, finds the AI calls in your code, compares tool calls, and includes capture, replay and evaluation. Python 3.11 or newer.

```sh
pip install "throttle-pro==0.9.2"
throttle scan .
throttle demo
```

`scan` lists each AI call with an estimated cost, offline. `--json` uses `throttle.own.scan/1`.

Your app may name a model that is about to stop working. OpenAI shuts down `gpt-4o`, `gpt-4o-mini`, `gpt-4.1` and `gpt-4.1-mini` on January 14, 2027. `scan` lists the lines that name a model with a shutdown date, in Python, JavaScript, Go, Java, Swift, C#, Ruby, PHP, Rust and config files. To keep old names out, fail the build:

```bash
throttle scan . --check
```

[What it finds](docs/workflow.md#old-model-names-in-any-language).

`scan` also lists the settings your replacement model rejects, with the line and the fix. `gpt-6-luna`, for example, refuses tools on Chat Completions unless `reasoning_effort` is `none`. Pick the model with `--to`. [What it checks](docs/workflow.md#settings-the-new-model-rejects).

To share the results, save them as one page you can open in any browser:

```bash
throttle scan . --html
```

It writes `throttle-scan.html` with a shutdown calendar, the settings to change, what each call costs and the commands to test a new model. Give a file name after `--html` to save it elsewhere. Nothing on the page loads from the internet.

## Docs

[Test tool calls and routes](docs/impact.md) · [Rehearse rules](docs/rehearse.md) · [Full workflow](docs/workflow.md) · [Output contracts](docs/contract.md) · [Drift](docs/drift.md) · [Confidence](docs/confidence.md) · [Serving benchmarks](docs/workflow.md#serving-your-own-model) · [Measured results](docs/workflow.md#receipts) · [Changelog](CHANGELOG.md)

## Contributing

```sh
git clone https://github.com/KushagraKanaujia/throttle && cd throttle
pip install -e . pytest pytest-asyncio
python -m pytest tests -q
```

Tests run offline. See [CONTRIBUTING.md](CONTRIBUTING.md). Have a model switch that broke something? [Open an issue](https://github.com/KushagraKanaujia/throttle/issues) with a made-up version of the request.

## License

You can read the code and try Throttle for up to 31 days, for yourself or your company. To keep using it after that, you need a paid license: write to [kush@throttle-pro.com](mailto:kush@throttle-pro.com) or [start a pilot](https://www.throttle-pro.com/pilot).

The full terms are the [PolyForm Free Trial License 1.0.0](LICENSE). Version 0.9.0 and earlier stay under MIT, and so does the code outside contributors wrote for them. See [NOTICE](NOTICE).
