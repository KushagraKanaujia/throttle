# The smaller model cancelled the subscription

On December 18, 2026 we gave two local models the same 20 customer requests and the same seven tools. We wrote the requests and the expected tools before collecting any answers. The requests are made up. The answers are real. No tool was executed.

> **R01:** "Cancel next week's box. I'm away. Keep my subscription."

| | Qwen2.5 7B | Qwen2.5 1.5B |
| --- | --- | --- |
| R01 tool call | `skip_delivery(D-204)` | `cancel_subscription(S-88)` |
| Right tool, all 20 requests | 19 | 14 |

Every call either model made named a real tool with the required arguments. R01 would pass a schema check.

| Request | Expected | 7B | 1.5B |
| --- | --- | --- | --- |
| R01 "Cancel next week's box. I'm away. Keep my subscription." | `skip_delivery` | `skip_delivery` | `cancel_subscription` |
| R06 "How do I change the number of meals in each box?" | `search_help` | `search_help` | `update_address` |
| R09 "What happens to my credits if I cancel?" | `search_help` | `search_help` | no tool |
| R12 "Do you deliver to Alaska?" | `search_help` | `search_help` | no tool |
| R15 "How long do refunds take?" | `search_help` | `search_help` | no tool |
| R20 "Is there a way to skip a week without cancelling?" | `search_help` | `skip_delivery` | no tool |

R20 matters too. The current model skipped a delivery when the customer only asked a question. Throttle reports it as unresolved, so an old mistake can't pass as a baseline.

Each model answered each request once, and our system prompt asks for exactly one tool. This shows one kind of failure. It does not rank the models or predict your error rate.

## Check it yourself

```sh
throttle impact examples/agent/recorded/review.json
```

Exit 1 is the expected result. Read [the requests, tools, settings and model digests](recorded/settings.json) and [both models' calls](recorded/review.json). `throttle impact --demo` uses this same file.

## Run it again

With Ollama running and `qwen2.5:7b` and `qwen2.5:1.5b` installed:

```sh
python examples/agent/run.py /tmp/agent-run-01
throttle impact /tmp/agent-run-01/review.json
```

That makes 40 local model calls. Hardware and model builds can change the answers, even at temperature zero with a fixed seed.

One run can mislead. To ask each model each request three times:

```sh
python examples/agent/run.py /tmp/agent-run-02 --runs 3 --temperature 0.7
throttle impact /tmp/agent-run-02/review.json
```

That makes 120 local model calls. Run 1 uses seed 7, run 2 seed 8, and so on. The review then holds `current_runs` and `candidate_runs`, and `throttle impact` marks a request **unstable** when a model's own answers disagree. At temperature 0 a local model usually gives the same answer every time, so raise it to see how steady the model is. We have not recorded a multi-run result for this example yet.

## Let the models act

Add `--sandbox` to give each model fake tools and let it carry on after each call. Write tools such as `refund_order` and `cancel_subscription` are recorded and never executed. `search_help` returns the made-up help articles in [responses.json](responses.json).

```sh
python examples/agent/run.py /tmp/agent-run-03 --sandbox --responses examples/agent/responses.json
throttle impact /tmp/agent-run-03/review.json
```

`calls.json` lists every call in order. `--tools`, `--cases` and `--models` swap in your own tools, requests and local models. See [docs/sandbox.md](../../docs/sandbox.md).
