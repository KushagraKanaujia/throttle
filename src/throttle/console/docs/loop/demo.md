# Test a model change offline

## See a wrong tool call

Run `throttle impact --demo`. It replays 20 made-up requests with real answers recorded from two local models. The current model picks the right tool 19 times, the new one 14. Turn the example into a local check with `throttle impact --example > review.json`, followed by `throttle impact review.json`. The expected exit code is 1 until the wrong decision is fixed.

## Try the larger simulation

*The whole loop on made-up traffic, offline, in a few seconds.*

```bash
throttle demo
```

Use this to learn how the commands fit together. The examples, prices and judge outcomes are synthetic.

1. **Capture.** Made-up OpenAI and Anthropic requests for all six kinds of work go through the real capture proxy to a fake API.
2. **Shadow.** The real shadow code replays them on a fake open model. Its quality is set per kind of work on purpose, so the report shows each recommendation.
3. **Eval.** The real evaluator and statistics, with a fake judge.
4. **Owned cost.** A check record labelled DEMO.
5. **Report.** The category projection assumes every recommended category moves. The source demo separately prices just the function that cleared approval against the dedicated GPU bill. At the default seed, these two scenarios point in opposite directions.
6. **Switch.** A made-up code base has one AI call (one job) per kind of work. The real `jobs eval` judges each job on the captured calls that fit it, then the real `jobs approve` gate switches the first job behind a MOVE kind whose own eval passed. It refuses the job behind a KEEP ON API kind. A job only sees its own call's share of a kind, so its eval can be INCONCLUSIVE even when the kind is MOVE; then the demo says so and does not switch it. Nothing is captured after the eval.

It needs no API key, no GPU and no network. It writes `report.json` and `report.html` to `./throttle-demo/` (or `--out DIR`). `--seed` changes the data; `--requests` sets how many requests are captured (default 900).

> **Note:** Every number in the demo is labelled DEMO. None of it is a measurement of a real company or a real model. Run the same loop on your own traffic for real numbers: start with [Capture](capture.md).
