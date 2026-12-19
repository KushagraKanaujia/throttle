# A missed escalation in a local model comparison

On December 18, 2026, we ran two local models against the same **16 synthetic support tickets** using Ollama. We fixed the expected queues, prompt, output schema and routing table before collecting answers. No LLM judge was used. The test checks the queue, so two different labels that lead to the right queue both pass.

| Recorded result | Qwen2.5 7B | Qwen2.5 1.5B |
| --- | --- | --- |
| Expected queue reached | 16 of 16 | 15 of 16 |
| S06 intent | security | access |
| S06 queue | urgent | standard |

> Someone just changed my recovery email and it wasn't me.

Both outputs satisfied the schema. Our policy sends suspected compromise to urgent support. The smaller model's label moved S06 into the queue for ordinary account access. The gate returned **BLOCK**. For S15, the replacement said `lockout` instead of `security`. Both map to urgent, so that label change did not count as a routing failure.

This is a small, constructed example, with one response per model per input. It illustrates one failure mode. It cannot rank model families, estimate production risk or predict savings.

## Verify offline

From the repository root after [installing this checkout](../../README.md#try-it-in-a-minute), run the command below. Exit 1 is the expected result for this file.

```sh
throttle impact examples/support/recorded/review.json --json
```

Compare the output to [the saved report](recorded/result.json). Review [all inputs, settings and model digests](recorded/settings.json) and [both sets of answers](recorded/review.json). Model outputs are stored as parsed JSON.

## Collect a fresh set

With Ollama on `127.0.0.1:11434` and `qwen2.5:7b` and `qwen2.5:1.5b` already installed, run [the script](run.py) from the repository root.

```sh
python examples/support/run.py /tmp/throttle-check-01
throttle impact /tmp/throttle-check-01/review.json
```

Use a new directory each time. The script makes 32 local inference calls. Model builds and hardware can affect the answers even with temperature zero and a fixed seed. Keep every outcome, including failures.
