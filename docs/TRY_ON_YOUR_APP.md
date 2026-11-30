# Try Throttle on your app and share what you found

Thanks for trying Throttle. This page shows three ways to run it, from 2
minutes to about an hour. It also says what is safe to share and how.

A shared result is most useful when it is honest. A "KEEP ON API" or "no
winner" result is just as welcome as a "MOVE".

## Before you start

- Python 3.11 or newer, or [uv](https://docs.astral.sh/uv/).
- Install a pinned version so your result can be reproduced:

```sh
pip install "throttle-pro==0.8.1"
```

## Level 1: scan your code (2 minutes, free, offline)

```sh
cd your-repo
throttle scan .
```

It lists the OpenAI and Anthropic SDK calls it can read, which model each one
uses, the list price per 1,000 calls, and up to two cheaper models to test.

What it does not do:

- It does not call any API, and it needs no key or network.
- Its dollar figures are an ESTIMATE: list price times an assumed 1,000
  tokens in and 300 out per call. They are not a measured saving.
- Its cheaper models are UNTESTED. It means they cost less, not that they
  do the job as well.
- It can't see calls made through your own wrapper or a framework such as
  LiteLLM or LangChain. If it finds nothing, that may be why. Level 3 sees
  those calls on real traffic.

**Worth sharing if:** it found a model that is about to be shut down (for
example GPT-4o or GPT-4.1 on OpenAI's API on Jan 14, 2027), it missed a call
it should have found, or the suggestion looks wrong to you.

## Level 2: the offline demo (1 minute, free)

```sh
throttle demo
```

This runs the whole loop on made-up traffic and writes
`throttle-demo/report.html`. Every number is labelled DEMO. **Please don't
share demo numbers as a result.** They are not a measurement of anything.
Share a demo only to tell us what was confusing.

## Level 3: test a model change on your own traffic (about 1 hour, a few dollars)

This answers the real question: can this job move to a newer or cheaper
model without getting worse?

1. **Capture.** Point one job at the local proxy for a while (staging is
   fine). It passes every request through unchanged and saves a copy with
   emails, keys and card numbers masked. See [The loop](../README.md#the-loop).
2. **Replay.** Send a sample of those saved requests to the new model:

   ```sh
   throttle shadow --candidate-url https://api.openai.com/v1 \
     --candidate-model gpt-6-luna --label luna --api-key-env OPENAI_API_KEY
   ```

   Today the replay speaks the OpenAI chat format only.
3. **Grade.** A judge model compares the old and new answer to each
   request, once in each order:

   ```sh
   throttle eval --candidate luna --judge-provider anthropic \
     --judge-model <judge> --judge-key-env ANTHROPIC_API_KEY --judge-max-usd 5
   ```

   `--judge-max-usd` caps what the judge can spend.
4. **Report.**

   ```sh
   throttle report --candidate luna --candidate-model gpt-6-luna
   ```

   This writes `throttle-report/report.json` and `report.html`.

Your costs: the replay calls and the judge calls, billed to your own keys.
Note that the replay and the judge send your captured prompts to the
servers you pick.

## What is safe to share

| File | Contains prompts or answers? | Share? |
|---|---|---|
| `throttle scan .` output | No. File paths, line numbers and model names. | Yes, after a look. |
| `throttle-report/report.json` and `report.html` | No. Counts, verdicts, intervals and prices per job type. | Yes, after a look. |
| `~/.throttle/own/capture/`, `shadow/`, `evals/` | **Yes.** Real requests and answers. | **No.** Keep these private. |

Masking is not perfect. It does not catch names, street addresses or dates
of birth. That is one more reason to share only the report, never the raw
files.

## How to share

Open a [Share a model-change result](https://github.com/KushagraKanaujia/throttle/issues/new?template=share-migration-result.yml)
issue. It's public. The form asks:

- what you ran and on which version;
- the old model, the new model and the job type;
- the verdict, pasted from the report;
- whether we may quote you, and whether we may name you or your company.

Prefer private? Email the report to the maintainer (address on the GitHub
profile). Nothing is published from a private email without your written yes.

## How we use shared results

- We never publish a result you marked private.
- We quote only what you wrote, word for word, and link to your issue.
- We never turn a result into a "you saved X%" claim. A scan estimate or a
  demo number is never presented as a saving.
- We name you or your company only if you ticked that box, and we ask
  again before a blog post goes out.
