---
name: throttle
description: Find the AI model calls in a codebase, the models that shut down soon, what each call costs, and the settings a replacement model rejects. Use when someone asks to check their AI models, prepare for a model shutdown, switch models, or cut their AI bill.
---

# Throttle

Throttle reads code and lists every OpenAI and Anthropic call: the model, its shutdown date, its estimated cost, cheaper models worth testing, and the settings a new model will reject. The scan works offline, needs no API key and calls no model.

## Set up and scan

1. Check Python 3.11 or newer with `python3 --version`.
2. Install Throttle in the project's virtual environment, or with `pipx` if there is none:
   ```sh
   pip install throttle-pro
   ```
3. Scan from the project root and save the page:
   ```sh
   throttle scan . --html
   ```
   This prints a summary and writes `throttle-scan.html`. Open it for the user (`open` on macOS, `xdg-open` on Linux).
   If `--html` is not recognized, upgrade with `pip install -U throttle-pro`, or run the scan without it.
4. For exact values, read the JSON instead of the table:
   ```sh
   throttle scan . --json
   ```
   Fields are documented as `throttle.own.scan/1`. `old_models` lists lines that name a model with a shutdown date. `jobs[].move.problems` lists settings the replacement rejects, each with a `fix`. `jobs[].candidates` are cheaper models, all marked `UNTESTED`.

## Tell the user

Lead with the most urgent finding, in plain words:

- The first shutdown: which model, the date, how many days are left and which lines use it.
- Each setting the new model rejects, with the file, the line and the fix.
- The monthly estimate only if they passed `--calls-per-day`. Otherwise give the cost per 1,000 calls.

Quote dates, prices and model names from Throttle's output. Do not work them out yourself.

## Rules

- Do not change a model name or setting without the user's approval. Show the change first.
- Cheaper models are untested on the user's traffic. Call them candidates to test, never recommendations, and never promise savings.
- Never print, log or commit API keys. The scan needs none.
- Dates are for the provider's own API, not Azure, Bedrock or Vertex. Say so if the project uses one of those.
- Scan finds direct SDK calls in Python and JavaScript, and model names in most languages and config files. Calls through a wrapper or an agent framework do not show up; `throttle capture` records those from real traffic.

## Keep old models out

To fail a build when code names a model that shuts down within 60 days:

```sh
throttle scan . --check
```

`--within N` changes the window. In GitHub Actions it marks the lines on the pull request.

## Prove a switch on real traffic

When the user wants to test a new model, show them the three steps printed at the end of `throttle scan` (capture, shadow, eval) and the "Prove it before you switch" section of the page. These steps call models with the user's own keys, so ask before running them.

Docs: https://github.com/KushagraKanaujia/throttle · License: 31-day trial, then paid. See LICENSE.
