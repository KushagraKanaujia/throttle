# Tool call health check

`throttle toolcheck` tells you if a model endpoint does tool calling right,
before you compare models on your traffic. A self-hosted server can answer
plain chat fine and still break every agent call: a missing server flag, the
wrong tool call parser, a model template with no tools section. This check
finds that in about ten requests and tells you the fix.

It works the same for OpenAI, Anthropic, vLLM, SGLang, Ollama and LMDeploy.

```bash
# vLLM on a GPU box
throttle toolcheck --target vllm --url http://gpu-box:8000/v1 --model Qwen/Qwen2.5-7B-Instruct

# Ollama on your laptop
throttle toolcheck --target ollama --url http://localhost:11434/v1 --model llama3.1

# OpenAI or Anthropic (reads OPENAI_API_KEY / ANTHROPIC_API_KEY)
throttle toolcheck --target openai --url https://api.openai.com/v1 --model gpt-4.1-mini
throttle toolcheck --target anthropic --url https://api.anthropic.com --model claude-haiku-4-5

# JSON, or only some cases
throttle toolcheck --target sglang --url http://gpu-box:30000 --model m --json --cases single_call,streaming
```

Flags:

| Flag | Meaning |
| --- | --- |
| `--target` | `openai`, `anthropic`, `vllm`, `sglang`, `ollama` or `lmdeploy` (required) |
| `--url` | server root, `/v1` base, or the full chat (or `/v1/messages`) URL (required) |
| `--model` | model name the server expects (required) |
| `--api-key-env VAR` | environment variable that holds the key. Default: `OPENAI_API_KEY` for openai, `ANTHROPIC_API_KEY` for anthropic, no key for the four stacks |
| `--cases a,b` | run only these cases |
| `--timeout S` | seconds per request (default 60) |
| `--json` | print the `throttle.own.toolcheck/1` document |
| `--dir DIR` | data directory for the saved result (default `~/.throttle/own`, or `$THROTTLE_OWN_DIR`) |
| `--out PATH` | save the result to this file instead |
| `--no-save` | do not save the result |

Exit codes: `0` healthy, `7` problems found, `2` usage error or the target
could not be tested (unreachable, key refused, wrong URL or model).

## Saved results

Every run saves its result, pass or fail, so you keep a history and the
dashboard can read it. One file per run, never overwritten:

```
~/.throttle/own/results/toolcheck/<YYYYmmddTHHMMSSZ>-<target>-<model>.json
```

The file is the `throttle.own.toolcheck/1` document plus `"ts"` (ISO UTC
time of the run). It is owner read/write only (0600) in an owner-only
folder. The path is printed to stderr as `saved: <path>`, so `--json` stdout
stays pure JSON. `--out PATH` writes there instead; `--no-save` skips it.
Usage errors save nothing. `shadow --toolcheck` does not save.

## The cases

Each case is one request. The requests are fixed, so two runs send the same
bytes. Stacks get `temperature 0`. OpenAI gets no temperature and
`max_completion_tokens`, because reasoning models reject the other two.

| Case | What it sends | What must come back |
| --- | --- | --- |
| `single_call` | weather question, `tool_choice` auto | one `get_weather` call |
| `forced_named` | time question, `tool_choice` names `get_time` | a `get_time` call |
| `forced_required` | weather question, `tool_choice` required (Anthropic `any`) | a call |
| `choice_none` | weather question, `tool_choice` none | text, no call |
| `parallel` | weather in two cities | two calls in one answer |
| `nested_args` | an order with a customer object, an item array and a priority enum | `create_order` with arguments that match the schema |
| `no_tool_needed` | "What is 2 + 2?" with tools offered | text, no call |
| `multi_turn` | a prior call plus a tool result message | text that uses the result |
| `streaming` | `single_call` with `stream=true` | deltas that join into a valid call |

OpenAI and the four stacks get the OpenAI chat format (`tools[].function`,
`role: tool` with `tool_call_id`). Anthropic gets the Messages API
(`tools[].input_schema`, `tool_use` and `tool_result` blocks).

Every answer is checked for:

- a call when one is expected, and none when it is not;
- a tool name that was offered;
- arguments that parse as a JSON object and match the declared schema
  (types, required fields, nested objects, arrays, enums);
- `finish_reason` `tool_calls` with calls and `stop` without (a forced named
  call may also end with `stop`, as OpenAI does); Anthropic `stop_reason`
  `tool_use` or `end_turn`;
- a call id, so the tool result can point at it;
- no tool call text in the text content (`<tool_call>`, `[TOOL_CALLS]`,
  `<|python_tag|>`, `{"name": "get_weather", ...}` and similar).

Streaming answers are joined with the same stream assemblers the capture
proxy uses, then checked the same way.

## Problem codes

Each problem has a code, the first detail seen with the cases it hit, and a
fix written for your target. Server flags come from `throttle.own.stacks`.

| Code | Usually means |
| --- | --- |
| `auto_tool_choice_disabled` | vLLM started without `--enable-auto-tool-choice` / `--tool-call-parser` |
| `tool_call_leaked_to_content` | the tool call parser is missing or wrong for the model (vLLM, SGLang, LMDeploy), or the Ollama template does not parse calls |
| `tool_call_missing` | the model answered in text; template or parser problem, or a weak model |
| `ollama_no_tools_template` | Ollama says the model does not support tools: pick a model with the `tools` tag or fix the Modelfile `TEMPLATE` |
| `tools_not_supported` | another server says the model does not support tools |
| `stream_deltas_broken` | streamed deltas do not join into a valid call (duplicated arguments or names, broken JSON, no call while non-streaming works) |
| `anthropic_tool_use_shape` | a `tool_use` block without `id` or `name`, or `input` that is not an object (common behind gateways) |
| `arguments_not_json` | arguments are not a JSON object |
| `arguments_schema_mismatch` | arguments break the declared schema |
| `unknown_tool_name` | the model called a tool that was not offered |
| `wrong_finish_reason` | calls ended with `stop`, or text with `tool_calls` |
| `tool_call_id_missing` | calls without an id |
| `tool_choice_ignored` | `tool_choice` named, required or none was not honored (Ollama does not enforce it) |
| `tool_choice_unsupported` | the server rejected the `tool_choice` value |
| `parallel_calls_missing` | one call where two were asked for |
| `called_when_not_needed` | a call for a question that needs none |
| `tool_result_rejected` | the server refused a `role: tool` message |
| `tool_result_ignored` | the answer did not use the tool result, or called again |
| `empty_answer`, `bad_response`, `http_error` | no answer, a body that is not the API's format, other HTTP errors |
| `unreachable`, `auth_failed`, `not_found` | could not test: exit 2 |

For vLLM, SGLang and LMDeploy the fix names a likely parser for the model
family when the model name gives it away (for example `hermes` for Qwen2.5
on vLLM, `llama3` for Llama 3.1 on SGLang). That is a hint from the model
name, not a probe. The docs link in the fix has the full list.

## Use it before shadowing

`throttle shadow --toolcheck` runs the non-streaming cases against the
candidate first. Shadow never streams, so a streaming-only bug does not block
it. If the check fails, captured requests that use tools are not shadowed;
the rest go ahead. If none of the selected requests use tools, the check is
skipped. If the candidate cannot be reached, shadow stops with exit 2.

```bash
throttle shadow --candidate-url http://gpu-box:8000/v1 --candidate-model Qwen/Qwen2.5-7B-Instruct \
  --label qwen@vllm --toolcheck
```

The stack is guessed from the URL port (8000 vLLM, 30000 SGLang, 11434
Ollama, 23333 LMDeploy, `api.openai.com` OpenAI). Pass
`--toolcheck-target` when it cannot be guessed. Without `--toolcheck`, shadow
behaves exactly as before.

From Python:

```python
from throttle.own import toolhealth

report = toolhealth.run_suite("vllm", "http://gpu-box:8000/v1", "Qwen/Qwen2.5-7B-Instruct")
report.ok, report.exit_code, report.to_json()["problems"]

toolhealth.preflight("http://gpu-box:8000/v1", "Qwen/Qwen2.5-7B-Instruct", "vllm")
```

## Limits

- The suite is small on purpose. Passing it means the server and template
  handle tool calls; it does not mean the model picks the right tool on your
  traffic. `throttle eval` checks that on your real requests.
- A model that is merely weak (wrong enum, extra call) shows up as a problem
  too. The fix text says when a problem is model quality, not setup.
- The tests run against fake servers for every target, including a broken
  fake per failure mode. No result in this document comes from a real GPU
  or a real provider run.
