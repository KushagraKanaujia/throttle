# Let the agent act, safely

To see which action a new model takes, it has to be allowed to act. `throttle sandbox` gives your agent fake tools for that. Tools that change something are recorded and never executed. Tools that only look something up return a response you saved with the request. The recorded calls go straight into [`throttle impact`](impact.md).

This is not released yet. It is on the development branch after 0.9.2.

## Sort your tools

```sh
throttle sandbox tools.json
```

```text
Recorded, never executed (write): 6
  skip_delivery        the name has "skip"
  cancel_subscription  the name has "cancel"
  refund_order         the name has "refund"
  send_invoice         the name has "send"
  update_address       the name has "update"
  escalate             the name has "escalate"
Saved responses (read): 1
  search_help          the name has "search"

Check this list. Use --write or --read to move a tool. Nothing here was run.
```

`tools.json` can be any of these:

- OpenAI function tools: a list, or an object with a `tools` list, like [examples/agent/recorded/settings.json](../examples/agent/recorded/settings.json).
- Anthropic tools, with `input_schema`.
- An MCP `tools/list` result, with or without the JSON-RPC wrapper.
- An OpenAPI 3 file. Each operation becomes a tool, named by its `operationId`. Only inline JSON schemas are read; `$ref` parameters are skipped.

`--json` prints the list for scripts. `--openai` prints the tools as OpenAI function tools, so you can give an MCP or OpenAPI tool set to a model.

### How a tool is sorted

1. Your list wins. `--write refund_order,add_note` and `--read lookup_customer` overrule everything else.
2. The tool file next. MCP `readOnlyHint: true` is a read. `destructiveHint: true` or `readOnlyHint: false` is a write. In OpenAPI, GET, HEAD and OPTIONS are reads and every other method is a write.
3. Then the first verb in the name. `refund_order`, `cancel_booking`, `delete_user`, `send_receipt`, `createTicket` and `change_dates` are writes. `get_order`, `list_messages`, `search_help` and `get_refund_status` are reads. `get_or_create_user` is a write.
4. Then the description: "Changes nothing" or "Look up ..." makes it a read.
5. Anything still unclear is a write, so it is recorded and not run.

Getting this wrong never runs anything. A read sorted as a write gets a plain "recorded" answer. A write sorted as a read gets a saved response or a placeholder. Check the list anyway, because it changes what the agent sees and which call the check judges.

## What the agent sees

| The agent calls | It gets back |
| --- | --- |
| A write tool | `{"status": "ok", "sandbox": "Recorded by Throttle. Nothing was executed."}`, or the response you saved for it |
| A read tool with a saved response | Your saved response, in call order. The last one repeats. |
| A read tool with no saved response | A placeholder: `{"_throttle_placeholder": "No saved response for this call. This is a made-up placeholder, not real data."}`, plus any required fields from the tool's MCP `outputSchema` |
| A tool that does not exist | `{"error": "There is no tool named ..."}` |

Saved responses look like this. `"*"` applies to every request:

```json
{
  "*": {"search_help": [{"text": "No article found."}]},
  "R01": {"get_order": [{"order_id": "O-731", "status": "delivered"}]}
}
```

Save the real lookup results with each request when you capture it, with personal data removed. An empty placeholder can change what the agent does next: a model that finds no help article may escalate to a person instead of answering.

## Record a run

[examples/agent/run.py](../examples/agent/run.py) asks two local Ollama models to handle each request with these fakes:

```sh
python examples/agent/run.py /tmp/sandbox-run --sandbox --responses examples/agent/responses.json
throttle impact /tmp/sandbox-run/review.json
```

Each model can make up to 8 replies per request. After each tool call it gets the fake result and goes on. A model that never stops is recorded as calling `throttle_step_limit`, so the case fails. The script writes three files:

- `review.json`, ready for `throttle impact`. For each request it holds the write calls the model made, or its read calls if it made no write. A lookup before a refund is not the decision; the refund is.
- `calls.json`, every call in order, with whether the answer was `saved`, `placeholder`, `recorded` or `error`.
- `settings.json`, the tools, settings, requests and how each tool was sorted.

To use your own agent's tools and requests:

```sh
python examples/agent/run.py /tmp/my-run --sandbox \
  --tools my-tools.json --cases my-cases.json --responses my-responses.json \
  --models qwen2.5:7b llama3.1:8b
```

`my-cases.json` holds the system prompt and the expected tool for each request:

```json
{
  "job": "support_agent.py::act",
  "system": "You are the support agent for ...",
  "cases": [
    {"id": "R01", "request": "Cancel next week's box. Keep my subscription.", "expected": "skip_delivery",
     "arguments": {"delivery_id": "D-204"}}
  ]
}
```

Add `--runs 3` to ask each model three times (see [Repeated runs](impact.md#repeated-runs)).

## Use it in your own loop

```python
import json
from throttle.own import sandbox

tools = sandbox.load_tools(json.load(open("tools.json")), write=["add_note"])
fakes = sandbox.Sandbox(tools, {"get_order": [{"status": "delivered"}]})
result = fakes.call("refund_order", {"order_id": "O-731"})   # recorded, not run
review_calls = fakes.decision()                              # for "current" or "candidate"
```

Give `result` back to the model as the tool's output. `fakes.calls` lists every call. The module uses only the Python standard library and opens no network connection.

## Limits

- The script only talks to Ollama on `127.0.0.1`. It does not call hosted models. To record a hosted model, use the `Sandbox` class from `throttle.own.sandbox` in your own loop, with your own keys.
- Fakes cannot show what your real backend would do next. A refund that your app would reject still looks fine here.
- The decision is the list of write calls. A request that needs two writes counts as `several_tools` and fails. Review one decision per request.
- Saved responses are matched by tool name and order, not by arguments.
- Tested with fake models in the test suite, and once by hand with `qwen2.5:7b` and `qwen2.5:1.5b` on one machine. MCP and OpenAPI files were tested with small hand-written examples, not with real servers.
