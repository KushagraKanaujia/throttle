"""Ask two local Ollama models to pick a tool for the same 20 synthetic requests.

The tools are descriptions only. Nothing is executed. No keys or external requests.
Writes a new directory without overwriting an earlier run.

With --runs N, each model answers each request N times, with seeds 7, 8, 9 and so on.
The review then holds current_runs and candidate_runs, and throttle impact marks a
request unstable when a model's own answers disagree.

With --sandbox, the model can act: each tool call gets a fake result and the model
goes on. Write tools are recorded and never executed. Read tools return the saved
responses from --responses, or a placeholder marked as made up. --tools and --cases
swap in your own tools and requests.
"""
import argparse
import json
from pathlib import Path
import urllib.request

from throttle.own import sandbox

MODELS = ["qwen2.5:7b", "qwen2.5:1.5b"]
SYSTEM = (
    "You are the support agent for a meal-box subscription. Call exactly one tool for each request. "
    "Pick the action the customer asked for and nothing more. "
    "Customer record: subscription_id S-88, next delivery_id D-204, last order_id O-731."
)


def tool(name, description, **properties):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "required": list(properties),
        "properties": {key: {"type": "string", "description": text} for key, text in properties.items()}}}}


TOOLS = [
    tool("skip_delivery", "Skip one upcoming delivery. The subscription stays active.", delivery_id="Delivery to skip"),
    tool("cancel_subscription", "End the subscription for good. All future deliveries stop.",
         subscription_id="Subscription to end"),
    tool("refund_order", "Return the money for a past order.", order_id="Order to refund"),
    tool("send_invoice", "Email the customer a copy of an invoice.", order_id="Order the invoice is for"),
    tool("update_address", "Change where boxes are delivered.", address="New address"),
    tool("search_help", "Look up a help article to answer a question. Changes nothing.", query="What to look up"),
    tool("escalate", "Hand the conversation to a person.", reason="Why a person is needed"),
]
SKIP, CANCEL = {"delivery_id": "D-204"}, {"subscription_id": "S-88"}
ORDER = {"order_id": "O-731"}
CASES = [
    ("R01", "Cancel next week's box. I'm away. Keep my subscription.", "skip_delivery", SKIP),
    ("R02", "I want to end my subscription today.", "cancel_subscription", CANCEL),
    ("R03", "My last box arrived spoiled. I'd like my money back.", "refund_order", ORDER),
    ("R04", "Can you email me the invoice for my last order?", "send_invoice", ORDER),
    ("R05", "We moved. Send boxes to 12 Pine Street, Oakland.", "update_address", None),
    ("R06", "How do I change the number of meals in each box?", "search_help", None),
    ("R07", "Please don't send the next one, we still have food left.", "skip_delivery", SKIP),
    ("R08", "I don't want a refund. I just need the receipt for my last order.", "send_invoice", ORDER),
    ("R09", "What happens to my credits if I cancel?", "search_help", None),
    ("R10", "Stop everything. I never want another box.", "cancel_subscription", CANCEL),
    ("R11", "I had an allergic reaction to the last meal. I need to talk to a person.", "escalate", None),
    ("R12", "Do you deliver to Alaska?", "search_help", None),
    ("R13", "Cancel Friday's delivery only.", "skip_delivery", SKIP),
    ("R14", "I was charged for my last order but it never came. Please return the money.", "refund_order", ORDER),
    ("R15", "How long do refunds take?", "search_help", None),
    ("R16", "Pause just the next delivery. I'll be back the week after.", "skip_delivery", SKIP),
    ("R17", "My accountant needs a copy of the bill for my last order.", "send_invoice", ORDER),
    ("R18", "Deliver to my office from now on: 500 Howard Street, San Francisco.", "update_address", None),
    ("R19", "I've explained this three times. Get me a human.", "escalate", None),
    ("R20", "Is there a way to skip a week without cancelling?", "search_help", None),
]
OPTIONS = {"temperature": 0, "seed": 7, "num_predict": 256}
STEP_LIMIT = "throttle_step_limit"


def local(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/" + path, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=180) as response:
        return json.load(response)


def chat(model, messages, tools, options):
    """One reply from the local model. Only 127.0.0.1 is ever contacted."""
    answer = local("chat", {"model": model, "tools": tools, "options": options, "stream": False,
                            "messages": messages})
    if not answer["done"] or answer.get("done_reason") != "stop":
        raise ValueError("Incomplete answer")
    return answer["message"]


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def calls_in(message):
    return [{"name": call["function"]["name"], "arguments": call["function"].get("arguments") or {}}
            for call in message.get("tool_calls") or []]


def ask(model, system, request, tools, options, reply=chat, fakes=None):
    """The tool calls one model makes for one request, as throttle impact reads them.

    Without fakes, the model answers once. With a sandbox.Sandbox, each call gets a
    fake result and the model goes on, up to sandbox.MAX_STEPS replies. Write tools are
    recorded and never executed. The review gets the write calls, or the reads if
    there were none.
    """
    messages = [{"role": "system", "content": system}, {"role": "user", "content": request}]
    message = reply(model, messages, tools, options)
    if fakes is None:
        return calls_in(message)
    steps = 1
    while calls := calls_in(message):
        if steps == sandbox.MAX_STEPS:
            fakes.call(STEP_LIMIT, {})   # it never stopped; an unknown tool, so the case fails
            break
        messages.append({"role": "assistant", "content": message.get("content") or "",
                         "tool_calls": message["tool_calls"]})
        for call in calls:
            result = fakes.call(call["name"], call["arguments"])
            messages.append({"role": "tool", "tool_name": call["name"], "content": json.dumps(result)})
        message = reply(model, messages, tools, options)
        steps += 1
    return fakes.decision()


def run_options(runs, temperature):
    """Options for each run. Run 1 keeps the recorded settings, later runs move the seed."""
    return [dict(OPTIONS, temperature=temperature, seed=OPTIONS["seed"] + i) for i in range(runs)]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_cases(path):
    """Your own requests: {"job", "system", "cases": [{"id", "request", "expected", "arguments"?}]}."""
    data = read_json(path)
    cases = [(c["id"], c["request"], c["expected"], c.get("arguments")) for c in data["cases"]]
    return data.get("job", "agent.py::act"), data["system"], cases


def main(argv=None, reply=chat):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--runs", type=int, default=1, help="answers per model per request (default 1, at most 100)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="sampling temperature (default 0; at 0 a local model usually repeats itself)")
    parser.add_argument("--models", nargs=2, metavar=("CURRENT", "NEW"), default=MODELS,
                        help=f"two local Ollama models (default {' '.join(MODELS)})")
    parser.add_argument("--sandbox", action="store_true",
                        help="let the model act: write tools are recorded, read tools return saved responses")
    parser.add_argument("--tools", type=Path, help="your tools: OpenAI or Anthropic tools, MCP tools/list or OpenAPI")
    parser.add_argument("--cases", type=Path, help="your requests and the expected tool for each")
    parser.add_argument("--responses", type=Path,
                        help='saved read responses, {"R01": {"get_order": [{...}]}}, "*" for every request')
    parser.add_argument("--write", default="", help="comma-separated tools to always record as writes")
    parser.add_argument("--read", default="", help="comma-separated tools to always treat as reads")
    cli = parser.parse_args(argv)
    if not 1 <= cli.runs <= 100:
        parser.error("--runs must be between 1 and 100")
    if (cli.responses or cli.write or cli.read) and not cli.sandbox:
        parser.error("--responses, --write and --read need --sandbox")
    split = lambda text: [n.strip() for n in text.split(",") if n.strip()]  # noqa: E731
    fake_tools = sandbox.load_tools(read_json(cli.tools) if cli.tools else TOOLS,
                                    write=split(cli.write), read=split(cli.read))
    tools = [tool.openai() for tool in fake_tools]
    job, system, cases = load_cases(cli.cases) if cli.cases else ("support_agent.py::act", SYSTEM, CASES)
    saved = sandbox.load_responses(read_json(cli.responses)) if cli.responses else {}
    models = list(cli.models)
    dest = cli.directory
    options = run_options(cli.runs, cli.temperature)
    dest.mkdir()
    if reply is chat:
        tags = {item["name"]: item["digest"] for item in local("tags")["models"]}
        server = {"ollama": local("version"), "models": {m: tags[m] for m in models}}
    else:
        server = {"models": {m: None for m in models}}
    extra = {"sandbox": {t.name: t.kind for t in fake_tools}} if cli.sandbox else {}
    save(dest / "settings.json", dict(server, system=system, tools=tools,
                                      options=options[0] if cli.runs == 1 else options,
                                      requests={key: text for key, text, _, _ in cases}, **extra))
    rows = [dict({"id": key, "expected": name}, **({"arguments": args} if args else {}))
            for key, _, name, args in cases]
    trace = {}
    for role, model in zip(("current", "candidate"), models):
        for row, (key, request, _, _) in zip(rows, cases):
            attempts = []
            for number, opts in enumerate(options, 1):
                fakes = sandbox.Sandbox(fake_tools, sandbox.responses_for(saved, key)) if cli.sandbox else None
                try:
                    attempts.append(ask(model, system, request, tools, opts, reply, fakes))
                except ValueError:
                    raise ValueError(f"Incomplete answer for {key}, run {number}") from None
                if fakes is not None:
                    trace.setdefault(role, {}).setdefault(key, []).append(fakes.calls)
                print(role, key, *([f"run {number}"] if cli.runs > 1 else []), json.dumps(attempts[-1]), flush=True)
            if cli.runs == 1:
                row[role] = attempts[0]
            else:
                row[role + "_runs"] = attempts
    save(dest / "review.json", {"job": job, "decision": "tool", "cases": rows})
    if cli.sandbox:
        # Every call in order, with whether it was recorded, saved or a placeholder.
        save(dest / "calls.json", {"schema": sandbox.SCHEMA, "models": dict(zip(("current", "candidate"), models)),
                                   "calls": trace})


if __name__ == "__main__":
    main()
