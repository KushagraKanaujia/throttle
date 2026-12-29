"""Record-only fake tools, so an agent can act during a check without touching anything real.

Give it the agent's tool definitions: OpenAI function tools, Anthropic tools, an
MCP ``tools/list`` result or an OpenAPI 3 file. Each tool is sorted into one of
two kinds:

- **write** tools (refund, cancel, delete, update, send, create and the like)
  are recorded and never executed. The agent gets a saved response if there is
  one, or a plain "recorded" answer.
- **read** tools (get, list, search, look up) return the response saved with
  that request, or a placeholder that says it is made up.

Sorting uses MCP annotations and OpenAPI methods when present, then the words
in the tool's name and description. Anything unclear counts as a write, so it
is recorded rather than run. Pass ``write`` and ``read`` lists to overrule it.

Nothing here opens a network connection or runs code from the tool file. The
module only reads JSON and returns JSON.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA = "throttle.sandbox/1"
PLACEHOLDER = "_throttle_placeholder"
HTTP_READ = {"get", "head", "options"}
HTTP_METHODS = HTTP_READ | {"post", "put", "patch", "delete"}
MAX_STEPS = 8

# Verbs that mean the tool changes something. Words that are often nouns (order, message,
# label, status) are left out, so get_order stays a read.
WRITE_WORDS = frozenset("""
accept add apply approve archive assign ban book buy cancel change charge checkout clear close confirm
create decline delete deny deploy deposit disable dispute downgrade drop edit email enable erase
escalate execute expire forward freeze grant handoff import insert invite kill lock merge modify move
notify patch pause pay post publish purchase put refund register reject remove rename renew reopen
replace reply request reschedule reserve reset restart restore resume revoke run save schedule sell send
set ship sign skip start stop submit suspend sync terminate transfer trigger unblock unfreeze unlock
unsubscribe update upgrade upload upsert void wipe withdraw write
""".split())
READ_WORDS = frozenset("""
browse calculate check compare count describe estimate explain fetch find get help inspect list look
lookup preview query quote read retrieve search show summarize validate verify view
""".split())
READ_PHRASES = ("changes nothing", "read-only", "read only", "does not change anything", "no side effects")


@dataclass
class Tool:
    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    output_schema: dict[str, Any] | None = None
    kind: str = "write"            # "read" or "write"
    why: str = ""

    def openai(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


def _words(text: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [w for w in re.split(r"[^a-z0-9]+", spaced.lower()) if w]


def classify(name: str, description: str = "", hint: str | None = None) -> tuple[str, str]:
    """Return ("read" or "write", why). ``hint`` comes from MCP annotations or the HTTP method."""
    if hint in ("read", "write"):
        return hint, "from the tool file"
    words = _words(name)
    # The first verb in the name decides: get_refund_status reads, refund_order writes.
    at = next((i for i, w in enumerate(words) if w in WRITE_WORDS or w in READ_WORDS), None)
    if at is not None:
        verb = words[at]
        if verb in WRITE_WORDS:
            return "write", f'the name has "{verb}"'
        rest = words[at + 1:]
        for i, word in enumerate(rest[1:], 1):     # get_or_create_user, find_and_delete
            if word in WRITE_WORDS and rest[i - 1] in ("or", "and", "then"):
                return "write", f'the name has "{word}"'
        return "read", f'the name has "{verb}"'
    text = description.lower()
    if any(phrase in text for phrase in READ_PHRASES):
        return "read", "the description says it changes nothing"
    first = _words(description)[:1]
    if first and first[0] in READ_WORDS:
        return "read", f'the description starts with "{first[0]}"'
    return "write", "unclear, so it is treated as a write and only recorded"


def _schema(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {"type": "object", "properties": {}}


def _openapi(doc: Mapping[str, Any]) -> list[tuple[dict[str, Any], str | None]]:
    out = []
    for path, item in (doc.get("paths") or {}).items():
        if not isinstance(item, dict):
            continue
        shared = item.get("parameters") or []
        for method, op in item.items():
            if method not in HTTP_METHODS or not isinstance(op, dict):
                continue
            props: dict[str, Any] = {}
            required: list[str] = []
            for param in [*shared, *(op.get("parameters") or [])]:
                if isinstance(param, dict) and isinstance(param.get("name"), str) and "$ref" not in param:
                    props[param["name"]] = _schema(param.get("schema")) | (
                        {"description": param["description"]} if param.get("description") else {})
                    if param.get("required"):
                        required.append(param["name"])
            body = (((op.get("requestBody") or {}).get("content") or {}).get("application/json") or {}).get("schema")
            if isinstance(body, dict) and "$ref" not in body:
                props.update(body.get("properties") or {})
                required += [r for r in body.get("required") or [] if isinstance(r, str)]
            name = op.get("operationId") or f"{method}_{path}"
            name = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_-]+", "_", str(name))).strip("_")[:64] or method
            out.append(({"name": name, "description": op.get("summary") or op.get("description") or "",
                         "parameters": {"type": "object", "properties": props, "required": required}},
                        "read" if method in HTTP_READ else "write"))
    return out


def _mcp_hint(tool: Mapping[str, Any]) -> str | None:
    notes = tool.get("annotations") or {}
    if not isinstance(notes, dict):
        return None
    if notes.get("readOnlyHint") is True:
        return "read"
    if notes.get("destructiveHint") is True or notes.get("readOnlyHint") is False:
        return "write"
    return None


def load_tools(data: Any, *, write: Iterable[str] = (), read: Iterable[str] = ()) -> list[Tool]:
    """Read tool definitions in any supported shape, and sort each into read or write."""
    entries: list[tuple[dict[str, Any], str | None]] = []
    if isinstance(data, dict) and "openapi" in data:
        entries = _openapi(data)
    else:
        if isinstance(data, dict) and isinstance(data.get("result"), dict):   # a JSON-RPC tools/list reply
            data = data["result"]
        if isinstance(data, dict):
            data = data.get("tools")
        if not isinstance(data, list):
            raise ValueError("expected a list of tools, a tools/list result, or an OpenAPI 3 file")
        for item in data:
            if not isinstance(item, dict):
                raise ValueError("each tool must be an object with a name")
            fn = item["function"] if isinstance(item.get("function"), dict) else item
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
                raise ValueError("each tool must be an object with a name")
            params = fn.get("parameters") or fn.get("inputSchema") or fn.get("input_schema")
            entries.append(({"name": fn["name"], "description": str(fn.get("description") or ""),
                             "parameters": _schema(params), "output": fn.get("outputSchema")}, _mcp_hint(fn)))
    write, read = set(write), set(read)
    if write & read:
        raise ValueError("a tool cannot be both read and write: " + ", ".join(sorted(write & read)))
    tools: dict[str, Tool] = {}
    for entry, hint in entries:
        name = entry["name"]
        if name in tools:
            raise ValueError(f"two tools are named {name}")
        if name in write or name in read:
            kind, why = ("write" if name in write else "read"), "you said so"
        else:
            kind, why = classify(name, entry["description"], hint)
        tools[name] = Tool(name, entry["description"], entry["parameters"],
                           entry.get("output") if isinstance(entry.get("output"), dict) else None, kind, why)
    unknown = (write | read) - set(tools)
    if unknown:
        raise ValueError("not in the tool file: " + ", ".join(sorted(unknown)))
    if not tools:
        raise ValueError("the tool file has no tools")
    return list(tools.values())


def placeholder(schema: Mapping[str, Any] | None, depth: int = 0) -> Any:
    """A value that fits a JSON schema, for a read tool with no saved response."""
    schema = schema if isinstance(schema, Mapping) else {}
    if "const" in schema:
        return copy.deepcopy(schema["const"])
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        return copy.deepcopy(schema["enum"][0])
    for key in ("anyOf", "oneOf", "allOf"):
        if isinstance(schema.get(key), list) and schema[key]:
            return placeholder(schema[key][0], depth + 1)
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "null")
    if depth > 8:
        return None
    if kind == "object" or (kind is None and "properties" in schema):
        props = schema.get("properties") or {}
        return {key: placeholder(props.get(key), depth + 1) for key in schema.get("required") or [] if key in props}
    return {"string": "placeholder", "integer": 0, "number": 0, "boolean": False, "array": [],
            "null": None}.get(kind, "placeholder")


def _made_up(tool: Tool) -> Any:
    value = placeholder(tool.output_schema) if tool.output_schema else {}
    note = "No saved response for this call. This is a made-up placeholder, not real data."
    if isinstance(value, dict):
        return {PLACEHOLDER: note, **value}
    return value   # the schema wants a non-object; the call record still says it is a placeholder


class Sandbox:
    """Fake tools for one request. Every call is recorded; nothing is executed.

    ``responses`` maps tool name to a list of saved responses, used in call order.
    The last one repeats if the agent calls the tool again.
    """

    def __init__(self, tools: Iterable[Tool], responses: Mapping[str, Any] | None = None):
        self.tools = {tool.name: tool for tool in tools}
        self.saved: dict[str, list[Any]] = {}
        for name, items in (responses or {}).items():
            if not isinstance(items, list) or not items:
                raise ValueError(f"saved responses for {name} must be a nonempty list")
            self.saved[name] = list(items)
        self.calls: list[dict[str, Any]] = []
        self._used: dict[str, int] = {}

    def call(self, name: str, arguments: Any = None) -> Any:
        """What the agent sees for one call. The call is recorded first."""
        tool = self.tools.get(name)
        kind = tool.kind if tool else "unknown"
        record = {"name": name, "arguments": arguments if arguments is not None else {}, "kind": kind}
        self.calls.append(record)
        if tool is None:
            record["response"] = "error"
            return {"error": f"There is no tool named {name}."}
        if name in self.saved:
            used = self._used.get(name, 0)
            self._used[name] = used + 1
            record["response"] = "saved"
            return copy.deepcopy(self.saved[name][min(used, len(self.saved[name]) - 1)])
        if kind == "write":
            record["response"] = "recorded"
            return {"status": "ok", "sandbox": "Recorded by Throttle. Nothing was executed."}
        record["response"] = "placeholder"
        return _made_up(tool)

    def decision(self) -> list[dict[str, Any]]:
        """The calls ``throttle impact`` should judge: the write calls, or if there were none, the reads.

        A lookup before a refund is not the decision; the refund is. A request
        answered by a lookup alone is judged on that lookup.
        """
        writes = [c for c in self.calls if c["kind"] != "read"]
        return [{"name": c["name"], "arguments": c["arguments"]} for c in (writes or self.calls)]


def load_responses(data: Any) -> dict[str, dict[str, list[Any]]]:
    """Saved responses: {request_id: {tool: [response, ...]}}, with "*" for every request."""
    if not isinstance(data, dict) or not all(
            isinstance(v, dict) and all(isinstance(r, list) and r for r in v.values()) for v in data.values()):
        raise ValueError('saved responses must look like {"R01": {"get_order": [{...}]}}, with "*" for all requests')
    return data


def responses_for(saved: Mapping[str, Mapping[str, list[Any]]], request_id: str) -> dict[str, list[Any]]:
    return {**saved.get("*", {}), **saved.get(request_id, {})}


def _read_json(path: Path) -> Any:
    return json.loads(path.expanduser().read_text(encoding="utf-8"))


def _names(text: str | None) -> list[str]:
    return [n.strip() for n in (text or "").split(",") if n.strip()]


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "sandbox", help="sort an agent's tools into ones to record and ones to fake",
        description="Read tool definitions and show which ones a check records (writes) and which return "
                    "saved responses (reads). Offline. Runs nothing.")
    parser.add_argument("tools", type=Path, help="OpenAI or Anthropic tools, an MCP tools/list result, or OpenAPI 3")
    parser.add_argument("--write", help="comma-separated tools to treat as writes, whatever their names say")
    parser.add_argument("--read", help="comma-separated tools to treat as reads")
    parser.add_argument("--json", action="store_true", help="print a machine-readable list")
    parser.add_argument("--openai", action="store_true",
                        help="print the tools as OpenAI function tools, to give to a model")


def handle(args: argparse.Namespace) -> int:
    try:
        tools = load_tools(_read_json(args.tools), write=_names(args.write), read=_names(args.read))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        print(f"throttle sandbox: could not read {args.tools} as JSON", file=sys.stderr)
        return 2
    except (ValueError, TypeError, AttributeError, RecursionError) as exc:
        message = str(exc) if type(exc) is ValueError else "the tool file is not in a shape Throttle reads"
        print(f"throttle sandbox: {message}", file=sys.stderr)
        return 2
    if args.openai:
        print(json.dumps([tool.openai() for tool in tools], indent=2))
        return 0
    if args.json:
        print(json.dumps({"schema": SCHEMA, "tools": [
            {"name": t.name, "kind": t.kind, "why": t.why} for t in tools]}, indent=2))
        return 0
    width = max(len(t.name) for t in tools)
    for label, kind in (("Recorded, never executed (write)", "write"), ("Saved responses (read)", "read")):
        group = [t for t in tools if t.kind == kind]
        print(f"{label}: {len(group)}")
        for t in group:
            print(f"  {t.name.ljust(width)}  {t.why}")
    print("\nCheck this list. Use --write or --read to move a tool. Nothing here was run.")
    return 0
