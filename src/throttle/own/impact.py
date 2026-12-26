"""Offline decision checks for a model change: the tool an agent calls, or the route an app takes.

Only data is accepted. Never import the target application or execute a rule.
The operator labels define correctness, not the earlier model's output.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from . import records

DEMO = Path(__file__).with_name("impact_demo.json")
DEMO_CONTEXT = Path(__file__).with_name("impact_demo_context.json")
HTML_DEFAULT = "throttle-check.html"
SCHEMA = "throttle.impact/1"
NO_TOOL = "no_tool"                # the answer called nothing
SEVERAL_TOOLS = "several_tools"    # never matches: one reviewed decision per case
_RESERVED = {NO_TOOL, SEVERAL_TOOLS}
_RAW_CALL = re.compile(r"<\|?(?:tool_call|function_call|python_tag)|\[TOOL_CALLS\]", re.IGNORECASE)
_TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./:@+#-]{0,159}")


def _token(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _TOKEN.fullmatch(value):
        raise ValueError(f"{name} must be a short identifier. See throttle impact --example.")
    return value


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def _bad_number(_: str) -> None:
    raise ValueError("non-finite JSON number")


def _whole_number(text: str) -> int:
    if len(text) > 400:
        raise ValueError("a JSON number is too long")
    return int(text)


def _load(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_unique, parse_constant=_bad_number, parse_int=_whole_number)


def _routes(value: Any) -> dict[str, str]:
    if not isinstance(value, dict) or not value:
        raise ValueError("expected a nonempty routing table")
    return {_token(k, "label"): _token(v, "decision") for k, v in value.items()}


def _arguments(value: Any) -> dict[str, Any] | None:
    """Arguments as an object, or None when the app could not have read them."""
    if value is None or value == "":
        return {}   # how some servers send a call with no arguments
    if isinstance(value, str):
        try:
            value = _load(value)
        except (ValueError, RecursionError):
            return None
    return value if isinstance(value, dict) else None


def _same(left: Any, right: Any) -> bool:
    """Equal as JSON: 1 equals 1.0, and neither equals true."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_same, left, right))
    return left == right


def _saved_calls(calls: list[dict[str, Any]], text: str | None, finish: str | None, key: str) -> list[dict[str, Any]]:
    """Accept "called nothing" only from a finished text answer.

    A filtered answer, or a call the server failed to parse, is missing
    evidence. Reading it as no_tool could pass a case nobody tested.
    """
    if finish in ("content_filter", "refusal"):
        raise ValueError(f"{key} was filtered before the answer finished")
    if not calls and (not text or finish in ("tool_calls", "tool_use", "function_call") or _RAW_CALL.search(text)):
        raise ValueError(f"{key} has no readable tool call or finished text answer")
    return calls


def _tool_decision(calls: Any, case: dict[str, Any]) -> str:
    """Name the tool one answer called. Argument values never reach the report."""
    key = case["id"]
    if not isinstance(calls, list) or any(not isinstance(call, dict) or "name" not in call for call in calls):
        raise ValueError(f"{key} needs a list of tool calls, each with a name")
    if not calls:
        return NO_TOOL
    names = [_token(call["name"], "tool name") for call in calls]
    if _RESERVED & set(names):
        raise ValueError(f"{key} calls a tool with a reserved name")
    if len(calls) > 1:
        return SEVERAL_TOOLS
    if names[0] != case["expected"]:
        return names[0]
    actual = _arguments(calls[0].get("arguments", {}))
    if actual is None:
        return f"{names[0]}(unreadable arguments)"
    wrong = [name for name, value in case.get("arguments", {}).items()
             if name not in actual or not _same(actual[name], value)]
    return f"{names[0]}(wrong {', '.join(wrong)})" if wrong else names[0]


def _saved_pairs(root: Path, candidate: str, job: str, ids: set[str],
                 tools: bool = False) -> dict[str, tuple[Any, Any]]:
    """Require an unambiguous pair for each reviewed ID, including repeat attempts."""
    before: dict[str, Any] = {}
    after: dict[str, Any] = {}
    model_pairs: set[tuple[str, str, str | None]] = set()
    current_models: dict[str, str] = {}
    for call in records.iter_exchanges(root):
        if call.id not in ids:
            continue
        if (call.id in before or call.job != job or call.served_by != records.SERVED_API
                or not call.ok or not call.has_bodies or not call.response or not call.model):
            raise ValueError(f"{call.id} needs one successful API capture for this job")
        norm = records.normalize(call)
        if norm.finish_reason in ("length", "max_tokens"):
            raise ValueError(f"{call.id} needs a complete answer")
        if tools:
            before[call.id] = _saved_calls(norm.output_tool_calls, norm.output_text, norm.finish_reason, call.id)
        elif norm.output_tool_calls or not norm.output_text:
            raise ValueError(f"{call.id} needs a complete JSON text answer")
        else:
            before[call.id] = _load(norm.output_text)
        current_models[call.id] = call.model
    for item in records.iter_shadow(candidate, root):
        if item.exchange_id not in ids or item.candidate != candidate:
            continue
        key = item.exchange_id
        if (key in after or key not in before or not item.ok or (item.tool_calls and not tools)
                or not item.candidate_model or item.finish_reason in ("length", "max_tokens")):
            raise ValueError(f"{key} needs one complete paired shadow answer. Use a fresh label for retries.")
        after[key] = (_saved_calls(item.tool_calls, item.output_text, item.finish_reason, key) if tools
                      else _load(item.output_text or ""))
        model_pairs.add((current_models[key], item.candidate_model, item.endpoint_sha256))
    if before.keys() != ids or after.keys() != ids:
        raise ValueError("missing capture or shadow for a reviewed ID")
    if len(model_pairs) != 1:
        raise ValueError("use one baseline model and one candidate model and endpoint per review")
    return {key: (before[key], after[key]) for key in ids}


def _label(output: Any, field: str, case_id: str) -> str:
    if not isinstance(output, dict) or field not in output:
        raise ValueError(f"{case_id} lacks the selected field")
    return _token(output[field], "output label")


def _diagnose(output_only: str, rules_only: str, expected: str) -> str:
    if output_only == expected and rules_only == expected:
        return "combination"
    if rules_only == expected:
        return "output"
    if output_only == expected:
        return "rules"
    return "either"


def review(spec: Any, *, candidate: str | None = None, root: Path | None = None) -> dict[str, Any]:
    """Compare each reviewed decision. With routing tables, hold one dimension fixed at a time."""
    tools = isinstance(spec, dict) and "decision" in spec
    allowed = {"job", "decision", "cases"} if tools else {"job", "field", "routes", "proposed_routes", "cases"}
    if not isinstance(spec, dict) or set(spec) - allowed:
        raise ValueError('expected a review object with job and cases, plus either "decision": "tool" '
                         "or field, routes and optional proposed_routes")
    job = _token(spec.get("job"), "job")
    field, routes, proposed = None, {}, {}
    if tools:
        if spec["decision"] != "tool":
            raise ValueError('decision must be "tool"')
    else:
        field = _token(spec.get("field"), "field")
        routes = _routes(spec.get("routes"))
        proposed = _routes(spec.get("proposed_routes", routes))
    cases = spec.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("supply at least one reviewed case")
    ids: set[str] = set()
    keys = {"id", "expected"} if candidate is not None else {"id", "expected", "current", "candidate"}
    for case in cases:
        if not isinstance(case, dict) or case.keys() - ({"arguments"} if tools else set()) != keys:
            raise ValueError("each case needs exactly " + ", ".join(sorted(keys))
                             + (" and optional arguments" if tools else ""))
        key = _token(case["id"], "case id")
        if key in ids:
            raise ValueError(f"duplicate case {key}")
        ids.add(key)
        _token(case["expected"], "expected decision")
        if tools and case["expected"] == SEVERAL_TOOLS:
            raise ValueError(f"{key} must expect one tool, or {NO_TOOL}")
        if "arguments" in case:
            if not isinstance(case["arguments"], dict) or not case["arguments"] or case["expected"] == NO_TOOL:
                raise ValueError(f"{key} needs a nonempty arguments object for an expected tool")
            for name in case["arguments"]:
                _token(name, "argument name")

    pairs = (_saved_pairs(root or records.default_root(), _token(candidate, "candidate"), job, ids, tools)
             if candidate is not None else {c["id"]: (c["current"], c["candidate"]) for c in cases})
    rows = []
    for case in cases:
        key, expected = case["id"], case["expected"]
        if tools:
            current, combined = (_tool_decision(calls, case) for calls in pairs[key])
            output_only, rules_only = combined, current
        else:
            old, new = (_label(output, field, key) for output in pairs[key])
            if any(label not in table for table in (routes, proposed) for label in (old, new)):
                raise ValueError(f"{key} has an unmapped label. Define both labels in each routing table.")
            current, output_only, rules_only, combined = routes[old], routes[new], proposed[old], proposed[new]
        if current == expected:
            status = "kept" if combined == expected else "regression"
        else:
            status = "fix" if combined == expected else "unresolved"
        rows.append({
            "id": key, "expected": expected, "current": current, "output_only": output_only,
            "rules_only": rules_only, "combined": combined, "status": status,
            "fails_with": _diagnose(output_only, rules_only, expected) if status == "regression" else None,
        })
    counts = {name: sum(row["status"] == name for row in rows)
              for name in ("kept", "fix", "regression", "unresolved")}
    return {
        "schema": SCHEMA, "job": job, "decision": "tool" if tools else "route", "field": field, "cases": rows, "counts": counts,
        "current_correct": counts["kept"] + counts["regression"],
        "proposed_correct": counts["kept"] + counts["fix"],
        "gate": "BLOCK" if counts["regression"] or counts["unresolved"] else "PASS",
    }


def render(doc: dict[str, Any]) -> str:
    n = len(doc["cases"])
    lines = [
        f'{doc["gate"]}   {doc["job"]}   {n} reviewed cases',
        f'Current {doc["current_correct"]}/{n} correct    Proposed {doc["proposed_correct"]}/{n} correct',
        "",
    ]
    for row in doc["cases"]:
        if row["status"] == "kept":
            continue
        lines.append(f'{row["id"]}  {row["status"].upper()}  {row["current"]} -> {row["combined"]}'
                     f'  (expected {row["expected"]})')
        if row["fails_with"] and doc["decision"] == "route":
            lines.append(f'  New output alone: {row["output_only"]}    New rules alone: {row["rules_only"]}')
            lines.append("  " + {
                "combination": "Only the combination fails.",
                "output": "The new output alone also fails.",
                "rules": "The new rules alone also fail.",
                "either": "Either change alone also fails.",
            }[row["fails_with"]])
    lines.append("    ".join(f"{v} {k}" for k, v in doc["counts"].items()))
    return "\n".join(lines)


def save_html(doc: dict[str, Any], target: Path, context_path: Path | None) -> int:
    """Write the browser page for ``--html``. Returns 0, or 2 when a file can't be read or written."""
    from throttle import __version__
    from . import impact_page

    context: dict[str, Any] = {}
    if context_path is not None:
        try:
            loaded = _load(context_path.expanduser().read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            print(f"throttle impact: could not read the context file {context_path}", file=sys.stderr)
            return 2
        if not isinstance(loaded, dict):
            print("throttle impact: the context file must be a JSON object", file=sys.stderr)
            return 2
        context = loaded
    try:
        target.write_text(impact_page.render(doc, context, version=__version__), encoding="utf-8")
    except OSError as exc:
        print(f"throttle impact: could not save the page to {target}: {exc.strerror or exc}", file=sys.stderr)
        return 2
    print(f"\nPage saved: {target}  (open it in any browser; nothing in it loads from the internet)",
          file=sys.stderr)
    return 0


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("impact", help="see which tool calls and decisions change with a new model",
                                  description="Check reviewed decisions offline. No model calls or live actions.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("file", nargs="?", type=Path, help="local JSON review file")
    group.add_argument("--demo", action="store_true", help="replay a recorded model change (demo exits 0)")
    group.add_argument("--example", action="store_true", help="print editable demo input as JSON")
    parser.add_argument("--json", action="store_true", help="print a machine-readable report")
    parser.add_argument("--candidate", help="pair reviewed IDs with existing Throttle captures and shadow label")
    parser.add_argument("--dir", type=Path, help="Throttle data directory for --candidate")
    parser.add_argument("--html", nargs="?", const=HTML_DEFAULT, default=None, metavar="FILE",
                        help=f"also save the check as one page to open in a browser (default: {HTML_DEFAULT})")
    parser.add_argument("--context", type=Path, default=None, metavar="FILE",
                        help="JSON with request text, tools, model names and high_risk tools, for the page")


def handle(args: argparse.Namespace) -> int:
    if ((args.candidate is not None and args.file is None)
            or (args.dir is not None and args.candidate is None) or (args.example and args.json)
            or (args.example and (args.html or args.context))):
        print("Use --candidate with a file, --dir with --candidate and --example alone.", file=sys.stderr)
        return 2
    try:
        spec = _load((args.file or DEMO).read_text(encoding="utf-8"))
        if args.example:
            print(json.dumps(spec, indent=2))
            return 0
        doc = review(spec, candidate=args.candidate, root=args.dir.expanduser() if args.dir else None)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, IndexError) as exc:
        # Never put a captured answer, prompt, or arbitrary file content in a log.
        message = str(exc) if type(exc) is ValueError else "check file access and JSON in the review and saved answers"
        print(f"throttle impact: {message}", file=sys.stderr)
        return 2
    doc["demo"] = args.demo
    args.app = {"result": doc, "source": args.file.name if args.file else None}
    if args.json:
        print(json.dumps(doc, indent=2))
    else:
        if args.demo:
            print("DEMO   20 made-up requests, real answers recorded from two local models.\n"
                  '       R01 asked: "Cancel next week\'s box. I\'m away. Keep my subscription."\n')
        print(render(doc))
    if args.html:
        saved = save_html(doc, Path(args.html).expanduser(), args.context or (DEMO_CONTEXT if args.demo else None))
        if saved:
            return saved
    return 0 if args.demo or doc["gate"] == "PASS" else 1
