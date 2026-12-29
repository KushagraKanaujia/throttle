"""Offline decision checks for a model change: the tool an agent calls, or the route an app takes.

Only data is accepted. Never import the target application or execute a rule.
The operator labels define correctness, not the earlier model's output.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from decimal import Decimal, InvalidOperation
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
# A string counts as a number only in plain JSON form, so "02134" stays text.
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
STATUSES = ("kept", "changed", "fix", "regression", "unresolved")
ODD_NAME = "(unusual name)"        # an argument name that is not a short identifier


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


def _canon(value: Any) -> Any:
    """The form two argument values are compared in. See docs/impact.md, "What counts as a change".

    Key order, spaces at the ends, repeated spaces, Unicode composition and a
    number written as a string do not count. A null value counts as missing.
    Case, list order, true versus "true" and any other text difference do count.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return ("number", Decimal(str(value)))
    if isinstance(value, str):
        text = " ".join(unicodedata.normalize("NFC", value).split())
        if len(text) <= 400 and _NUMBER.fullmatch(text):
            try:
                return ("number", Decimal(text))
            except InvalidOperation:   # pragma: no cover - the pattern only admits valid numbers
                return text
        return text
    if isinstance(value, list):
        return [_canon(item) for item in value]
    if isinstance(value, dict):
        return {key: _canon(item) for key, item in value.items() if item is not None}
    return value


def _same(left: Any, right: Any) -> bool:
    """Equal once harmless differences are removed: 1 equals 1.0 and "1", and neither equals true."""
    return _canon(left) == _canon(right)


def _arg_name(name: str) -> str:
    return name if _TOKEN.fullmatch(name) else ODD_NAME


def _changes(old: dict[str, Any], new: dict[str, Any], tool: str, ignore: set[str],
             show_values: bool) -> list[dict[str, Any]]:
    """Name each top-level argument whose value differs. Values only with show_values."""
    out = []
    for name in sorted(set(old) | set(new)):
        if name in ignore or f"{tool}.{name}" in ignore:
            continue
        before, after = old.get(name), new.get(name)
        if _same(before, after):
            continue
        change = "added" if before is None else "removed" if after is None else "changed"
        row: dict[str, Any] = {"name": _arg_name(name), "change": change}
        if show_values:
            row.update({side: value for side, value in (("current", before), ("candidate", after))
                        if value is not None})
        out.append(row)
    return out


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


def _tool_decision(calls: Any, case: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """Name the tool one answer called, plus its arguments when it made one readable call.

    Argument values never reach the report unless the caller asks for them.
    """
    key = case["id"]
    if not isinstance(calls, list) or any(not isinstance(call, dict) or "name" not in call for call in calls):
        raise ValueError(f"{key} needs a list of tool calls, each with a name")
    if not calls:
        return NO_TOOL, None
    names = [_token(call["name"], "tool name") for call in calls]
    if _RESERVED & set(names):
        raise ValueError(f"{key} calls a tool with a reserved name")
    if len(calls) > 1:
        return SEVERAL_TOOLS, None
    actual = _arguments(calls[0].get("arguments", {}))
    if names[0] != case["expected"]:
        return names[0], actual
    if actual is None:
        return f"{names[0]}(unreadable arguments)", None
    wrong = [name for name, value in case.get("arguments", {}).items() if not _same(actual.get(name), value)]
    return (f"{names[0]}(wrong {', '.join(wrong)})" if wrong else names[0]), actual


def _tool_name(decision: str) -> str:
    """skip_delivery(wrong delivery_id) -> skip_delivery."""
    return decision.split("(", 1)[0]


def _names(value: Any, what: str) -> set[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{what} must be a list of names")
    return {_token(item, what) for item in value}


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


def review(spec: Any, *, candidate: str | None = None, root: Path | None = None,
           show_values: bool = False) -> dict[str, Any]:
    """Compare each reviewed decision. With routing tables, hold one dimension fixed at a time.

    In a tool review, a case where both models call the same tool also lists the
    arguments whose values changed. Values are copied only with ``show_values``.
    """
    tools = isinstance(spec, dict) and "decision" in spec
    allowed = ({"job", "decision", "cases", "high_risk", "ignore_arguments"} if tools
               else {"job", "field", "routes", "proposed_routes", "cases"})
    if not isinstance(spec, dict) or set(spec) - allowed:
        raise ValueError('expected a review object with job and cases, plus either "decision": "tool" '
                         "(and optional high_risk and ignore_arguments) or field, routes and optional proposed_routes")
    job = _token(spec.get("job"), "job")
    field, routes, proposed = None, {}, {}
    risky: set[str] = set()
    ignore: set[str] = set()
    if tools:
        if spec["decision"] != "tool":
            raise ValueError('decision must be "tool"')
        risky = _names(spec.get("high_risk", []), "high_risk")
        ignore = _names(spec.get("ignore_arguments", []), "ignore_arguments")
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
        changes: list[dict[str, Any]] = []
        if tools:
            (current, old_args), (combined, new_args) = (_tool_decision(calls, case) for calls in pairs[key])
            output_only, rules_only = combined, current
            tool = _tool_name(combined)
            if tool == _tool_name(current) and old_args is not None and new_args is not None:
                changes = _changes(old_args, new_args, tool, ignore, show_values)
        else:
            old, new = (_label(output, field, key) for output in pairs[key])
            if any(label not in table for table in (routes, proposed) for label in (old, new)):
                raise ValueError(f"{key} has an unmapped label. Define both labels in each routing table.")
            current, output_only, rules_only, combined = routes[old], routes[new], proposed[old], proposed[new]
        if current == expected:
            status = "kept" if combined == expected else "regression"
        else:
            status = "fix" if combined == expected else "unresolved"
        if status == "kept" and changes:
            status = "changed"
        row = {
            "id": key, "expected": expected, "current": current, "output_only": output_only,
            "rules_only": rules_only, "combined": combined, "status": status,
            "fails_with": _diagnose(output_only, rules_only, expected) if status == "regression" else None,
        }
        if tools:
            row["changed_arguments"] = changes
            row["high_risk"] = _tool_name(combined) in risky
        rows.append(row)
    # Only a tool review can see changed arguments, so a routing report keeps its four counts.
    counts = {name: sum(row["status"] == name for row in rows) for name in STATUSES if tools or name != "changed"}
    same = counts["kept"] + counts.get("changed", 0)
    risky_changes = sum(row["status"] == "changed" and row["high_risk"] for row in rows)
    doc = {
        "schema": SCHEMA, "job": job, "decision": "tool" if tools else "route", "field": field, "cases": rows, "counts": counts,
        "current_correct": same + counts["regression"],
        "proposed_correct": same + counts["fix"],
        "gate": "BLOCK" if counts["regression"] or counts["unresolved"] or risky_changes else "PASS",
    }
    if tools:
        doc.update(high_risk=sorted(risky), values_shown=show_values)
    return doc


def without_values(doc: dict[str, Any]) -> dict[str, Any]:
    """The report with every argument value taken out, for anything saved outside the terminal."""
    if not doc.get("values_shown"):
        return doc
    rows = [dict(row, changed_arguments=[{"name": c["name"], "change": c["change"]} for c in row["changed_arguments"]])
            for row in doc["cases"]]
    return dict(doc, cases=rows, values_shown=False)


def _value(value: Any) -> str:
    text = json.dumps(value, sort_keys=True)   # escapes line breaks and control characters
    return text if len(text) <= 120 else text[:117] + "..."


def _change_words(changes: list[dict[str, Any]]) -> str:
    return ", ".join(f'{c["name"]} {c["change"]}' for c in changes)


def render(doc: dict[str, Any]) -> str:
    n = len(doc["cases"])
    lines = [
        f'{doc["gate"]}   {doc["job"]}   {n} reviewed cases',
        f'Current {doc["current_correct"]}/{n} correct    Proposed {doc["proposed_correct"]}/{n} correct',
        "",
    ]
    for row in doc["cases"]:
        changes = row.get("changed_arguments") or []
        if row["status"] == "kept":
            continue
        if row["status"] == "changed":
            note = "  (high-risk tool, so this blocks)" if row["high_risk"] else ""
            lines.append(f'{row["id"]}  CHANGED  {row["combined"]}: {_change_words(changes)}{note}')
        else:
            lines.append(f'{row["id"]}  {row["status"].upper()}  {row["current"]} -> {row["combined"]}'
                         f'  (expected {row["expected"]})')
            if changes:
                lines.append(f"  Arguments: {_change_words(changes)}")
        if doc.get("values_shown"):
            for c in changes:
                old = _value(c["current"]) if "current" in c else "(missing)"
                new = _value(c["candidate"]) if "candidate" in c else "(missing)"
                lines.append(f'  {c["name"]}: {old} -> {new}')
        if row["fails_with"] and doc["decision"] == "route":
            lines.append(f'  New output alone: {row["output_only"]}    New rules alone: {row["rules_only"]}')
            lines.append("  " + {
                "combination": "Only the combination fails.",
                "output": "The new output alone also fails.",
                "rules": "The new rules alone also fail.",
                "either": "Either change alone also fails.",
            }[row["fails_with"]])
    lines.append("    ".join(f"{v} {k}" for k, v in doc["counts"].items()))
    if doc["counts"].get("changed"):
        lines.append("CHANGED: same tool, different argument values. Only high_risk tools block.")
    if any(r.get("changed_arguments") for r in doc["cases"]) and not doc.get("values_shown"):
        lines.append("Values are hidden. Add --show-values to print them.")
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
    parser.add_argument("--show-values", action="store_true",
                        help="print the old and new value of each changed argument (hidden by default; "
                             "they can hold customer data)")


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
        doc = review(spec, candidate=args.candidate, root=args.dir.expanduser() if args.dir else None,
                     show_values=args.show_values)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, IndexError) as exc:
        # Never put a captured answer, prompt, or arbitrary file content in a log.
        message = str(exc) if type(exc) is ValueError else "check file access and JSON in the review and saved answers"
        print(f"throttle impact: {message}", file=sys.stderr)
        return 2
    doc["demo"] = args.demo
    # The desktop app never receives argument values, even with --show-values.
    args.app = {"result": without_values(doc), "source": args.file.name if args.file else None}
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
