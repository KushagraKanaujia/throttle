"""``throttle contract``: does your model answer in the same shape as the API?

Code that reads a model's answer depends on its shape, not its wording: the
JSON fields it reads, their types, the tools it calls and their arguments.
A cheaper model that writes good prose but drops a field breaks the app.

This module infers that shape, the *output contract*, from answers:

* **Baseline**: the API's captured answers (``Exchange``, served by the API).
* **Candidate**: the candidate's shadow answers on the same items.

and diffs the two. What it records per group of answers:

* **Shape** of each answer: ``text``, ``json`` (an object or array, a bare
  ``json`` or one inside a ```` ``` ```` fence) or ``tool_calls``.
* **JSON fields** as dotted paths (``customer.email``, ``items[].sku``; the
  root is ``$``), the JSON types seen at each, and whether it is *required*:
  present every time its parent object was present.
* **Tool calls**: tool names, argument paths and types (same rules), whether
  the answers call tools at all, and the most calls in one answer.

Breaking changes: a required field missing, a type the API never sent (an
integer where the API sent numbers is fine), a different shape (text vs
JSON vs tool calls, fenced vs bare JSON, parallel calls where the API made
one), a tool the API called that the candidate never calls, a tool argument
missing or of another type, a tool the request did not declare. New optional
fields and new declared tools are reported but only break with ``--strict``.

Everything is deterministic and offline: it reads ``capture/`` and
``shadow/`` and never calls a model.

Exit codes: 0 compatible, 6 breaking, 2 usage error or nothing to compare.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import records
from ..evalcompare import parse_json_answer

SCHEMA = "throttle.own.contract/1"
DIFF_SCHEMA = "throttle.own.contract-diff/1"
CHECK_SCHEMA = "throttle.own.contract-check/1"
EXIT_OK, EXIT_USAGE, EXIT_BREAKING = 0, 2, 6

TEXT, JSON, TOOL_CALLS, MIXED = "text", "json", "tool_calls", "mixed"
SHAPES = (TEXT, JSON, TOOL_CALLS)
ROOT = "$"

MISSING_FIELD = "missing_field"
NEW_FIELD = "new_field"
TYPE_CHANGED = "type_changed"
TOOL_MISSING = "tool_missing"
TOOL_ADDED = "tool_added"
TOOL_ARG_CHANGED = "tool_arg_changed"
SHAPE_CHANGED = "shape_changed"
CHANGE_KINDS = (MISSING_FIELD, NEW_FIELD, TYPE_CHANGED, TOOL_MISSING, TOOL_ADDED, TOOL_ARG_CHANGED, SHAPE_CHANGED)

# Fewer baseline answers than this and "required" means little; the output says so.
LOW_N = 5
NO_JOB = "(no job)"


# ---------------------------------------------------------------------------
# Field statistics
# ---------------------------------------------------------------------------


def json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "integer" if value.is_integer() else "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


@dataclass
class FieldStat:
    """One path: the types seen, how often it was present (``seen``), how
    often its parent object was present (``of``) and how often the value
    itself was an object (``objects``, the ``of`` of its children)."""

    parent: str | None
    types: set[str] = field(default_factory=set)
    seen: int = 0
    of: int = 0
    objects: int = 0
    path_is_item: bool = False     # an array element path (``items[]``): types only

    @property
    def required(self) -> bool:
        return not self.path_is_item and self.of > 0 and self.seen >= self.of

    def to_json(self) -> dict[str, Any]:
        return {"types": sorted(self.types), "required": self.required, "seen": self.seen, "of": self.of,
                "objects": self.objects, "parent": self.parent}

    @classmethod
    def from_json(cls, path: str, data: Mapping[str, Any]) -> "FieldStat":
        return cls(parent=data.get("parent"), types=set(data.get("types") or []), seen=int(data.get("seen") or 0),
                   of=int(data.get("of") or 0), objects=int(data.get("objects") or 0),
                   path_is_item=path.endswith("[]"))


def _key(name: str) -> str:
    """A dict key as a path segment; keys that would be ambiguous are quoted."""
    if not name or any(ch in name for ch in ".[]\"") or name == ROOT:
        return json.dumps(name)
    return name


class _Tree:
    """Collects FieldStats for every value walked into it."""

    def __init__(self) -> None:
        self.stats: dict[str, FieldStat] = {}

    def add(self, value: Any) -> None:
        self._visit(ROOT, None, value, item=False)

    def _stat(self, path: str, parent: str | None, item: bool) -> FieldStat:
        stat = self.stats.get(path)
        if stat is None:
            stat = self.stats[path] = FieldStat(parent=parent, path_is_item=item)
        return stat

    def _visit(self, path: str, parent: str | None, value: Any, *, item: bool) -> None:
        stat = self._stat(path, parent, item)
        stat.seen += 1
        stat.types.add(json_type(value))
        if isinstance(value, dict):
            stat.objects += 1
            for name, child in value.items():
                key = _key(str(name))
                self._visit(key if path == ROOT else f"{path}.{key}", path, child, item=False)
        elif isinstance(value, list):
            child_path = "[]" if path == ROOT else f"{path}[]"
            for child in value:
                self._visit(child_path, path, child, item=True)

    def finish(self) -> dict[str, FieldStat]:
        for path, stat in self.stats.items():
            if path == ROOT:
                stat.of = stat.seen
            elif stat.path_is_item:
                stat.of = 0
            else:
                parent = self.stats.get(stat.parent or ROOT)
                stat.of = parent.objects if parent else 0
        return self.stats


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------


@dataclass
class Contract:
    n: int = 0
    excluded: int = 0
    shapes: dict[str, int] = field(default_factory=dict)
    fenced: int = 0
    fields: dict[str, FieldStat] = field(default_factory=dict)
    tools: dict[str, dict[str, FieldStat]] = field(default_factory=dict)
    tool_calls: dict[str, int] = field(default_factory=dict)     # name -> calls
    invalid_arguments: dict[str, int] = field(default_factory=dict)
    samples_with_calls: int = 0
    max_parallel: int = 0
    declared: list[str] | None = None

    @property
    def kind(self) -> str:
        present = [s for s in SHAPES if self.shapes.get(s)]
        if not present:
            return TEXT
        return present[0] if len(present) == 1 else MIXED

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA, "kind": self.kind, "n": self.n, "excluded": self.excluded,
            "shapes": {k: v for k, v in sorted(self.shapes.items()) if v}, "fenced": self.fenced,
            "fields": {p: s.to_json() for p, s in sorted(self.fields.items())},
            "tools": {name: {p: s.to_json() for p, s in sorted(args.items())} for name, args in sorted(self.tools.items())},
            "tool_use": {
                "samples_with_calls": self.samples_with_calls, "max_parallel": self.max_parallel,
                "calls": dict(sorted(self.tool_calls.items())),
                "invalid_arguments": dict(sorted(self.invalid_arguments.items())),
                "declared": sorted(self.declared) if self.declared is not None else None,
            },
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Contract":
        use = data.get("tool_use") or {}
        declared = use.get("declared")
        return cls(
            n=int(data.get("n") or 0), excluded=int(data.get("excluded") or 0),
            shapes={k: int(v) for k, v in (data.get("shapes") or {}).items()}, fenced=int(data.get("fenced") or 0),
            fields={p: FieldStat.from_json(p, s) for p, s in (data.get("fields") or {}).items()},
            tools={name: {p: FieldStat.from_json(p, s) for p, s in args.items()}
                   for name, args in (data.get("tools") or {}).items()},
            tool_calls={k: int(v) for k, v in (use.get("calls") or {}).items()},
            invalid_arguments={k: int(v) for k, v in (use.get("invalid_arguments") or {}).items()},
            samples_with_calls=int(use.get("samples_with_calls") or 0), max_parallel=int(use.get("max_parallel") or 0),
            declared=list(declared) if declared is not None else None,
        )


@dataclass
class _Sample:
    text: str | None
    calls: list[dict[str, Any]]
    declared: set[str] | None


def _declared_names(tools: Sequence[Mapping[str, Any]]) -> set[str]:
    names: set[str] = set()
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool.get("function"), Mapping) else tool
        name = function.get("name") if isinstance(function, Mapping) else None
        if isinstance(name, str):
            names.add(name)
    return names


def _sample(output: Any) -> _Sample | None:
    """One answer as text + calls; None when it is a failed answer."""
    if isinstance(output, _Sample):
        return output
    if isinstance(output, records.Normalized):
        return _Sample(output.output_text, list(output.output_tool_calls), _declared_names(output.tools))
    if isinstance(output, Mapping):
        text = output.get("output_text")
        calls = output.get("tool_calls", output.get("output_tool_calls")) or []
        failed = output.get("error") or not 200 <= int(output.get("status") or 200) < 300
        if failed or (text is None and not calls):
            return None
        return _Sample(text, list(calls), None)
    ok = getattr(output, "ok", True)
    if not ok:
        return None
    calls = getattr(output, "tool_calls", None)
    if calls is None:
        calls = getattr(output, "output_tool_calls", None) or []
    return _Sample(getattr(output, "output_text", None), list(calls), None)


def _shape(sample: _Sample) -> tuple[str, Any, bool]:
    """(shape, parsed JSON value or None, fenced)."""
    if sample.calls:
        return TOOL_CALLS, None, False
    text = (sample.text or "").strip()
    if text[:1] in "{[`":
        ok, value = parse_json_answer(text)
        if ok and isinstance(value, (dict, list)):
            return JSON, value, text.startswith("```")
    return TEXT, None, False


def _args(raw: Any) -> tuple[bool, Any]:
    if isinstance(raw, Mapping):
        return True, dict(raw)
    if not isinstance(raw, str):
        return False, None
    try:
        value = json.loads(raw) if raw.strip() else {}
    except ValueError:
        return False, None
    return isinstance(value, dict), value


def infer_contract(outputs: Iterable[Any]) -> Contract:
    """The output contract of a set of answers: ``records.Normalized`` views
    of captured exchanges (their API answer), ``ShadowResult``s, or mappings
    with ``output_text`` / ``tool_calls``. Failed answers are excluded and
    counted."""
    contract = Contract()
    fields = _Tree()
    trees: dict[str, _Tree] = defaultdict(_Tree)
    shapes: Counter[str] = Counter()
    calls: Counter[str] = Counter()
    invalid: Counter[str] = Counter()
    declared: set[str] | None = None
    for output in outputs:
        sample = _sample(output)
        if sample is None:
            contract.excluded += 1
            continue
        contract.n += 1
        if sample.declared is not None and sample.declared:
            declared = (declared or set()) | sample.declared
        shape, value, fenced = _shape(sample)
        shapes[shape] += 1
        if shape == JSON:
            fields.add(value)
            contract.fenced += int(fenced)
        if sample.calls:
            contract.samples_with_calls += 1
            contract.max_parallel = max(contract.max_parallel, len(sample.calls))
        for call in sample.calls:
            name = str(call.get("name") or "")
            calls[name] += 1
            ok, args = _args(call.get("arguments"))
            if ok:
                trees[name].add(args)
            else:
                invalid[name] += 1
                trees[name]  # the tool exists even when its arguments are broken
    contract.shapes = dict(shapes)
    contract.fields = fields.finish()
    contract.tools = {name: tree.finish() for name, tree in trees.items()}
    contract.tool_calls = dict(calls)
    contract.invalid_arguments = dict(invalid)
    contract.declared = sorted(declared) if declared is not None else None
    return contract


# ---------------------------------------------------------------------------
# Diff
# ---------------------------------------------------------------------------


@dataclass
class Change:
    path: str
    kind: str
    before: Any
    after: Any
    breaking: bool = True
    detail: str = ""

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "kind": self.kind, "before": self.before, "after": self.after,
                "breaking": self.breaking, "detail": self.detail}


@dataclass
class ContractDiff:
    changes: list[Change]
    strict: bool = False

    @property
    def breaking(self) -> list[Change]:
        return [c for c in self.changes if c.breaking]

    @property
    def compatible(self) -> bool:
        return not self.breaking

    def to_json(self) -> dict[str, Any]:
        return {"schema": DIFF_SCHEMA, "compatible": self.compatible, "strict": self.strict,
                "breaking": [c.to_json() for c in self.breaking],
                "changes": [c.to_json() for c in self.changes]}


def _compatible_types(before: set[str], after: set[str]) -> set[str]:
    """Types in ``after`` the baseline never had (an integer where the
    baseline had numbers is fine)."""
    allowed = set(before)
    if "number" in allowed:
        allowed.add("integer")
    return after - allowed


def _under(path: str, prefixes: Sequence[str]) -> bool:
    return any(path == p or path.startswith(p + ".") or path.startswith(p + "[]") for p in prefixes)


def _diff_tree(before: Mapping[str, FieldStat], after: Mapping[str, FieldStat], *, label: str, strict: bool,
               missing_kind: str, type_kind: str, new_kind: str, prefix: str = "") -> list[Change]:
    out: list[Change] = []
    skip: list[str] = []
    for path in sorted(before, key=lambda p: (p.count(".") + p.count("[]"), p)):
        if path == ROOT and prefix:
            continue
        if _under(path, skip):
            continue
        b = before[path]
        a = after.get(path)
        name = f"{prefix}{path}"
        if not b.path_is_item and b.required:
            parent = after.get(b.parent or ROOT) if path != ROOT else None
            parent_objects = parent.objects if parent else 0
            seen = a.seen if a else 0
            if path != ROOT and parent_objects > 0 and seen < parent_objects:
                out.append(Change(name, missing_kind, f"in {b.seen} of {b.of}", f"in {seen} of {parent_objects}",
                                  detail=f"{label} always sent {name}; the candidate left it out "
                                         f"{parent_objects - seen} time{'s' if parent_objects - seen != 1 else ''}"))
                skip.append(path)
                continue
        if a is not None:
            extra = _compatible_types(b.types, a.types)
            if extra:
                out.append(Change(name, type_kind, sorted(b.types), sorted(a.types),
                                  detail=f"{name} was {'/'.join(sorted(b.types))}; the candidate also sent "
                                         f"{'/'.join(sorted(extra))}"))
                skip.append(path)
    new_skip: list[str] = []
    for path in sorted(after, key=lambda p: (p.count(".") + p.count("[]"), p)):
        if path in before or _under(path, skip) or _under(path, new_skip):
            continue
        a = after[path]
        if a.parent is not None and a.parent not in before:
            continue
        new_skip.append(path)
        name = f"{prefix}{path}"
        out.append(Change(name, new_kind, None, sorted(a.types), breaking=strict,
                          detail=f"new {'field' if new_kind == NEW_FIELD else 'argument'} {name}"
                                 + ("" if strict else " (not breaking; --strict makes it breaking)")))
    return out


def diff_contract(baseline: Contract, candidate: Contract, *, strict: bool = False) -> ContractDiff:
    """What the candidate's answers change against the baseline's contract.
    An empty side (no answers) gives no changes."""
    changes: list[Change] = []
    if baseline.n == 0 or candidate.n == 0:
        return ContractDiff(changes, strict)
    base_shapes = {s for s, n in baseline.shapes.items() if n}
    new_shapes = sorted(s for s, n in candidate.shapes.items() if n and s not in base_shapes)
    if new_shapes:
        count = sum(candidate.shapes[s] for s in new_shapes)
        changes.append(Change(ROOT, SHAPE_CHANGED, baseline.kind, candidate.kind,
                              detail=f"the API answered with {baseline.kind}; the candidate answered with "
                                     f"{' / '.join(new_shapes)} on {count} of {candidate.n}"))
    if baseline.shapes.get(JSON) and candidate.shapes.get(JSON) and baseline.fenced == 0 and candidate.fenced:
        changes.append(Change(ROOT, SHAPE_CHANGED, "bare JSON", "JSON inside a ``` fence",
                              detail=f"the candidate wrapped its JSON in a Markdown fence on {candidate.fenced} "
                                     f"of {candidate.shapes[JSON]}; code that calls json.loads on the answer fails"))
    if baseline.shapes.get(JSON) and candidate.shapes.get(JSON):
        changes += _diff_tree(baseline.fields, candidate.fields, label="the API", strict=strict,
                              missing_kind=MISSING_FIELD, type_kind=TYPE_CHANGED, new_kind=NEW_FIELD)
    if baseline.samples_with_calls and candidate.samples_with_calls:
        if baseline.max_parallel <= 1 < candidate.max_parallel:
            changes.append(Change("tool_calls", SHAPE_CHANGED, baseline.max_parallel, candidate.max_parallel,
                                  detail=f"the API made one tool call per answer; the candidate made up to "
                                         f"{candidate.max_parallel} at once"))
        for name in sorted(baseline.tool_calls):
            if name not in candidate.tool_calls:
                changes.append(Change(name, TOOL_MISSING, baseline.tool_calls[name], 0,
                                      detail=f"the API called {name} {baseline.tool_calls[name]} times; "
                                             f"the candidate never did"))
                continue
            if candidate.invalid_arguments.get(name):
                bad = candidate.invalid_arguments[name]
                changes.append(Change(f"{name}:{ROOT}", TOOL_ARG_CHANGED, "JSON object", "not a JSON object",
                                      detail=f"{name} arguments were not a JSON object {bad} time{'s' if bad != 1 else ''}"))
            changes += _diff_tree(baseline.tools.get(name, {}), candidate.tools.get(name, {}), label="the API",
                                  strict=strict, missing_kind=TOOL_ARG_CHANGED, type_kind=TOOL_ARG_CHANGED,
                                  new_kind=TOOL_ARG_CHANGED, prefix=f"{name}:")
    if candidate.samples_with_calls:
        for name in sorted(candidate.tool_calls):
            if name in baseline.tool_calls:
                continue
            undeclared = baseline.declared is not None and name not in baseline.declared
            changes.append(Change(name, TOOL_ADDED, None, candidate.tool_calls[name], breaking=strict or undeclared,
                                  detail=(f"the candidate called {name}, which the request never offered"
                                          if undeclared else f"the candidate called {name}, which the API never did")))
    return ContractDiff(changes, strict)


def contract_check(norm: records.Normalized | None, output_text: str | None, tool_calls: Sequence[Mapping[str, Any]],
                   baseline: Contract) -> bool | None:
    """Does one answer keep the baseline's contract? None when there is no
    baseline to check against. A single answer never calls every tool the
    API used across many items, so a missing tool is not a failure here; a
    tool the request did not declare is."""
    if baseline.n == 0:
        return None
    item = infer_contract([_Sample(output_text, list(tool_calls or []), None)])
    if item.n == 0:
        return False
    diff = diff_contract(baseline, item)
    if any(c.kind != TOOL_MISSING for c in diff.breaking):
        return False
    if norm is not None and norm.tools and tool_calls:
        declared = _declared_names(norm.tools)
        if any(c.get("name") not in declared for c in tool_calls):
            return False
    return True


# ---------------------------------------------------------------------------
# Pairing captured answers with shadow answers
# ---------------------------------------------------------------------------


@dataclass
class Item:
    exchange: records.Exchange
    norm: records.Normalized
    shadow: records.ShadowResult | None
    workload: str


def _latest(results: Iterable[records.ShadowResult]) -> dict[str, records.ShadowResult]:
    from .evaluate import pick_shadow

    grouped: dict[str, list[records.ShadowResult]] = defaultdict(list)
    for result in results:
        grouped[result.exchange_id].append(result)
    out = {}
    for exchange_id, found in grouped.items():
        pick = pick_shadow(found)
        if pick is not None:
            out[exchange_id] = pick
    return out


def baseline_ok(exchange: records.Exchange) -> bool:
    """An API answer with its body: the only kind that defines the contract."""
    return exchange.ok and exchange.has_bodies and exchange.served_by == records.SERVED_API


def pair_items(exchanges: Iterable[records.Exchange], shadows: Mapping[str, records.ShadowResult],
               classify: Any = None) -> list[Item]:
    from .shadow import resolve_classifier, workload_type

    classifier = resolve_classifier(classify)
    out = []
    for exchange in exchanges:
        if not baseline_ok(exchange) or exchange.id not in shadows:
            continue
        norm = records.normalize(exchange)
        kind = exchange.workload_type or workload_type(exchange, norm, classifier)
        out.append(Item(exchange, norm, shadows[exchange.id], kind))
    return out


def check_items(items: Sequence[Item], *, strict: bool = False) -> dict[str, Any]:
    """Contract result for one group of paired items: baseline and candidate
    contracts over the items where both answered, the diff and how many
    single answers break the baseline's contract."""
    good = [i for i in items if i.shadow is not None and i.shadow.ok]
    failed = len(items) - len(good)
    baseline = infer_contract(i.norm for i in good)
    candidate = infer_contract(i.shadow for i in good)  # type: ignore[misc]
    diff = diff_contract(baseline, candidate, strict=strict)
    failing = 0
    for item in good:
        ok = contract_check(item.norm, item.shadow.output_text, item.shadow.tool_calls, baseline)  # type: ignore[union-attr]
        failing += int(ok is False)
    status = "no_data" if not good else ("breaking" if diff.breaking else "compatible")
    return {
        "status": status, "n": len(good), "candidate_failed": failed, "low_n": 0 < len(good) < LOW_N,
        "items_failing": failing, "baseline": baseline.to_json(), "candidate": candidate.to_json(),
        "diff": diff.to_json(),
    }


def check_exchanges(root: Path | None, exchanges: Iterable[records.Exchange], candidate: str, *,
                    strict: bool = False) -> dict[str, Any]:
    """One group's contract result for ``candidate`` on these captured
    exchanges (pr-check uses this per job)."""
    shadows = _latest(records.iter_shadow(candidate, root))
    items = pair_items(exchanges, shadows, classify=lambda e, n: "all")
    return check_items(items, strict=strict)


def run_contract(root: Path | None, candidate: str, *, job: str | None = None, workload: str | None = None,
                 strict: bool = False, classify: Any = None) -> dict[str, Any]:
    now = records.utc_now_iso()
    shadows = _latest(records.iter_shadow(candidate, root))
    items = pair_items(records.iter_exchanges(root), shadows, classify=classify)
    if job is not None:
        items = [i for i in items if i.exchange.job == job]
    if workload is not None:
        items = [i for i in items if i.workload == workload]
    by_job: dict[str, list[Item]] = defaultdict(list)
    by_type: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        by_job[item.exchange.job or NO_JOB].append(item)
        by_type[item.workload].append(item)
    groups = {
        "job": {name: check_items(group, strict=strict) for name, group in sorted(by_job.items())},
        "type": {name: check_items(group, strict=strict) for name, group in sorted(by_type.items())},
    }
    breaking = any(g["status"] == "breaking" for side in groups.values() for g in side.values())
    return {
        "schema": CHECK_SCHEMA, "ts": now, "generated_at": now, "candidate": candidate, "strict": strict,
        "filters": {"job": job, "type": workload}, "items": len(items),
        "shadow_answers": len(shadows), "breaking": breaking, "groups": groups,
    }


# ---------------------------------------------------------------------------
# Text output
# ---------------------------------------------------------------------------


def describe(change: Mapping[str, Any]) -> str:
    kind = change["kind"]
    words = {
        MISSING_FIELD: "missing field", NEW_FIELD: "new field", TYPE_CHANGED: "type changed",
        TOOL_MISSING: "tool never called", TOOL_ADDED: "new tool", TOOL_ARG_CHANGED: "tool argument changed",
        SHAPE_CHANGED: "shape changed",
    }[kind]
    if change["path"] == ROOT:
        return f"{words} ({change['detail']})"
    return f"{words}: {change['path']} ({change['detail']})"


def _missing_evidence(doc: Mapping[str, Any]) -> bool:
    """Calls without a job share one group, so a type can be empty while its job is not."""
    return any(g["status"] == "no_data" for side in doc["groups"].values() for g in side.values())


def render_text(doc: Mapping[str, Any]) -> str:
    lines = [f"Output contract: {doc['candidate']} vs the API's answers on the same {doc['items']} items"
             + (" (strict)" if doc["strict"] else ""), ""]
    for side, title in (("job", "Job"), ("type", "Type")):
        for name, group in doc["groups"][side].items():
            base, cand = group["baseline"], group["candidate"]
            status = {"breaking": "BREAKING", "compatible": "COMPATIBLE", "no_data": "NO DATA"}[group["status"]]
            head = (f"{title} {name}: {status}. {group['n']} items, API {base['kind']}, candidate {cand['kind']}")
            if group["candidate_failed"]:
                head += f", {group['candidate_failed']} candidate errors left out"
            lines.append(head + ".")
            if group["low_n"]:
                lines.append(f"  Few items (under {LOW_N}): a field the API sent every time may still be optional.")
            if group["items_failing"]:
                lines.append(f"  {group['items_failing']} of {group['n']} answers break the API's contract on their own.")
            for change in group["diff"]["changes"]:
                lines.append(("  BREAKS " if change["breaking"] else "  note   ") + describe(change))
        lines.append("")
    n_break = sum(1 for side in doc["groups"].values() for g in side.values() if g["status"] == "breaking")
    if doc["breaking"]:
        lines.append(f"Result: BREAKING in {n_break} group{'s' if n_break != 1 else ''}. Exit {EXIT_BREAKING}.")
    elif _missing_evidence(doc):
        lines.append(f"Result: NO DATA for at least one job or type. Exit {EXIT_USAGE}.")
    else:
        lines.append(f"Result: COMPATIBLE. Exit {EXIT_OK}.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "contract",
        help="check that your model answers in the same shape as the API (JSON fields, types, tool calls)",
        description=(
            "Infer the output contract of the API's captured answers (JSON fields and types, required fields, "
            "tool calls and their arguments) and of your model's shadow answers on the same items, per job and "
            "per workload type, and list what breaks. Reads only. Exit 0 compatible, 6 breaking, 2 no data."
        ),
    )
    parser.add_argument("--candidate", required=True, help="your model's label from `throttle shadow`")
    parser.add_argument("--job", default=None, help="only this job (X-Throttle-Job / `throttle jobs` id)")
    parser.add_argument("--type", dest="workload", default=None, help="only this workload type, e.g. extraction")
    parser.add_argument("--strict", action="store_true", help="new optional fields and new tools also break")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    parser.add_argument("--dir", type=Path, default=None, help="data directory (default ~/.throttle/own)")
    parser.add_argument("--out", type=Path, default=None, metavar="PATH",
                        help="save the result document here instead of <dir>/results/contract/")
    parser.add_argument("--no-save", action="store_true", help="do not save the result document")


def results_dir(root: Path) -> Path:
    return root / "results" / "contract"


def save_result(root: Path, doc: Mapping[str, Any], out: Path | None = None) -> Path:
    """Write the result document (mode 0600): ``out``, else
    ``<root>/results/contract/<UTC YYYYmmddTHHMMSSZ>-<candidate slug>.json``."""
    if out is None:
        stamp = records.parse_iso(doc["ts"]).strftime("%Y%m%dT%H%M%SZ")
        out = results_dir(root) / f"{stamp}-{records.slug(str(doc['candidate']))}.json"
    out = out.expanduser()
    records.ensure_private_dir(out.parent)
    records.write_private_text(out, json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return out


def handle(args: argparse.Namespace, *, classify: Any = None) -> int:
    root = args.dir.expanduser() if args.dir else records.default_root()
    doc = run_contract(root, args.candidate, job=args.job, workload=args.workload, strict=args.strict,
                       classify=classify)
    if not doc["shadow_answers"]:
        print(f"throttle contract: no shadow answers for {args.candidate!r} in {root}. "
              "Run `throttle shadow --label ...` first.", file=sys.stderr)
        return EXIT_USAGE
    if not doc["items"]:
        scope = " ".join(f"--{k} {v}" for k, v in doc["filters"].items() if v)
        print(f"throttle contract: no captured API answers paired with {args.candidate!r}'s answers"
              + (f" for {scope}" if scope else "") + ".", file=sys.stderr)
        return EXIT_USAGE
    if args.json:
        print(json.dumps(doc, indent=2, sort_keys=True))
    else:
        print(render_text(doc))
    if not args.no_save:
        try:
            path = save_result(root, doc, args.out)
        except OSError as exc:
            print(f"throttle contract: could not save the result: {exc}", file=sys.stderr)
        else:
            print(f"saved: {path}", file=sys.stderr)
    if doc["breaking"]:
        return EXIT_BREAKING
    if _missing_evidence(doc):
        print("throttle contract: at least one paired job or type has no successful candidate answer.", file=sys.stderr)
        return EXIT_USAGE
    return EXIT_OK
