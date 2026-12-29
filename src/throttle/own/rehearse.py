"""``throttle rehearse``: try a rule on what your agent already did, before the rule goes live.

Give it a log of the actions an AI agent took (each tool call, with its time,
arguments and optional amount) and one or more rules. It replays the log and
reports which actions each rule would have stopped or sent to a person, and
how much money those actions moved. Nothing is executed and no model is called.

Reports name tools, rules, action IDs, times and amounts. Argument values,
request text and customer IDs stay out unless ``--show-values`` is given.
See docs/rehearse.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from . import impact
from .rehearse_rules import RuleError, matches, read

DEMO = Path(__file__).with_name("rehearse_demo.json")
DEMO_RULES = (
    "refunds over $200 need a human",
    "block cancellations when the customer says keep",
    "refund_order per customer per day > 3 -> block",
)
DEMO_NOTES = {"2026-12-03": "Delivery outage", "2026-11-26": "Thanksgiving"}
HTML_DEFAULT = "throttle-rehearse.html"
SCHEMA = "throttle.rehearse/1"
AMOUNT_ARGS = ("amount", "refund_amount")
KNOWN = {"id", "time", "tool", "arguments", "agent", "request", "amount", "currency", "customer", "outcome"}
MAX_ACTIONS = 200_000
MAX_TEXT = 20_000
MAX_RULES = 50
EXAMPLES = 3
_CURRENCY = re.compile(r"[A-Za-z]{3}")
_SYMBOLS = {"USD": "$", "EUR": "\u20ac", "GBP": "\u00a3", "CAD": "CA$", "AUD": "A$", "JPY": "\u00a5", "INR": "\u20b9"}


# ---------------------------------------------------------------------------
# Reading the action log
# ---------------------------------------------------------------------------


def _where(n: int, line: int | None) -> str:
    return f"action {n} (line {line})" if line else f"action {n}"


def _records(text: str) -> list[tuple[Any, int | None]]:
    """The raw actions with their line numbers: a JSON array, {"actions": [...]}, or one object per line."""
    stripped = text.lstrip()
    if stripped.startswith("["):
        try:
            doc = impact._load(text)
        except (ValueError, RecursionError):
            raise ValueError("the action log is not valid JSON") from None
        if not isinstance(doc, list):
            raise ValueError('the action log must be a JSON array, {"actions": [...]}, or one JSON object per line')
        return [(item, None) for item in doc]
    if stripped.startswith('{"actions"'):
        try:
            doc = impact._load(text)
        except (ValueError, RecursionError):
            doc = None
        if isinstance(doc, dict) and set(doc) == {"actions"} and isinstance(doc["actions"], list):
            return [(item, None) for item in doc["actions"]]
    out = []
    for line, row in enumerate(text.splitlines(), start=1):
        if not row.strip():
            continue
        try:
            out.append((impact._load(row), line))
        except (ValueError, RecursionError):
            raise ValueError(f"line {line} is not valid JSON") from None
    return out


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        value = float(value)
    elif isinstance(value, str) and impact._NUMBER.fullmatch(value.strip()) and len(value) <= 40:
        value = float(value.strip())
    else:
        return None
    return value if math.isfinite(value) else None


def _short(value: Any, name: str, at: str, *, token: bool = False, limit: int = 200) -> str | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool) and name in ("id", "customer"):
        value = str(value)
    if not isinstance(value, str) or not value or len(value) > limit:
        raise ValueError(f"{at}: {name} must be text of 1 to {limit} characters")
    if token and not impact._TOKEN.fullmatch(value):
        raise ValueError(f"{at}: {name} must be a short name such as refund_order, without spaces")
    return value


def load(text: str, *, amount_args: Sequence[str] = AMOUNT_ARGS, currency: str | None = None) -> list[dict[str, Any]]:
    """Check every action and return them in time order. Raises ValueError naming the action and field.

    Each returned action has ``day`` (its date as written in the timestamp),
    ``hour`` and ``at`` (the moment, for ordering), next to the logged fields.
    """
    raw = _records(text)
    if not raw:
        raise ValueError("the action log is empty")
    if len(raw) > MAX_ACTIONS:
        raise ValueError(f"the action log has more than {MAX_ACTIONS:,} actions. Split it or use --days")
    seen: set[str] = set()
    out = []
    for n, (item, line) in enumerate(raw, start=1):
        at = _where(n, line)
        if not isinstance(item, dict):
            raise ValueError(f"{at} must be a JSON object")
        extra = sorted(set(item) - KNOWN)
        if extra:
            names = ", ".join(impact._arg_name(k) for k in extra[:3])
            raise ValueError(f"{at} has an unknown field: {names}. Put tool inputs in arguments. "
                             f"Allowed: {', '.join(sorted(KNOWN))}")
        for need in ("id", "time", "tool", "arguments"):
            if need not in item:
                raise ValueError(f"{at} needs {need}")
        key = _short(item["id"], "id", at)
        assert key is not None
        if key in seen:
            raise ValueError(f"{at} repeats the id of an earlier action")
        seen.add(key)
        stamp = item["time"]
        try:
            when = datetime.fromisoformat(stamp) if isinstance(stamp, str) and len(stamp) <= 40 else None
        except ValueError:
            when = None
        if when is None or when.tzinfo is None or "T" not in stamp.upper():
            raise ValueError(f"{at}: time must be ISO 8601 with a time zone, like 2026-11-03T14:05:00Z")
        args = impact._arguments(item["arguments"])
        if args is None:
            raise ValueError(f"{at}: arguments must be a JSON object, or a string holding one")
        amount = item.get("amount")
        if amount is not None:
            amount = _number(amount) if not isinstance(amount, str) else None
            if amount is None or amount < 0:
                raise ValueError(f"{at}: amount must be a number of 0 or more")
        else:
            for name in amount_args:
                got = _number(args.get(name))
                if got is not None and got >= 0:
                    amount = got
                    break
        cur = item.get("currency")
        if cur is not None and (not isinstance(cur, str) or not _CURRENCY.fullmatch(cur)):
            raise ValueError(f"{at}: currency must be a three-letter code such as USD")
        request = item.get("request")
        if request is not None and (not isinstance(request, str) or len(request) > MAX_TEXT):
            raise ValueError(f"{at}: request must be text of at most {MAX_TEXT:,} characters")
        out.append({
            "id": key, "time": stamp, "tool": _short(item["tool"], "tool", at, token=True),
            "arguments": args, "agent": _short(item.get("agent"), "agent", at, token=True),
            "request": request, "amount": amount, "currency": cur.upper() if cur else None,
            "customer": _short(item.get("customer"), "customer", at),
            "outcome": _short(item.get("outcome"), "outcome", at, token=True),
            "day": when.date().isoformat(), "hour": when.hour,
            "at": when.astimezone(timezone.utc), "order": n,
        })
    codes = {a["currency"] for a in out if a["currency"] and a["amount"] is not None}
    if currency:
        codes.add(currency.upper())
    if len(codes) > 1:
        raise ValueError(f"the log mixes currencies ({', '.join(sorted(codes))}). Rehearse one currency at a time")
    out.sort(key=lambda a: (a["at"], a["order"]))
    return out


def window(actions: list[dict[str, Any]], days: int | None) -> list[dict[str, Any]]:
    """Keep the last ``days`` calendar days, counting back from the newest action."""
    if not days:
        return actions
    last = max(date.fromisoformat(a["day"]) for a in actions)
    first = (last - timedelta(days=days - 1)).isoformat()
    return [a for a in actions if a["day"] >= first]


def read_rules(texts: Sequence[str], files: Sequence[Path]) -> list[str]:
    """Rules from --rule and --rules files: one per line, # starts a comment."""
    out = list(texts)
    for path in files:
        try:
            body = path.expanduser().read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            raise ValueError(f"could not read the rules file {path}") from None
        out += [line.strip() for line in body.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if len(out) > MAX_RULES:
        raise ValueError(f"rehearse at most {MAX_RULES} rules at a time")
    return out


# ---------------------------------------------------------------------------
# The rehearsal
# ---------------------------------------------------------------------------


def _cents(value: float) -> float:
    return round(value, 2) + 0.0   # + 0.0 turns -0.0 into 0.0


def _sha(text: str | bytes) -> str:
    return hashlib.sha256(text.encode("utf-8") if isinstance(text, str) else text).hexdigest()


def _examples(order: list[int], actions: list[dict[str, Any]]) -> list[int]:
    """The first few actions in ``order``, skipping repeats of a request already chosen when others exist."""
    picked, said = [], set()
    for i in order:
        text = " ".join(str(actions[i]["request"] or "").lower().split())
        if text and text in said:
            continue
        picked.append(i)
        said.add(text)
        if len(picked) == EXAMPLES:
            return picked
    return (picked + [i for i in order if i not in picked])[:EXAMPLES]


def rehearse(actions: list[dict[str, Any]], rule_texts: Sequence[str], *, show_values: bool = False,
             currency: str | None = None, source: dict[str, Any] | None = None,
             version: str = "", now: datetime | None = None) -> dict[str, Any]:
    """Replay the actions against the rules and return a ``throttle.rehearse/1`` report.

    Raises ValueError listing every rule that could not be read.
    """
    if not actions:
        raise ValueError("no actions in the chosen window")
    if not rule_texts:
        raise ValueError('give at least one rule, for example --rule "refund_order where amount > 200 -> human"')
    tools = sorted({a["tool"] for a in actions})
    rules, problems = [], []
    for n, text in enumerate(rule_texts, start=1):
        try:
            rules.append({"id": f"R{n}", **read(text, tools)})
        except RuleError as exc:
            problems.append(f"rule {n}: {exc}")
    if problems:
        raise ValueError("\n".join(problems))
    first, last = date.fromisoformat(actions[0]["day"]), date.fromisoformat(actions[0]["day"])
    for a in actions:
        d = date.fromisoformat(a["day"])
        first, last = min(first, d), max(last, d)
    days = [(first + timedelta(days=i)).isoformat() for i in range(max(1, (last - first).days + 1))]
    index = {d: i for i, d in enumerate(days)}
    hits = [matches(rule, actions) for rule in rules]
    decided: list[str | None] = []
    for i in range(len(actions)):
        effects = {rule["effect"] for rule, h in zip(rules, hits) if h[i]}
        decided.append(next((e for e in ("allow", "block", "human") if e in effects), None))

    def money(rows: Sequence[int]) -> float:
        return _cents(sum(actions[i]["amount"] or 0.0 for i in rows))

    report_rules = []
    for rule, h in zip(rules, hits):
        rows = [i for i, hit in enumerate(h) if hit]
        per_day = [0] * len(days)
        for i in rows:
            per_day[index[actions[i]["day"]]] += 1
        biggest = _examples(sorted(rows, key=lambda i: (-(actions[i]["amount"] or 0.0), i)), actions)
        report_rules.append({
            "id": rule["id"], "text": rule["text"], "english": rule["english"], "parsed": rule["parsed"],
            "effect": rule["effect"], "matched": len(rows), "amount": money(rows),
            "per_day": per_day, "per_tool": dict(Counter(actions[i]["tool"] for i in rows).most_common()),
            "examples": [actions[i]["id"] for i in biggest],
            "tools_in_log": rule["target"] == "any" or rule["target"].lower() in {t.lower() for t in tools},
        })
    overlap = []
    for x in range(len(rules)):
        for y in range(x + 1, len(rules)):
            both = sum(1 for a, b in zip(hits[x], hits[y]) if a and b)
            if both:
                overlap.append({"rules": [rules[x]["id"], rules[y]["id"]], "actions": both})
    by = {e: [i for i, d in enumerate(decided) if d == e] for e in ("block", "human", "allow")}
    day_rows = [{"date": d, "actions": 0, "blocked": 0, "human": 0, "amount_blocked": 0.0, "amount_human": 0.0}
                for d in days]
    for i, a in enumerate(actions):
        row = day_rows[index[a["day"]]]
        row["actions"] += 1
        if decided[i] == "block":
            row["blocked"] += 1
            row["amount_blocked"] = _cents(row["amount_blocked"] + (a["amount"] or 0.0))
        elif decided[i] == "human":
            row["human"] += 1
            row["amount_human"] = _cents(row["amount_human"] + (a["amount"] or 0.0))
    codes = {a["currency"] for a in actions if a["currency"]}
    matched = []
    for i, a in enumerate(actions):
        ids = [rule["id"] for rule, h in zip(rules, hits) if h[i]]
        if not ids:
            continue
        row = {"id": a["id"], "time": a["time"], "tool": a["tool"], "amount": a["amount"],
               "decision": decided[i], "rules": ids}
        if show_values:
            row.update(customer=a["customer"], request=a["request"], arguments=a["arguments"])
        matched.append(row)
    parsed = "\n".join(r["parsed"] for r in rules)
    return {
        "schema": SCHEMA, "throttle": version,
        "made": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "demo": False, "values_shown": show_values,
        "source": source or {"name": None, "sha256": None},
        "window": {"start": days[0], "end": days[-1], "days": len(days)},
        "currency": (currency or next(iter(codes), None) or "USD").upper(),
        "totals": {
            "actions": len(actions), "with_amount": sum(a["amount"] is not None for a in actions),
            "amount": money(range(len(actions))),
            "blocked": len(by["block"]), "human": len(by["human"]), "allowed": len(by["allow"]),
            "untouched": sum(d is None for d in decided),
            "amount_blocked": money(by["block"]), "amount_human": money(by["human"]),
            "at_stake": money(by["block"] + by["human"]),
        },
        "rules": report_rules, "rules_sha256": _sha(parsed), "overlap": overlap,
        "days": day_rows, "actions": matched,
    }


def app_result(doc: dict[str, Any]) -> dict[str, Any]:
    """What the desktop app keeps: counts, rule texts and amounts. Never values or action IDs."""
    rules = [{k: r[k] for k in ("id", "text", "parsed", "effect", "matched", "amount", "per_day")}
             for r in doc["rules"]]
    return {"schema": doc["schema"], "throttle": doc.get("throttle", ""), "demo": doc["demo"], "window": doc["window"], "currency": doc["currency"],
            "totals": doc["totals"], "rules": rules, "overlap": doc["overlap"],
            "days": [{k: d[k] for k in ("date", "actions", "blocked", "human")} for d in doc["days"]],
            "source": doc["source"], "rules_sha256": doc["rules_sha256"]}


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------


def money(value: float | None, currency: str, cents: bool = False) -> str:
    if value is None:
        return "-"
    symbol = _SYMBOLS.get(currency)
    number = f"{value:,.2f}" if cents or (0 < abs(value) < 100 and value != int(value)) else f"{value:,.0f}"
    return f"{symbol}{number}" if symbol else f"{number} {currency}"


def short_day(iso: str, year: bool = False) -> str:
    d = date.fromisoformat(iso)
    return f"{d:%b} {d.day}, {d.year}" if year else f"{d:%b} {d.day}"


def span(doc: dict[str, Any]) -> str:
    w = doc["window"]
    a, b = date.fromisoformat(w["start"]), date.fromisoformat(w["end"])
    left = short_day(w["start"], year=a.year != b.year)
    return f"{left} to {short_day(w['end'], year=True)}"


def _n(n: int, word: str, plural: str | None = None) -> str:
    return f"{n:,} {word if n == 1 else plural or word + 's'}"


def verdict(doc: dict[str, Any]) -> tuple[str, str]:
    """The headline sentence and the one after it, shared by the terminal and the page."""
    t = doc["totals"]
    n = len(doc["rules"])
    these = "This rule" if n == 1 else f"These {n} rules"
    period = f"in the last {doc['window']['days']} days" if doc["window"]["days"] > 1 else "on that day"
    stake = (f", with {money(t['at_stake'], doc['currency'])} at stake" if t["at_stake"] else "")
    if t["blocked"]:
        title = f"{these} would have stopped {t['blocked']:,} of {t['actions']:,} actions {period}"
        if t["human"]:
            title += f" and sent {t['human']:,} more to a person"
        title += stake + "."
    elif t["human"]:
        title = f"{these} would have sent {t['human']:,} of {t['actions']:,} actions {period} to a person{stake}."
    elif t["allowed"]:
        title = f"{these} would have let {t['allowed']:,} of {t['actions']:,} actions through and stopped none."
    else:
        title = f"{these} would not have touched any of the {t['actions']:,} actions {period}."
    rest = "Throttle replayed what the agent already did. Nothing was run, sent or changed."
    if t["allowed"] and (t["blocked"] or t["human"]):
        rest = (f"Allow rules let {_n(t['allowed'], 'action')} through before any block or review applied. "
                + rest)
    return title, rest


def render(doc: dict[str, Any], by_id: dict[str, dict[str, Any]] | None = None) -> str:
    """The plain-text report, at most 80 columns."""
    cur = doc["currency"]
    t = doc["totals"]
    title, rest = verdict(doc)
    lines = [f"REHEARSAL   {_n(len(doc['rules']), 'rule')}   {_n(t['actions'], 'action')}   {span(doc)}", ""]
    lines += _wrap(title) + _wrap(rest) + [""]
    said = {"block": "stopped", "human": "to a person", "allow": "let through"}
    requests = doc["values_shown"] or doc["demo"]
    for r in doc["rules"]:
        lines += _wrap(f"{r['id']}  {r['text']}", indent="    ")
        if r["english"] or r["parsed"] != r["text"]:
            lines += _wrap(f"Read as  {r['parsed']}", first="    ", indent="             ")
        busiest = max(range(len(r["per_day"])), key=lambda i: (r["per_day"][i], -i)) if r["matched"] else None
        parts = [f"{_n(r['matched'], 'action')} {said[r['effect']]}"]
        if r["amount"]:
            parts.append(money(r["amount"], cur))
        if busiest is not None and len(r["per_day"]) > 1:
            parts.append(f"most on {short_day(doc['days'][busiest]['date'])} ({r['per_day'][busiest]})")
        lines.append("    " + "   ".join(parts))
        if not r["tools_in_log"]:
            lines.append("    No action in the log uses this tool. Check the name.")
        for key in r["examples"] if by_id else ():
            a = by_id[key]   # type: ignore[index]
            when = f"{short_day(a['day'])} {a['time'][11:16]}"
            amount = money(a["amount"], cur, cents=True) if a["amount"] is not None else ""
            lines.append(f"    {a['id']:<10} {when:<13} {a['tool'][:28]:<28} {amount}".rstrip())
            if requests and a.get("request"):
                quote = " ".join(a["request"].split())
                lines.append(f'               "{quote[:58] + "..." if len(quote) > 61 else quote}"')
        lines.append("")
    for o in doc["overlap"]:
        a, b = o["rules"]
        lines.append(f"{a} and {b} both match {_n(o['actions'], 'action')}.")
    if not requests:
        lines.append("Request text and argument values are hidden. Add --show-values to print them.")
    return "\n".join(lines)


def _wrap(text: str, width: int = 80, first: str = "", indent: str = "") -> list[str]:
    import textwrap
    return textwrap.wrap(text, width=width, initial_indent=first, subsequent_indent=indent,
                         break_long_words=True, break_on_hyphens=False) or [first.rstrip()]


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "rehearse", help="try a rule on your agent's past actions before it goes live",
        description="Replay an agent's recorded actions against rules and see what each rule would have stopped "
                    "or sent to a person. Offline. Nothing is executed.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("file", nargs="?", type=Path, help="action log: JSON lines or a JSON array")
    group.add_argument("--demo", action="store_true", help="rehearse three rules on a made-up 30-day log")
    group.add_argument("--example", action="store_true", help="print a few made-up actions as JSON lines")
    parser.add_argument("--rule", action="append", default=[], metavar="RULE",
                        help="a rule, e.g. 'refunds over $200 need a human' (repeatable; single quotes keep the $)")
    parser.add_argument("--rules", action="append", default=[], type=Path, metavar="FILE",
                        help="a file with one rule per line")
    parser.add_argument("--days", type=int, default=None, metavar="N",
                        help="only the last N days of the log (default: all of it)")
    parser.add_argument("--amount-arg", action="append", default=None, metavar="NAME",
                        help="argument to read the amount from when an action has none "
                             f"(default: {', '.join(AMOUNT_ARGS)})")
    parser.add_argument("--currency", default=None, metavar="CODE", help="currency of the amounts (default: USD)")
    parser.add_argument("--json", action="store_true", help=f"print the {SCHEMA} report")
    parser.add_argument("--html", nargs="?", const=HTML_DEFAULT, default=None, metavar="FILE",
                        help=f"also save the rehearsal as one page (default: {HTML_DEFAULT})")
    parser.add_argument("--show-values", action="store_true",
                        help="include request text, argument values and customer IDs (hidden by default)")
    parser.add_argument("--fail-on", type=int, default=None, metavar="N",
                        help="exit 1 if the rules would have stopped more than N actions")


def _fail(message: str) -> int:
    for line in message.splitlines():
        print(f"throttle rehearse: {line}", file=sys.stderr)
    return 2


def handle(args: argparse.Namespace) -> int:
    from throttle import __version__

    if args.example:
        if args.rule or args.rules or args.json or args.html:
            return _fail("use --example alone")
        for row in json.loads(DEMO.read_text(encoding="utf-8"))[:5]:
            print(json.dumps(row, ensure_ascii=False))
        return 0
    if args.days is not None and args.days < 1:
        return _fail("--days must be 1 or more")
    if args.fail_on is not None and args.fail_on < 0:
        return _fail("--fail-on must be 0 or more")
    if args.currency and not _CURRENCY.fullmatch(args.currency):
        return _fail("--currency must be a three-letter code such as USD")
    path = DEMO if args.demo else args.file
    try:
        data = path.expanduser().read_bytes()
        text = data.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return _fail(f"could not read the action log {path}")
    try:
        texts = read_rules(args.rule, args.rules)
        if args.demo and not texts:
            texts = list(DEMO_RULES)
        actions = window(load(text, amount_args=tuple(args.amount_arg or AMOUNT_ARGS), currency=args.currency),
                         args.days)
        show = args.show_values
        doc = rehearse(actions, texts, show_values=show, currency=args.currency,
                       source={"name": "rehearse_demo.json" if args.demo else path.name, "sha256": _sha(data)},
                       version=__version__)
    except ValueError as exc:
        # Messages name the action and field, never the logged value.
        return _fail(str(exc))
    doc["demo"] = bool(args.demo)
    args.app = {"result": app_result(doc), "source": doc["source"]["name"]}
    if args.json:
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        if args.demo:
            print("DEMO   A made-up month of a meal-kit support agent. The customers, messages\n"
                  "       and money are invented. Nothing real was stopped.\n")
        print(render(doc, {a["id"]: a for a in actions}))
        if not args.html:
            print("\nAdd --html to see the timeline and try your own rules in a browser.")
    if args.html:
        code = save_html(doc, actions, Path(args.html).expanduser(), values=show or bool(args.demo))
        if code:
            return code
    if args.fail_on is not None and doc["totals"]["blocked"] > args.fail_on:
        print(f"\nthrottle rehearse: the rules would have stopped {doc['totals']['blocked']:,} actions, "
              f"more than --fail-on {args.fail_on}.", file=sys.stderr)
        return 1
    return 0


def save_html(doc: dict[str, Any], actions: list[dict[str, Any]], target: Path, *, values: bool) -> int:
    from . import rehearse_page

    try:
        page = rehearse_page.render(doc, actions, values=values, notes=DEMO_NOTES if doc["demo"] else None)
        target.write_text(page, encoding="utf-8")
    except OSError as exc:
        return _fail(f"could not save the page to {target}: {exc.strerror or exc}")
    print(f"\nPage saved: {target}  (open it in any browser; nothing in it loads from the internet)",
          file=sys.stderr)
    return 0
