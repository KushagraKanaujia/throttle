"""The rule language for ``throttle rehearse``, and the plain-English patterns it reads.

A rule names the actions it is about, optional conditions, an optional rate
limit and what should happen::

    refund_order where amount > 200 -> human
    cancel_subscription where request contains "keep" -> block
    any where tool in [delete_account, close_account] -> block
    refund_order per customer per day > 3 -> block

A few plain-English sentences are read too, with regular expressions and no
model: "refunds over $200 need a human". Each one is turned into the rule
language first, and the report always shows that form, so nothing is guessed
silently. A sentence with a word the patterns do not cover is rejected.

``assets/rehearse.js`` is a line-for-line port used by the page's "try a rule"
box. ``tests/fixtures/rehearse_rules.json`` runs the same cases through both.
See docs/rehearse.md for the grammar.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Sequence

FIELDS = ("tool", "amount", "agent", "customer", "currency", "outcome", "request")
OPS = (">", ">=", "<", "<=", "==", "!=", "contains", "in")
ORDER_OPS = (">", ">=", "<", "<=")
EFFECTS = ("block", "human", "allow")
KEYS = ("customer", "agent")
PERIODS = ("day", "hour")
KEYWORDS = {"any", "where", "and", "per", "contains", "in", *EFFECTS}
MAX_RULE = 500
EXAMPLE = "refund_order where amount > 200 -> human"

_TOKEN = re.compile(r"""\s*(?:
    (?P<arrow>->|\u2192|=>)
  | (?P<op>>=|<=|==|!=|>|<|=)
  | (?P<str>"(?:[^"\\]|\\.)*"|'[^']*')
  | (?P<num>\$\d{1,3}(?:,\d{3})+(?:\.\d+)?|\$?-?\d+(?:\.\d+)?)
  | (?P<word>[A-Za-z_][A-Za-z0-9_]*(?:[.\-][A-Za-z0-9_]+)*)
  | (?P<punct>[\[\],])
)""", re.X)
_SIMPLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:[.\-][A-Za-z0-9_]+)*")
_ARG = re.compile(r"(?:arguments|args)\.([A-Za-z_][A-Za-z0-9_]*)")
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
# Symbols mean the rule language, so a rule without "-> effect" gets the right hint.
_RULE_LANGUAGE = re.compile(r"->|\u2192|=>|[<>\[]|==|!=")


class RuleError(ValueError):
    """A rule that could not be read. The message says what to write instead."""


# ---------------------------------------------------------------------------
# The rule language
# ---------------------------------------------------------------------------


def _tokens(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    pos = 0
    while text[pos:].strip():
        m = _TOKEN.match(text, pos)
        if not m:
            bad = text[pos:].strip()[:1]
            raise RuleError(f'unexpected "{bad}". Write rules like: {EXAMPLE}')
        kind = m.lastgroup or ""
        out.append((kind, m.group(kind)))
        pos = m.end()
    return out


def fmt_number(value: float) -> str:
    """How a number is written in a parsed rule: 200, not 200.0. Matches JavaScript's String()."""
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return repr(float(value))


def _number(text: str) -> float:
    return float(text.replace("$", "").replace(",", ""))


def _string(text: str) -> str:
    if text.startswith('"'):
        try:
            return str(json.loads(text))
        except ValueError:
            raise RuleError("a quoted value has a bad escape") from None
    return text[1:-1]


class _Reader:
    def __init__(self, text: str) -> None:
        self.toks = _tokens(text)
        self.i = 0

    def peek(self) -> tuple[str, str] | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self) -> tuple[str, str] | None:
        tok = self.peek()
        if tok is not None:
            self.i += 1
        return tok

    def word(self, *choices: str) -> str | None:
        tok = self.peek()
        if tok and tok[0] == "word" and tok[1].lower() in choices:
            self.i += 1
            return tok[1].lower()
        return None


def _value(tok: tuple[str, str] | None, after: str) -> float | str:
    if tok is None:
        raise RuleError(f'expected a value after "{after}"')
    kind, text = tok
    if kind == "num":
        return _number(text)
    if kind == "str":
        return _string(text)
    if kind == "word" and text.lower() not in KEYWORDS:
        return text
    raise RuleError(f'expected a value after "{after}", not "{text}"')


def _condition(r: _Reader) -> dict[str, Any]:
    tok = r.take()
    if tok is None or tok[0] != "word":
        raise RuleError(f"expected a field after where: {', '.join(FIELDS)} or arguments.NAME")
    name = tok[1]
    arg = _ARG.fullmatch(name)
    field = f"arguments.{arg.group(1)}" if arg else name.lower()
    if not arg and field not in FIELDS:
        raise RuleError(f'unknown field "{name}". Use {", ".join(FIELDS)} or arguments.NAME')
    tok = r.take()
    op = None
    if tok and tok[0] == "op":
        op = "==" if tok[1] == "=" else tok[1]
    elif tok and tok[0] == "word" and tok[1].lower() in ("contains", "in"):
        op = tok[1].lower()
    if op is None:
        raise RuleError(f'expected an operator after "{name}": > >= < <= == != contains in')
    value: Any
    if op == "in":
        if r.take() != ("punct", "["):
            raise RuleError('"in" needs a list, like tool in [delete_account, close_account]')
        value = []
        while True:
            value.append(_value(r.take(), "["))
            nxt = r.take()
            if nxt == ("punct", "]"):
                break
            if nxt != ("punct", ","):
                raise RuleError('a list needs commas between values and a closing "]"')
    else:
        value = _value(r.take(), op)
    items = value if isinstance(value, list) else [value]
    if field == "amount" and (op == "contains" or any(isinstance(v, str) for v in items)):
        raise RuleError("amount compares with a number, like amount > 200")
    if op in ORDER_OPS and not isinstance(value, float):
        raise RuleError(f"{op} needs a number, like amount {op} 200")
    if op in ORDER_OPS and not (field == "amount" or arg):
        raise RuleError(f"use {op} with amount or an argument, not {field}")
    return {"field": field, "op": op, "value": value}


def parse_rule(text: str) -> dict[str, Any]:
    """Read one rule written in the rule language. Raises RuleError with a hint."""
    if len(text) > MAX_RULE:
        raise RuleError(f"a rule can be at most {MAX_RULE} characters")
    r = _Reader(text)
    tok = r.take()
    if tok is None:
        raise RuleError(f"the rule is empty. Write rules like: {EXAMPLE}")
    if tok[0] != "word" or tok[1].lower() in KEYWORDS - {"any"}:
        raise RuleError(f"start with a tool name or any. Write rules like: {EXAMPLE}")
    target = "any" if tok[1].lower() == "any" else tok[1]
    where: list[dict[str, Any]] = []
    if r.word("where"):
        where.append(_condition(r))
        while r.word("and"):
            where.append(_condition(r))
    rate = None
    if r.word("per"):
        key = r.word(*KEYS)
        again = r.word("per")
        period = r.word(*PERIODS)
        op = r.take()
        limit = r.take()
        if (key is None or again is None or period is None or op is None or op[1] not in (">", ">=")
                or limit is None or limit[0] != "num" or not re.fullmatch(r"\d+", limit[1])):
            raise RuleError("write a rate as: per customer per day > 3 (or per agent per hour >= 10)")
        rate = {"key": key, "period": period, "op": op[1], "limit": int(limit[1])}
    tok = r.take()
    if tok is None or tok[0] != "arrow":
        nxt = f', not "{tok[1]}"' if tok else ""
        raise RuleError(f'expected "-> block", "-> human" or "-> allow" at the end{nxt}')
    effect = r.word(*EFFECTS)
    if effect is None:
        raise RuleError("the effect must be block, human or allow")
    extra = r.peek()
    if extra is not None:
        raise RuleError(f'unexpected "{extra[1]}" after the effect')
    return {"target": target, "where": where, "rate": rate, "effect": effect}


def _show(value: Any, field: str) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_show(v, field) for v in value) + "]"
    if isinstance(value, float):
        return fmt_number(value)
    quote = (field == "request" or field.startswith("arguments.") or not _SIMPLE.fullmatch(value)
             or value.lower() in KEYWORDS)
    return json.dumps(value, ensure_ascii=False) if quote else value


def canonical(rule: dict[str, Any]) -> str:
    """The parsed form, written back in the rule language. This is what reports show."""
    text = rule["target"]
    if rule["where"]:
        text += " where " + " and ".join(f'{c["field"]} {c["op"]} {_show(c["value"], c["field"])}'
                                         for c in rule["where"])
    if rule["rate"]:
        rate = rule["rate"]
        text += f' per {rate["key"]} per {rate["period"]} {rate["op"]} {rate["limit"]}'
    return f'{text} -> {rule["effect"]}'


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and len(value) <= 40 and _NUMBER.fullmatch(value.strip()):
        return float(value.strip())
    return None


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return fmt_number(float(value))
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _field(action: dict[str, Any], field: str) -> Any:
    if field.startswith("arguments."):
        return (action.get("arguments") or {}).get(field[10:])
    return action.get(field)


def _equal(left: Any, right: float | str) -> bool:
    if isinstance(right, float):
        n = _as_number(left)
        return n is not None and n == right
    return _as_text(left).lower() == right.lower()


def _holds(cond: dict[str, Any], action: dict[str, Any]) -> bool:
    left = _field(action, cond["field"])
    if left is None:
        return False   # a missing value never matches, whatever the operator
    op, right = cond["op"], cond["value"]
    if op in ORDER_OPS:
        n = _as_number(left)
        if n is None:
            return False
        return {">": n > right, ">=": n >= right, "<": n < right, "<=": n <= right}[op]
    if op == "==":
        return _equal(left, right)
    if op == "!=":
        return not _equal(left, right)
    if op == "contains":
        needle = fmt_number(right) if isinstance(right, float) else right
        return needle.lower() in _as_text(left).lower()
    return any(_equal(left, item) for item in right)


def matches(rule: dict[str, Any], actions: Sequence[dict[str, Any]]) -> list[bool]:
    """Which actions the rule matches. Actions must be in time order for rate rules.

    A rate rule lets the first ``limit`` matching actions in each customer-day
    (or agent-hour) through and matches the ones after them. Each action needs
    ``day`` and ``hour`` from its timestamp for that.
    """
    target = rule["target"].lower()
    base = [(target == "any" or str(a.get("tool", "")).lower() == target)
            and all(_holds(c, a) for c in rule["where"]) for a in actions]
    rate = rule["rate"]
    if not rate:
        return base
    seen: dict[tuple[Any, ...], int] = {}
    out = []
    for hit, a in zip(base, actions):
        who = a.get(rate["key"])
        if not hit or who is None:
            out.append(False)
            continue
        bucket = (who, a["day"]) if rate["period"] == "day" else (who, a["day"], a["hour"])
        seen[bucket] = seen.get(bucket, 0) + 1
        n = seen[bucket]
        out.append(n > rate["limit"] if rate["op"] == ">" else n >= rate["limit"])
    return out


# ---------------------------------------------------------------------------
# Plain English
# ---------------------------------------------------------------------------

_E_RATE = re.compile(r"\b(?:(no more than|not more than|at most|up to|max(?:imum)? of|max)|(more than|over))\s+"
                     r"(\d+)\s+([a-z_]+)\s+(?:per|a|an|each|every)\s+(customer|agent)\s+"
                     r"(?:per|a|an|each|every)\s+(day|hour)\b")
_E_SAYS = re.compile(r"\b(?:when|if|where|whenever)\s+(?:the\s+)?(?:customer|user|request|message)\s+"
                     r"(?:says|said|writes|wrote|mentions|mentioned|contains|includes|uses the word|asks for|asks to)"
                     r"\s+(\"[^\"]+\"|'[^']+'|[a-z0-9]+)")
_E_AMOUNT = re.compile(r"\b(over|above|more than|greater than|exceeding|at least|under|below|less than|at most)"
                       r"\s+\$?(\d[\d,]*(?:\.\d+)?)(?:\s*(?:dollars|usd|euros|euro|eur|pounds|gbp))?(?![\w.])")
_E_HUMAN = re.compile(r"\b(?:needs?|requires?|go(?:es)? to|gets?|get sent to|(?:are|is|be) sent to|sent to|"
                      r"go through|wait for|hold for|held for)\s+"
                      r"(?:an?\s+|the\s+)?(?:human|person|reviewer|manager|approval|review|human review|"
                      r"manual review|sign-off|signoff)(?:\s+(?:for\s+)?(?:review|approval|first))?\b"
                      r"|\b(?:to|for)\s+(?:an?\s+|the\s+)(?:human|person|reviewer|manager)(?:\s+(?:for\s+)?(?:review|approval|first))?\b")
_E_BLOCK = re.compile(r"^(?:block|stop|deny|reject|prevent|forbid|never allow|don't allow|do not allow|never|no)\b"
                      r"|\b(?:are|is|get|gets|should be|must be|be)?\s*(?:blocked|stopped|denied|rejected|forbidden|"
                      r"not allowed)\b")
_E_ALLOW = re.compile(r"^(?:always\s+)?allow\b|\b(?:are|is|be)?\s*(?:always\s+)?allowed\b")
_E_ANY = re.compile(r"\b(?:any actions?|all actions|every action|anything|actions?|any tool)\b")
_AMOUNT_OPS = {"over": ">", "above": ">", "more than": ">", "greater than": ">", "exceeding": ">",
               "at least": ">=", "under": "<", "below": "<", "less than": "<", "at most": "<="}
_FILLER = {"the", "a", "an", "all", "every", "each", "that", "which", "should", "must", "will", "always",
           "be", "is", "are", "of", "for", "by", "with", "on", "to", "please", "only", "send", "route", "hold",
           "any", "calls", "call", "tool", "tools"}


def _stem(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    for end in ("ation", "ion"):
        if word.endswith(end) and len(word) - len(end) >= 4:
            return word[:-len(end)]
    return word


def _tools_for(word: str, tools: Iterable[str]) -> set[str]:
    exact = {t for t in tools if t.lower() == word}
    if exact:
        return exact
    stem = _stem(word)
    out = set()
    for tool in tools:
        for part in re.split(r"[_\-.]|(?<=[a-z])(?=[A-Z])", tool):
            part = part.lower()
            if part and (part == stem or (len(stem) >= 4 and len(part) >= 4
                                          and (part.startswith(stem) or stem.startswith(part)))):
                out.add(tool)
    return out


def _target(text: str, tools: Sequence[str]) -> tuple[set[str] | None, list[str]]:
    """Tools named by the words left over, or None for "any". Also the words nobody understood."""
    any_word = bool(_E_ANY.search(text))
    text = _E_ANY.sub(" ", text)
    found: set[str] = set()
    unknown: list[str] = []
    for group in re.split(r"\band\b|\bor\b|,|/", text):
        words = [w for w in re.findall(r"[a-z0-9_'.$-]+", group) if w not in _FILLER]
        hits: set[str] | None = None
        for w in words:
            got = _tools_for(w, tools)
            if not got:
                unknown.append(w)
                continue
            hits = got if hits is None else hits & got
        if hits is not None:
            if not hits:
                unknown.append(" ".join(words))
            found |= hits
    if not found and not unknown and not any_word:
        unknown.append("(which actions?)")
    return (None if any_word and not found else found), unknown


def english(text: str, tools: Sequence[str]) -> str:
    """Turn one plain-English sentence into the rule language, or raise RuleError."""
    raw = text
    text = text.lower().replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\s+", " ", text).strip().rstrip(".!")
    where: list[str] = []
    rate = ""
    effect = None
    noun = ""
    m = _E_RATE.search(text)
    if m:
        rate = f" per {m.group(5)} per {m.group(6)} > {int(m.group(3))}"
        noun = m.group(4)
        effect = "block" if m.group(1) else None   # "no more than 3" stops the 4th
        text = text[:m.start()] + " " + text[m.end():]
    m = _E_SAYS.search(text)
    if m:
        where.append("request contains " + json.dumps(m.group(1).strip("\"'"), ensure_ascii=False))
        text = text[:m.start()] + " " + text[m.end():]
    m = _E_AMOUNT.search(text)
    if m:
        where.insert(0, f"amount {_AMOUNT_OPS[m.group(1)]} {fmt_number(_number(m.group(2)))}")
        text = text[:m.start()] + " " + text[m.end():]
    said: list[str] = []
    for pattern, name in ((_E_HUMAN, "human"), (_E_ALLOW, "allow"), (_E_BLOCK, "block")):
        text = text.strip()
        m = pattern.search(text)
        if m:
            said.append(name)
            text = text[:m.start()] + " " + text[m.end():]
    if len(said) > 1:
        raise RuleError(f'"{raw}" asks for more than one thing. Pick one of block, human or allow')
    effect = said[0] if said else effect
    if effect is None:
        raise RuleError(f'"{raw}" does not say what should happen. End it with "need a human", or start '
                        f"with block. Or write it in the rule language: {_suggest(tools)}")
    found, unknown = _target(f"{noun} {text}", tools)
    if unknown:
        words = ", ".join(f'"{w}"' for w in unknown)
        raise RuleError(f'"{raw}": Throttle did not understand {words}. Name a tool from the log, or write '
                        f"it in the rule language: {_suggest(tools)}")
    target = "any"
    if found and len(found) == 1:
        target = next(iter(found))
    elif found:
        where.insert(0, "tool in [" + ", ".join(sorted(found)) + "]")
    return target + (" where " + " and ".join(where) if where else "") + rate + f" -> {effect}"


def _suggest(tools: Sequence[str]) -> str:
    tool = next((t for t in tools if "refund" in t.lower()), tools[0] if tools else "refund_order")
    return f"{tool} where amount > 200 -> human"


def read(text: str, tools: Sequence[str]) -> dict[str, Any]:
    """Read a rule in either form. Returns the parsed rule plus ``text``, ``parsed`` and ``english``."""
    text = text.strip()
    if not text:
        raise RuleError(f"the rule is empty. Write rules like: {EXAMPLE}")
    is_english = not _RULE_LANGUAGE.search(text)
    rule = parse_rule(english(text, tools) if is_english else text)
    return {**rule, "text": text, "english": is_english, "parsed": canonical(rule)}
