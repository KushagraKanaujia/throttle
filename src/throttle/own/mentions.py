"""Lines that name a model with a published shutdown date, in any language.

:mod:`throttle.own.scan` reads Python and JavaScript calls. The model name is
often somewhere else: a constant, a YAML file, a Dockerfile, a Go or Java
service. This looks for the exact names in ``deprecations.json``:

* inside quotes in source code, or as the SDK's own constant in Go, Java,
  Kotlin, Swift, C# and Rust (``openai.ChatModelGPT4o``, ``ChatModel.GPT_4O``);
* as a value in config files (YAML, TOML, .env, Terraform, Dockerfile), and in
  JSON only under a key that says model, engine, deployment or llm.

Left out on purpose: comments, docs, lock files, comparisons (``== "gpt-4o"``),
token counters, price tables, old database migrations, router names (``openai/gpt-4o``), and lines or files
that say Azure, Bedrock or Vertex, because the dates are for the provider's own
API. A code file that names four or more old models (ten in a config file) is a
list of models, so it is reported as one line.

Only the path, the line number and the model name are kept, never the line.
"""

from __future__ import annotations

import io
import json
import re
import tokenize
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

from . import scan as scan_mod

CATALOG = 4                 # this many different old names in one code file: a list of models
CONFIG_CATALOG = 10         # a config file can really use several, so it takes more
MAX_LINE = 1_000            # longer lines are minified or generated
NEAR = 200                  # how much of the line before a name decides what the name is for
CODE = frozenset("py js jsx mjs cjs ts tsx mts cts vue svelte go java kt kts scala groovy swift m cs fs rb php rs dart ex "
                 "exs clj lua r jl c cc cpp h hpp".split())
CONFIG = frozenset("yaml yml toml ini cfg conf env properties tf tfvars hcl sh bash zsh dockerfile".split())
TYPED = frozenset("go java kt kts scala swift cs rs".split())
_NO_BLOCK_COMMENTS = frozenset("py rb ex exs clj lua r jl".split())
# Old migrations record what happened. Nobody should edit them.
_SKIP_DIR = frozenset({"migrations", "alembic"})
_SKIP_FILE = re.compile(r"(\.min\.js|\.lock|-lock\.json|-lock\.yaml|\.generated\.\w+|\.pb\.go|\.d\.ts)$", re.IGNORECASE)
_TEST_FILE = re.compile(r"(_test\.go|(Test|Tests|Spec|IT)\.(java|kt|kts|scala|groovy|swift|cs)|_(test|spec)\.(rb|exs?|dart)"
                        r"|Test\.php)$")
_TEST_DIR = re.compile(r"(Tests?|-tests?|_tests?|testdata|__snapshots__|cassettes)$")
_OTHER_CLOUD = re.compile(r"azure|bedrock|vertex", re.IGNORECASE)
_OTHER_CLIENT = re.compile(r"AzureOpenAI|AzureChatOpenAI|AnthropicBedrock|AnthropicVertex|BedrockRuntime|azure_endpoint\s*=")
_OTHER_PROVIDER = re.compile(r"(?:provider|backend|api_type)[\"']?\s*[:=]\s*[\"']?\w*(?:azure|bedrock|vertex)", re.IGNORECASE)
_OWN_CLIENT = re.compile(r"(?<![A-Za-z])(?:Async)?(?:Chat)?(?:OpenAI|Anthropic)\(")
_BLOCK_COMMENT = re.compile(r"(?:^|(?<=[\s{(,;]))/\*.*?\*/|<!--.*?-->", re.DOTALL | re.MULTILINE)
_LINE_COMMENT = re.compile(r"\s*(//|#|\*|/\*|<!--|--\s|;)")
_TAIL_COMMENT = re.compile(r"""(?:^|\s)(?://|#[\s"'])""")
# What comes right before a name that is compared or counted, not used.
_COMPARED = re.compile(
    r"""(?:[=!]==?|\bis(?:\s+not)?)\s*\(?\s*$"""
    r"""|\b(?:case|when)\s(?!.*\bthen\b)[^:>]*$"""
    r"""|(?:starts_?with|has_?prefix|start_with\?|ends_?with|includes|include\?|contains|index_?of|equals(?:ignorecase)?)\([^)]*$"""
    r"""|(?:count_?tokens?|tokens?_?(?:count|size|len)|num_?tokens|encoding_?for|get_?encod|tokeni[sz]e|tiktoken\.)\w*\([^)=]*(?:model\s*[=:]\s*)?$"""
    r"""|^\s*(?:el)?(?:if|while)?\s*\[{1,2}\s.*\s={1,2}\s*$"""     # shell: [ "$MODEL" = "gpt-4o" ]
    r"""|(?<!\|)\|\s*$""", re.IGNORECASE)
_MEMBER = re.compile(r"\b(?:if|elif|and|or|not|while|return|assert)\b(?!.*\bfor\b).*\bin\s*[(\[{][^)\]}]*$")
_COMPARED_AFTER = re.compile(
    r"\s*(?:[=!]=|(?:not\s+)?in\b|->|\|(?!\|)|\.(?:equals|equalsIgnoreCase|starts|contains)\w*\()"
    r"|[^\]]*\]\s*(?:as const\s*)?\)?\.(?:includes|include\?|indexOf|contains)\(", re.IGNORECASE)
_KEY_AFTER = re.compile(r":|\s*=>|\]\s*=[^=]")
_PRICED = re.compile(r"(?:\b(?:put|of|entry|set|add)\(|[{,])\s*$", re.IGNORECASE)       # prices.put("gpt-4o", 2.5)
_NUMBER_AFTER = re.compile(r"\s*,\s*[\d.]+\w?\s*[,)}]")
# One of these is in every name. Plain text search, so a large repo stays fast.
_WORDS = ("gpt", "claude", "o1", "o3", "o4", "whisper", "tts-1", "dall-e", "sora-2", "text-moderation", "davinci", "babbage",
          "codex", "computer-use")
_TYPED_WORDS = ("GPT", "Gpt", "Claude", "CLAUDE", "O1", "O3", "O4", "Whisper", "WHISPER", "TTS", "Dall", "DALL")
_MODEL_WORD = re.compile(r"model|engine|deployment|llm", re.IGNORECASE)
_MODEL_KEY = re.compile(r"""["'][\w.-]*(?:model|engine|deployment|llm)[\w.-]*["']\s*:\s*(?:\[[^\]]*)?$""", re.IGNORECASE)
_SAYS_MODEL = re.compile(r"model|engine|llm", re.IGNORECASE)
_OWNER = re.compile(r"(?:\b(?:openai|anthropic|\w*Models?|\w*(?:OpenAI|Anthropic)\w*)(?:\.|::)|(?<![\w)\]])\.)$", re.IGNORECASE)
_CONSTANT = re.compile(r"\b(?P<prefix>[A-Za-z]*?Models?_?)?(?P<bare>(?:gpt|claude|o[134]|whisper|tts|dall)\w*)", re.IGNORECASE)


@dataclass(frozen=True)
class Mention:
    path: str
    line: int
    model: str
    provider: str
    shutdown_date: str
    replacement: str | None
    where: str = "app"          # app, test or example
    others: int = 0             # over 0: the file lists this many more old models

    @property
    def location(self) -> str:
        return f"{self.path}:{self.line}"

    def days_left(self, today: date) -> int:
        return (date.fromisoformat(self.shutdown_date) - today).days

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "line": self.line, "model": self.model, "provider": self.provider,
                "shutdown_date": self.shutdown_date, "replacement": self.replacement, "where": self.where,
                "other_old_models_in_file": self.others}


def _squash(name: str) -> str:
    """``gpt-4.1-mini``, ``GPT_4_1_MINI`` and ``GPT4Dot1Mini`` all read the same."""
    return re.sub(r"[-._]|dot", "", name.lower()).replace("ttsmodel", "tts")


@lru_cache(maxsize=1)
def _names() -> tuple[dict[str, Mapping[str, Any]], dict[str, str], re.Pattern[str], re.Pattern[str]]:
    from .drift import load_deprecations  # imported here: drift loads the HTTP client

    entries = {e["model"]: e for e in load_deprecations()}
    either = "|".join(re.escape(n) for n in sorted(entries, key=len, reverse=True))
    quoted = re.compile(rf"""(?P<q>["'`])(?P<name>{either})(?P=q)""")
    # NAME=gpt-4o and --model gpt-4o may have more after them. "key: gpt-4o" must end there, or it is a sentence.
    value = re.compile(rf"""(?:(?P<set>=|:-|--[\w-]*model[\w-]*[\s=]+)|[:=]\s*|^\s*-\s+|\[\s*|,\s*|^\s*(?:ENV|ARG)\s+\w+\s+)"""
                       rf"""(?P<q>["']?)(?P<name>{either})(?P=q)"""
                       r"""(?(set)(?=["']?(?:$|[\s,;}})\]]))|(?=\s*(?:$|[,}}\]]|\s#)))""".replace("}}", "}"))
    return entries, {_squash(n): n for n in entries}, quoted, value


def kind(path: str) -> str | None:
    """``code``, ``config`` or ``json`` for files worth reading, else None."""
    parts = PurePosixPath(path).parts
    name = parts[-1]
    if any(p in scan_mod.SKIP_DIRS or p in _SKIP_DIR or (p.startswith(".") and p not in (".github", ".circleci")) for p in parts[:-1]):
        return None
    if _SKIP_FILE.search(name) or _OTHER_CLOUD.search(path):
        return None
    if name.startswith((".env", "Dockerfile", "Containerfile")):
        return "config"
    ending = name.rpartition(".")[2].lower() if "." in name else ""
    return "code" if ending in CODE else "config" if ending in CONFIG else "json" if ending in ("json", "jsonc", "json5") else None


def _place(path: str) -> str:
    from .scan_cost import WHERE_TEST, where

    parts = PurePosixPath(path).parts
    if _TEST_FILE.search(parts[-1]) or any(_TEST_DIR.search(d) for d in parts[:-1]):
        return WHERE_TEST
    return where(path)


def _python_strings(source: str) -> set[tuple[int, int]] | None:
    """Where each string starts, so an example inside a docstring is not a match."""
    try:
        return {(t.start[0], t.start[1] + len(t.string) - len(t.string.lstrip("rRbBuU")))
                for t in tokenize.generate_tokens(io.StringIO(source).readline) if t.type == tokenize.STRING}
    except (tokenize.TokenError, SyntaxError, ValueError):
        return None


def _json_models(source: str) -> set[str]:
    """Old names that are values somewhere under a key about models."""
    entries, out = _names()[0], set()

    def walk(node: Any, about_models: bool) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                walk(child, about_models or bool(_MODEL_WORD.search(key)))
        elif isinstance(node, list):
            for child in node:
                walk(child, about_models)
        elif about_models and isinstance(node, str) and node in entries:
            out.add(node)

    try:
        walk(json.loads(source), False)
    except (ValueError, RecursionError):   # comments in it, or not JSON: the key on the same line still counts
        pass
    return out


def _lines(source: str, words: Sequence[str]) -> list[tuple[int, str]]:
    """The lines that contain one of ``words``, with their numbers."""
    starts: list[int] | None = None
    hits: set[int] = set()
    for word in words:
        at = source.find(word)
        while at >= 0:
            if starts is None:
                starts = [0, *(m.end() for m in re.finditer("\n", source))]
            number = bisect_right(starts, at)
            hits.add(number)
            if number == len(starts):
                break
            at = source.find(word, starts[number])
    return [(n, source[starts[n - 1]:starts[n] if n < len(starts) else None].rstrip("\r\n")) for n in sorted(hits)] if starts else []


def find_in(path: str, source: str) -> list[Mention]:
    """Every old model name in one file, in order."""
    sort = kind(path)
    entries, squashed, quoted, value = _names()
    if sort is None:
        return []
    ending = path.rpartition(".")[2].lower()
    lines = _lines(source, _WORDS + _TYPED_WORDS if ending in TYPED else _WORDS)
    if not lines:
        return []
    if (_OTHER_CLIENT.search(source) and not _OWN_CLIENT.search(source)) if sort == "code" else _OTHER_PROVIDER.search(source):
        return []   # Azure, Bedrock and Vertex set their own dates
    if sort == "code" and ending not in _NO_BLOCK_COMMENTS and ("/*" in source or "<!--" in source):
        source = _BLOCK_COMMENT.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), source)   # same lines, same columns
        lines = _lines(source, _WORDS + _TYPED_WORDS if ending in TYPED else _WORDS)
    in_json = _json_models(source) if sort == "json" else set()
    strings = _python_strings(source) if ending == "py" and quoted.search(source) else None
    pattern = value if sort == "config" else quoted
    found: list[tuple[int, str]] = []
    listed: set[str] = set()     # old names used as map keys too: they say "this file is a list"
    for number, line in lines:
        if len(line) > MAX_LINE or _LINE_COMMENT.match(line) or _OTHER_CLOUD.search(line):
            continue
        for m in pattern.finditer(line):
            start = m.start("name") - len(m["q"])
            name, before, after = m["name"], line[max(0, start - NEAR): start], line[m.end(): m.end() + NEAR]
            if strings is not None and (number, m.start()) not in strings:
                continue
            if m["q"] == "`" and before.count('"') % 2:
                continue   # markdown inside a string
            if _TAIL_COMMENT.search(before):
                continue
            if len(name) <= 3 and not _SAYS_MODEL.search(line):   # "o1" can be anything
                listed.add(name)
                continue
            if sort != "config" and (_KEY_AFTER.match(after) or (_PRICED.search(before) and _NUMBER_AFTER.match(after))):
                listed.add(name)
                continue
            if sort == "json":
                if name not in in_json and not _MODEL_KEY.search(before):
                    continue
            elif _COMPARED.search(before) or _MEMBER.search(before) or _COMPARED_AFTER.match(after):
                continue
            found.append((number, name))
        if ending in TYPED:
            for m in _CONSTANT.finditer(line):
                before, after = line[max(0, m.start() - NEAR): m.start()], line[m.end(): m.end() + NEAR]
                name = squashed.get(_squash(m["bare"]), "")
                if not name or not (m["prefix"] or _OWNER.search(before)) or _TAIL_COMMENT.search(before):
                    continue
                before = _OWNER.sub("", before)
                if _KEY_AFTER.match(after) or (_PRICED.search(before) and _NUMBER_AFTER.match(after)):
                    listed.add(name)
                elif not (_COMPARED.search(before) or _COMPARED_AFTER.match(after)):
                    found.append((number, name))
    if not found:
        return []
    place = _place(path)
    different = listed | {name for _, name in found}
    is_list = len(different) >= (CONFIG_CATALOG if sort == "config" else CATALOG)
    if is_list:
        today = date.today()
        found = [min(found, key=lambda f: abs((date.fromisoformat(entries[f[1]]["shutdown_date"]) - today).days))]
    others = len(different) - 1 if is_list else 0
    return [Mention(path, number, name, entries[name]["provider"], entries[name]["shutdown_date"],
                    entries[name].get("replacement"), place, others) for number, name in dict.fromkeys(found)]


def find(root: Path) -> list[Mention]:
    """Every old model name under ``root``, by path and line."""
    root = Path(root)
    home = root.resolve()
    out: list[Mention] = []
    for path in scan_mod._walk(root):
        rel = path.relative_to(root).as_posix()
        if kind(rel) is None:
            continue
        try:
            if not path.is_file() or (path.is_symlink() and not path.resolve().is_relative_to(home)):
                continue  # never read a file outside the repo
            if path.stat().st_size > scan_mod.MAX_FILE_BYTES:
                continue
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        out.extend(find_in(rel, source))
    return out


def by_urgency(found: Iterable[Mention], today: date) -> list[tuple[str, list[Mention]]]:
    """Grouped by model, the date closest to today first."""
    groups: dict[str, list[Mention]] = {}
    for m in found:
        groups.setdefault(m.model, []).append(m)
    return sorted(groups.items(), key=lambda g: (abs(g[1][0].days_left(today)), g[0]))


def living(replacement: str | None) -> str | None:
    """The provider's replacement, unless that model has a shutdown date too."""
    entries = _names()[0]
    return None if not replacement or re.split(r"[ ,]", replacement)[0] in entries else replacement


def due(found: Sequence[Mention], today: date, within: int) -> list[Mention]:
    """The lines a check fails on: already shut down, or shutting down within ``within`` days."""
    return [m for m in found if not m.others and m.days_left(today) <= within]
