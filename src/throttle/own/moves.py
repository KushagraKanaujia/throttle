"""Settings a replacement model rejects, found in the code before the switch.

Changing the model name is often not enough. ``gpt-6-luna`` answers HTTP 400 to
a Chat Completions call with tools unless ``reasoning_effort`` is ``none``, and
``claude-sonnet-5-5`` answers 400 to any ``temperature``. This reads the
settings written at each call and lists the ones the new model refuses.

Every rule comes from a provider's own page (``SOURCES``), except ``max_tokens``
on GPT-6, see ``_MAX_TOKENS_NOTE``. Only direct OpenAI and Anthropic SDK calls
are checked: wrappers such as LiteLLM and LangChain rewrite settings themselves.
A value decided at run time is reported with "if your code sets it", and a
reasoning effort decided at run time silences the checks that depend on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .scan import RUNTIME, CallSite

CHECKED = "2026-12-19"
_GPT6 = "https://developers.openai.com/api/docs/guides/latest-model/gpt-6-astra.md"
_GPT62 = "https://developers.openai.com/api/docs/guides/latest-model/gpt-6.2-astra.md"
_GPT56 = "https://developers.openai.com/api/docs/guides/upgrading-to-gpt-5p6-sol.md"
_CLAUDE = "https://platform.claude.com/docs/en/models/{}/migration-guide"
# OpenAI's reference calls max_tokens deprecated and incompatible with its
# reasoning models. The exact 400 on gpt-6-luna is in public bug reports, e.g.
# https://github.com/JerryZLiu/Dayflow/issues/412.
_MAX_TOKENS_NOTE = "https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create"


@dataclass(frozen=True)
class OpenAIRules:
    source: str
    none_ok: bool          # accepts reasoning effort "none"
    chat_tools: bool       # tools work on Chat Completions (only with effort "none")


@dataclass(frozen=True)
class ClaudeRules:
    source: str
    forced_tools: bool     # accepts tool_choice "any" and "tool"
    thinking_off: bool     # accepts thinking {"type": "disabled"}
    thinking_off_fix: str = ""


RULES: dict[str, OpenAIRules | ClaudeRules] = {
    "gpt-6-luna": OpenAIRules(_GPT6, True, True),
    "gpt-6-sol": OpenAIRules(_GPT6, True, True),
    "gpt-6.1-terra": OpenAIRules(_GPT6, True, False),
    "gpt-6.1-sol": OpenAIRules(_GPT6, False, False),
    "gpt-6-astra": OpenAIRules(_GPT6, False, False),
    "gpt-6.2-sol": OpenAIRules(_GPT62, False, False),
    "gpt-6.2-astra": OpenAIRules(_GPT62, False, False),
    "gpt-5.6-luna": OpenAIRules(_GPT56, True, True),
    "gpt-5.6-terra": OpenAIRules(_GPT56, True, True),
    "gpt-5.6-sol": OpenAIRules(_GPT56, True, True),
    "claude-sonnet-5-5": ClaudeRules(_CLAUDE.format("sonnet-5-5"), False, False,
                                     'Send thinking {"type": "between_tools"} instead.'),
    "claude-opus-5-5": ClaudeRules(_CLAUDE.format("opus-5-5"), False, False,
                                   "Remove it. Thinking is always on."),
    "claude-haiku-5-5": ClaudeRules(_CLAUDE.format("haiku-5-5"), True, True),
}


@dataclass(frozen=True)
class Problem:
    setting: str
    why: str
    fix: str
    source: str

    def to_json(self) -> dict[str, str]:
        return {"setting": self.setting, "why": self.why, "fix": self.fix, "source": self.source}


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _maybe(settings: dict[str, Any], names: list[str]) -> str:
    return "If your code sets a value here: " if all(settings[n] == RUNTIME for n in names) else ""


def _openai(site: CallSite, to: str, rules: OpenAIRules) -> list[Problem]:
    s = site.settings
    chat = site.api == "chat.completions"
    if chat:
        effort = s.get("reasoning_effort")
        setting = 'reasoning_effort="none"' if site.language == "python" else 'reasoning_effort: "none"'
    else:
        reasoning = s.get("reasoning")
        effort = reasoning.get("effort") if isinstance(reasoning, dict) else reasoning
        setting = 'reasoning={"effort": "none"}' if site.language == "python" else 'reasoning: { effort: "none" }'
    name = "reasoning_effort" if chat else "reasoning effort"
    out: list[Problem] = []
    if effort == "minimal":
        out.append(Problem(name, f'{to} does not accept "minimal".', 'Use "low".', rules.source))
    if effort == "none" and not rules.none_ok:
        out.append(Problem(name, f'{to} does not accept "none".', 'Use "low".', rules.source))
    off = effort == "none" and rules.none_ok
    # With no effort written, these models think at "medium". When the effort is
    # decided at run time, or could be hiding in **kwargs, nobody can tell.
    known = effort != RUNTIME and not (effort is None and site.settings_hidden)
    if chat and site.has_tools:
        if not rules.chat_tools:
            out.append(Problem("tools", f"{to} only accepts tools on the Responses API.",
                               "Move this call to client.responses.create.", rules.source))
        elif known and not off:
            out.append(Problem("tools", f"On Chat Completions, {to} rejects tools while its reasoning is on, and it "
                               "is on by default.", f"Add {setting}, or move the call to the Responses API.", rules.source))
    sampling = [k for k in ("temperature", "top_p", "logprobs", "top_logprobs")
                if k in s and not (k == "temperature" and s[k] == 1) and s[k] is not False]
    if sampling and known and not off:
        names = _and(sampling)
        fix = f"Add {setting}, or remove {names}." if rules.none_ok else f"Remove {names}."
        out.append(Problem(names, _maybe(s, sampling) + f"{to} rejects {'this' if len(sampling) == 1 else 'these'} while its reasoning is on"
                           + (", and it is on by default." if rules.none_ok else ", and it cannot be turned off."),
                           fix, rules.source))
    if chat and "max_tokens" in s:
        out.append(Problem("max_tokens", f"{to} rejects it. The new name also counts hidden reasoning, so a low limit "
                           "can return an empty answer.", "Rename it to max_completion_tokens.", _MAX_TOKENS_NOTE))
    return out


def _claude(site: CallSite, to: str, rules: ClaudeRules) -> list[Problem]:
    s = site.settings
    out: list[Problem] = []
    sampling = [k for k in ("temperature", "top_p", "top_k") if k in s]
    if sampling:
        names = _and(sampling)
        out.append(Problem(names, _maybe(s, sampling) + f"{to} does not support {'it' if len(sampling) == 1 else 'them'}.",
                           f"Remove {names}. Guide the model in the prompt instead.", rules.source))
    thinking = s.get("thinking")
    kind = thinking.get("type") if isinstance(thinking, dict) else None
    if kind == "enabled":
        out.append(Problem("thinking", f"{to} rejects a thinking budget.",
                           'Send thinking {"type": "adaptive"} and set output_config effort.', rules.source))
    elif kind == "disabled" and not rules.thinking_off:
        out.append(Problem("thinking", f'{to} rejects "disabled".', rules.thinking_off_fix, rules.source))
    choice = s.get("tool_choice")
    forced = choice.get("type") if isinstance(choice, dict) else None
    if forced in ("any", "tool") and not rules.forced_tools:
        out.append(Problem("tool_choice", f"{to} cannot be forced to call a tool.",
                           'Use {"type": "auto"} and say in the prompt when to call it.', rules.source))
    return out


def check(site: CallSite, to: str) -> list[Problem] | None:
    """What ``to`` would reject in this call, or None when there are no rules for it."""
    rules = RULES.get(to)
    if isinstance(rules, OpenAIRules) and site.api in ("chat.completions", "responses"):
        return _openai(site, to, rules)
    if isinstance(rules, ClaudeRules) and site.api == "messages":
        return _claude(site, to, rules)
    return None


def to_json(to: str, problems: list[Problem]) -> dict[str, Any]:
    return {"to": to, "checked": CHECKED, "problems": [p.to_json() for p in problems]}
