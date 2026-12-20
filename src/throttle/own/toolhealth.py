"""Tool call health check: ``throttle toolcheck``.

Before any model comparison, check that a target actually does tool calling
correctly. A fixed, deterministic suite of requests goes to the endpoint:

    single_call       one call with required args (tool_choice auto)
    forced_named      tool_choice names one function
    forced_required   tool_choice "required" (Anthropic: {"type": "any"})
    choice_none       tool_choice "none": must answer in text
    parallel          two independent calls in one turn
    nested_args       nested object + array + enum arguments
    no_tool_needed    tools offered, none needed: must not call
    multi_turn        a tool result message, then a text answer that uses it
    streaming         the single_call request with stream=true, deltas joined

OpenAI, vLLM, SGLang, Ollama and LMDeploy get the OpenAI chat wire format.
Anthropic gets the native Messages API (``tools[].input_schema``,
``tool_use`` / ``tool_result`` blocks).

Each answer is checked for: call present or absent as expected, a declared
tool name, arguments that parse as a JSON object and match the declared
schema, the right ``finish_reason`` / ``stop_reason``, a call id, and no
tool call text leaked into the text content. Failures become problem codes
with a fix written for the target (flags come from ``stacks.STACK_INFO``).

Exit codes: 0 healthy, 7 problems found, 2 usage error or target unreachable
(also auth failures and wrong URL/model). Nothing here runs unless asked;
there is no telemetry.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlparse

import httpx

from . import moves, records
from .capture import AnthropicStreamAssembler, OpenAIStreamAssembler, SSEParser
from .evaluate import validate_schema
from .stacks import PROVIDERS, STACK_INFO, TARGETS

SCHEMA_ID = "throttle.own.toolcheck/1"
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_PROBLEMS = 7
DEFAULT_TIMEOUT = 60.0
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}

CASES: tuple[str, ...] = (
    "single_call", "forced_named", "forced_required", "choice_none", "parallel",
    "nested_args", "no_tool_needed", "multi_turn", "streaming",
)
PREFLIGHT_CASES: tuple[str, ...] = tuple(c for c in CASES if c != "streaming")

# Problems that mean "could not test", not "tool calling is broken".
SETUP_CODES = ("unreachable", "auth_failed", "not_found")
PROBLEM_CODES: tuple[str, ...] = SETUP_CODES + (
    "auto_tool_choice_disabled", "tool_call_leaked_to_content", "tool_call_missing",
    "ollama_no_tools_template", "tools_not_supported", "stream_deltas_broken",
    "anthropic_tool_use_shape", "arguments_not_json", "arguments_schema_mismatch",
    "unknown_tool_name", "wrong_finish_reason", "tool_call_id_missing", "tool_choice_ignored",
    "tool_choice_unsupported", "parallel_calls_missing", "called_when_not_needed",
    "tool_result_rejected", "tool_result_ignored", "empty_answer", "bad_response", "http_error",
)


# ---------------------------------------------------------------------------
# The fixed suite
# ---------------------------------------------------------------------------

_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. Paris"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "unit"],
            "additionalProperties": False,
        },
    },
}
_TIME = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current local time in an IANA time zone.",
        "parameters": {
            "type": "object",
            "properties": {"timezone": {"type": "string", "description": "IANA zone, e.g. Asia/Tokyo"}},
            "required": ["timezone"],
            "additionalProperties": False,
        },
    },
}
_ORDER = {
    "type": "function",
    "function": {
        "name": "create_order",
        "description": "Create a customer order.",
        "parameters": {
            "type": "object",
            "properties": {
                "customer": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                    "required": ["name", "email"],
                    "additionalProperties": False,
                },
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
                        "required": ["sku", "qty"],
                        "additionalProperties": False,
                    },
                },
                "priority": {"type": "string", "enum": ["low", "normal", "high"]},
            },
            "required": ["customer", "items", "priority"],
            "additionalProperties": False,
        },
    },
}
TOOLS: dict[str, dict[str, Any]] = {t["function"]["name"]: t for t in (_WEATHER, _TIME, _ORDER)}

SYSTEM = "You are a test assistant. Call the provided tools when a question needs them."
WEATHER_ASK = "What is the weather in Paris right now? Use celsius."
WEATHER_RESULT = {"city": "Paris", "temperature_c": 18, "conditions": "sunny"}
PRIOR_CALL_ID = "call_toolcheck_1"
PRIOR_ARGS = {"city": "Paris", "unit": "celsius"}

# expect: "call" one or more calls, "parallel" two or more, "none" text only.
# choice: "auto" | "required" | "none" | a tool name (forced named).


@dataclass(frozen=True)
class Case:
    name: str
    about: str
    prompt: str
    tools: tuple[str, ...]
    expect: str
    choice: str = "auto"
    stream: bool = False
    multi_turn: bool = False
    must_mention: str | None = None
    want_tool: str | None = None


SUITE: dict[str, Case] = {c.name: c for c in (
    Case("single_call", "one call with required args", WEATHER_ASK, ("get_weather", "get_time"),
         "call", want_tool="get_weather"),
    Case("forced_named", "tool_choice names a function", "What time is it in Tokyo?",
         ("get_weather", "get_time"), "call", choice="get_time", want_tool="get_time"),
    Case("forced_required", "tool_choice required", "Tell me about the weather in Paris, in celsius.",
         ("get_weather", "get_time"), "call", choice="required"),
    Case("choice_none", "tool_choice none: answer in text", WEATHER_ASK, ("get_weather", "get_time"),
         "none", choice="none"),
    Case("parallel", "two independent calls in one turn",
         "Get the weather in Paris and Tokyo, both in celsius. Make one get_weather call per city, "
         "both in this turn.", ("get_weather", "get_time"), "parallel", want_tool="get_weather"),
    Case("nested_args", "nested object, array and enum args",
         "Place an order for Ana Diaz (ana@example.com): 2 of SKU A-1 and 1 of SKU B-2, high priority.",
         ("get_weather", "create_order"), "call", want_tool="create_order"),
    Case("no_tool_needed", "tools offered but not needed", "What is 2 + 2? Reply with only the number.",
         ("get_weather", "get_time"), "none"),
    Case("multi_turn", "uses a tool result message", WEATHER_ASK, ("get_weather", "get_time"),
         "none", multi_turn=True, must_mention="18"),
    Case("streaming", "stream=true deltas join into a valid call", WEATHER_ASK,
         ("get_weather", "get_time"), "call", stream=True, want_tool="get_weather"),
)}


def _anthropic_tool(tool: Mapping[str, Any]) -> dict[str, Any]:
    fn = tool["function"]
    return {"name": fn["name"], "description": fn["description"], "input_schema": fn["parameters"]}


def build_request(case: Case, target: str, model: str) -> dict[str, Any]:
    """The request body this case sends to ``target``. Deterministic."""
    tools = [TOOLS[name] for name in case.tools]
    if target == "anthropic":
        messages: list[dict[str, Any]] = [{"role": "user", "content": case.prompt}]
        if case.multi_turn:
            messages += [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_toolcheck_1", "name": "get_weather", "input": PRIOR_ARGS}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_toolcheck_1",
                     "content": json.dumps(WEATHER_RESULT)}]},
            ]
        body: dict[str, Any] = {
            "model": model, "max_tokens": 1024, "temperature": 0, "system": SYSTEM,
            "messages": messages, "tools": [_anthropic_tool(t) for t in tools],
        }
        if model in moves.RULES:   # Claude 5.5 models answer 400 to any temperature
            del body["temperature"]
        if case.choice == "required":
            body["tool_choice"] = {"type": "any"}
        elif case.choice in ("auto", "none"):
            body["tool_choice"] = {"type": case.choice}
        else:
            body["tool_choice"] = {"type": "tool", "name": case.choice}
        if case.stream:
            body["stream"] = True
        return body

    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": case.prompt}]
    if case.multi_turn:
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": PRIOR_CALL_ID, "type": "function",
                 "function": {"name": "get_weather", "arguments": json.dumps(PRIOR_ARGS)}}]},
            {"role": "tool", "tool_call_id": PRIOR_CALL_ID, "content": json.dumps(WEATHER_RESULT)},
        ]
    body = {"model": model, "messages": messages, "tools": tools, "stream": case.stream}
    if case.choice in ("auto", "required", "none"):
        body["tool_choice"] = case.choice
    else:
        body["tool_choice"] = {"type": "function", "function": {"name": case.choice}}
    if target == "openai":
        # Reasoning models reject temperature and max_tokens; leave room to think.
        body["max_completion_tokens"] = 2048
        rules = moves.RULES.get(model)
        if isinstance(rules, moves.OpenAIRules) and rules.chat_tools:   # they take tools here only with reasoning off
            body["reasoning_effort"] = "none"
    else:
        body["temperature"] = 0
        body["max_tokens"] = 512
    return body


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class CaseResult:
    name: str
    status: int | None = None
    finish_reason: str | None = None
    text: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    symptoms: list[tuple[str, str]] = field(default_factory=list)  # (code, detail)
    latency_ms: float = 0.0
    skipped: bool = False

    @property
    def ok(self) -> bool:
        return not self.skipped and not self.symptoms

    def add(self, code: str, detail: str) -> None:
        if code not in {c for c, _ in self.symptoms}:
            self.symptoms.append((code, detail))

    def codes(self) -> list[str]:
        return [c for c, _ in self.symptoms]

    def to_json(self) -> dict[str, Any]:
        text = self.text
        if text is not None and len(text) > 200:
            text = text[:200] + "..."
        return {
            "name": self.name, "ok": self.ok, "skipped": self.skipped, "status": self.status,
            "finish_reason": self.finish_reason, "text": text,
            "tool_calls": [{"name": c.get("name"), "arguments": c.get("arguments")} for c in self.tool_calls],
            "problems": self.codes(), "latency_ms": round(self.latency_ms, 1),
        }


@dataclass
class HealthReport:
    target: str
    url: str
    model: str
    cases: list[CaseResult]
    problems: list[dict[str, str]]

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def problem_codes(self) -> list[str]:
        return [p["code"] for p in self.problems]

    @property
    def setup_failed(self) -> bool:
        return any(code in SETUP_CODES for code in self.problem_codes)

    @property
    def exit_code(self) -> int:
        if self.setup_failed:
            return EXIT_USAGE
        return EXIT_PROBLEMS if self.problems else EXIT_OK

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_ID, "target": self.target, "url": self.url, "model": self.model,
            "ok": self.ok, "cases": [c.to_json() for c in self.cases],
            "problems": [dict(p) for p in self.problems],
        }


# ---------------------------------------------------------------------------
# Wire helpers
# ---------------------------------------------------------------------------


def chat_url(url: str) -> str:
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def messages_url(url: str) -> str:
    url = url.rstrip("/")
    if url.endswith("/messages"):
        return url
    if url.endswith("/v1"):
        return url + "/messages"
    return url + "/v1/messages"


def detect_target(url: str) -> str | None:
    """Guess the target from a URL: provider host or a stack's default port."""
    try:
        parsed = urlparse(url if "//" in url else f"http://{url}")
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        return None
    if host.endswith("openai.com"):
        return "openai"
    if host.endswith("anthropic.com"):
        return "anthropic"
    for name, info in STACK_INFO.items():
        if port == info.default_port:
            return name
    return None


def resolve_api_key(target: str, api_key_env: str | None) -> str | None:
    if api_key_env:
        value = os.environ.get(api_key_env)
        if not value:
            raise ValueError(f"environment variable {api_key_env} is not set")
        return value
    default = DEFAULT_KEY_ENV.get(target)
    if default is None:
        return None
    value = os.environ.get(default)
    if not value:
        raise ValueError(f"set {default} or pass --api-key-env VAR naming the variable that holds the key")
    return value


def _headers(target: str, key: str | None) -> dict[str, str]:
    headers = {"content-type": "application/json"}
    if target == "anthropic":
        headers["anthropic-version"] = ANTHROPIC_VERSION
        if key:
            headers["x-api-key"] = key
    elif key:
        headers["authorization"] = f"Bearer {key}"
    return headers


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:300]
    if isinstance(body, Mapping):
        err = body.get("error")
        if isinstance(err, Mapping) and err.get("message"):
            return str(err["message"])[:300]
        if isinstance(err, str):
            return err[:300]
        if body.get("message"):
            return str(body["message"])[:300]
        if body.get("detail"):
            return str(body["detail"])[:300]
    return response.text[:300]


# ---------------------------------------------------------------------------
# Checking one answer
# ---------------------------------------------------------------------------

_LEAK_MARKERS = (
    "<tool_call>", "</tool_call>", "[TOOL_CALLS]", "<|python_tag|>", "<function=", "<|tool_call",
    "<tool_calls>", "<｜tool▁call", "<|action_start|>", "<|plugin|>", "functools[",
)
_NAMES = "|".join(sorted(TOOLS))
_LEAK_JSON = re.compile(r'"name"\s*:\s*"(?:%s)"' % _NAMES)
_LEAK_PY = re.compile(r"\b(?:%s)\s*\(\s*\w+\s*=" % _NAMES)


def leaked(text: str | None) -> bool:
    if not text:
        return False
    return any(m in text for m in _LEAK_MARKERS) or bool(_LEAK_JSON.search(text) or _LEAK_PY.search(text))


def _finish_sets(target: str, case: Case) -> tuple[set[str], set[str]]:
    """(allowed finish reasons with calls, without calls)."""
    if target == "anthropic":
        return {"tool_use"}, {"end_turn"}
    forced = case.choice not in ("auto", "none")
    # OpenAI answers a forced named call with finish_reason "stop"; servers vary.
    return ({"tool_calls", "stop"} if forced else {"tool_calls"}), {"stop"}


def _anthropic_shape(payload: Mapping[str, Any], result: CaseResult) -> None:
    for block in payload.get("content") or []:
        if not isinstance(block, Mapping) or block.get("type") != "tool_use":
            continue
        missing = [k for k in ("id", "name") if not (isinstance(block.get(k), str) and block.get(k))]
        if missing:
            result.add("anthropic_tool_use_shape", f"tool_use block without {', '.join(missing)}")
        if not isinstance(block.get("input"), dict):
            result.add("anthropic_tool_use_shape",
                       f"tool_use input is {type(block.get('input')).__name__}, not a JSON object")


def check_answer(case: Case, target: str, payload: Mapping[str, Any], result: CaseResult) -> None:
    """Fill ``result`` from a parsed (or stream-assembled) answer."""
    if target == "anthropic":
        if not isinstance(payload.get("content"), list):
            result.add("bad_response", "answer has no content list")
            return
        _anthropic_shape(payload, result)
        view = records.normalize_anthropic(None, payload)
    else:
        if not payload.get("choices"):
            result.add("bad_response", "answer has no choices")
            return
        view = records.normalize_openai(None, payload)
    result.text = view.output_text
    result.finish_reason = view.finish_reason
    calls = list(view.output_tool_calls)
    result.tool_calls = calls
    with_calls, without_calls = _finish_sets(target, case)

    is_leak = leaked(view.output_text)
    if is_leak:
        result.add("tool_call_leaked_to_content",
                   f"text content holds tool call markup: {view.output_text[:80]!r}")

    if case.expect in ("call", "parallel"):
        if not calls:
            if not is_leak:
                code = "_forced_no_call" if case.choice not in ("auto", "none") else (
                    "_stream_no_call" if case.stream else "tool_call_missing")
                result.add(code, f"no tool call (finish {view.finish_reason!r}, text {(view.output_text or '')[:60]!r})")
            return
        if case.expect == "parallel" and len(calls) < 2:
            result.add("parallel_calls_missing", f"{len(calls)} call where 2 independent calls were asked for")
        names = [c.get("name") for c in calls]
        unknown = [n for n in names if n not in case.tools]
        if unknown:
            result.add("unknown_tool_name", f"called undeclared tool {unknown[0]!r}")
        elif case.choice not in ("auto", "none", "required") and any(n != case.choice for n in names):
            result.add("tool_choice_ignored", f"tool_choice named {case.choice!r} but the model called {names[0]!r}")
        elif case.want_tool and case.choice == "auto" and case.want_tool not in names:
            result.add("tool_call_missing", f"expected a {case.want_tool} call, got {names}")
        if target != "anthropic" and any(not c.get("id") for c in calls):
            result.add("tool_call_id_missing", "a tool call has no id")
        for call in calls:
            try:
                args = json.loads(call.get("arguments") or "")
            except (TypeError, ValueError):
                args = None
            if not isinstance(args, dict):
                code = "anthropic_tool_use_shape" if target == "anthropic" else "arguments_not_json"
                result.add(code, f"{call.get('name')} arguments are not a JSON object: {str(call.get('arguments'))[:60]!r}")
                continue
            tool = TOOLS.get(str(call.get("name")))
            if tool and call.get("name") in case.tools and validate_schema(tool["function"]["parameters"], args) is False:
                result.add("arguments_schema_mismatch",
                           f"{call.get('name')} arguments break the declared schema: {json.dumps(args)[:120]}")
        if view.finish_reason not in with_calls:
            result.add("wrong_finish_reason",
                       f"tool call came with {'stop_reason' if target == 'anthropic' else 'finish_reason'} "
                       f"{view.finish_reason!r}, expected {' or '.join(sorted(with_calls))}")
        return

    # expect no call
    if calls:
        if case.choice == "none":
            result.add("tool_choice_ignored", f"tool_choice none but the model called {calls[0].get('name')!r}")
        elif case.multi_turn:
            result.add("tool_result_ignored", "called the tool again instead of answering from the tool result")
        else:
            result.add("called_when_not_needed", f"called {calls[0].get('name')!r} for a question that needs no tool")
        return
    if not (view.output_text or "").strip():
        result.add("empty_answer", "no text and no tool call")
        return
    if case.must_mention and case.must_mention not in (view.output_text or ""):
        result.add("tool_result_ignored",
                   f"answer does not use the tool result (no {case.must_mention!r}): {view.output_text[:80]!r}")
    if view.finish_reason not in without_calls:
        result.add("wrong_finish_reason",
                   f"text answer came with {view.finish_reason!r}, expected {' or '.join(sorted(without_calls))}")


_STREAM_MAPPED = {"arguments_not_json", "unknown_tool_name", "tool_call_id_missing", "wrong_finish_reason",
                  "anthropic_tool_use_shape", "bad_response"}


def _classify_http(case: Case, target: str, status: int, message: str) -> tuple[str, str]:
    low = message.lower()
    detail = f"HTTP {status}: {message}"
    if status in (401, 403):
        return "auth_failed", f"HTTP {status}"
    if status == 404 and "tool" not in low:
        return "not_found", detail
    if "enable-auto-tool-choice" in low or ('"auto" tool choice' in low):
        return "auto_tool_choice_disabled", detail
    if "does not support tools" in low or "tools are not supported" in low:
        return ("ollama_no_tools_template" if target == "ollama" else "tools_not_supported"), detail
    if "tool-call-parser" in low or "tool_call_parser" in low:
        return "auto_tool_choice_disabled", detail
    if 400 <= status < 500:
        if case.multi_turn:
            return "tool_result_rejected", detail
        if case.choice != "auto":
            return "tool_choice_unsupported", detail
    return "http_error", detail


def _run_case(client: httpx.Client, case: Case, target: str, url: str, model: str,
              headers: Mapping[str, str], timeout: float) -> CaseResult:
    result = CaseResult(name=case.name)
    body = build_request(case, target, model)
    endpoint = messages_url(url) if target == "anthropic" else chat_url(url)
    started = time.perf_counter()
    try:
        response = client.post(endpoint, json=body, headers=dict(headers), timeout=timeout)
    except httpx.TimeoutException:
        result.latency_ms = (time.perf_counter() - started) * 1000.0
        result.add("unreachable", f"no answer from {endpoint} within {timeout:g}s")
        return result
    except httpx.HTTPError as exc:
        result.latency_ms = (time.perf_counter() - started) * 1000.0
        result.add("unreachable", f"POST {endpoint} failed: {type(exc).__name__}")
        return result
    result.latency_ms = (time.perf_counter() - started) * 1000.0
    result.status = response.status_code
    if not 200 <= response.status_code < 300:
        code, detail = _classify_http(case, target, response.status_code, _error_message(response))
        result.add(code, detail)
        return result

    if case.stream:
        payload = _assemble_stream(target, response.text)
        if payload is None:
            result.add("stream_deltas_broken", "stream=true answer had no parseable events")
            return result
        check_answer(case, target, payload, result)
        result.symptoms = [
            ("stream_deltas_broken", f"after joining deltas: {detail}") if code in _STREAM_MAPPED else (code, detail)
            for code, detail in result.symptoms
        ]
        deduped: list[tuple[str, str]] = []
        for code, detail in result.symptoms:
            if code not in {c for c, _ in deduped}:
                deduped.append((code, detail))
        result.symptoms = deduped
        return result

    try:
        payload = response.json()
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        result.add("bad_response", f"answer is not a JSON object: {response.text[:60]!r}")
        return result
    check_answer(case, target, payload, result)
    return result


def _assemble_stream(target: str, raw: str) -> dict[str, Any] | None:
    stripped = raw.lstrip()
    if stripped.startswith("{"):
        return None  # server ignored stream=true and sent one JSON body
    parser = SSEParser()
    assembler = AnthropicStreamAssembler() if target == "anthropic" else OpenAIStreamAssembler()
    events = parser.feed(raw) + parser.flush()
    if not events:
        return None
    for name, data in events:
        assembler.event(name, data)
    return assembler.result()


# ---------------------------------------------------------------------------
# Problems and fixes
# ---------------------------------------------------------------------------

# Model family -> tool call parser name, per stack. A hint only; the docs
# link in each fix has the full list. First match wins, so more specific
# needles come first (qwen4 before qwen, deepseek-v3.1 before deepseek-v3).
# Every name was checked on 2026-12-09 against the stack's parser registry
# at a pinned commit and its docs (PARSER_SOURCES); tests hold a frozen
# allowlist so a typo fails.
PARSER_SOURCES: dict[str, dict[str, str]] = {
    "vllm": {
        "registry": "https://github.com/vllm-project/vllm/blob/6f5c73c62d18b539a19a950ea7e0ba1b8b241bc2/vllm/tool_parsers/__init__.py",
        "docs": "https://docs.vllm.ai/en/latest/features/tool_calling/",
    },
    "sglang": {
        "registry": "https://github.com/sgl-project/sglang/blob/9ff53d642946075986a492ab225b77ece303582c/python/sglang/srt/function_call/parser_names.py",
        "removed": "https://github.com/sgl-project/sglang/blob/9ff53d642946075986a492ab225b77ece303582c/python/sglang/srt/arg_groups/choices.py",
        "docs": "https://docs.sglang.io/docs/advanced_features/tool_parser",
    },
    "lmdeploy": {
        "registry": "https://github.com/InternLM/lmdeploy/tree/dbf2a38971fb65d47fe567eb20b0c5a18e044653/lmdeploy/serve/parsers/tool_parser",
        "docs": "https://lmdeploy.readthedocs.io/en/latest/llm/api_server_tools.html",
    },
}

_PARSER_HINTS: dict[str, tuple[tuple[str, str], ...]] = {
    "vllm": (
        ("qwen3-coder", "qwen3_coder"),        # registry (Qwen3EngineToolParser; docs alias qwen3_xml)
        ("qwen3_coder", "qwen3_coder"),        # registry
        ("qwen4", "qwen4"),                    # registry
        ("qwen", "hermes"),                    # docs: Qwen2.5 / QwQ use hermes; registry qwen3_json aliases hermes
        ("hermes", "hermes"),                  # docs: Hermes-2-Pro, 2-Theta, 3
        ("llama-4", "llama4_pythonic"),        # docs: "For Llama 4 model, use llama4_pythonic"
        ("llama4", "llama4_pythonic"),         # docs
        ("llama", "llama3_json"),              # docs: Llama 3.1 / 3.2
        ("mistral", "mistral"),                # docs
        ("deepseek-v3.1", "deepseek_v31"),     # docs: DeepSeek-V3.1
        ("deepseek-v3.2", "deepseek_v32"),     # registry
        ("deepseek-v3", "deepseek_v3"),        # docs: DeepSeek-V3-0324, R1-0528
        ("internlm", "internlm"),              # docs: internlm2.5
        ("granite-4.2", "granite_toolcall_parser"),  # registry
        ("granite-4", "granite4"),             # registry: Granite 4.0
        ("granite", "granite"),                # docs: Granite 3.0 / 3.1
    ),
    "sglang": (
        ("qwen3-coder", "qwen3_coder"),        # docs + registry
        ("qwen3_coder", "qwen3_coder"),        # docs + registry
        ("qwen4", "qwen4"),                    # registry
        ("qwen", "qwen"),                      # choices.py: qwen25 "was removed in SGLang 1.0; use qwen"
        ("llama-4", "pythonic"),               # docs: pythonic covers Llama-3.2/3.3/4
        ("llama4", "pythonic"),                # docs
        ("llama", "llama3"),                   # docs: Llama 3.1 / 3.2 / 3.3
        ("mistral", "mistral"),                # docs
        ("deepseek-v3.2-exp", "deepseekv31"),  # docs: DeepSeek-V3.1, V3.2-Exp
        ("deepseek-v3.1", "deepseekv31"),      # docs
        ("deepseek-v3.2", "deepseekv32"),      # docs: DeepSeek-V3.2
        ("deepseek-v3", "deepseekv3"),         # docs: DeepSeek-V3-0324
    ),
    "lmdeploy": (
        ("internlm", "internlm"),              # docs + registry
        ("qwen3-coder", "qwen3coder"),         # registry
        ("qwen3_coder", "qwen3coder"),         # registry
        ("qwen", "qwen"),                      # docs: "Supported names are: internlm, qwen, llama3"
        ("llama", "llama3"),                   # docs: Llama 3.1
    ),
}


def parser_hint(target: str, model: str) -> str | None:
    key = (model or "").lower()
    for needle, parser in _PARSER_HINTS.get(target, ()):
        if needle in key:
            return parser
    return None


def _parser_text(target: str, model: str) -> str:
    info = STACK_INFO[target]
    hint = parser_hint(target, model)
    flags = " ".join((*info.tool_flags, f"{info.parser_flag} {hint or '<parser>'}"))
    likely = f" (`{hint}` is the usual parser for this model family)" if hint else \
        " (pick the parser for your model family)"
    return f"start {info.display} with {flags}{likely}. Parsers: {info.docs}"


def fix_for(code: str, target: str, model: str = "") -> str:
    """One plain fix for a problem code on a target."""
    info = STACK_INFO.get(target)
    name = info.display if info else {"openai": "OpenAI", "anthropic": "Anthropic"}.get(target, target)
    docs = f" See {info.docs}" if info else ""
    provider = target in PROVIDERS
    is_parser_stack = bool(info and info.parser_flag)
    upgrade = f"Upgrade {name}" if not provider else f"This is on the {name} side; try another model"

    if code == "unreachable":
        if info:
            return (f"Check that {name} is running and --url points at it "
                    f"(default port {info.default_port}, e.g. http://host:{info.default_port}/v1).")
        return "Check --url and your network connection, then run again."
    if code == "auth_failed":
        return "The key was refused. Pass --api-key-env VAR naming the environment variable that holds a valid key."
    if code == "not_found":
        return ("Check --url (a base like http://host:port/v1) and that --model is a model the server serves "
                "(GET /v1/models lists them).")
    if code in ("auto_tool_choice_disabled", "tool_call_leaked_to_content", "tool_call_missing", "arguments_not_json"):
        lead = {
            "auto_tool_choice_disabled": "The server refused tool_choice auto.",
            "tool_call_leaked_to_content": "The tool call came back as plain text in content, not as tool_calls.",
            "tool_call_missing": "The model answered in text where a tool call was expected.",
            "arguments_not_json": "Tool call arguments are not a JSON object.",
        }[code]
        if is_parser_stack:
            text = f"{lead} The tool call parser is missing or wrong for this model: {_parser_text(target, model)}"
            if code == "tool_call_missing":
                text += " Also check the model's chat template supports tools."
            return text
        if target == "ollama":
            return (f"{lead} Ollama turns tool calls into tool_calls only through the model's template. "
                    "Use a model whose Ollama library page has the 'tools' tag, or give it a Modelfile "
                    f"whose TEMPLATE handles .Tools and tool calls.{docs}")
        if target == "anthropic":
            return (f"{lead} Send tools with input_schema and read tool_use blocks. If --url is a gateway in "
                    "front of Anthropic, it is translating tool calls wrongly.")
        return (f"{lead} This model does not do tool calling reliably on {name}. "
                "Try a model with stronger tool use, or keep tool workloads where they are.")
    if code == "ollama_no_tools_template":
        if target == "ollama":
            return ("This model's template has no tools support, so Ollama refuses tools. Pull a model whose "
                    "Ollama library page has the 'tools' tag (for example qwen2.5 or llama3.1), or write a "
                    f"Modelfile whose TEMPLATE handles .Tools.{docs}")
        return fix_for("tools_not_supported", target, model)
    if code == "tools_not_supported":
        if is_parser_stack:
            return f"The server says this model does not support tools: {_parser_text(target, model)}"
        if target == "ollama":
            return fix_for("ollama_no_tools_template", target, model)
        return f"{name} says this model does not support tools. Pick a model that does."
    if code == "stream_deltas_broken":
        if target == "anthropic":
            return ("Streamed input_json_delta pieces do not join into the tool input, or stop_reason is wrong. "
                    "If --url is a gateway, its stream translation is broken; keep streaming tool workloads "
                    "on the direct API.")
        if is_parser_stack:
            return (f"Streamed tool call deltas do not join into a valid call (non-streaming may work). "
                    f"This is the streaming side of the {info.parser_flag} parser: upgrade {name}, or try "
                    f"another parser for the model; until then keep streaming tool workloads on the API.{docs}")
        if target == "ollama":
            return ("Streamed tool call deltas do not join into a valid call. Upgrade Ollama, or keep "
                    "streaming tool workloads on the API.")
        return f"Streamed tool call deltas from {name} do not join into a valid call. Keep streaming off for tool workloads."
    if code == "anthropic_tool_use_shape":
        if target == "anthropic":
            return ("Each tool_use block needs a string id, a string name and input as a JSON object; tools "
                    "need input_schema. If --url is a gateway in front of Anthropic, it builds tool_use "
                    "blocks wrongly. See https://docs.anthropic.com/en/docs/build-with-claude/tool-use")
        return "This check is for the Anthropic Messages API; run toolcheck with --target anthropic."
    if code == "arguments_schema_mismatch":
        extra = ""
        if target == "vllm":
            extra = " On vLLM a named or required tool_choice uses guided decoding, which keeps arguments in the schema."
        return ("The model filled arguments that break the declared schema (nested object, array or enum). "
                "That is model quality more than server setup: keep tool workloads with nested arguments on "
                f"the current model, or try a larger one.{extra}")
    if code == "unknown_tool_name":
        hint = f" On {name}, a wrong {info.parser_flag} can mangle names." if is_parser_stack else ""
        return f"The model called a tool that was not offered. Agent code will fail on it.{hint}"
    if code == "wrong_finish_reason":
        if target == "anthropic":
            return "A tool_use answer must end with stop_reason tool_use, and a text answer with end_turn."
        return (f"Tool calls should end with finish_reason tool_calls and text with stop. Agent loops that "
                f"check finish_reason will miss these calls. {upgrade}.")
    if code == "tool_call_id_missing":
        return (f"Tool calls have no id, so the tool result message cannot point at them. {upgrade}"
                + (f" or check the {info.parser_flag} parser." if is_parser_stack else "."))
    if code == "tool_choice_ignored":
        if target == "ollama":
            return ("Ollama does not enforce tool_choice (named, required or none). Do not move workloads "
                    "that depend on tool_choice to Ollama.")
        return (f"{name} did not honor tool_choice. {upgrade}; keep workloads that force or disable "
                "tool calls where they are until this passes.")
    if code == "tool_choice_unsupported":
        return (f"{name} rejected this tool_choice value. {upgrade}, or keep workloads that send it "
                "where they are.")
    if code == "parallel_calls_missing":
        hint = f" Check that the {info.parser_flag} parser you use supports parallel calls." if is_parser_stack else ""
        return ("The model made one call where two independent calls were asked for. Calls still work but "
                f"agent steps take more round trips.{hint}")
    if code == "called_when_not_needed":
        return ("The model called a tool for a question that needs none. That adds cost and latency to every "
                "such turn; try a stronger model or a clearer system prompt.")
    if code == "tool_result_rejected":
        hint = " Check that the chat template renders role tool messages." if not provider else ""
        return f"{name} rejected a tool result message, so multi-turn agent loops will fail. {upgrade}.{hint}"
    if code == "tool_result_ignored":
        hint = " The chat template may drop role tool messages; check it renders them." if not provider else ""
        return f"The answer did not use the tool result.{hint}"
    if code == "empty_answer":
        return "The model sent no text and no tool call. Check max tokens and the chat template."
    if code == "bad_response":
        wire = "Anthropic Messages" if target == "anthropic" else "OpenAI chat completions"
        return f"The answer was not a valid {wire} response. Check --url points at the API, not a web page or proxy."
    return "The server returned an error; see the detail."


def _finalize(results: Sequence[CaseResult]) -> None:
    """Turn the provisional "no call" codes into real ones, using the other
    cases: a forced case with no call is ``tool_choice_ignored`` unless the
    model never calls tools at all; a streaming case with no call is
    ``stream_deltas_broken`` when the same request works without streaming."""
    ran = {r.name: r for r in results if not r.skipped}
    single = ran.get("single_call")
    auto_missing = any("tool_call_missing" in r.codes() for r in ran.values())
    for result in results:
        fixed: list[tuple[str, str]] = []
        for code, detail in result.symptoms:
            if code == "_forced_no_call":
                code = "tool_call_missing" if auto_missing else "tool_choice_ignored"
            elif code == "_stream_no_call":
                code = "stream_deltas_broken" if (single is not None and single.ok) else "tool_call_missing"
            if code not in {c for c, _ in fixed}:
                fixed.append((code, detail))
        result.symptoms = fixed


def _problems(results: Sequence[CaseResult], target: str, model: str) -> list[dict[str, str]]:
    grouped: dict[str, list[tuple[str, str]]] = {}
    for result in results:
        for code, detail in result.symptoms:
            grouped.setdefault(code, []).append((result.name, detail))
    order = {c: i for i, c in enumerate(PROBLEM_CODES)}
    out = []
    for code in sorted(grouped, key=lambda c: order.get(c, len(order))):
        items = grouped[code]
        cases = ", ".join(dict.fromkeys(name for name, _ in items))
        out.append({"code": code, "detail": f"{items[0][1]} (cases: {cases})", "fix": fix_for(code, target, model)})
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _resolve_cases(cases: Iterable[str] | None) -> list[Case]:
    if cases is None:
        return [SUITE[c] for c in CASES]
    chosen = [c.strip() for c in cases if c and c.strip()]
    unknown = [c for c in chosen if c not in SUITE]
    if unknown or not chosen:
        raise ValueError(f"unknown case {', '.join(unknown) or '(none)'}; choose from {', '.join(CASES)}")
    return [SUITE[c] for c in CASES if c in chosen]


def run_suite(target: str, url: str, model: str, *, api_key_env: str | None = None,
              transport: httpx.BaseTransport | None = None, cases: Iterable[str] | None = None,
              timeout: float = DEFAULT_TIMEOUT) -> HealthReport:
    """Run the tool calling suite against ``url``. Raises ``ValueError`` for
    usage errors (unknown target or case, missing key); never raises for a
    broken or unreachable server: that comes back in the report."""
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; expected one of {', '.join(TARGETS)}")
    selected = _resolve_cases(cases)
    key = resolve_api_key(target, api_key_env)
    headers = _headers(target, key)
    results: list[CaseResult] = []
    with httpx.Client(transport=transport) as client:
        stop = False
        for case in selected:
            if stop:
                results.append(CaseResult(name=case.name, skipped=True))
                continue
            result = _run_case(client, case, target, url, model, headers, timeout)
            results.append(result)
            stop = any(code in SETUP_CODES for code in result.codes())
    _finalize(results)
    return HealthReport(target=target, url=url, model=model, cases=results,
                        problems=_problems(results, target, model))


def preflight(url: str, model: str, target: str, *, api_key_env: str | None = None,
              transport: httpx.BaseTransport | None = None, timeout: float = DEFAULT_TIMEOUT) -> HealthReport:
    """The non-streaming part of the suite, for ``shadow --toolcheck`` and
    ``adapt``: shadow and replay never stream, so a streaming-only bug does
    not block them."""
    return run_suite(target, url, model, api_key_env=api_key_env, transport=transport,
                     cases=PREFLIGHT_CASES, timeout=timeout)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def render(report: HealthReport) -> str:
    lines = [f"Tool call health check: {report.target} at {report.url}, model {report.model}", ""]
    for result in report.cases:
        about = SUITE[result.name].about
        if result.skipped:
            status, tail = "SKIP", "not run (setup problem above)"
        elif result.ok:
            status, tail = "PASS", about
        else:
            status, tail = "FAIL", ", ".join(result.codes())
        lines.append(f"  {status}  {result.name:<16} {tail}")
    ran = [r for r in report.cases if not r.skipped]
    passed = sum(1 for r in ran if r.ok)
    lines.append("")
    if report.ok:
        lines.append(f"Result: healthy. {passed}/{len(ran)} cases passed.")
        return "\n".join(lines)
    if report.setup_failed:
        lines.append("Result: could not test tool calling.")
    else:
        lines.append(f"Result: {len(report.problems)} problem(s) found. {passed}/{len(ran)} cases passed.")
    for problem in report.problems:
        lines += ["", f"  {problem['code']}", f"    {problem['detail']}", f"    Fix: {problem['fix']}"]
    return "\n".join(lines)


RESULTS_COMMAND = "toolcheck"


def _file_stamp(now: datetime) -> str:
    return now.strftime("%Y%m%dT%H%M%SZ")


def save_result(doc: Mapping[str, Any], *, root: Path | None = None, out: Path | None = None,
                now: datetime | None = None) -> Path:
    """Save the result document plus ``ts`` (ISO UTC), mode 0600. Default path:
    ``<root>/results/toolcheck/<YYYYmmddTHHMMSSZ>-<slug>.json``, one file per run."""
    now = now or datetime.now(timezone.utc)
    saved = {**doc, "ts": now.isoformat(timespec="milliseconds").replace("+00:00", "Z")}
    if out is not None:
        path = Path(out).expanduser()
    else:
        folder = (root or records.default_root()) / "results" / RESULTS_COMMAND
        name = records.slug(f"{doc.get('target', 'target')}-{doc.get('model', 'model')}")
        path = folder / f"{_file_stamp(now)}-{name}.json"
    records.ensure_private_dir(path.parent)
    records.write_private_text(path, json.dumps(saved, indent=2, sort_keys=True) + "\n")
    return path


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "toolcheck",
        help="check that a model endpoint does tool calling correctly",
        description=(
            "Send a fixed tool calling suite (single, forced, none, parallel, nested args, "
            "no tool needed, multi-turn, streaming) to an OpenAI, Anthropic, vLLM, SGLang, Ollama "
            "or LMDeploy endpoint and explain what is broken. Exit 0 healthy, 7 problems found, "
            "2 usage error or unreachable."
        ),
    )
    parser.add_argument("--target", required=True, choices=TARGETS, help="provider or serving stack")
    parser.add_argument("--url", required=True, help="endpoint, e.g. http://gpu-box:8000/v1")
    parser.add_argument("--model", required=True, help="model name the endpoint expects")
    parser.add_argument("--api-key-env", default=None, metavar="VAR",
                        help="environment variable holding the API key "
                             "(default OPENAI_API_KEY / ANTHROPIC_API_KEY for those targets, none for stacks)")
    parser.add_argument("--cases", default=None, help=f"comma-separated subset of: {','.join(CASES)}")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="seconds per request (default 60)")
    parser.add_argument("--json", action="store_true", help=f"print the {SCHEMA_ID} document")
    parser.add_argument("--dir", type=Path, default=None,
                        help="data directory for the saved result (default ~/.throttle/own)")
    parser.add_argument("--out", type=Path, default=None, metavar="PATH",
                        help="save the result here instead of <dir>/results/toolcheck/")
    parser.add_argument("--no-save", action="store_true", help="do not save the result")


def handle(args: argparse.Namespace, *, transport: httpx.BaseTransport | None = None) -> int:
    cases = args.cases.split(",") if args.cases else None
    try:
        report = run_suite(args.target, args.url, args.model, api_key_env=args.api_key_env,
                           transport=transport, cases=cases, timeout=args.timeout)
    except ValueError as exc:
        print(f"throttle toolcheck: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if args.json:
        print(json.dumps(report.to_json(), indent=2, sort_keys=True))
    else:
        print(render(report))
    if not args.no_save:
        try:
            path = save_result(report.to_json(), root=args.dir, out=args.out)
        except OSError as exc:
            print(f"throttle toolcheck: could not save the result: {exc}", file=sys.stderr)
        else:
            print(f"saved: {path}", file=sys.stderr)
    return report.exit_code
