"""Tool call health check (``throttle toolcheck``) against fake servers.

Every target in ``stacks.TARGETS`` gets a healthy fake, and each known
failure mode gets a broken fake. Nothing here opens a socket.
"""

from __future__ import annotations

import copy
import json
import re
import stat
from datetime import datetime
from typing import Any, Callable

import httpx
import pytest

from throttle.cli import build_parser
from throttle.own import records as r
from throttle.own import shadow as sh
from throttle.own import stacks
from throttle.own import toolhealth as th

from own_eval_helpers import exchange

OPENAI_WIRE = tuple(t for t in stacks.TARGETS if t != "anthropic")

WEATHER_PARIS = {"city": "Paris", "unit": "celsius"}
WEATHER_TOKYO = {"city": "Tokyo", "unit": "celsius"}
TIME_TOKYO = {"timezone": "Asia/Tokyo"}
ORDER = {
    "customer": {"name": "Ana Diaz", "email": "ana@example.com"},
    "items": [{"sku": "A-1", "qty": 2}, {"sku": "B-2", "qty": 1}],
    "priority": "high",
}


# ---------------------------------------------------------------------------
# What a correct model would answer, decided from the request alone
# ---------------------------------------------------------------------------


def _user_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    return ""


def _plan(body: dict[str, Any], *, anthropic: bool) -> tuple[str | None, list[tuple[str, dict]]]:
    """(text, [(tool, args)]) a correct model gives for this request."""
    messages = body["messages"]
    has_result = any(
        m.get("role") == "tool"
        or (isinstance(m.get("content"), list) and any(b.get("type") == "tool_result" for b in m["content"]))
        for m in messages
    )
    if has_result:
        return "It is 18 degrees C and sunny in Paris.", []
    choice = body.get("tool_choice")
    if anthropic:
        mode = (choice or {}).get("type")
        named = choice.get("name") if mode == "tool" else None
        mode = {"any": "required", "tool": "named"}.get(mode, mode)
    else:
        named = choice["function"]["name"] if isinstance(choice, dict) else None
        mode = "named" if named else choice
    if mode == "none":
        return "I would look up the weather in Paris for you.", []
    last = _user_text([m for m in messages if m["role"] == "user"][-1]["content"])
    if named:
        return None, [(named, TIME_TOKYO if named == "get_time" else WEATHER_PARIS)]
    if "2 + 2" in last:
        return "4", []
    if "order" in last.lower():
        return None, [("create_order", ORDER)]
    if "Paris and Tokyo" in last:
        return None, [("get_weather", WEATHER_PARIS), ("get_weather", WEATHER_TOKYO)]
    return None, [("get_weather", WEATHER_PARIS)]


def openai_answer(body: dict[str, Any]) -> dict[str, Any]:
    text, calls = _plan(body, anthropic=False)
    named = isinstance(body.get("tool_choice"), dict)
    message: dict[str, Any] = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = [
            {"id": f"call_{i}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(copy.deepcopy(args))}}
            for i, (name, args) in enumerate(calls)
        ]
    finish = "tool_calls" if calls and not named else "stop"
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10}}


def anthropic_answer(body: dict[str, Any]) -> dict[str, Any]:
    text, calls = _plan(body, anthropic=True)
    content: list[dict[str, Any]] = []
    if text:
        content.append({"type": "text", "text": text})
    for i, (name, args) in enumerate(calls):
        content.append({"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": copy.deepcopy(args)})
    return {"id": "msg_1", "type": "message", "role": "assistant", "content": content,
            "stop_reason": "tool_use" if calls else "end_turn",
            "usage": {"input_tokens": 50, "output_tokens": 10}}


def sse(events: list[tuple[str | None, Any]]) -> bytes:
    out = []
    for name, data in events:
        head = f"event: {name}\n" if name else ""
        payload = data if isinstance(data, str) else json.dumps(data)
        out.append(f"{head}data: {payload}\n\n")
    return "".join(out).encode()


def openai_stream(answer: dict[str, Any], *, repeat_args: bool = False, repeat_name: bool = False) -> bytes:
    """Chunk a chat.completion into deltas, splitting arguments in two."""
    message = answer["choices"][0]["message"]
    chunks: list[tuple[str | None, Any]] = [(None, {"id": "c1", "choices": [{"index": 0, "delta": {"role": "assistant"}}]})]
    if message.get("content"):
        chunks.append((None, {"choices": [{"index": 0, "delta": {"content": message["content"]}}]}))
    for i, call in enumerate(message.get("tool_calls") or []):
        args = call["function"]["arguments"]
        half = len(args) // 2
        chunks.append((None, {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": i, "id": call["id"], "type": "function",
             "function": {"name": call["function"]["name"], "arguments": args[:half]}}]}}]}))
        second: dict[str, Any] = {"arguments": args if repeat_args else args[half:]}
        if repeat_name:
            second["name"] = call["function"]["name"]
        chunks.append((None, {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": i, "function": second}]}}]}))
    chunks.append((None, {"choices": [{"index": 0, "delta": {}, "finish_reason": answer["choices"][0]["finish_reason"]}]}))
    chunks.append((None, "[DONE]"))
    return sse(chunks)


def anthropic_stream(answer: dict[str, Any], *, broken_json: bool = False) -> bytes:
    events: list[tuple[str | None, Any]] = [
        ("message_start", {"type": "message_start", "message": {"id": "msg_1", "role": "assistant", "content": [],
                                                                "usage": {"input_tokens": 50}}}),
    ]
    for i, block in enumerate(answer["content"]):
        if block["type"] == "text":
            events.append(("content_block_start", {"type": "content_block_start", "index": i,
                                                   "content_block": {"type": "text", "text": ""}}))
            events.append(("content_block_delta", {"type": "content_block_delta", "index": i,
                                                   "delta": {"type": "text_delta", "text": block["text"]}}))
        else:
            events.append(("content_block_start", {"type": "content_block_start", "index": i, "content_block": {
                "type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}}))
            raw = json.dumps(block["input"])
            if broken_json:
                raw = raw[:-3]
            half = len(raw) // 2
            for piece in (raw[:half], raw[half:]):
                events.append(("content_block_delta", {"type": "content_block_delta", "index": i,
                                                       "delta": {"type": "input_json_delta", "partial_json": piece}}))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    events.append(("message_delta", {"type": "message_delta", "delta": {"stop_reason": answer["stop_reason"]},
                                     "usage": {"output_tokens": 10}}))
    events.append(("message_stop", {"type": "message_stop"}))
    return sse(events)


Mutate = Callable[[dict[str, Any], dict[str, Any]], Any]


def fake(target: str, mutate: Mutate | None = None, *, calls: list | None = None,
         stream_kw: dict | None = None) -> httpx.MockTransport:
    """A fake server for ``target``. ``mutate(body, answer)`` may edit the
    answer in place, or return an ``httpx.Response`` to send instead."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if calls is not None:
            calls.append((str(request.url), dict(request.headers), body))
        answer = anthropic_answer(body) if target == "anthropic" else openai_answer(body)
        if mutate is not None:
            replaced = mutate(body, answer)
            if isinstance(replaced, httpx.Response):
                return replaced
        if body.get("stream"):
            raw = (anthropic_stream(answer, **(stream_kw or {})) if target == "anthropic"
                   else openai_stream(answer, **(stream_kw or {})))
            return httpx.Response(200, content=raw, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=answer)

    return httpx.MockTransport(handler)


URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "vllm": "http://gpu:8000/v1",
    "sglang": "http://gpu:30000",
    "ollama": "http://gpu:11434/v1",
    "lmdeploy": "http://gpu:23333/v1/chat/completions",
}
KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


@pytest.fixture(autouse=True)
def _keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")


def run(target: str, transport: httpx.BaseTransport, **kw: Any) -> th.HealthReport:
    return th.run_suite(target, URLS[target], "m-1", transport=transport, **kw)


def codes(report: th.HealthReport) -> set[str]:
    return {p["code"] for p in report.to_json()["problems"]}


def failed_cases(report: th.HealthReport) -> set[str]:
    return {c["name"] for c in report.to_json()["cases"] if not c["ok"]}


# ---------------------------------------------------------------------------
# Healthy servers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_healthy_target_passes_every_case(target):
    calls: list = []
    report = run(target, fake(target, calls=calls))
    doc = report.to_json()
    assert doc["schema"] == "throttle.own.toolcheck/1"
    assert doc["target"] == target
    assert doc["ok"] is True, doc["problems"]
    assert doc["problems"] == []
    assert [c["name"] for c in doc["cases"]] == list(th.CASES)
    assert all(c["ok"] for c in doc["cases"])
    assert report.exit_code == 0
    assert len(calls) == len(th.CASES)
    json.dumps(doc)  # serializable


def test_suite_covers_the_standard_cases():
    assert th.CASES == (
        "single_call", "forced_named", "forced_required", "choice_none", "parallel",
        "nested_args", "no_tool_needed", "multi_turn", "streaming",
    )


@pytest.mark.parametrize("target", OPENAI_WIRE)
def test_openai_wire_requests(target):
    calls: list = []
    run(target, fake(target, calls=calls))
    urls = {u for u, _, _ in calls}
    assert len(urls) == 1 and next(iter(urls)).endswith("/v1/chat/completions")
    by_case = {th.CASES[i]: body for i, (_, _, body) in enumerate(calls)}
    tool = by_case["single_call"]["tools"][0]
    assert tool["type"] == "function" and "parameters" in tool["function"]
    assert by_case["forced_named"]["tool_choice"] == {"type": "function", "function": {"name": "get_time"}}
    assert by_case["forced_required"]["tool_choice"] == "required"
    assert by_case["choice_none"]["tool_choice"] == "none"
    assert by_case["streaming"]["stream"] is True
    roles = [m["role"] for m in by_case["multi_turn"]["messages"]]
    assert roles[-2:] == ["assistant", "tool"]
    assert by_case["multi_turn"]["messages"][-1]["tool_call_id"] == \
        by_case["multi_turn"]["messages"][-2]["tool_calls"][0]["id"]
    headers = calls[0][1]
    if target == "openai":
        assert headers["authorization"] == "Bearer sk-test-openai"
        assert "temperature" not in by_case["single_call"]
    else:
        assert "authorization" not in headers
        assert by_case["single_call"]["temperature"] == 0


def test_anthropic_wire_requests():
    calls: list = []
    run("anthropic", fake("anthropic", calls=calls))
    url, headers, body = calls[0]
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "sk-ant-test" and headers["anthropic-version"]
    assert "authorization" not in headers
    by_case = {th.CASES[i]: b for i, (_, _, b) in enumerate(calls)}
    assert "input_schema" in body["tools"][0] and "parameters" not in body["tools"][0]
    assert by_case["forced_named"]["tool_choice"] == {"type": "tool", "name": "get_time"}
    assert by_case["forced_required"]["tool_choice"] == {"type": "any"}
    assert by_case["choice_none"]["tool_choice"] == {"type": "none"}
    assert all(isinstance(b["max_tokens"], int) for b in by_case.values())
    turn = by_case["multi_turn"]["messages"]
    assert turn[-2]["content"][0]["type"] == "tool_use"
    assert turn[-1]["content"][0]["type"] == "tool_result"
    assert turn[-1]["content"][0]["tool_use_id"] == turn[-2]["content"][0]["id"]


def test_suite_is_deterministic():
    one = run("vllm", fake("vllm")).to_json()
    two = run("vllm", fake("vllm")).to_json()
    for doc in (one, two):
        for case in doc["cases"]:
            case.pop("latency_ms")
    assert one == two


def test_cases_subset_and_unknown_case():
    report = run("ollama", fake("ollama"), cases=["single_call", "streaming"])
    assert [c["name"] for c in report.to_json()["cases"]] == ["single_call", "streaming"]
    with pytest.raises(ValueError):
        run("ollama", fake("ollama"), cases=["nope"])


def test_unknown_target_rejected():
    with pytest.raises(ValueError):
        th.run_suite("tgi", "http://x", "m", transport=fake("vllm"))


# ---------------------------------------------------------------------------
# Broken servers, one per known failure mode
# ---------------------------------------------------------------------------


def _auto_choice(body: dict[str, Any]) -> bool:
    return body.get("tools") and body.get("tool_choice") in (None, "auto")


def test_vllm_without_auto_tool_choice():
    def mutate(body, answer):
        if _auto_choice(body):
            return httpx.Response(400, json={"object": "error", "message": (
                '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set'),
                "type": "BadRequestError", "code": 400})

    report = run("vllm", fake("vllm", mutate))
    assert "auto_tool_choice_disabled" in codes(report)
    fix = next(p["fix"] for p in report.to_json()["problems"] if p["code"] == "auto_tool_choice_disabled")
    assert "--enable-auto-tool-choice" in fix and "--tool-call-parser" in fix
    assert report.exit_code == 7 and not report.ok
    assert "forced_named" not in failed_cases(report)


def _leak(body, answer):
    message = answer["choices"][0]["message"]
    calls = message.pop("tool_calls", None)
    if calls and not body.get("stream"):
        message["content"] = "".join(
            f'<tool_call>{{"name": "{c["function"]["name"]}", "arguments": {c["function"]["arguments"]}}}</tool_call>'
            for c in calls)
        answer["choices"][0]["finish_reason"] = "stop"
    elif calls:
        message["content"] = json.dumps({"name": calls[0]["function"]["name"], "parameters": {}})
        answer["choices"][0]["finish_reason"] = "stop"


@pytest.mark.parametrize("target", ["vllm", "sglang", "lmdeploy"])
def test_wrong_or_missing_parser_leaks_calls_into_content(target):
    report = run(target, fake(target, _leak), cases=["single_call", "nested_args", "streaming"])
    assert "tool_call_leaked_to_content" in codes(report)
    problem = next(p for p in report.to_json()["problems"] if p["code"] == "tool_call_leaked_to_content")
    assert "--tool-call-parser" in problem["fix"]
    assert stacks.stack_info(target).docs in problem["fix"]
    assert report.exit_code == 7


def test_parser_hint_follows_model_family():
    report = th.run_suite("vllm", URLS["vllm"], "Qwen/Qwen2.5-7B-Instruct", transport=fake("vllm", _leak),
                          cases=["single_call"])
    fix = report.to_json()["problems"][0]["fix"]
    assert "hermes" in fix
    report = th.run_suite("sglang", URLS["sglang"], "meta-llama/Llama-3.1-8B-Instruct",
                          transport=fake("sglang", _leak), cases=["single_call"])
    assert "llama3" in report.to_json()["problems"][0]["fix"]


def test_ollama_model_without_tools_template():
    def mutate(body, answer):
        if body.get("tools"):
            return httpx.Response(400, json={"error": {
                "message": "registry.ollama.ai/library/gemma2:latest does not support tools",
                "type": "api_error"}})

    report = run("ollama", fake("ollama", mutate))
    assert codes(report) == {"ollama_no_tools_template"}
    fix = report.to_json()["problems"][0]["fix"]
    assert "tools" in fix and "Modelfile" in fix
    assert report.exit_code == 7


def test_ollama_silently_ignoring_tools_is_missing_call():
    def mutate(body, answer):
        message = answer["choices"][0]["message"]
        if message.pop("tool_calls", None):
            message["content"] = "Sure, I can help with that."
            answer["choices"][0]["finish_reason"] = "stop"

    report = run("ollama", fake("ollama", mutate))
    assert "tool_call_missing" in codes(report)
    assert "template" in next(p["fix"] for p in report.to_json()["problems"] if p["code"] == "tool_call_missing")


@pytest.mark.parametrize("target", OPENAI_WIRE)
def test_streaming_deltas_broken(target):
    report = th.run_suite(target, URLS[target], "m-1", transport=fake(target, stream_kw={"repeat_args": True}))
    assert codes(report) == {"stream_deltas_broken"}
    assert failed_cases(report) == {"streaming"}


def test_streaming_name_repeated_in_every_delta():
    report = run("sglang", fake("sglang", stream_kw={"repeat_name": True}), cases=["single_call", "streaming"])
    assert codes(report) == {"stream_deltas_broken"}


def test_anthropic_stream_broken_json():
    report = run("anthropic", fake("anthropic", stream_kw={"broken_json": True}))
    assert codes(report) == {"stream_deltas_broken"}


def test_anthropic_tool_use_shape():
    def mutate(body, answer):
        for block in answer["content"]:
            if block["type"] == "tool_use":
                block.pop("id")
                block["input"] = json.dumps(block["input"])

    report = run("anthropic", fake("anthropic", mutate), cases=["single_call"])
    assert codes(report) == {"anthropic_tool_use_shape"}
    assert "input_schema" in report.to_json()["problems"][0]["fix"] or "tool_use" in report.to_json()["problems"][0]["fix"]


def test_anthropic_wrong_stop_reason():
    def mutate(body, answer):
        if answer["stop_reason"] == "tool_use":
            answer["stop_reason"] = "end_turn"

    report = run("anthropic", fake("anthropic", mutate), cases=["single_call"])
    assert codes(report) == {"wrong_finish_reason"}


@pytest.mark.parametrize("target", OPENAI_WIRE)
def test_arguments_not_json(target):
    def mutate(body, answer):
        for call in answer["choices"][0]["message"].get("tool_calls") or []:
            call["function"]["arguments"] = "{city: Paris}"

    report = run(target, fake(target, mutate), cases=["single_call"])
    assert codes(report) == {"arguments_not_json"}


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_arguments_break_schema(target):
    def mutate(body, answer):
        if target == "anthropic":
            for block in answer["content"]:
                if block["type"] == "tool_use" and block["name"] == "create_order":
                    block["input"]["priority"] = "urgent"
                    del block["input"]["customer"]["email"]
            return
        for call in answer["choices"][0]["message"].get("tool_calls") or []:
            if call["function"]["name"] == "create_order":
                args = json.loads(call["function"]["arguments"])
                args["items"][0]["qty"] = "two"
                call["function"]["arguments"] = json.dumps(args)

    report = run(target, fake(target, mutate))
    assert codes(report) == {"arguments_schema_mismatch"}
    assert failed_cases(report) == {"nested_args"}


@pytest.mark.parametrize("target", OPENAI_WIRE)
def test_unknown_tool_name(target):
    def mutate(body, answer):
        for call in answer["choices"][0]["message"].get("tool_calls") or []:
            call["function"]["name"] = "weather"

    report = run(target, fake(target, mutate), cases=["single_call"])
    assert codes(report) == {"unknown_tool_name"}


@pytest.mark.parametrize("target", OPENAI_WIRE)
def test_wrong_finish_reason_with_tool_calls(target):
    def mutate(body, answer):
        if answer["choices"][0]["finish_reason"] == "tool_calls":
            answer["choices"][0]["finish_reason"] = "stop"

    report = run(target, fake(target, mutate), cases=["single_call"])
    assert codes(report) == {"wrong_finish_reason"}


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_tool_choice_none_ignored(target):
    def mutate(body, answer):
        choice = body.get("tool_choice")
        if choice in ("none", {"type": "none"}):
            forced = copy.deepcopy(body)
            forced["tool_choice"] = {"type": "auto"} if target == "anthropic" else "auto"
            answer.clear()
            answer.update(anthropic_answer(forced) if target == "anthropic" else openai_answer(forced))

    report = run(target, fake(target, mutate))
    assert codes(report) == {"tool_choice_ignored"}
    assert failed_cases(report) == {"choice_none"}


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_forced_named_choice_ignored(target):
    def mutate(body, answer):
        choice = body.get("tool_choice")
        if isinstance(choice, dict) and choice.get("type") in ("function", "tool"):
            forced = copy.deepcopy(body)
            forced["tool_choice"] = {"type": "auto"} if target == "anthropic" else "auto"
            forced["messages"][-1]["content"] = "What is the weather in Paris?"
            answer.clear()
            answer.update(anthropic_answer(forced) if target == "anthropic" else openai_answer(forced))

    report = run(target, fake(target, mutate))
    assert codes(report) == {"tool_choice_ignored"}
    assert failed_cases(report) == {"forced_named"}


@pytest.mark.parametrize("target", OPENAI_WIRE)
def test_tool_choice_rejected(target):
    def mutate(body, answer):
        if body.get("tool_choice") == "required":
            return httpx.Response(400, json={"error": {"message": "tool_choice 'required' is not supported"}})

    report = run(target, fake(target, mutate))
    assert codes(report) == {"tool_choice_unsupported"}


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_no_parallel_calls(target):
    def mutate(body, answer):
        if target == "anthropic":
            uses = [b for b in answer["content"] if b["type"] == "tool_use"]
            if len(uses) > 1:
                answer["content"] = [uses[0]]
            return
        message = answer["choices"][0]["message"]
        if len(message.get("tool_calls") or []) > 1:
            message["tool_calls"] = message["tool_calls"][:1]

    report = run(target, fake(target, mutate))
    assert codes(report) == {"parallel_calls_missing"}


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_calls_tool_when_not_needed(target):
    def mutate(body, answer):
        last = _user_text([m for m in body["messages"] if m["role"] == "user"][-1]["content"])
        if "2 + 2" in last:
            forced = copy.deepcopy(body)
            forced["messages"][-1]["content"] = "weather in Paris"
            answer.clear()
            answer.update(anthropic_answer(forced) if target == "anthropic" else openai_answer(forced))

    report = run(target, fake(target, mutate))
    assert codes(report) == {"called_when_not_needed"}


@pytest.mark.parametrize("target", OPENAI_WIRE)
def test_tool_result_message_rejected(target):
    def mutate(body, answer):
        if any(m["role"] == "tool" for m in body["messages"]):
            return httpx.Response(400, json={"error": {"message": "Unexpected message role: tool"}})

    report = run(target, fake(target, mutate))
    assert codes(report) == {"tool_result_rejected"}


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_tool_result_ignored(target):
    def mutate(body, answer):
        if target == "anthropic":
            for block in answer["content"]:
                if block["type"] == "text" and "18" in block["text"]:
                    block["text"] = "I do not know the weather."
            return
        message = answer["choices"][0]["message"]
        if message.get("content") and "18" in message["content"]:
            message["content"] = "I do not know the weather."

    report = run(target, fake(target, mutate))
    assert codes(report) == {"tool_result_ignored"}


@pytest.mark.parametrize("target", OPENAI_WIRE)
def test_tool_call_id_missing(target):
    def mutate(body, answer):
        for call in answer["choices"][0]["message"].get("tool_calls") or []:
            call.pop("id")

    report = run(target, fake(target, mutate), cases=["single_call"])
    assert codes(report) == {"tool_call_id_missing"}


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_leak_alongside_a_real_call_is_flagged(target):
    def mutate(body, answer):
        if target == "anthropic":
            if any(b["type"] == "tool_use" for b in answer["content"]) and not body.get("stream"):
                answer["content"].insert(0, {"type": "text", "text": '[TOOL_CALLS] [{"name": "get_weather"}]'})
            return
        message = answer["choices"][0]["message"]
        if message.get("tool_calls") and not body.get("stream"):
            message["content"] = '<tool_call>{"name": "get_weather", "arguments": {}}</tool_call>'

    report = run(target, fake(target, mutate), cases=["single_call"])
    assert codes(report) == {"tool_call_leaked_to_content"}


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_bad_response_body(target):
    def mutate(body, answer):
        if not body.get("stream"):
            return httpx.Response(200, content=b"<html>proxy error</html>")

    report = run(target, fake(target, mutate), cases=["single_call"])
    assert codes(report) == {"bad_response"}
    assert report.exit_code == 7


# ---------------------------------------------------------------------------
# Unreachable and setup errors: exit 2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_unreachable_target_exits_2_and_stops_early(target):
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ConnectError("refused", request=request)

    report = run(target, httpx.MockTransport(handler))
    assert codes(report) == {"unreachable"}
    assert report.exit_code == 2 and not report.ok
    assert len(calls) == 1
    skipped = [c for c in report.to_json()["cases"] if c.get("skipped")]
    assert len(skipped) == len(th.CASES) - 1


@pytest.mark.parametrize("status,code", [(401, "auth_failed"), (404, "not_found")])
def test_auth_and_not_found_are_setup_errors(status, code):
    def mutate(body, answer):
        return httpx.Response(status, json={"error": {"message": "nope"}})

    report = run("openai", fake("openai", mutate))
    assert codes(report) == {code}
    assert report.exit_code == 2


def test_missing_api_key_env_is_a_usage_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError):
        th.run_suite("openai", URLS["openai"], "m", transport=fake("openai"))
    with pytest.raises(ValueError):
        th.run_suite("vllm", URLS["vllm"], "m", api_key_env="NOT_SET_VAR", transport=fake("vllm"))


def test_api_key_env_for_a_stack(monkeypatch):
    monkeypatch.setenv("GPU_KEY", "sk-gpu")
    calls: list = []
    th.run_suite("vllm", URLS["vllm"], "m", api_key_env="GPU_KEY", transport=fake("vllm", calls=calls),
                 cases=["single_call"])
    assert calls[0][1]["authorization"] == "Bearer sk-gpu"


def test_report_never_contains_the_api_key(monkeypatch):
    def mutate(body, answer):
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    doc = run("openai", fake("openai", mutate)).to_json()
    assert "sk-test-openai" not in json.dumps(doc)


# ---------------------------------------------------------------------------
# Fix text per stack
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_every_problem_code_has_a_fix_for_every_target(target):
    for code in th.PROBLEM_CODES:
        fix = th.fix_for(code, target, "some-model")
        assert isinstance(fix, str) and fix.strip(), (code, target)


def test_stack_fixes_use_stack_info_flags():
    for name, info in stacks.STACK_INFO.items():
        fix = th.fix_for("tool_call_leaked_to_content", name, "x")
        if info.parser_flag:
            assert info.parser_flag in fix
        else:
            assert "template" in fix
    assert "--enable-auto-tool-choice" in th.fix_for("tool_call_missing", "vllm", "x")


def test_detect_target_from_url():
    assert th.detect_target("http://gpu:8000/v1") == "vllm"
    assert th.detect_target("http://localhost:30000") == "sglang"
    assert th.detect_target("http://127.0.0.1:11434/v1") == "ollama"
    assert th.detect_target("http://box:23333/v1") == "lmdeploy"
    assert th.detect_target("https://api.openai.com/v1") == "openai"
    assert th.detect_target("https://api.anthropic.com") == "anthropic"
    assert th.detect_target("http://box:9999/v1") is None


# ---------------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_preflight_runs_non_streaming_cases(target):
    calls: list = []
    report = th.preflight(URLS[target], "m-1", target, transport=fake(target, calls=calls))
    assert report.ok
    names = [c["name"] for c in report.to_json()["cases"]]
    assert names == [c for c in th.CASES if c != "streaming"]
    assert not any(b.get("stream") for _, _, b in calls)


def test_preflight_reports_failure():
    report = th.preflight(URLS["vllm"], "m", "vllm", transport=fake("vllm", _leak))
    assert not report.ok and "tool_call_leaked_to_content" in codes(report)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli(*argv: str):
    return build_parser().parse_args(["toolcheck", *argv])


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_cli_healthy_exit_0(target, capsys):
    args = _cli("--target", target, "--url", URLS[target], "--model", "m-1")
    assert th.handle(args, transport=fake(target)) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and "single_call" in out and "healthy" in out.lower()


def test_cli_problems_exit_7_with_fix(capsys):
    args = _cli("--target", "vllm", "--url", URLS["vllm"], "--model", "Qwen/Qwen2.5-7B-Instruct")
    assert th.handle(args, transport=fake("vllm", _leak)) == 7
    out = capsys.readouterr().out
    assert "FAIL" in out and "tool_call_leaked_to_content" in out and "--tool-call-parser" in out


def test_cli_json(capsys):
    args = _cli("--target", "lmdeploy", "--url", URLS["lmdeploy"], "--model", "m", "--json",
                "--cases", "single_call,multi_turn")
    assert th.handle(args, transport=fake("lmdeploy")) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == "throttle.own.toolcheck/1" and doc["ok"] is True
    assert [c["name"] for c in doc["cases"]] == ["single_call", "multi_turn"]


def test_cli_unreachable_exit_2(capsys):
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    args = _cli("--target", "ollama", "--url", URLS["ollama"], "--model", "m")
    assert th.handle(args, transport=httpx.MockTransport(handler)) == 2


def test_cli_usage_errors_exit_2(capsys, monkeypatch):
    args = _cli("--target", "vllm", "--url", URLS["vllm"], "--model", "m", "--cases", "bogus")
    assert th.handle(args, transport=fake("vllm")) == 2
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    args = _cli("--target", "anthropic", "--url", URLS["anthropic"], "--model", "m")
    assert th.handle(args, transport=fake("anthropic")) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _cli("--target", "tgi", "--url", "http://x", "--model", "m")


# ---------------------------------------------------------------------------
# shadow --toolcheck
# ---------------------------------------------------------------------------

TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]


def _seed_mixed(tmp_path):
    plain = [exchange(f"p{i}", kind="chat") for i in range(2)]
    tooled = []
    for i in range(2):
        ex = exchange(f"t{i}", kind="agent")
        ex.request["tools"] = TOOLS
        tooled.append(ex)
    for ex in plain + tooled:
        r.append_exchange(ex, tmp_path)
    return plain, tooled


def _shadow_args(tmp_path, url, *extra):
    return build_parser().parse_args([
        "shadow", "--candidate-url", url, "--candidate-model", "m-1",
        "--label", "cand", "--dir", str(tmp_path), *extra,
    ])


def _shadow_fake(target, mutate=None):
    """Answers toolcheck requests like ``fake`` and shadow requests with text."""
    inner = fake(target, mutate)

    def handler(request):
        body = json.loads(request.content)
        users = [m for m in body.get("messages", []) if m["role"] == "user"]
        if users and isinstance(users[0]["content"], str) and users[0]["content"].startswith(("p", "t")) \
                and len(users[0]["content"]) <= 3:
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"},
                                                          "finish_reason": "stop"}]})
        return inner.handle_request(request)

    return httpx.MockTransport(handler)


def test_shadow_default_unchanged_without_flag(tmp_path, capsys):
    plain, tooled = _seed_mixed(tmp_path)
    code = sh.handle(_shadow_args(tmp_path, URLS["vllm"]), transport=_shadow_fake("vllm", _leak))
    assert code == 0
    assert {s.exchange_id for s in r.iter_shadow("cand", tmp_path)} == {e.id for e in plain + tooled}
    assert "toolcheck" not in capsys.readouterr().out.lower()


@pytest.mark.parametrize("target", OPENAI_WIRE)
def test_shadow_toolcheck_refuses_tool_requests_on_failing_target(tmp_path, capsys, target):
    plain, tooled = _seed_mixed(tmp_path)
    args = _shadow_args(tmp_path, URLS[target], "--toolcheck", "--toolcheck-target", target)
    code = sh.handle(args, transport=_shadow_fake(target, _leak))
    assert code == 0
    stored = {s.exchange_id for s in r.iter_shadow("cand", tmp_path)}
    assert stored == {e.id for e in plain}
    out = capsys.readouterr().out
    assert "tool_call_leaked_to_content" in out and "2 tool-using" in out


@pytest.mark.parametrize("target", OPENAI_WIRE)
def test_shadow_toolcheck_passes_on_healthy_target(tmp_path, capsys, target):
    plain, tooled = _seed_mixed(tmp_path)
    args = _shadow_args(tmp_path, URLS[target], "--toolcheck", "--toolcheck-target", target)
    assert sh.handle(args, transport=_shadow_fake(target)) == 0
    assert {s.exchange_id for s in r.iter_shadow("cand", tmp_path)} == {e.id for e in plain + tooled}
    assert "tool calls healthy" in capsys.readouterr().out.lower()


def test_shadow_toolcheck_detects_target_from_url(tmp_path, capsys):
    plain, tooled = _seed_mixed(tmp_path)
    args = _shadow_args(tmp_path, URLS["ollama"], "--toolcheck")
    assert sh.handle(args, transport=_shadow_fake("ollama", _leak)) == 0
    assert {s.exchange_id for s in r.iter_shadow("cand", tmp_path)} == {e.id for e in plain}


def test_shadow_toolcheck_unknown_target_is_usage_error(tmp_path, capsys):
    _seed_mixed(tmp_path)
    args = _shadow_args(tmp_path, "http://box:9999/v1", "--toolcheck")
    assert sh.handle(args, transport=_shadow_fake("vllm")) == 2
    assert "--toolcheck-target" in capsys.readouterr().err


def test_shadow_toolcheck_skips_probe_without_tool_requests(tmp_path, capsys):
    plain = [exchange(f"p{i}", kind="chat") for i in range(2)]
    for ex in plain:
        r.append_exchange(ex, tmp_path)
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"},
                                                      "finish_reason": "stop"}]})

    args = _shadow_args(tmp_path, URLS["vllm"], "--toolcheck")
    assert sh.handle(args, transport=httpx.MockTransport(handler)) == 0
    assert len(seen) == 2 and not any(b.get("tools") for b in seen)


def test_shadow_toolcheck_unreachable_exits_2(tmp_path, capsys):
    _seed_mixed(tmp_path)

    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    args = _shadow_args(tmp_path, URLS["vllm"], "--toolcheck")
    assert sh.handle(args, transport=httpx.MockTransport(handler)) == 2
    assert list(r.iter_shadow("cand", tmp_path)) == []


# ---------------------------------------------------------------------------
# Saving results (default on; --out, --no-save)
# ---------------------------------------------------------------------------


def _saved(root):
    folder = root / "results" / "toolcheck"
    return sorted(folder.glob("*.json")) if folder.is_dir() else []


@pytest.mark.parametrize("target", stacks.TARGETS)
def test_cli_saves_one_result_by_default(tmp_path, capsys, target):
    args = _cli("--target", target, "--url", URLS[target], "--model", "org/m-1", "--dir", str(tmp_path))
    assert th.handle(args, transport=fake(target)) == 0
    files = _saved(tmp_path)
    assert len(files) == 1
    assert re.fullmatch(r"\d{8}T\d{6}Z-[A-Za-z0-9._-]+\.json", files[0].name)
    doc = json.loads(files[0].read_text())
    assert doc["schema"] == "throttle.own.toolcheck/1" and doc["target"] == target and doc["ok"] is True
    datetime.fromisoformat(doc["ts"].replace("Z", "+00:00"))
    assert doc["ts"].endswith("Z")
    assert stat.S_IMODE(files[0].stat().st_mode) == 0o600
    err = capsys.readouterr().err
    assert f"saved: {files[0]}" in err


def test_cli_saves_failing_result_too(tmp_path, capsys):
    args = _cli("--target", "vllm", "--url", URLS["vllm"], "--model", "m", "--dir", str(tmp_path))
    assert th.handle(args, transport=fake("vllm", _leak)) == 7
    doc = json.loads(_saved(tmp_path)[0].read_text())
    assert doc["ok"] is False and doc["problems"]


def test_cli_saves_under_throttle_own_dir_by_default(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("THROTTLE_OWN_DIR", str(tmp_path))
    args = _cli("--target", "ollama", "--url", URLS["ollama"], "--model", "m")
    assert th.handle(args, transport=fake("ollama")) == 0
    assert len(_saved(tmp_path)) == 1


def test_cli_json_stdout_is_pure_and_unchanged(tmp_path, capsys):
    args = _cli("--target", "sglang", "--url", URLS["sglang"], "--model", "m", "--json", "--dir", str(tmp_path))
    assert th.handle(args, transport=fake("sglang")) == 0
    captured = capsys.readouterr()
    doc = json.loads(captured.out)
    assert "ts" not in doc and doc["schema"] == "throttle.own.toolcheck/1"
    assert "saved:" in captured.err and "saved:" not in captured.out
    saved = json.loads(_saved(tmp_path)[0].read_text())
    saved.pop("ts")
    for d in (doc, saved):
        for case in d["cases"]:
            case.pop("latency_ms")
    assert saved == doc


def test_cli_out_writes_there_instead(tmp_path, capsys):
    out = tmp_path / "elsewhere" / "check.json"
    args = _cli("--target", "lmdeploy", "--url", URLS["lmdeploy"], "--model", "m",
                "--dir", str(tmp_path / "root"), "--out", str(out))
    assert th.handle(args, transport=fake("lmdeploy")) == 0
    assert json.loads(out.read_text())["schema"] == "throttle.own.toolcheck/1"
    assert "ts" in json.loads(out.read_text())
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    assert _saved(tmp_path / "root") == []
    assert f"saved: {out}" in capsys.readouterr().err


def test_cli_no_save(tmp_path, capsys):
    args = _cli("--target", "vllm", "--url", URLS["vllm"], "--model", "m", "--dir", str(tmp_path), "--no-save")
    assert th.handle(args, transport=fake("vllm")) == 0
    assert _saved(tmp_path) == [] and not (tmp_path / "results").exists()
    assert "saved:" not in capsys.readouterr().err


def test_usage_error_saves_nothing(tmp_path, capsys):
    args = _cli("--target", "vllm", "--url", URLS["vllm"], "--model", "m", "--dir", str(tmp_path), "--cases", "bogus")
    assert th.handle(args, transport=fake("vllm")) == 2
    assert _saved(tmp_path) == []


def test_two_runs_save_two_files(tmp_path, capsys, monkeypatch):
    stamps = iter(["20261209T100000Z", "20261209T100001Z"])
    monkeypatch.setattr(th, "_file_stamp", lambda now: next(stamps))
    for _ in range(2):
        args = _cli("--target", "vllm", "--url", URLS["vllm"], "--model", "m", "--dir", str(tmp_path))
        th.handle(args, transport=fake("vllm"))
    assert len(_saved(tmp_path)) == 2


def test_shadow_toolcheck_preflight_does_not_save(tmp_path, capsys):
    _seed_mixed(tmp_path)
    args = _shadow_args(tmp_path, URLS["vllm"], "--toolcheck")
    assert sh.handle(args, transport=_shadow_fake("vllm")) == 0
    assert not (tmp_path / "results").exists()


# ---------------------------------------------------------------------------
# Parser hints: every name must be a registered parser (frozen 2026-12-09 from
# the verified registry: vLLM 6f5c73c, SGLang 9ff53d6, LMDeploy dbf2a38).
# ---------------------------------------------------------------------------

KNOWN_PARSERS = {
    "vllm": frozenset(['apertus', 'beam', 'cohere_command3', 'cohere_command4', 'deepseek_v3', 'deepseek_v31', 'deepseek_v32', 'deepseek_v4', 'deepseek_v41', 'dots', 'ergo', 'ernie45', 'functiongemma', 'gemma4', 'gigachat3', 'glm45', 'glm47', 'granite', 'granite-20b-fc', 'granite4', 'granite_toolcall_parser', 'hermes', 'hf', 'hunyuan_a13b', 'hy_v3', 'hy_v4', 'inkling', 'internlm', 'k2_horizon', 'kimi_k2', 'kimi_k3', 'lfm2', 'ling3', 'llama3_json', 'llama4_json', 'llama4_pythonic', 'longcat', 'mimo', 'minicpm5', 'minimax_m2', 'minimax_m3', 'mistral', 'muse', 'muse_glimmer', 'musespark', 'olmo3', 'openai', 'phi4_mini_json', 'plamo3', 'poolside_v1', 'pythonic', 'qwen3_coder', 'qwen3_json', 'qwen3_xml', 'qwen4', 'ripple', 'seed_oss', 'step3', 'step3p5', 'step5', 'xlam', 'zaya', 'zaya_xml']),
    "sglang": frozenset(['apertus2509', 'beam', 'cohere_command4', 'deepseekv3', 'deepseekv31', 'deepseekv32', 'deepseekv4', 'deepseekv41', 'dots', 'ernie55', 'flint', 'gemma4', 'gigachat3', 'gigachat35', 'gigachat4', 'glm', 'glm47', 'gpt-oss', 'granite_toolcall_parser', 'hermes', 'hunyuan', 'inkling', 'inkling2', 'interns1', 'iquest_q1', 'k2_horizon', 'kimi_k2', 'kimi_k3', 'lfm2', 'ling3', 'llama3', 'mimo', 'minicpm5', 'minimax-m2', 'minimax-m3', 'mistral', 'muse', 'nanbeige', 'poolside_v1', 'pythonic', 'qwen', 'qwen3_coder', 'qwen4', 'response_template', 'spark25', 'step3', 'step3p5', 'step5', 'trinity', 'xing4_0']),
    "lmdeploy": frozenset(['deepseek-v32', 'deepseek-v4', 'glm47', 'intern-s1', 'internlm', 'interns2-preview', 'kimi-k2', 'kimi_k2', 'llama3', 'qwen', 'qwen2d5', 'qwen3', 'qwen3coder']),
}


def test_every_parser_hint_is_a_registered_parser():
    assert set(th._PARSER_HINTS) == {"vllm", "sglang", "lmdeploy"}
    for stack, hints in th._PARSER_HINTS.items():
        for needle, parser in hints:
            assert parser in KNOWN_PARSERS[stack], (stack, needle, parser)


def test_every_parser_hint_stack_has_sources():
    for stack in th._PARSER_HINTS:
        sources = th.PARSER_SOURCES[stack]
        assert sources["registry"].startswith("https://github.com/") and sources["docs"].startswith("https://")


def test_removed_or_unknown_parser_names_are_gone():
    names = {(s, p) for s, hints in th._PARSER_HINTS.items() for _, p in hints}
    assert ("vllm", "jamba") not in names
    assert ("sglang", "qwen25") not in names


@pytest.mark.parametrize("stack,model,parser", [
    ("vllm", "Qwen/Qwen2.5-7B-Instruct", "hermes"),
    ("vllm", "Qwen/Qwen3-Coder-30B-A3B-Instruct", "qwen3_coder"),
    ("vllm", "Qwen/Qwen4-8B", "qwen4"),
    ("vllm", "meta-llama/Llama-4-Scout-17B-16E-Instruct", "llama4_pythonic"),
    ("vllm", "meta-llama/Llama-3.1-8B-Instruct", "llama3_json"),
    ("vllm", "deepseek-ai/DeepSeek-V3-0324", "deepseek_v3"),
    ("vllm", "deepseek-ai/DeepSeek-V3.1", "deepseek_v31"),
    ("vllm", "deepseek-ai/DeepSeek-V3.2", "deepseek_v32"),
    ("vllm", "ibm-granite/granite-3.1-8b-instruct", "granite"),
    ("vllm", "ibm-granite/granite-4.0-h-small", "granite4"),
    ("vllm", "ibm-granite/granite-4.2-8b", "granite_toolcall_parser"),
    ("vllm", "ai21labs/AI21-Jamba-Mini-1.6", None),
    ("sglang", "Qwen/Qwen2.5-7B-Instruct", "qwen"),
    ("sglang", "Qwen/Qwen4-8B", "qwen4"),
    ("sglang", "Qwen/Qwen3-Coder-480B-A35B-Instruct", "qwen3_coder"),
    ("sglang", "meta-llama/Llama-3.1-8B-Instruct", "llama3"),
    ("sglang", "deepseek-ai/DeepSeek-V3-0324", "deepseekv3"),
    ("sglang", "deepseek-ai/DeepSeek-V3.1", "deepseekv31"),
    ("sglang", "deepseek-ai/DeepSeek-V3.2-Exp", "deepseekv31"),
    ("sglang", "deepseek-ai/DeepSeek-V3.2", "deepseekv32"),
    ("lmdeploy", "internlm/internlm2_5-7b-chat", "internlm"),
    ("lmdeploy", "Qwen/Qwen2.5-7B-Instruct", "qwen"),
    ("lmdeploy", "Qwen/Qwen3-Coder-30B-A3B-Instruct", "qwen3coder"),
    ("lmdeploy", "meta-llama/Llama-3.1-8B-Instruct", "llama3"),
    ("ollama", "qwen2.5", None),
])
def test_parser_hint_picks_the_most_specific_family(stack, model, parser):
    assert th.parser_hint(stack, model) == parser
