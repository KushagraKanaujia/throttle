"""In-flight request dedup: concurrent identical requests share one backend call.

Dedup is reliability, not caching: nothing is kept after the call finishes,
and one caller's answer is never handed to another caller. Offline: the
backend is an httpx.MockTransport.
"""

from __future__ import annotations

import asyncio
import inspect
import json

import httpx
import pytest

from throttle import dedup
from throttle.cli import build_parser
from throttle.own.stacks import STACK_INFO, STACKS
from throttle.proxy import ProxyServer, create_app

CHAT = {"model": "m", "messages": [{"role": "user", "content": "same prompt"}]}
KEY_A = {"Authorization": "Bearer key-A"}
KEY_B = {"Authorization": "Bearer key-B"}
SALT = b"s" * 32


# ---------------------------------------------------------------------------
# dedup.py on its own
# ---------------------------------------------------------------------------


def test_module_does_not_depend_on_cache_embeddings_or_scope_keys():
    source = inspect.getsource(dedup)
    for word in ("cache", "embedding", "similarity", "scope", "expire"):
        assert word not in source.lower()


def test_caller_identity_hashes_the_key_and_never_holds_it():
    a = dedup.caller_identity({"authorization": "Bearer sk-secret-A"}, SALT)
    b = dedup.caller_identity({"authorization": "Bearer sk-secret-B"}, SALT)
    assert a and b and a != b
    assert "sk-secret" not in a
    assert dedup.caller_identity({"authorization": "Bearer sk-secret-A"}, SALT) == a
    assert dedup.caller_identity({"authorization": "Bearer sk-secret-A"}, b"t" * 32) != a


def test_caller_identity_from_api_key_or_explicit_caller_header():
    assert dedup.caller_identity({"x-api-key": "k"}, SALT)
    assert dedup.caller_identity({dedup.CALLER_HEADER: "team-a"}, SALT)
    assert dedup.caller_identity({dedup.CALLER_HEADER: "team-a"}, SALT) != dedup.caller_identity(
        {dedup.CALLER_HEADER: "team-b"}, SALT)
    # No key and no caller header: anonymous, never coalesced.
    assert dedup.caller_identity({}, SALT) is None
    assert dedup.caller_identity({"openai-organization": "org-1"}, SALT) is None


@pytest.mark.parametrize("header", ["openai-organization", "openai-project"])
def test_org_and_project_split_the_identity(header):
    base = {"authorization": "Bearer shared"}
    assert dedup.caller_identity({**base, header: "one"}, SALT) != dedup.caller_identity({**base, header: "two"}, SALT)


def test_key_is_canonical_over_body_key_order():
    a = dedup.request_key("POST", "/v1/chat/completions", {"model": "m", "temperature": 0, "messages": []}, "c")
    b = dedup.request_key("POST", "/v1/chat/completions", {"messages": [], "temperature": 0, "model": "m"}, "c")
    assert a == b


@pytest.mark.parametrize("change", [
    {"method": "PUT"}, {"path": "/v1/completions"}, {"caller": "other"},
    {"body": {**CHAT, "temperature": 0.7}}, {"body": {**CHAT, "model": "m2"}},
])
def test_key_differs_when_anything_differs(change):
    args = {"method": "POST", "path": "/v1/chat/completions", "body": CHAT, "caller": "c"}
    assert dedup.request_key(**args) != dedup.request_key(**{**args, **change})


@pytest.mark.parametrize("body,ok", [
    (CHAT, True),
    ({**CHAT, "stream": False}, True),
    ({**CHAT, "n": 1}, True),
    ({**CHAT, "stream": True}, False),
    ({**CHAT, "n": 2}, False),
    ({**CHAT, "n": "3"}, False),
])
def test_eligible_only_non_streaming_single_choice(body, ok):
    assert dedup.eligible(body) is ok


async def test_coalescer_shares_one_call_between_concurrent_waiters():
    co = dedup.Coalescer()
    calls = 0

    async def call():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        return {"answer": calls}

    results = await asyncio.gather(*[co.run("k", call) for _ in range(5)])
    assert calls == 1
    assert results == [{"answer": 1}] * 5
    assert co.coalesced == 4
    assert co.in_flight == 0


async def test_coalescer_waiters_get_independent_copies():
    co = dedup.Coalescer()

    async def call():
        await asyncio.sleep(0.01)
        return {"choices": [{"message": {"content": "x"}}]}

    a, b = await asyncio.gather(co.run("k", call), co.run("k", call))
    a["choices"][0]["message"]["content"] = "changed"
    assert b["choices"][0]["message"]["content"] == "x"


async def test_coalescer_keeps_nothing_after_completion():
    co = dedup.Coalescer()
    calls = 0

    async def call():
        nonlocal calls
        calls += 1
        return calls

    assert await co.run("k", call) == 1
    assert co.in_flight == 0
    assert await co.run("k", call) == 2
    assert co.coalesced == 0


async def test_coalescer_propagates_errors_to_every_waiter_and_does_not_reuse_them():
    co = dedup.Coalescer()
    calls = 0

    async def failing():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        raise RuntimeError("backend down")

    results = await asyncio.gather(*[co.run("k", failing) for _ in range(3)], return_exceptions=True)
    assert calls == 1
    assert all(isinstance(r, RuntimeError) and str(r) == "backend down" for r in results)
    assert co.in_flight == 0

    async def ok():
        return "fresh"

    assert await co.run("k", ok) == "fresh"


async def test_coalescer_different_keys_run_separately():
    co = dedup.Coalescer()
    calls = []

    async def call(name):
        calls.append(name)
        await asyncio.sleep(0.01)
        return name

    results = await asyncio.gather(co.run("a", lambda: call("a")), co.run("b", lambda: call("b")))
    assert sorted(calls) == ["a", "b"] and results == ["a", "b"]


async def test_cancelled_first_caller_does_not_cancel_the_others():
    co = dedup.Coalescer()

    async def call():
        await asyncio.sleep(0.05)
        return "done"

    first = asyncio.create_task(co.run("k", call))
    await asyncio.sleep(0)
    second = asyncio.create_task(co.run("k", call))
    await asyncio.sleep(0.01)
    first.cancel()
    assert await second == "done"
    with pytest.raises(asyncio.CancelledError):
        await first
    assert co.in_flight == 0


# ---------------------------------------------------------------------------
# Wired into throttle proxy
# ---------------------------------------------------------------------------


class Backend:
    def __init__(self, stack: str = "vllm", *, delay: float = 0.05, status: int = 200, stream: bool = False):
        self.path = STACK_INFO[stack].chat_path
        self.calls: list[httpx.Request] = []
        self.delay = delay
        self.status = status
        self.stream = stream

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == self.path
        self.calls.append(request)
        n = len(self.calls)
        await asyncio.sleep(self.delay)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": f"fail {n}"}})
        if self.stream:
            chunk = {"id": "s", "model": "m", "created": 1,
                     "choices": [{"index": 0, "delta": {"content": f"part{n}"}, "finish_reason": "stop"}]}
            return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
                                  headers={"content-type": "text/event-stream"})
        who = request.headers.get("authorization") or "anonymous"
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": f"answer {n} for {who}"},
                         "finish_reason": "stop"}],
        })


def _proxy(backend, **kwargs) -> ProxyServer:
    proxy = ProxyServer("http://backend.test", **kwargs)
    proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    return proxy


def _front(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080")


async def _post_many(proxy, bodies_and_headers):
    async with _front(proxy.app) as client:
        return await asyncio.gather(*[
            client.post("/v1/chat/completions", json=body, headers=headers)
            for body, headers in bodies_and_headers
        ])


def _text(resp):
    return resp.json()["choices"][0]["message"]["content"]


def test_dedup_is_on_by_default():
    assert ProxyServer("http://backend.test").enable_dedup is True
    assert inspect.signature(create_app).parameters["enable_dedup"].default is True


@pytest.mark.parametrize("stack", STACKS)
async def test_proxy_coalesces_concurrent_identical_requests(stack):
    backend = Backend(stack)
    proxy = _proxy(backend)
    results = await _post_many(proxy, [(CHAT, KEY_A)] * 4)
    assert len(backend.calls) == 1
    assert [r.status_code for r in results] == [200] * 4
    assert {_text(r) for r in results} == {"answer 1 for Bearer key-A"}
    async with _front(proxy.app) as client:
        health = (await client.get("/health")).json()
    assert health == {"status": "ok", "backend_calls": 1, "deduplicated_requests": 3}


@pytest.mark.parametrize("stack", STACKS)
async def test_proxy_never_hands_one_callers_answer_to_another(stack):
    backend = Backend(stack)
    proxy = _proxy(backend)
    results = await _post_many(proxy, [(CHAT, KEY_A), (CHAT, KEY_B), (CHAT, KEY_A), (CHAT, KEY_B)])
    assert len(backend.calls) == 2
    texts = [_text(r) for r in results]
    assert texts[0] == texts[2] and "key-A" in texts[0]
    assert texts[1] == texts[3] and "key-B" in texts[1]


async def test_proxy_explicit_caller_header_coalesces_without_a_key_and_is_not_forwarded():
    backend = Backend()
    proxy = _proxy(backend)
    team_a = {dedup.CALLER_HEADER: "team-a"}
    team_b = {dedup.CALLER_HEADER: "team-b"}
    await _post_many(proxy, [(CHAT, team_a), (CHAT, team_a), (CHAT, team_b)])
    assert len(backend.calls) == 2
    assert all(dedup.CALLER_HEADER not in c.headers for c in backend.calls)


async def test_proxy_anonymous_requests_are_not_coalesced():
    backend = Backend()
    proxy = _proxy(backend)
    await _post_many(proxy, [(CHAT, {})] * 3)
    assert len(backend.calls) == 3


async def test_proxy_different_bodies_are_not_coalesced():
    backend = Backend()
    proxy = _proxy(backend)
    other = {**CHAT, "temperature": 0.5}
    await _post_many(proxy, [(CHAT, KEY_A), (other, KEY_A)])
    assert len(backend.calls) == 2


@pytest.mark.parametrize("stack", STACKS)
async def test_proxy_streaming_requests_bypass_dedup(stack):
    backend = Backend(stack, stream=True)
    proxy = _proxy(backend)
    results = await _post_many(proxy, [({**CHAT, "stream": True}, KEY_A)] * 3)
    assert len(backend.calls) == 3
    assert all(r.headers["content-type"].startswith("text/event-stream") for r in results)


async def test_proxy_n_greater_than_one_bypasses_dedup():
    backend = Backend()
    proxy = _proxy(backend)
    await _post_many(proxy, [({**CHAT, "n": 2}, KEY_A)] * 3)
    assert len(backend.calls) == 3


@pytest.mark.parametrize("stack", STACKS)
async def test_proxy_error_reaches_every_waiter_and_is_not_reused(stack):
    backend = Backend(stack, status=503)
    proxy = _proxy(backend)
    results = await _post_many(proxy, [(CHAT, KEY_A)] * 3)
    assert len(backend.calls) == 1
    assert [r.status_code for r in results] == [503] * 3
    assert all(r.json() == {"error": {"message": "fail 1"}} for r in results)
    # The failed call is gone: the next request goes to the backend again.
    await _post_many(proxy, [(CHAT, KEY_A)])
    assert len(backend.calls) == 2


async def test_proxy_timeout_reaches_every_waiter():
    calls = 0

    async def slow(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        raise httpx.ReadTimeout("slow", request=request)

    proxy = _proxy(slow)
    results = await _post_many(proxy, [(CHAT, KEY_A)] * 3)
    assert calls == 1
    assert [r.status_code for r in results] == [504] * 3


async def test_proxy_sequential_repeats_reach_the_backend_each_time():
    backend = Backend(delay=0)
    proxy = _proxy(backend)
    for _ in range(3):
        await _post_many(proxy, [(CHAT, KEY_A)])
    assert len(backend.calls) == 3


async def test_proxy_with_dedup_off_forwards_every_request():
    backend = Backend()
    proxy = _proxy(backend, enable_dedup=False)
    results = await _post_many(proxy, [(CHAT, KEY_A)] * 4)
    assert len(backend.calls) == 4
    assert len({_text(r) for r in results}) == 4


def test_cli_has_no_dedup_flag_defaulting_to_on():
    parser = build_parser()
    assert parser.parse_args(["proxy", "--backend-url", "http://x"]).enable_dedup is True
    assert parser.parse_args(["proxy", "--backend-url", "http://x", "--no-dedup"]).enable_dedup is False
    sub = next(a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction")
    assert "--no-dedup" in sub.choices["proxy"].format_help()
