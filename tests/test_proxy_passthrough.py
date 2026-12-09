"""`throttle proxy` is a pass-through: it stores no answers. Requests that do not
overlap in time each reach the backend (in-flight dedup is in test_dedup.py).

Offline: the backend is an httpx.MockTransport. The proxy speaks the
OpenAI-compatible chat API, so it is tested against each self-hosted stack's
chat path (all four serve /v1/chat/completions).
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from throttle.own.stacks import STACK_INFO, STACKS
from throttle.proxy import ProxyServer

CHAT = {"model": "m", "messages": [{"role": "user", "content": "same prompt every time"}]}
AUTH = {"Authorization": "Bearer key-A"}


def _completion(text: str) -> dict:
    return {
        "id": "x", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
    }


class Backend:
    """Numbers its answers so a reused answer would be visible."""

    def __init__(self, stack: str, *, delay: float = 0.0, status: int = 200, stream: bool = False) -> None:
        self.path = STACK_INFO[stack].chat_path
        self.calls: list[httpx.Request] = []
        self.delay = delay
        self.status = status
        self.stream = stream

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == self.path
        self.calls.append(request)
        n = len(self.calls)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "model not found"}})
        if self.stream:
            chunks = [
                {"id": "s", "model": "m", "created": 1, "choices": [{"index": 0, "delta": {"content": f"part{n} "}}]},
                {"id": "s", "model": "m", "created": 1,
                 "choices": [{"index": 0, "delta": {"content": "end"}, "finish_reason": "stop"}]},
            ]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        who = request.headers.get("authorization") or "anonymous"
        return httpx.Response(200, json=_completion(f"answer {n} for {who}"))


def _proxy(backend, **kwargs) -> ProxyServer:
    proxy = ProxyServer("http://backend.test", **kwargs)
    proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    return proxy


def _front(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080")


def _text(resp: httpx.Response) -> str:
    return resp.json()["choices"][0]["message"]["content"]


@pytest.mark.parametrize("stack", STACKS)
async def test_repeated_identical_requests_each_reach_the_backend(stack):
    backend = Backend(stack)
    proxy = _proxy(backend)
    async with _front(proxy.app) as client:
        first = await client.post("/v1/chat/completions", json=CHAT, headers=AUTH)
        second = await client.post("/v1/chat/completions", json=CHAT, headers=AUTH)
    assert len(backend.calls) == 2
    assert _text(first) == "answer 1 for Bearer key-A"
    assert _text(second) == "answer 2 for Bearer key-A"


@pytest.mark.parametrize("stack", STACKS)
async def test_concurrent_identical_requests_are_not_merged_with_dedup_off(stack):
    backend = Backend(stack, delay=0.05)
    proxy = _proxy(backend, enable_dedup=False)
    async with _front(proxy.app) as client:
        results = await asyncio.gather(
            *[client.post("/v1/chat/completions", json=CHAT, headers=AUTH) for _ in range(4)]
        )
    assert len(backend.calls) == 4
    assert all(r.status_code == 200 for r in results)
    assert len({_text(r) for r in results}) == 4


@pytest.mark.parametrize("stack", STACKS)
async def test_requests_without_a_key_are_forwarded(stack):
    backend = Backend(stack)
    proxy = _proxy(backend)
    async with _front(proxy.app) as client:
        resp = await client.post("/v1/chat/completions", json=CHAT)
    assert resp.status_code == 200
    assert _text(resp) == "answer 1 for anonymous"


@pytest.mark.parametrize("header", ["Authorization", "x-api-key", "OpenAI-Organization", "OpenAI-Project"])
async def test_identity_headers_are_forwarded_as_sent(header):
    backend = Backend("vllm")
    proxy = _proxy(backend)
    async with _front(proxy.app) as client:
        await client.post("/v1/chat/completions", json=CHAT, headers={header: "one"})
        await client.post("/v1/chat/completions", json=CHAT, headers={header: "two"})
    assert [c.headers.get(header) for c in backend.calls] == ["one", "two"]


@pytest.mark.parametrize("stack", STACKS)
async def test_streaming_request_returns_sse_from_the_backend(stack):
    backend = Backend(stack, stream=True)
    proxy = _proxy(backend)
    body = {**CHAT, "stream": True}
    async with _front(proxy.app) as client:
        texts = []
        for _ in range(2):
            resp = await client.post("/v1/chat/completions", json=body, headers=AUTH)
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            lines = [ln[6:] for ln in resp.text.splitlines() if ln.startswith("data: ")]
            assert lines[-1] == "[DONE]"
            texts.append("".join(
                json.loads(ln)["choices"][0]["delta"].get("content", "") for ln in lines[:-1]
            ))
    assert texts == ["part1 end", "part2 end"]
    assert len(backend.calls) == 2


@pytest.mark.parametrize("stack", STACKS)
async def test_backend_errors_pass_through_every_time(stack):
    backend = Backend(stack, status=404)
    proxy = _proxy(backend)
    async with _front(proxy.app) as client:
        for _ in range(2):
            resp = await client.post("/v1/chat/completions", json=CHAT, headers=AUTH)
            assert resp.status_code == 404
            assert resp.json() == {"error": {"message": "model not found"}}
    assert len(backend.calls) == 2


async def test_backend_timeout_is_504():
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    proxy = _proxy(slow)
    async with _front(proxy.app) as client:
        resp = await client.post("/v1/chat/completions", json=CHAT, headers=AUTH)
    assert resp.status_code == 504


async def test_health_reports_backend_calls_and_nothing_about_a_cache():
    backend = Backend("ollama")
    proxy = _proxy(backend)
    async with _front(proxy.app) as client:
        await client.post("/v1/chat/completions", json=CHAT, headers=AUTH)
        health = (await client.get("/health")).json()
    assert health == {"status": "ok", "backend_calls": 1, "deduplicated_requests": 0}


def test_proxy_keeps_no_response_store():
    proxy = ProxyServer("http://backend.test")
    for name in ("cache", "_caller_scope", "_extract_scope_key", "enable_cache"):
        assert not hasattr(proxy, name)
