"""Throttle Proxy: OpenAI-compatible pass-through proxy for LLM inference backends.

This module provides a lightweight HTTP proxy server that sits in front of a
real inference backend and forwards /v1/chat/completions requests to it.
It stores no answers. Concurrent identical non-streaming requests from the same
caller share one backend call while it is in flight (see dedup.py; turn off
with enable_dedup=False / --no-dedup).

Verified compatible with Ollama. Expected compatible with vLLM, SGLang, LMDeploy,
and other OpenAI-compatible servers (GPU verification pending).

Agent Session Profiling: When enable_session_tracking=True, the proxy records
multi-turn agent sessions to ~/.throttle/sessions.db for analysis. Tracking is
async and adds <5ms overhead per request.

Single tenant: run one proxy per team or app, not one shared by unrelated
callers.

- The Authorization, x-api-key, OpenAI-Organization and OpenAI-Project
  headers are forwarded to the backend as they came and are never stored.
- When the proxy is bound to a loopback address, it only answers requests
  whose Host header is a loopback name (a DNS-rebinding guard, the same one
  the Throttle Console uses).
"""

import asyncio
import ipaddress
import json
import secrets
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse, StreamingResponse, JSONResponse

from . import dedup

# Headers that identify the caller. They are forwarded to the backend as they
# came and never stored.
IDENTITY_HEADERS = ("authorization", "x-api-key", "openai-organization", "openai-project")
_FORWARDED_NAMES = {
    "authorization": "Authorization",
    "x-api-key": "x-api-key",
    "openai-organization": "OpenAI-Organization",
    "openai-project": "OpenAI-Project",
}


def is_loopback_host(host: str) -> bool:
    """True for localhost and loopback IP literals (with or without [])."""
    host = (host or "").strip().strip("[]").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _host_name(header: str) -> str:
    """The host part of a Host header: 'a:80' -> 'a', '[::1]:80' -> '::1'."""
    header = (header or "").strip()
    if header.startswith("["):
        return header[1:].split("]", 1)[0]
    if header.count(":") == 1:
        return header.split(":", 1)[0]
    return header


class ProxyServer:
    """OpenAI-compatible pass-through proxy. Stores no answers; coalesces
    concurrent identical requests per caller unless ``enable_dedup`` is False."""

    def __init__(
        self,
        backend_url: str,
        *,
        # NOTE: 120s default is not evidence-based. 30s risks killing cold model loads and long generations.
        backend_timeout_seconds: float = 120.0,
        enable_session_tracking: bool = False,
        session_db_path: Optional[str] = None,
        lifespan=None,
        bind_host: Optional[str] = None,
        enable_dedup: bool = True,
    ):
        """``bind_host``: the address the server listens on. When it is a
        loopback address, requests whose Host header is not a loopback name
        get 403. None (in-process use, tests) applies no Host check."""
        self.backend_url = backend_url.rstrip("/")
        self.bind_host = bind_host
        self._host_guard = bind_host is not None and is_loopback_host(bind_host)
        self.backend_timeout_seconds = backend_timeout_seconds
        self.enable_session_tracking = enable_session_tracking
        self.enable_dedup = enable_dedup
        # Per-process salt for the caller hash; the hash never leaves memory.
        self._dedup_salt = secrets.token_bytes(32)
        self._coalescer = dedup.Coalescer()

        # Session tracking (optional)
        self._session_tracker = None
        # Strong references to in-flight record_turn tasks (asyncio only keeps
        # weak references, so un-referenced tasks can be garbage collected).
        self._session_tasks: set = set()
        if self.enable_session_tracking:
            from pathlib import Path

            from .sessions import SessionTracker

            self._session_tracker = SessionTracker(
                db_path=Path(session_db_path).expanduser() if session_db_path else None
            )

        self.app = FastAPI(title="Throttle Proxy", version="0.3.0", lifespan=lifespan)
        if self._host_guard:
            @self.app.middleware("http")
            async def _loopback_host_guard(request: Request, call_next):  # type: ignore[no-untyped-def]
                # DNS-rebinding guard: a loopback-bound proxy only answers to
                # loopback host names.
                if not is_loopback_host(_host_name(request.headers.get("host", ""))):
                    return PlainTextResponse("forbidden host", status_code=403)
                return await call_next(request)
        self.app.post("/v1/chat/completions")(self.chat_completions)
        self.app.get("/health")(self.health)

        # HTTP client for backend requests
        self._client: Optional[httpx.AsyncClient] = None

        # Backend call counter
        self._backend_calls = 0

    async def startup(self):
        """Initialize HTTP client and session tracker."""
        self._client = httpx.AsyncClient(timeout=self.backend_timeout_seconds)

        if self._session_tracker:
            await self._session_tracker.start_background_flush()

    async def shutdown(self):
        """Cleanup HTTP client and session tracker."""
        if self._session_tasks:
            await asyncio.gather(*list(self._session_tasks), return_exceptions=True)
        if self._session_tracker:
            await self._session_tracker.shutdown()

        if self._client:
            await self._client.aclose()

    async def health(self):
        """Health check endpoint."""
        return {
            "status": "ok",
            "backend_calls": self._backend_calls,
            "deduplicated_requests": self._coalescer.coalesced,
        }

    @staticmethod
    def _forward_headers(headers: Any) -> Dict[str, str]:
        out = {"Content-Type": "application/json"}
        for name in IDENTITY_HEADERS:
            value = headers.get(name)
            if value:
                out[_FORWARDED_NAMES[name]] = value
        return out

    async def _sse_response(
        self, response: Dict[str, Any]
    ) -> AsyncIterator[str]:
        """Re-stream an assembled backend response as SSE chunks, so streaming
        clients get the chunk shape they expect."""

        # First chunk with role
        first_chunk = {
            "id": response.get("id", "chatcmpl-throttle"),
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": response.get("model", "unknown"),
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(first_chunk)}\n\n"
        await asyncio.sleep(0.001)  # Small delay to simulate streaming

        # Content chunks
        content = response.get("choices", [{}])[0].get("message", {}).get("content", "")
        # Split content into small chunks to simulate real streaming
        chunk_size = 10
        for i in range(0, len(content), chunk_size):
            chunk_content = content[i:i+chunk_size]
            content_chunk = {
                "id": response.get("id", "chatcmpl-throttle"),
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": response.get("model", "unknown"),
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": chunk_content},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(content_chunk)}\n\n"
            await asyncio.sleep(0.001)

        # Final chunk with finish_reason
        final_chunk = {
            "id": response.get("id", "chatcmpl-throttle"),
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": response.get("model", "unknown"),
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": response.get("choices", [{}])[0].get("finish_reason", "stop"),
                }
            ],
        }
        yield f"data: {json.dumps(final_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    async def _make_backend_request(
        self,
        request_body: Dict[str, Any],
        headers: Dict[str, str],
        is_streaming: bool,
    ) -> Dict[str, Any]:
        """Make the actual backend request and return the complete response.

        For non-streaming: returns response directly.
        For streaming: accumulates the stream and returns complete response.
        """
        self._backend_calls += 1

        # One backend for every request (per-model routing was removed in v0.9.0)
        backend_url = self.backend_url

        if is_streaming:
            # For streaming, accumulate the complete response
            accumulated_content = []
            response_metadata = {}

            async with self._client.stream(
                "POST",
                f"{backend_url}/v1/chat/completions",
                json=request_body,
                headers=headers,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str.strip() == "[DONE]":
                            continue

                        try:
                            chunk = json.loads(data_str)

                            if not response_metadata:
                                response_metadata["id"] = chunk.get("id", "")
                                response_metadata["model"] = chunk.get("model", "")
                                response_metadata["created"] = chunk.get("created", int(time.time()))

                            for choice in chunk.get("choices", []):
                                delta = choice.get("delta", {})
                                if "content" in delta:
                                    accumulated_content.append(delta["content"])
                                if choice.get("finish_reason"):
                                    response_metadata["finish_reason"] = choice["finish_reason"]
                        except json.JSONDecodeError:
                            pass

            full_content = "".join(accumulated_content)
            return {
                "id": response_metadata.get("id", ""),
                "object": "chat.completion",
                "created": response_metadata.get("created", int(time.time())),
                "model": response_metadata.get("model", ""),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": full_content,
                        },
                        "finish_reason": response_metadata.get("finish_reason", "stop"),
                    }
                ],
            }
        else:
            # Non-streaming request
            response = await self._client.post(
                f"{backend_url}/v1/chat/completions",
                json=request_body,
                headers=headers,
            )
            response.raise_for_status()
            return response.json()

    def _track_session_turn(
        self,
        request: Request,
        request_body: Dict[str, Any],
        response: Dict[str, Any],
        latency_ms: float,
        ttft_ms: Optional[float],
        started_at: float,
    ) -> None:
        """Record a turn in the background; profiling must never affect the response."""
        if not self._session_tracker:
            return
        task = asyncio.create_task(
            self._session_tracker.record_turn(
                request=request,
                request_body=request_body,
                response=response,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                started_at=started_at,
            )
        )
        self._session_tasks.add(task)

        def _done(t: asyncio.Task) -> None:
            self._session_tasks.discard(t)
            if not t.cancelled() and t.exception() is not None:
                import sys

                print(f"Session tracking error: {t.exception()!r}", file=sys.stderr)

        task.add_done_callback(_done)

    async def chat_completions(self, request: Request):
        """Handle /v1/chat/completions: forward to the backend, return its answer.

        Concurrent identical requests from the same caller share one backend
        call (dedup.py) unless dedup is off."""
        start_time = time.perf_counter()
        started_at_wall = time.time()  # wall-clock arrival, for session gap timing
        request_body = await request.json()
        is_streaming = request_body.get("stream", False)
        headers = self._forward_headers(request.headers)

        def call():
            return self._make_backend_request(request_body, headers, is_streaming)

        key = None
        if self.enable_dedup and dedup.eligible(request_body):
            caller = dedup.caller_identity(request.headers, self._dedup_salt)
            if caller is not None:
                key = dedup.request_key(request.method, request.url.path, request_body, caller)
        try:
            response_data = await (self._coalescer.run(key, call) if key else call())
        except httpx.TimeoutException:
            return JSONResponse(status_code=504, content={"error": "Backend request timed out"})
        except httpx.HTTPStatusError as e:
            try:
                error_body = e.response.json()
            except Exception:
                error_body = {"error": e.response.text or str(e)}
            return JSONResponse(content=error_body, status_code=e.response.status_code)
        total_latency_ms = (time.perf_counter() - start_time) * 1000
        self._track_session_turn(request, request_body, response_data, total_latency_ms, None, started_at_wall)
        if is_streaming:
            return StreamingResponse(self._sse_response(response_data), media_type="text/event-stream")
        return JSONResponse(response_data)


def create_app(
    backend_url: str,
    # NOTE: 120s default is not evidence-based. 30s risks killing cold model loads and long generations.
    backend_timeout_seconds: float = 120.0,
    enable_session_tracking: bool = False,
    session_db_path: Optional[str] = None,
    host: Optional[str] = "127.0.0.1",
    enable_dedup: bool = True,
) -> FastAPI:
    """Factory function to create a proxy app.

    ``host`` is the address the server will listen on; when it is a loopback
    address only loopback Host headers are answered (pass None to skip the
    check, e.g. behind your own reverse proxy).
    """
    # ProxyServer will be captured by the lifespan closure
    proxy = None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Startup
        await proxy.startup()
        yield
        # Shutdown
        await proxy.shutdown()

    proxy = ProxyServer(
        backend_url,
        backend_timeout_seconds=backend_timeout_seconds,
        enable_session_tracking=enable_session_tracking,
        session_db_path=session_db_path,
        lifespan=lifespan,
        bind_host=host,
        enable_dedup=enable_dedup,
    )

    return proxy.app
