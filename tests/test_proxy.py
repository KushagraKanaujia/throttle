"""Tests for the Throttle proxy server with real HTTP clients."""

import asyncio
import os
from multiprocessing import Process

import httpx
import pytest

from throttle.proxy import create_app

# OpenAI SDKs always send a key; the proxy forwards it as sent.
AUTH = {"Authorization": "Bearer test-key"}

# Backend configuration from environment
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:11434")
BACKEND_MODEL = os.getenv("BACKEND_MODEL", "llama3.2:1b")


def is_backend_available(backend_url: str) -> bool:
    """Check if backend is reachable.

    Tries both Ollama-specific endpoint and generic health endpoint.
    """
    try:
        # Try Ollama-specific endpoint
        response = httpx.get(f"{backend_url.rstrip('/')}/api/tags", timeout=5.0)
        if response.status_code == 200:
            return True
    except Exception:
        pass

    try:
        # Try generic health endpoint
        response = httpx.get(f"{backend_url.rstrip('/')}/health", timeout=5.0)
        if response.status_code == 200:
            return True
    except Exception:
        pass

    try:
        # Try OpenAI-compatible models endpoint
        response = httpx.get(f"{backend_url.rstrip('/')}/v1/models", timeout=5.0)
        if response.status_code == 200:
            return True
    except Exception:
        pass

    return False


def run_proxy_server(port: int):
    """Run the proxy server in a separate process."""
    import uvicorn
    app = create_app(backend_url=BACKEND_URL)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")


@pytest.mark.skipif(
    not is_backend_available(BACKEND_URL),
    reason=f"Integration test requires real backend at {BACKEND_URL}"
)
@pytest.mark.asyncio
async def test_proxy_forwards_every_request_with_real_http_client():
    """A real HTTP client gets backend answers; repeats go to the backend too."""
    proxy_port = 58080
    proxy_process = Process(target=run_proxy_server, args=(proxy_port,))
    proxy_process.start()
    await asyncio.sleep(2)

    try:
        async with httpx.AsyncClient(timeout=60.0, headers=AUTH) as client:
            request_body = {
                "model": BACKEND_MODEL,
                "messages": [{"role": "user", "content": "What is 2+2? Answer briefly."}],
                "max_tokens": 20,
            }
            for _ in range(2):
                response = await client.post(
                    f"http://127.0.0.1:{proxy_port}/v1/chat/completions", json=request_body
                )
                assert response.status_code == 200
                assert response.json()["choices"][0]["message"]["content"]

            health = await client.get(f"http://127.0.0.1:{proxy_port}/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok", "backend_calls": 2, "deduplicated_requests": 0}
    finally:
        proxy_process.terminate()
        proxy_process.join(timeout=5)
        if proxy_process.is_alive():
            proxy_process.kill()


@pytest.mark.skipif(
    not is_backend_available(BACKEND_URL),
    reason=f"Integration test requires real backend at {BACKEND_URL}"
)
@pytest.mark.asyncio
async def test_proxy_streaming_with_real_http_client():
    """Streaming requests come back as SSE chunks ending in [DONE]."""
    proxy_port = 58081
    proxy_process = Process(target=run_proxy_server, args=(proxy_port,))
    proxy_process.start()
    await asyncio.sleep(2)

    try:
        async with httpx.AsyncClient(timeout=60.0, headers=AUTH) as client:
            request_body = {
                "model": BACKEND_MODEL,
                "messages": [{"role": "user", "content": "Count from 1 to 3"}],
                "max_tokens": 20,
                "stream": True,
            }
            async with client.stream(
                "POST",
                f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                json=request_body,
            ) as response:
                assert response.status_code == 200
                chunks = [line async for line in response.aiter_lines() if line.startswith("data: ")]
            assert len(chunks) > 1
            assert chunks[-1].strip() == "data: [DONE]"
    finally:
        proxy_process.terminate()
        proxy_process.join(timeout=5)
        if proxy_process.is_alive():
            proxy_process.kill()
