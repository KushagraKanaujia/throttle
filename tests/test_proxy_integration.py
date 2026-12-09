"""Integration tests for proxy against a real inference backend.

These tests verify that the pass-through proxy forwards every request, streams,
and propagates errors, with real HTTP calls against OpenAI-compatible backends.

Backend and model can be configured via environment variables:
- BACKEND_URL: Backend server URL (default: http://localhost:11434 for Ollama)
- BACKEND_URL_2: Secondary backend URL for MODEL_2 (default: same as BACKEND_URL)
- BACKEND_MODEL: Model name (default: llama3.2:1b for Ollama)
- BACKEND_MODEL_2: Secondary model name (default: llama3.2:3b for Ollama)

Tests are skipped if no backend is available rather than failing.
"""

import asyncio
import json
import os
import time
import unittest
from typing import List, Dict, Any

import httpx
import pytest
import uvicorn

from throttle.proxy import ProxyServer

# OpenAI SDKs always send a key; the proxy forwards it as sent.
AUTH = {"Authorization": "Bearer test-key"}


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


BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:11434")
BACKEND_URL_2 = os.getenv("BACKEND_URL_2", os.getenv("BACKEND_URL", "http://localhost:11434"))
BACKEND_MODEL = os.getenv("BACKEND_MODEL", "llama3.2:1b")
BACKEND_MODEL_2 = os.getenv("BACKEND_MODEL_2", "llama3.2:3b")
SKIP_REASON = f"Backend not available at {BACKEND_URL}"


@pytest.mark.skipif(not is_backend_available(BACKEND_URL), reason=SKIP_REASON)
class ProxyIntegrationTests(unittest.IsolatedAsyncioTestCase):
    """Integration tests with real Ollama backend."""

    async def asyncSetUp(self):
        """Start the proxy server."""
        # Build model-to-backend mapping
        # If BACKEND_URL_2 differs from BACKEND_URL, route BACKEND_MODEL_2 to it
        model_backends = {}
        if BACKEND_URL_2 != BACKEND_URL:
            model_backends[BACKEND_MODEL_2] = BACKEND_URL_2

        self.proxy = ProxyServer(
            backend_url=BACKEND_URL,
            model_backends=model_backends if model_backends else None,
        )

        app = self.proxy.app

        @app.on_event("startup")
        async def startup():
            await self.proxy.startup()

        @app.on_event("shutdown")
        async def shutdown():
            await self.proxy.shutdown()

        # Use random port
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
        self.server = uvicorn.Server(config)

        # Start server in background
        self.server_task = asyncio.create_task(self.server.serve())
        await asyncio.sleep(1)  # Wait for server to start

        # Get the actual port assigned
        self.proxy_port = self.server.servers[0].sockets[0].getsockname()[1]
        self.proxy_url = f"http://127.0.0.1:{self.proxy_port}/v1"

    async def asyncTearDown(self):
        """Stop proxy server."""
        if hasattr(self, 'server'):
            self.server.should_exit = True
            await self.server_task

    async def _make_request(
        self,
        messages: List[Dict[str, str]],
        model: str = None,
        stream: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """Make chat completion request through proxy."""
        if model is None:
            model = BACKEND_MODEL

        async with httpx.AsyncClient(timeout=60.0, headers=AUTH) as client:
            payload = {
                "model": model,
                "messages": messages,
                "stream": stream,
                **kwargs
            }
            response = await client.post(
                f"{self.proxy_url}/chat/completions",
                json=payload,
            )
            response.raise_for_status()

            if stream:
                # Collect all chunks
                chunks = []
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data != "[DONE]":
                            chunks.append(json.loads(data))
                return {"chunks": chunks}
            else:
                return response.json()

    async def _get_health(self) -> Dict[str, Any]:
        """Get proxy health metrics."""
        async with httpx.AsyncClient() as client:
            response = await client.get(f"http://127.0.0.1:{self.proxy_port}/health")
            response.raise_for_status()
            return response.json()

    async def test_repeated_request_reaches_backend_each_time(self):
        """No answer is stored: an exact repeat goes to the backend again."""
        messages = [{"role": "user", "content": "What is 2+2?"}]
        before = (await self._get_health())["backend_calls"]

        for _ in range(2):
            response = await self._make_request(messages, max_tokens=20)
            self.assertTrue(response["choices"][0]["message"]["content"])

        after = (await self._get_health())["backend_calls"]
        self.assertEqual(after, before + 2)

    async def test_concurrent_identical_requests_each_reach_backend(self):
        """Concurrent identical requests are not merged."""
        messages = [{"role": "user", "content": "Say hello in one word."}]
        before = (await self._get_health())["backend_calls"]

        results = await asyncio.gather(
            *[self._make_request(messages, max_tokens=10) for _ in range(3)]
        )
        self.assertEqual(len(results), 3)

        after = (await self._get_health())["backend_calls"]
        self.assertEqual(after, before + 3)

    async def test_streaming_response(self):
        """Streaming requests come back as SSE chunks with content."""
        messages = [{"role": "user", "content": "Count from 1 to 3"}]
        result = await self._make_request(messages, stream=True, max_tokens=20)
        content = "".join(
            chunk["choices"][0]["delta"].get("content", "")
            for chunk in result["chunks"]
            if chunk.get("choices")
        )
        self.assertTrue(content)

    async def test_backend_error_propagation(self):
        """Backend errors propagate with their status, every time."""
        messages = [{"role": "user", "content": "test"}]
        before = (await self._get_health())["backend_calls"]

        for _ in range(2):
            with self.assertRaises(httpx.HTTPStatusError) as cm:
                await self._make_request(messages, model="nonexistent-model-12345")
            self.assertEqual(cm.exception.response.status_code, 404)

        after = (await self._get_health())["backend_calls"]
        self.assertEqual(after, before + 2)
