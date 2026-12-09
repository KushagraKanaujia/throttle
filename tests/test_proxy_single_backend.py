"""The legacy proxy sends every request to its one backend.

Per-model backend routing (``model_backends``) was removed in v0.9.0: the
proxy no longer picks a backend per request.
"""

import inspect
import unittest
from unittest.mock import AsyncMock, MagicMock

import pytest

from throttle.proxy import ProxyServer, create_app


def test_model_backends_is_no_longer_accepted():
    with pytest.raises(TypeError):
        ProxyServer(backend_url="http://default-backend:7000", model_backends={"model-a": "http://a:8000"})
    assert "model_backends" not in inspect.signature(ProxyServer.__init__).parameters
    assert "model_backends" not in inspect.signature(create_app).parameters
    proxy = ProxyServer(backend_url="http://default-backend:7000")
    assert not hasattr(proxy, "model_backends") and not hasattr(proxy, "_get_backend_url")


class TestOneBackend(unittest.IsolatedAsyncioTestCase):
    async def test_every_model_goes_to_the_one_backend(self):
        proxy = ProxyServer(backend_url="http://default-backend:7000/")
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=MagicMock(json=lambda: {}))
        proxy._client = mock_client
        for model in ("model-a", "model-b", "model-c"):
            await proxy._make_backend_request({"model": model, "messages": [{"role": "user", "content": "t"}]},
                                              {}, "t", is_streaming=False)
        urls = [call[0][0] for call in mock_client.post.call_args_list]
        self.assertEqual(urls, ["http://default-backend:7000/v1/chat/completions"] * 3)
