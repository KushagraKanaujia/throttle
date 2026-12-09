"""In-flight request dedup: concurrent identical requests share one backend call.

This is a reliability feature, not answer storage. When the same caller sends
the same request several times before the first one is answered (client
retries, a fan-out bug, a thundering herd), the backend sees one call and every
waiter gets its own copy of that one answer. The entry is dropped the moment
the call finishes, whether it succeeded or failed, so the next request always
goes to the backend.

Rules:

- The key is method + path + canonical JSON body + caller identity, hashed.
- The caller identity is a salted HMAC of the API key headers (Authorization,
  x-api-key) plus OpenAI-Organization, OpenAI-Project and the explicit
  ``X-Throttle-Caller`` header. A request with no API key and no caller header
  is anonymous and is never coalesced, so one caller's answer is never handed
  to another caller.
- Only non-streaming requests that ask for one choice (``n`` absent or 1).
- An error or exception reaches every waiter. A failed call is not reused.
- The shared call runs as its own task: if the first client disconnects, the
  other waiters still get the answer.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import hmac
import json
from typing import Any, Awaitable, Callable, Mapping, Optional

# Optional header a client can send to name itself when it has no API key, or
# to split traffic that shares one key. It is read by the proxy and not
# forwarded to the backend.
CALLER_HEADER = "x-throttle-caller"

_KEY_HEADERS = ("authorization", "x-api-key")
_IDENTITY_HEADERS = ("authorization", "x-api-key", "openai-organization", "openai-project", CALLER_HEADER)


def caller_identity(headers: Mapping[str, str], salt: bytes) -> Optional[str]:
    """Salted hash of who is calling, or None for an anonymous request.

    ``headers`` must answer lower-case names (Starlette headers and plain
    dicts with lower-case keys both do). The raw values are never kept.
    """
    if not any(headers.get(name) for name in (*_KEY_HEADERS, CALLER_HEADER)):
        return None
    parts = [[name, headers.get(name) or ""] for name in _IDENTITY_HEADERS]
    payload = json.dumps(parts, separators=(",", ":")).encode("utf-8")
    return hmac.new(salt, payload, hashlib.sha256).hexdigest()


def eligible(body: Any) -> bool:
    """True for a JSON object body that is non-streaming and asks for one choice."""
    if not isinstance(body, dict):
        return False
    if body.get("stream") not in (None, False):
        return False
    n = body.get("n")
    return n is None or (n == 1 and not isinstance(n, bool))


def request_key(method: str, path: str, body: Any, caller: str) -> str:
    """Hash of method, path, canonical JSON body and caller identity."""
    canonical = json.dumps(
        [method.upper(), path, body, caller], sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Coalescer:
    """Runs one call per key at a time; concurrent callers with the same key wait for it."""

    def __init__(self) -> None:
        self._calls: dict[str, asyncio.Task] = {}
        self.coalesced = 0  # requests answered by another request's backend call

    @property
    def in_flight(self) -> int:
        return len(self._calls)

    async def run(self, key: str, call: Callable[[], Awaitable[Any]]) -> Any:
        task = self._calls.get(key)
        if task is None:
            task = asyncio.ensure_future(call())
            self._calls[key] = task
            task.add_done_callback(lambda t, k=key: self._finished(k, t))
        else:
            self.coalesced += 1
        # Each caller gets its own copy, so no caller can change another's answer.
        return copy.deepcopy(await asyncio.shield(task))

    def _finished(self, key: str, task: asyncio.Task) -> None:
        if self._calls.get(key) is task:
            del self._calls[key]
        if not task.cancelled():
            task.exception()  # mark retrieved even if every waiter went away
