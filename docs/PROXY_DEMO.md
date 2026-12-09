# Throttle Proxy - OpenAI-Compatible Pass-Through Proxy

`throttle proxy` is a small HTTP server that sits in front of one inference
server and forwards `/v1/chat/completions` requests to it. It stores no
answers. Concurrent identical requests from the same caller share one backend
call while it is in flight (see [Request dedup](#request-dedup)). Its main use is the agent session
profiler (`--enable-session-tracking`, see `throttle sessions`).

**Verified compatible:** Ollama (CI integration tests)
**Expected compatible:** vLLM, SGLang, LMDeploy (GPU verification pending - see `validation/gpu_backend_verification.sh`)

## Quick Start

### 1. Start Ollama

```bash
# Install Ollama from https://ollama.com/download if not already installed
ollama pull llama3.2:1b
ollama serve  # Leave running in background
```

### 2. Start the Proxy

The proxy appends `/v1/chat/completions` to the backend URL itself, so give the
base URL (a trailing `/v1` is accepted too):

```bash
throttle proxy --backend-url http://localhost:11434 --port 8080
```

You should see:
```
Starting Throttle proxy server on 127.0.0.1:8080
Backend: http://localhost:11434
```

### 3. Send a Request

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer any-value" \
  -d '{
    "model": "llama3.2:1b",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 50
  }'
```

The answer is the backend's answer, unchanged.

### 4. Check Health

```bash
curl http://localhost:8080/health
```

```json
{"status": "ok", "backend_calls": 1, "deduplicated_requests": 0}
```

`backend_calls` counts requests sent to the backend since the proxy started.
Send the same request twice, one after the other, and it reads 2.
`deduplicated_requests` counts requests answered by another request's
in-flight backend call.

## Configuration Options

| Option | Default | Description |
|--------|---------|-------------|
| `--backend-url` | *required* | Backend inference server URL |
| `--host` | `127.0.0.1` | Proxy server host |
| `--port` | `8080` | Proxy server port |
| `--backend-timeout-seconds` | `120.0` | Backend request timeout |
| `--no-dedup` | dedup on | Send every request to the backend, even concurrent identical ones |
| `--enable-session-tracking` | off | Record agent sessions to `~/.throttle/sessions.db` |

## Behavior

- **Headers:** `Authorization`, `x-api-key`, `OpenAI-Organization` and
  `OpenAI-Project` are forwarded as sent and never stored.
- **Streaming:** a streaming request is read in full from the backend, then sent
  to the client as SSE chunks ending in `data: [DONE]`. Time to first token is
  not preserved through the proxy.
- **Backend error (4xx/5xx):** the client gets the backend's status code and
  error body.
- **Backend timeout:** the client gets HTTP 504.
- **Loopback guard:** bound to a loopback address, the proxy only answers
  requests whose Host header is a loopback name.

## Request dedup

On by default. Turn it off with `--no-dedup`.

When the same caller sends the same request again before the first one is
answered (a client retry, a fan-out bug), the backend gets one call and every
waiting client gets its own copy of that answer.

- **Same request:** same method, path and JSON body (key order does not matter).
- **Same caller:** same `Authorization` or `x-api-key`, plus the same
  `OpenAI-Organization`, `OpenAI-Project` and `X-Throttle-Caller` headers.
  The proxy keeps only a salted hash of these, in memory.
  `X-Throttle-Caller` names a caller that has no key; it is not forwarded.
  A request with no key and no `X-Throttle-Caller` is never coalesced.
- **Only** non-streaming requests that ask for one choice (`n` absent or 1).
  Streaming requests and `n` > 1 always go to the backend.
- **Nothing is kept** once the call finishes. A request that arrives after
  the answer came back goes to the backend again.
- **Errors:** a backend error or timeout reaches every waiting client. The
  failed call is not reused.

## Limitations

- **Single tenant:** run one proxy per team or app.
- **Chat completions only:** other OpenAI endpoints are not proxied.
- **No authentication of its own:** keys are passed through to the backend.
