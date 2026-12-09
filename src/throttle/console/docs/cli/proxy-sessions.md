# proxy and sessions

*An optional pass-through proxy and agent-session profiler.*

## Pass-through proxy

```bash
throttle proxy --backend-url http://localhost:11434 --port 8090
```

An OpenAI-compatible server (`/v1/chat/completions`, `/health`) that sits in front of your inference server: change your client's base URL to it. The proxy stores no answers. Concurrent identical non-streaming requests from the same caller (same key, or same `X-Throttle-Caller` header) share one backend call while it is in flight; errors reach every waiting client and nothing is kept afterwards. Turn this off with `--no-dedup`. `/health` returns `{"status": "ok", "backend_calls": N, "deduplicated_requests": M}`. Verified against Ollama; vLLM, SGLang and LMDeploy are expected to work but not yet verified through the proxy on a GPU.

## Agent session profiler

```bash
throttle proxy --backend-url http://localhost:11434 --port 8091 --enable-session-tracking
throttle sessions
throttle sessions <session-id>
```

Records every turn's timing and token counts to `~/.throttle/sessions.db` and shows where an agent's wall-clock time goes (generating vs waiting on the client), an estimate of redundant prefill, and rule-based suggestions naming backend flags to check. Prompt and completion text are never stored, only content hashes, timings and token counts.

<details><summary>Full `throttle proxy --help` output</summary>

```text
usage: throttle proxy [-h] --backend-url BACKEND_URL [--host HOST]
                      [--port PORT]
                      [--backend-timeout-seconds BACKEND_TIMEOUT_SECONDS]
                      [--no-dedup] [--enable-session-tracking]

Start a lightweight HTTP pass-through proxy that sits in front of a real
inference backend and forwards requests to it. It stores no answers;
concurrent identical non-streaming requests from the same caller share one
backend call while it is in flight (turn off with --no-dedup). Verified
compatible with Ollama. Expected compatible with vLLM, SGLang, LMDeploy, and
other OpenAI-compatible servers (GPU verification pending, see
validation/gpu_backend_verification.sh). Single tenant: run one proxy per team
or app. The Authorization, x-api-key, OpenAI-Organization and OpenAI-Project
headers are forwarded as sent and never stored. Bound to 127.0.0.1, it only
answers loopback Host names.

options:
  -h, --help            show this help message and exit
  --backend-url BACKEND_URL, --url BACKEND_URL, --endpoint-url BACKEND_URL
                        backend inference server URL, with or without /v1
                        (e.g., http://localhost:8000; --url is accepted too)
  --host HOST           proxy server host (default: 127.0.0.1)
  --port PORT           proxy server port (default: 8080)
  --backend-timeout-seconds BACKEND_TIMEOUT_SECONDS
                        backend request timeout in seconds (default: 120.0).
                        NOTE: this value is not evidence-based; 30 seconds
                        risks killing cold model loads and long generations.
  --no-dedup            send every request to the backend, even concurrent
                        identical ones (default: concurrent identical non-
                        streaming requests from the same caller share one
                        backend call)
  --enable-session-tracking
                        enable agent session profiling (records to
                        ~/.throttle/sessions.db)
```

</details>

<details><summary>Full `throttle sessions --help` output (0.4.2)</summary>

```text
usage: throttle sessions [-h] [--since SINCE] [--db DB] [--limit LIMIT]
                         [session_id]

Analyze multi-turn agent sessions captured by the proxy. Shows where wall
clock time is spent and provides actionable findings to improve performance.

positional arguments:
  session_id     Show detailed view of a specific session (full ID or unique
                 prefix)

options:
  -h, --help     show this help message and exit
  --since SINCE  Time window to query (e.g., '30m', '24h', '7d', '2w').
                 Default: 24h
  --db DB        Path to the session database (default:
                 ~/.throttle/sessions.db)
  --limit LIMIT  Maximum number of sessions to show (default: 50)
```

</details>
