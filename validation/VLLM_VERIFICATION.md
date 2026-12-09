# vLLM Backend Verification

This document describes how to verify Throttle proxy compatibility with vLLM using the integration test suite.

## Quick Start with Automated Script

For a fully automated verification of vLLM, SGLang, and LMDeploy, use the GPU backend verification script:

```bash
./validation/gpu_backend_verification.sh vllm
```

This script handles:
- vLLM installation
- Server launch with appropriate configuration
- Running all integration tests with correct environment variables
- Cleanup

For details on what the script does, continue reading the manual procedure below.

## Manual Verification Procedure

### Prerequisites

- Linux machine with NVIDIA GPU
- CUDA drivers installed
- Python 3.11 or later
- At least 8GB GPU memory for small models

### 1. Install vLLM

```bash
pip install vllm
```

### 2. Launch vLLM Server

Use a small, fast model for testing. Recommended: `Qwen/Qwen2.5-0.5B-Instruct` (500M parameters)

```bash
python3 -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --port 8100 \
    --dtype half \
    --max-model-len 512
```

**Server startup time:** 30-90 seconds depending on hardware. Wait for the message:
```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8100
```

**Health check:**
```bash
curl http://localhost:8100/health
# Should return: {"status":"ok"}
```

### 3. Set Environment Variables

```bash
export BACKEND_URL="http://localhost:8100"
export BACKEND_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
```

These environment variables configure the integration tests to use vLLM instead of the default Ollama backend.

### 4. Run Integration Tests

**All 6 integration tests:**
```bash
python3 -m pytest tests/test_proxy_integration.py tests/test_proxy.py -v --tb=short
```

**Individual test files:**
```bash
# 4 tests from test_proxy_integration.py
python3 -m pytest tests/test_proxy_integration.py -v

# 2 tests from test_proxy.py
python3 -m pytest tests/test_proxy.py -v
```

### 5. What Constitutes PASS

All 6 tests pass. They verify:
1. An exact repeat reaches the backend again (the proxy stores no answers)
2. Concurrent identical requests are coalesced: every client gets an answer, and backend calls plus deduplicated requests add up to the number sent
3. Streaming responses come back as SSE chunks with content
4. A backend 404 propagates with its status, every time
5. A real external HTTP client gets backend answers and `/health` counts both backend calls
6. Streaming through a real external HTTP client ends in `data: [DONE]`

These are correctness checks only. They do not measure latency or cost; use
`throttle check` or `throttle benchmark` against the vLLM server for that.

### 6. Known vLLM-Specific Considerations

**Response shape:** vLLM uses OpenAI-compatible response format. No changes needed.

**Endpoint paths:** vLLM implements `/v1/chat/completions`, `/health`, and `/v1/models`. Fully compatible with test suite.

## Troubleshooting

**Issue:** `Connection refused` when running tests
**Solution:** Ensure vLLM server is running and listening on port 8100. Check server logs for startup errors.

**Issue:** `Model not found` error
**Solution:** Verify the model name matches exactly: `Qwen/Qwen2.5-0.5B-Instruct`. Check vLLM server logs to confirm model loaded successfully.

**Issue:** CUDA out of memory
**Solution:** Use a smaller model (e.g., `Qwen/Qwen2.5-0.5B-Instruct` instead of larger variants) or reduce `--max-model-len`.

**Issue:** Tests timeout
**Solution:** vLLM first-time model download can be slow. Wait for model download to complete before running tests. Subsequent runs will use cached model.
