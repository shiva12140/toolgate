# ToolGate

Deterministic streaming LLM tool-call proxy, schema firewall, and chaos replay harness (`shiva12140/toolgate`).

> **Status — Milestone 2 (Async Streaming Reverse Proxy & In-Process Mock Upstream):**
> This repository is being built incrementally. Currently implemented modules are `toolgate.models`, `toolgate.sse_codec`, `toolgate.mock_upstream`, and `toolgate.proxy`.

## Architecture

```mermaid
flowchart LR
    Agent["Agent Client (httpx / OpenAI SDK)"] -->|"POST /v1/chat/completions"| Proxy["ToolGateProxy (Milestone 2)"]
    Proxy -->|"Incremental frame & UTF-8 check"| Codec["SSECodec & SSEDecoder (Milestone 1)"]
    Proxy -->|"Microsecond TTFT / TPOT hooks"| Telemetry["TimingHooks & StreamTelemetry (Milestone 2)"]
    Proxy -->|"HTTP / SSE passthrough"| Upstream["MockUpstreamServer / LLM Upstream (Milestone 2)"]
    Proxy -.->|"Planned: Record / Replay"| Cassette["SQLite WAL Cassette Store (Planned)"]
    Proxy -.->|"Planned: Stream Firewall"| Guards["Schema Guard & Capability Sandbox (Planned)"]
    Upstream -.->|"Planned: Seeded Faults"| Chaos["Chaos Injector (Planned)"]
```

## Implemented Components (Milestones 1–2)

- **`src/toolgate/models.py`**: Strongly typed Python 3.11+ dataclasses and `StrEnum` definitions covering:
  - OpenAI-compatible chat request, response, tool-call, and streaming chunk payloads (`ChatCompletionRequest`, `ChatCompletionResponse`, `ChatCompletionChunk`, `ToolDefinition`, `ToolCall`).
  - `SSEEvent` frames with `[DONE]` termination detection and JSON parsing.
  - Microsecond TTFT/TPOT tracking (`TimingMetrics`).
  - Schema validation diagnostics, capability sandbox policies (`CapabilityPolicy`, `PathRule`, `EgressRule`, `RedactionRule`, `BudgetPolicy`), cassette chunks, and chaos configuration (`ChaosConfig`).
- **`src/toolgate/sse_codec.py`**: Incremental WHATWG-compliant `text/event-stream` decoder and wire encoder (`SSEDecoder`, `SSECodec`, `encode_sse_event`, `encode_sse_json`, `encode_sse_done`, `encode_sse_comment`, `iter_sse_events`, `aiter_sse_events`):
  - Reassembles frames split across arbitrary TCP/HTTP chunk boundaries (including 1-byte splits).
  - Handles multi-byte UTF-8 sequences and leading UTF-8 BOM split across chunks.
  - Normalizes `\n`, `\r\n`, and bare `\r` line endings—even when `\r\n` is split across chunk boundaries.
  - Enforces configurable `max_frame_bytes` memory guards and exposes `has_incomplete_frame` for detecting mid-stream drops.
- **`src/toolgate/mock_upstream.py`**: Deterministic in-process async OpenAI-style mock HTTP server (`MockUpstreamServer`, `MockUpstreamConfig`, `MockResponseSpec`, `RecordedRequest`):
  - Binds ephemeral localhost ports and serves `/health`, `/v1/models`, and streaming/non-streaming `/v1/chat/completions`.
  - Generates deterministic SHA-256-seeded text and schema-aware tool-call completions, plus configurable TTFT/inter-chunk delays, queued scripted responses, raw split-byte SSE injection, and mid-stream drops.
- **`src/toolgate/proxy.py`**: Async `aiohttp` streaming reverse proxy (`ToolGateProxy`, `ProxyConfig`, `TimingHooks`, `StreamTelemetry`):
  - Forwards `/v1/chat/completions` and auxiliary endpoints with hop-by-hop header filtering and byte-exact SSE streaming passthrough.
  - Validates incoming SSE streams incrementally via `SSEDecoder` while capturing microsecond TTFT, TPOT, total latency, byte/event counts, and incomplete-frame diagnostics.
  - Exposes sync/async `TimingHooks` (`on_request_start`, `on_upstream_headers`, `on_first_token`, `on_chunk`, `on_complete`) and bounded per-request telemetry lookup via `X-ToolGate-Request-Id`.

## Setup & Usage

Requires Python **3.11+**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the test suite:

```bash
pytest -q
pytest -q tests/test_sse_codec.py
pytest -q tests/test_proxy.py
```

Example running the in-process `MockUpstreamServer` and `ToolGateProxy` with `httpx.AsyncClient`:

```python
import asyncio
import httpx
from toolgate import MockUpstreamServer, ProxyConfig, ToolGateProxy, iter_sse_events

async def main() -> None:
    async with MockUpstreamServer() as upstream:
        async with ToolGateProxy(ProxyConfig(upstream_url=upstream.base_url)) as proxy:
            payload = {
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello ToolGate"}],
            }
            async with httpx.AsyncClient() as client:
                async with client.stream("POST", proxy.chat_completions_url, json=payload) as resp:
                    req_id = resp.headers["X-ToolGate-Request-Id"]
                    chunks = [chunk async for chunk in resp.aiter_bytes()]

            events = list(iter_sse_events(chunks))
            telemetry = proxy.get_telemetry(req_id)
            assert events[-1].is_done
            assert telemetry is not None and telemetry.done_received

asyncio.run(main())
```

## Incremental Roadmap

1. **Day 1 (Completed):** Core Scaffold, Domain Models & Incremental SSE Codec
2. **Day 2 (Completed):** Async Streaming Reverse Proxy & In-Process Mock Upstream
3. **Day 3:** Content-Addressed SQLite Cassette Recorder & Offline Replay
4. **Day 4:** Incremental Streaming JSON-Argument Parser & Schema Firewall
5. **Day 5:** Capability Sandbox, Secret Redactor & Budget Circuit Breaker
6. **Day 6:** Seeded Chaos Fault-Injector for Agent Loop Testing
7. **Day 7:** TTFT/TPOT Streaming Profiler, Mermaid Emitter & CLI
8. **Day 8:** End-to-End Integration, Docker Packaging & Benchmark Verification
