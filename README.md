# ToolGate

Deterministic streaming LLM tool-call proxy, schema firewall, and chaos replay harness (`shiva12140/toolgate`).

> **Status — Milestone 1 (Core Scaffold, Domain Models & Incremental SSE Codec):**
> This repository is being built incrementally. Currently implemented modules are `toolgate.models` and `toolgate.sse_codec`.

## Architecture

```mermaid
flowchart LR
    Agent["Agent Client"] -->|"POST /v1/chat/completions"| Codec["SSECodec & SSEDecoder (Milestone 1)"]
    Codec -->|"SSEEvent frames & models"| Models["Domain Models & Policies (Milestone 1)"]
    Models -->|"Planned: Proxy & Timing"| Proxy["Async Reverse Proxy (Planned)"]
    Proxy -->|"Planned: Record / Replay"| Cassette["SQLite WAL Cassette Store (Planned)"]
    Proxy -->|"Planned: Stream Firewall"| Guards["Schema Guard & Capability Sandbox (Planned)"]
    Proxy -->|"Planned: Seeded Faults"| Chaos["Chaos Injector & Upstream (Planned)"]
```

## Implemented Components (Milestone 1)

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
```

Example using `SSECodec` and `SSEDecoder` directly:

```python
from toolgate import SSECodec, SSEDecoder, SSEEvent

codec = SSECodec()
wire = (
    codec.encode_json({"id": "chatcmpl-1", "choices": [{"delta": {"content": "hi 🚀"}}]})
    + codec.encode_done()
)

decoder = SSEDecoder()
events = []
for idx in range(0, len(wire), 3):
    events.extend(decoder.feed(wire[idx : idx + 3]))
events.extend(decoder.finish())

assert events[0].parse_json()["choices"][0]["delta"]["content"] == "hi 🚀"
assert events[1].is_done
```

## Incremental Roadmap

1. **Day 1 (Completed):** Core Scaffold, Domain Models & Incremental SSE Codec
2. **Day 2:** Async Streaming Reverse Proxy & In-Process Mock Upstream
3. **Day 3:** Content-Addressed SQLite Cassette Recorder & Offline Replay
4. **Day 4:** Incremental Streaming JSON-Argument Parser & Schema Firewall
5. **Day 5:** Capability Sandbox, Secret Redactor & Budget Circuit Breaker
6. **Day 6:** Seeded Chaos Fault-Injector for Agent Loop Testing
7. **Day 7:** TTFT/TPOT Streaming Profiler, Mermaid Emitter & CLI
8. **Day 8:** End-to-End Integration, Docker Packaging & Benchmark Verification
