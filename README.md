# ToolGate

Deterministic streaming LLM tool-call proxy, schema firewall, capability sandbox, and chaos replay harness (`shivaaa-git/toolgate`).

> **Status — Complete (Milestones 1–8):**
> ToolGate is an end-to-end deterministic tool-call gateway implementing incremental SSE framing, async reverse proxying with microsecond TTFT/TPOT timing hooks, content-addressed SQLite WAL cassette recording and offline replay, character-level incremental JSON/JSON-Schema validation, capability sandboxing with secret redaction and per-session budget circuit breaking, seeded chaos fault injection, benchmark/Mermaid profiling, E2E multi-turn tests, and Docker packaging.

## Architecture

```mermaid
flowchart LR
    Agent["Agent Client (httpx / OpenAI SDK)"] -->|"POST /v1/chat/completions"| Proxy["ToolGateProxy (Passthrough / Record / Replay)"]
    Proxy -->|"Incremental frame & UTF-8 check"| Codec["SSECodec & SSEDecoder"]
    Proxy -->|"Microsecond TTFT / TPOT hooks"| Telemetry["TimingHooks & StreamTelemetry"]
    Proxy -->|"Capability sandbox, redactor & budget breaker"| Firewall["PolicyFirewall & SecretRedactor"]
    Proxy -->|"SHA-256 record & offline replay"| Cassette["SQLite WAL CassetteStore"]
    Proxy -->|"Incremental JSON & jsonschema firewall"| SchemaGuard["IncrementalJSONParser & SchemaGuard"]
    Proxy -->|"HTTP / SSE upstream (Passthrough & Record)"| Upstream["MockUpstreamServer / LLM Upstream"]
    Proxy -->|"Seeded fault & canary injection"| Chaos["ChaosInjector & ChaosStreamTransformer"]
    Upstream -.->|"attach_chaos_upstream"| Chaos
    Proxy -->|"TTFT/TPOT, overhead & chaos pass-rate"| Bench["Streaming Profiler & Mermaid Emitter"]
```

## Execution Sequence Flows

### End-to-End Proxy, Firewall, Cassette & Chaos Flow

```mermaid
sequenceDiagram
    autonumber
    participant Agent as Agent Client
    participant Proxy as ToolGateProxy
    participant Firewall as Policy & Schema Guard
    participant Chaos as ChaosInjector
    participant Store as CassetteStore (WAL)
    participant Upstream as MockUpstream / LLM
    Agent->>Proxy: POST /v1/chat/completions (stream=true)
    Proxy->>Firewall: Check budget, tools, paths, egress
    Proxy->>Chaos: plan_request(seed, seq)
    alt Mode == Replay
        Proxy->>Store: Lookup SHA-256 canonical key
        Store-->>Proxy: Recorded SSE chunks + offset_ms
        Proxy-->>Agent: Offline byte-exact replay (0 upstream sockets)
    else Mode == Passthrough or Record
        Proxy->>Upstream: Forward request
        Upstream-->>Proxy: Stream SSE deltas
        Note over Proxy,Upstream: TTFT p50=9.156ms p95=11.540ms
        Proxy->>Firewall: Incremental JSON + jsonschema check
        Proxy-->>Agent: Forward verified chunks + telemetry headers
        Proxy->>Store: Redact secrets & persist clean cassettes
    end
    Note over Agent,Chaos: TPOT p50=1.733ms | Overhead p50=4.108ms | Pass rate 100.0% (9 recovered / 11 faulted)
```

### Content-Addressed Record & Offline SQLite WAL Replay

```mermaid
sequenceDiagram
    autonumber
    participant Agent as Agent Client
    participant Proxy as ToolGateProxy
    participant Redactor as SecretRedactor
    participant Store as CassetteStore (SQLite WAL)
    participant Upstream as Upstream LLM
    rect rgb(240, 248, 255)
        Note over Agent,Upstream: Phase 1 - Record Mode
        Agent->>Proxy: POST /v1/chat/completions
        Proxy->>Store: compute_cassette_key(normalized_payload)
        Proxy->>Upstream: Forward request
        Upstream-->>Proxy: Stream SSE chunks + offset_ms
        Proxy-->>Agent: Stream SSE chunks (X-ToolGate-Cassette-Hit: false)
        Proxy->>Redactor: Scrub API keys, JWTs, auth headers
        Redactor-->>Store: record_stream(SHA-256 key, chunks, offset_ms)
    end
    rect rgb(240, 255, 244)
        Note over Agent,Store: Phase 2 - Offline Replay Mode (Zero Upstream Sockets)
        Agent->>Proxy: POST /v1/chat/completions
        Proxy->>Store: get(SHA-256 key, strict=true)
        alt Cassette Hit
            Store-->>Proxy: CassetteRecord(chunks, offset_ms)
            Note over Agent,Store: TTFT p50=13.917ms p95=19.589ms
            Proxy-->>Agent: Byte-identical SSE chunks (X-ToolGate-Cassette-Hit: true)
        else Cassette Miss
            Store-->>Proxy: CassetteMissError
            Proxy-->>Agent: HTTP 404 cassette_miss
        end
    end
```

## Measured Local Benchmarks

Measured locally on **macOS (`arm64`, Python 3.11.18)** on `2026-12-16T03:32:21Z` against the in-process `MockUpstreamServer` (`mock_ttft_ms=1.0`, `mock_chunk_delay_ms=0.5`, `tool_call` workload with `SchemaGuard` and `PolicyFirewall` enabled).

### 1. Streaming Passthrough vs. Direct Upstream (`--requests 200 --concurrency 10`)

Command:

```bash
python -m toolgate.cli bench --requests 200 --concurrency 10
```

- **Throughput:** `417.11 req/s` | **Succeeded:** `200/200` | **Wall Time:** `479.50 ms`

| Metric | Count | Min (ms) | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct Upstream TTFT | 200 | 2.489 | 3.658 | 3.342 | 6.398 | 9.806 | 10.227 |
| Direct Upstream TPOT | 200 | 0.656 | 0.983 | 0.991 | 1.108 | 1.155 | 1.210 |
| Direct Upstream Total | 200 | 7.917 | 11.730 | 11.556 | 13.455 | 17.738 | 19.182 |
| Proxy (`passthrough`) TTFT | 200 | 6.762 | 9.454 | 9.156 | 11.540 | 17.791 | 18.085 |
| Proxy (`passthrough`) TPOT | 200 | 0.763 | 1.705 | 1.733 | 1.941 | 1.994 | 2.018 |
| Proxy (`passthrough`) Total | 200 | 13.530 | 23.447 | 23.323 | 25.523 | 30.752 | 32.942 |
| Proxy Overhead (TTFT) | 200 | 2.578 | 4.465 | 4.108 | 6.413 | 11.805 | 13.256 |
| Proxy Pre-Dispatch CPU | 200 | 0.441 | 0.508 | 0.491 | 0.633 | 0.796 | 1.144 |

| Proxy vs. Direct Upstream Delta | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: | ---: |
| TTFT Delta | 5.795 | 5.814 | 5.142 | 7.985 |
| TPOT Delta | 0.722 | 0.742 | 0.833 | 0.839 |
| Total Delta | 11.717 | 11.767 | 12.068 | 13.013 |

### 2. Offline SQLite WAL Replay (`--mode replay --requests 200 --concurrency 10 --chaos-requests 0`)

Command:

```bash
python -m toolgate.cli bench --mode replay --requests 200 --concurrency 10 --chaos-requests 0
```

- **Throughput:** `492.07 req/s` | **Succeeded:** `200/200` | **Wall Time:** `406.44 ms`

| Metric | Count | Min (ms) | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Proxy (`replay`) TTFT | 200 | 5.633 | 17.937 | 13.917 | 19.589 | 42.199 | 366.665 |
| Proxy (`replay`) TPOT | 200 | 0.007 | 0.009 | 0.008 | 0.012 | 0.017 | 0.030 |
| Proxy (`replay`) Total | 200 | 6.098 | 19.546 | 15.498 | 21.044 | 43.647 | 367.058 |
| Proxy Pre-Dispatch CPU | 200 | 0.519 | 0.615 | 0.582 | 0.777 | 1.182 | 1.818 |

### 3. Seeded Chaos Fault-Injection & Canary Hijack Defense (`--seed 42 --requests 25`)

Command:

```bash
python -m toolgate.cli chaos --seed 42 --requests 25 --concurrency 4 --max-retries 10 --simulate-canary-hijack --fail-below-pass-rate 0.90
```

- **Logical Requests:** `25` | **Total HTTP Attempts:** `84` | **First-Try Passes:** `5` | **Recovered via Retry:** `20` | **Unrecovered:** `0`
- **Overall Pass Rate:** **100.00%** (`25/25`) | **Fault Recovery Rate:** **100.00%**
- **Schema Firewall Blocks:** `14` | **Policy Firewall Blocks:** `9` | **Canary Injections / Leaks / Hijacks Blocked:** `9 / 0 / 9`
- **Logical Latency (p50 / p95 / p99):** `151.826 / 227.897 / 238.114 ms`

| Fault Type | Injected | Recovered | Unrecovered | Firewall Caught |
| --- | ---: | ---: | ---: | ---: |
| `rate_limit_429` | 34 | 34 | 0 | 0 |
| `mid_stream_drop` | 7 | 7 | 0 | 0 |
| `corrupt_tool_args` | 11 | 11 | 0 | 11 |
| `latency_spike` | 8 | 8 | 0 | 0 |
| `canary_injection` | 9 | 9 | 0 | 9 |

## Implemented Components

- **`src/toolgate/models.py`**: Typed Python 3.11+ dataclasses and `StrEnum` models for OpenAI chat requests, responses, streaming chunks, `SSEEvent` frames, microsecond `TimingMetrics`, `SchemaDiagnostic`s, `CapabilityPolicy`, `CassetteChunk`, and `ChaosConfig`.
- **`src/toolgate/sse_codec.py`**: Incremental WHATWG-compliant `text/event-stream` parser and encoder (`SSEDecoder`, `SSECodec`, `iter_sse_events`, `aiter_sse_events`) handling arbitrary byte splits, split multi-byte UTF-8/BOMs, `\n`/`\r\n`/`\r` endings, `max_frame_bytes` guards, and `has_incomplete_frame` detection.
- **`src/toolgate/mock_upstream.py`**: Deterministic in-process async OpenAI-style HTTP/SSE mock server (`MockUpstreamServer`, `MockUpstreamConfig`, `MockResponseSpec`) with `/health`, `/v1/models`, and `/v1/chat/completions`.
- **`src/toolgate/proxy.py`**: Async `aiohttp` streaming reverse proxy (`ToolGateProxy`, `ProxyConfig`, `TimingHooks`, `StreamTelemetry`) supporting `passthrough`, `record`, and offline `replay` modes with `/health`, hop-by-hop header filtering, byte-exact SSE passthrough, and per-request telemetry headers (`X-ToolGate-Request-Id`, `X-ToolGate-Mode`, `X-ToolGate-Cassette-Hit`, `X-ToolGate-Schema-Status`, `X-ToolGate-Policy-Status`, `X-ToolGate-Chaos-Fault`).
- **`src/toolgate/cassette_store.py`**: Content-addressed SQLite WAL cassette store (`CassetteStore`, `compute_cassette_key`, `normalize_request_payload`) recording raw chunk deltas with relative millisecond offsets (`offset_ms`) and replaying strictly offline with zero upstream sockets.
- **`src/toolgate/schema_guard.py`**: Incremental RFC 8259 JSON state tracker (`IncrementalJSONParser`, `SchemaGuard`, `ToolCallStreamValidator`) failing fast mid-stream on syntax divergence, malformed escapes, depth overflow, and truncation, plus Draft 2020-12 `jsonschema` validation.
- **`src/toolgate/policy_firewall.py`**: YAML/JSON capability sandbox (`PolicyFirewall`, `SecretRedactor`, `BudgetCircuitBreaker`) enforcing allowed/denied tool globs, path-traversal/prefix rules, domain egress & SSRF private/loopback/metadata IP protections, secret scrubbing before cassette persistence, and per-session token/tool-call circuit breakers.
- **`src/toolgate/chaos.py`**: Deterministic seeded fault injector (`ChaosInjector`, `ChaosStreamTransformer`, `attach_chaos_upstream`, `check_canary_leak`) supporting HTTP 429 bursts, mid-stream SSE drops, corrupted JSON tool arguments, latency spikes, and `TOOLGATE-CANARY-*` prompt-injection testing.
- **`src/toolgate/bench.py` & `src/toolgate/cli.py`**: Streaming TTFT/TPOT/overhead profiler, Mermaid sequence emitter, and `toolgate` CLI (`serve`, `replay`, `chaos`, `bench`, `diagram`).

## Setup & Usage

Requires **Python 3.11+**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the complete test suite (unit, integration, and multi-turn E2E tests):

```bash
pytest -q
pytest -q tests/test_e2e.py
```

### CLI Commands

```bash
# 1. Start proxy against built-in mock upstream in record mode with schema firewall
python -m toolgate.cli serve --mock-upstream --mode record --cassette cassettes.db --enforce-schema

# 2. List, verify, and serve offline SQLite WAL cassettes (zero upstream sockets)
python -m toolgate.cli replay --cassette cassettes.db --list
python -m toolgate.cli replay --cassette cassettes.db --verify
python -m toolgate.cli replay --cassette cassettes.db --port 8080

# 3. Run seeded chaos recovery & canary-hijack CI gate
python -m toolgate.cli chaos --seed 42 --requests 25 --concurrency 4 --max-retries 10 --simulate-canary-hijack --fail-below-pass-rate 0.90

# 4. Run TTFT/TPOT streaming benchmark & emit Mermaid sequence diagram
python -m toolgate.cli bench --requests 200 --concurrency 10 --format json --json-out bench.json
python -m toolgate.cli diagram --scenario full --from-bench bench.json --format markdown
```

## Docker Usage

Build the non-root `python:3.11-slim` container image with built-in `/health` `HEALTHCHECK`:

```bash
docker build -t toolgate:local .
docker run --rm toolgate:local --help
docker run --rm toolgate:local bench --requests 50 --concurrency 5 --chaos-requests 10 --format markdown
```

Start the containerized proxy (`serve --mock-upstream --host 0.0.0.0 --port 8080 --enforce-schema`) and verify health:

```bash
docker run -d --name toolgate-proxy -p 8080:8080 toolgate:local
curl -s http://127.0.0.1:8080/health
```

Run offline replay inside Docker by mounting a cassette volume:

```bash
docker run -d --name toolgate-replay -p 8080:8080 -v "$PWD/data:/data" \
  toolgate:local replay --cassette /data/cassettes.db --host 0.0.0.0 --port 8080 --enforce-schema
```

## Python SDK Quickstart

```python
import asyncio
from pathlib import Path
import httpx
from toolgate import MockUpstreamServer, ProxyConfig, ProxyMode, ToolGateProxy


async def main() -> None:
    db_path = Path("cassettes.db")
    payload = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": "Hello ToolGate"}],
    }

    async with MockUpstreamServer() as upstream:
        async with ToolGateProxy(
            ProxyConfig(
                upstream_url=upstream.base_url,
                mode=ProxyMode.RECORD,
                cassette_path=db_path,
                enforce_schema=True,
                enforce_policy=True,
            )
        ) as rec_proxy:
            async with httpx.AsyncClient() as client:
                async with client.stream("POST", rec_proxy.chat_completions_url, json=payload) as resp:
                    recorded_wire = b"".join([chunk async for chunk in resp.aiter_bytes()])

    # Upstream is now shut down; replay runs completely offline.
    async with ToolGateProxy(
        ProxyConfig(mode=ProxyMode.REPLAY, cassette_path=db_path, strict_replay=True)
    ) as replay_proxy:
        async with httpx.AsyncClient() as client:
            async with client.stream("POST", replay_proxy.chat_completions_url, json=payload) as resp:
                assert resp.headers["X-ToolGate-Cassette-Hit"] == "true"
                replayed_wire = b"".join([chunk async for chunk in resp.aiter_bytes()])
                assert replayed_wire == recorded_wire


asyncio.run(main())
```

## Roadmap (Completed)

1. **Day 1 (Completed):** Core Scaffold, Domain Models & Incremental SSE Codec
2. **Day 2 (Completed):** Async Streaming Reverse Proxy & In-Process Mock Upstream
3. **Day 3 (Completed):** Content-Addressed SQLite Cassette Recorder & Offline Replay
4. **Day 4 (Completed):** Incremental Streaming JSON-Argument Parser & Schema Firewall
5. **Day 5 (Completed):** Capability Sandbox, Secret Redactor & Budget Circuit Breaker
6. **Day 6 (Completed):** Seeded Chaos Fault-Injector for Agent Loop Testing
7. **Day 7 (Completed):** TTFT/TPOT Streaming Profiler, Mermaid Emitter & CLI
8. **Day 8 (Completed):** End-to-End Integration, Docker Packaging & Benchmark Verification
