# ToolGate

Deterministic streaming LLM tool-call proxy, schema firewall, and chaos replay harness (`shivaaa-git/toolgate`).

> **Status — Milestone 7 (TTFT/TPOT Streaming Profiler, Mermaid Emitter & CLI):**
> This repository is being built incrementally. Currently implemented modules are `toolgate.models`, `toolgate.sse_codec`, `toolgate.mock_upstream`, `toolgate.proxy`, `toolgate.cassette_store`, `toolgate.schema_guard`, `toolgate.policy_firewall`, `toolgate.chaos`, `toolgate.bench`, and `toolgate.cli`.

## Architecture

```mermaid
flowchart LR
    Agent["Agent Client (httpx / OpenAI SDK)"] -->|"POST /v1/chat/completions"| Proxy["ToolGateProxy (Passthrough / Record / Replay)"]
    Proxy -->|"Incremental frame & UTF-8 check"| Codec["SSECodec & SSEDecoder (Milestone 1)"]
    Proxy -->|"Microsecond TTFT / TPOT hooks"| Telemetry["TimingHooks & StreamTelemetry (Milestone 2)"]
    Proxy -->|"Capability sandbox, redactor & budget breaker"| Firewall["PolicyFirewall & SecretRedactor (Milestone 5)"]
    Proxy -->|"SHA-256 record & offline replay"| Cassette["SQLite WAL CassetteStore (Milestone 3)"]
    Proxy -->|"Incremental JSON & jsonschema firewall"| SchemaGuard["IncrementalJSONParser & SchemaGuard (Milestone 4)"]
    Proxy -->|"HTTP / SSE upstream (Passthrough & Record)"| Upstream["MockUpstreamServer / LLM Upstream (Milestone 2)"]
    Proxy -->|"Seeded fault & canary injection"| Chaos["ChaosInjector & ChaosStreamTransformer (Milestone 6)"]
    Upstream -.->|"attach_chaos_upstream"| Chaos
    Proxy -->|"TTFT/TPOT, overhead & chaos pass-rate"| Bench["Streaming Profiler & Mermaid Emitter (Milestone 7)"]
```

## Implemented Components (Milestones 1–7)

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
  - Supports `ProxyMode.PASSTHROUGH`, `ProxyMode.RECORD`, and offline `ProxyMode.REPLAY` (with `strict_replay` and configurable `replay_timing_scale`).
  - Forwards `/v1/chat/completions` and auxiliary endpoints with hop-by-hop header filtering and byte-exact SSE streaming passthrough.
  - Validates incoming SSE streams incrementally via `SSEDecoder` while capturing microsecond TTFT, TPOT, total latency, byte/event counts, cassette hit/miss status, and incomplete-frame diagnostics.
  - Exposes sync/async `TimingHooks` (`on_request_start`, `on_upstream_headers`, `on_first_token`, `on_chunk`, `on_complete`) and bounded per-request telemetry lookup via `X-ToolGate-Request-Id`.
- **`src/toolgate/cassette_store.py`**: Content-addressed SQLite WAL recorder and offline replay store (`CassetteStore`, `CassetteRecord`, `CassetteSummary`, `CassetteMissError`, `CassetteCorruptionError`, `compute_cassette_key`, `normalize_request_payload`):
  - Computes canonical SHA-256 keys from recursively normalized message/tool request payloads (key sorting, default normalization, tool-argument JSON canonicalization, while preserving JSON Schema `null` literals).
  - Persists raw SSE chunk deltas (`CassetteChunk`) with relative millisecond offsets (`offset_ms`) and non-streaming responses atomically in SQLite WAL tables.
  - Replays byte-identical SSE streams offline with zero upstream sockets and optional timing pacing, failing loudly with `CassetteMissError` / HTTP `404 cassette_miss` on cache misses in strict mode.
- **`src/toolgate/schema_guard.py`**: Incremental streaming JSON-argument state tracker and JSON Schema firewall (`IncrementalJSONParser`, `SchemaGuard`, `SchemaGuardConfig`, `SchemaGuardSession`, `ToolCallStreamValidator`, `SchemaValidationError`, `format_json_path`):
  - Parses streamed tool-call argument deltas character-by-character per RFC 8259, failing fast mid-stream on malformed escapes, invalid `\uXXXX` hex sequences, trailing commas, leading zeros, unescaped control characters, depth overflows, byte-limit breaches, and trailing garbage.
  - Detects premature truncation at EOF or `finish_reason` boundaries with exact JSONPath and character offset diagnostics.
  - Validates completed tool-call arguments with `jsonschema` (`additionalProperties: False` extra-key paths, wrong-type paths, missing `required` keys, `$defs`/`$ref`) and integrates directly with `ToolGateProxy` (`enforce_schema=True`) to block invalid streaming or non-streaming tool calls before delivery or cassette persistence.
- **`src/toolgate/policy_firewall.py`**: Capability sandbox, secret redactor, and per-session budget circuit breaker (`PolicyFirewall`, `PolicyFirewallConfig`, `PolicyFirewallSession`, `SecretRedactor`, `BudgetCircuitBreaker`, `load_policy_file`, `load_policy_text`, `load_policy_dict`, `validate_path_value`, `validate_egress_value`):
  - Loads YAML and JSON capability manifests (`CapabilityPolicy`) enforcing `allowed_tools`/`denied_tools` glob rules, `max_json_depth`, and `max_payload_bytes`.
  - Blocks filesystem path traversal (`../`, backslash, percent-encoded, null-byte, and symlink escapes) and enforces `allowed_prefixes` on tool arguments.
  - Enforces outbound egress allow/block domain rules and SSRF private/loopback/metadata IP protections (including IPv6 and numeric/octal/hex IPv4 literals).
  - Scrubs API keys, GitHub/AWS/Slack/JWT/Bearer tokens, PEM private keys, URL userinfo credentials, and sensitive headers across plain text, JSON, and split SSE chunks before `CassetteStore` persistence.
  - Meters per-session prompt, completion, total tokens, and tool calls (`X-ToolGate-Session-Id`) with configurable HTTP `429` (`Retry-After`) or `403` circuit-breaker trips.
- **`src/toolgate/chaos.py`**: Seeded reproducible fault injector (`ChaosInjector`, `ChaosInjectorConfig`, `ChaosRequestPlan`, `ChaosFaultEvent`, `ChaosStreamTransformer`, `attach_chaos_upstream`, `check_canary_leak`):
  - Generates deterministic fault sequences from `ChaosConfig.seed` (supporting `reset()` and `deterministic_signature()` comparison) across both proxy-side execution (`ProxyConfig(chaos=...)` / `ToolGateProxy(..., chaos_injector=...)`) and upstream simulation (`attach_chaos_upstream`).
  - Supports HTTP `429` rate-limit bursts (`Retry-After` headers and OpenAI-style error bodies), mid-stream SSE drops (`force_close`, UTF-8-safe `truncate_frame`, `drop_before_done`), corrupted JSON tool arguments (`truncated_json`, `syntax_error`, `invalid_escape`, `trailing_comma`, `wrong_type`, `extra_key`, `missing_required`), injected TTFT/tail-chunk latency spikes, and seeded `TOOLGATE-CANARY-*` prompt-injection payloads in `role="tool"` messages.
  - Prevents chaos-corrupted/dropped streams from polluting `CassetteStore` while recording structured `StreamTelemetry.chaos_faults`, `X-ToolGate-Chaos-Fault` headers, and `TimingHooks.on_chaos_fault` callbacks.
- **`src/toolgate/bench.py`**: Async TTFT/TPOT streaming profiler, overhead analyzer, chaos-recovery profiler, and Mermaid sequence diagram emitter (`run_benchmark`, `run_chaos_profile`, `BenchmarkConfig`, `BenchmarkResult`, `LatencyStats`, `ProxyOverheadMetrics`, `ChaosRecoveryMetrics`, `emit_mermaid_sequence_diagram`, `render_benchmark_markdown`):
  - Profiles direct upstream vs. `ToolGateProxy` (`passthrough`, `record`, and offline `replay`) across configurable request counts and concurrency levels.
  - Computes real microsecond-derived `min`, `mean`, `p50`, `p95`, `p99`, `max`, and `stddev` distributions for client TTFT, TPOT, end-to-end duration, per-request TTFT proxy overhead, and pre-dispatch proxy CPU latency.
  - Profiles chaos fault injection and retry recovery pass rates across 429 bursts, mid-stream SSE drops, schema-blocked corrupted tool arguments, latency spikes, and canary prompt injections.
  - Emits annotated Mermaid `sequenceDiagram` outputs, Markdown tables, and JSON reports.
- **`src/toolgate/cli.py`**: Unified `toolgate` / `python -m toolgate.cli` CLI with five subcommands (`serve`, `replay`, `chaos`, `bench`, `diagram`):
  - `serve`: Runs `ToolGateProxy` in `passthrough` or `record` mode against `--upstream-url` or `--mock-upstream`, with optional schema, policy, and chaos enforcement.
  - `replay`: Runs offline `ToolGateProxy` against a SQLite WAL `--cassette` database or inspects/verifies stored cassettes (`--list`, `--verify`).
  - `chaos`: Runs seeded chaos recovery experiments with optional `--fail-below-pass-rate` CI threshold gates and `--simulate-canary-hijack` testing.
  - `bench`: Benchmarks TTFT, TPOT, p50/p95/p99 proxy overhead, and chaos recovery pass rates, emitting Markdown, JSON, or Mermaid sequence diagrams.
  - `diagram`: Emits Mermaid sequence diagrams (`full`, `proxy`, `replay`, `chaos`, `schema`, `firewall`) in Mermaid, Markdown, or JSON format, optionally annotated from `--from-bench` JSON or `--live` mock traces.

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
pytest -q tests/test_cassette_store.py
pytest -q tests/test_schema_guard.py
pytest -q tests/test_policy_firewall.py
pytest -q tests/test_chaos.py
pytest -q tests/test_cli_bench.py
```

CLI commands (using `python -m toolgate.cli` or `toolgate`):

```bash
python -m toolgate.cli bench --requests 100 --concurrency 8
python -m toolgate.cli bench --requests 100 --concurrency 8 --format json --json-out bench.json
python -m toolgate.cli chaos --seed 42 --requests 25 --concurrency 4 --simulate-canary-hijack
python -m toolgate.cli diagram --scenario full --from-bench bench.json --format markdown
python -m toolgate.cli serve --mock-upstream --mode record --cassette cassettes.db --enforce-schema
python -m toolgate.cli replay --cassette cassettes.db --list
python -m toolgate.cli replay --cassette cassettes.db --port 8080
```

Example recording against `MockUpstreamServer` and replaying offline with zero upstream sockets:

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

## Incremental Roadmap

1. **Day 1 (Completed):** Core Scaffold, Domain Models & Incremental SSE Codec
2. **Day 2 (Completed):** Async Streaming Reverse Proxy & In-Process Mock Upstream
3. **Day 3 (Completed):** Content-Addressed SQLite Cassette Recorder & Offline Replay
4. **Day 4 (Completed):** Incremental Streaming JSON-Argument Parser & Schema Firewall
5. **Day 5 (Completed):** Capability Sandbox, Secret Redactor & Budget Circuit Breaker
6. **Day 6 (Completed):** Seeded Chaos Fault-Injector for Agent Loop Testing
7. **Day 7 (Completed):** TTFT/TPOT Streaming Profiler, Mermaid Emitter & CLI
8. **Day 8:** End-to-End Integration, Docker Packaging & Benchmark Verification
