"""Command-line interface for ToolGate proxy, replay, chaos, profiling, and diagrams."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import signal
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from toolgate.bench import (
    DIAGRAM_SCENARIOS,
    BenchmarkConfig,
    BenchmarkResult,
    ChaosRecoveryMetrics,
    diagram_to_dict,
    emit_mermaid_sequence_diagram,
    render_chaos_markdown,
    render_diagram_markdown,
    run_benchmark,
    run_chaos_profile,
)
from toolgate.cassette_store import (
    CassetteCorruptionError,
    CassetteError,
    CassetteStore,
)
from toolgate.chaos import ChaosError
from toolgate.mock_upstream import MockUpstreamConfig, MockUpstreamServer
from toolgate.models import ChaosConfig, ProxyMode
from toolgate.policy_firewall import PolicyFirewallError
from toolgate.proxy import ProxyConfig, ToolGateProxy
from toolgate.schema_guard import SchemaGuardError
from toolgate.sse_codec import SSEDecodeError


def _write_output(text: str, output_path: Path | None) -> None:
    rendered = text if text.endswith("\n") else f"{text}\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
        return
    sys.stdout.write(rendered)
    sys.stdout.flush()


async def _wait_for_shutdown(stop_event: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    registered: list[signal.Signals] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
            registered.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
    try:
        await stop_event.wait()
    finally:
        for sig in registered:
            try:
                loop.remove_signal_handler(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                pass


def _build_chaos_from_args(args: argparse.Namespace) -> ChaosConfig | None:
    probs = (
        args.rate_limit_prob,
        args.stream_drop_prob,
        args.corrupt_args_prob,
        args.latency_spike_prob,
        args.canary_prob,
    )
    has_chaos_flag = getattr(args, "chaos_seed", None) is not None or any(
        p > 0.0 for p in probs
    )
    if not has_chaos_flag:
        return None
    seed = args.chaos_seed if getattr(args, "chaos_seed", None) is not None else 42
    return ChaosConfig(
        seed=seed,
        enabled=True,
        rate_limit_prob=args.rate_limit_prob,
        stream_drop_prob=args.stream_drop_prob,
        corrupt_args_prob=args.corrupt_args_prob,
        latency_spike_prob=args.latency_spike_prob,
        latency_spike_ms=args.latency_spike_ms,
        canary_injection_prob=args.canary_prob,
    )


async def run_serve(
    args: argparse.Namespace,
    *,
    stop_event: asyncio.Event | None = None,
    on_ready: Callable[[ToolGateProxy, MockUpstreamServer | None], Awaitable[None] | Any]
    | None = None,
) -> int:
    """Start the ToolGate reverse proxy in passthrough or record mode."""
    if args.mock_upstream and args.upstream_url is not None:
        raise ValueError("Provide either --upstream-url or --mock-upstream, not both")
    if not args.mock_upstream and args.upstream_url is None:
        raise ValueError("Either --upstream-url or --mock-upstream is required for 'serve'")

    mode = ProxyMode(args.mode)
    if mode == ProxyMode.RECORD and args.cassette is None:
        raise ValueError("--cassette is required when --mode is 'record'")

    owned_upstream: MockUpstreamServer | None = None
    upstream_url = args.upstream_url
    if args.mock_upstream:
        owned_upstream = MockUpstreamServer(
            MockUpstreamConfig(
                ttft_delay_ms=args.mock_ttft_ms,
                chunk_delay_ms=args.mock_chunk_delay_ms,
                chunk_size=args.mock_chunk_size,
            )
        )
        await owned_upstream.start()
        upstream_url = owned_upstream.base_url

    chaos_cfg = _build_chaos_from_args(args)
    proxy = ToolGateProxy(
        ProxyConfig(
            upstream_url=upstream_url,
            host=args.host,
            port=args.port,
            mode=mode,
            cassette_path=args.cassette,
            policy_path=args.policy,
            enforce_schema=args.enforce_schema,
            enforce_policy=args.enforce_policy or args.policy is not None,
            redact_cassettes=not args.no_redact,
            chaos=chaos_cfg,
        )
    )

    try:
        await proxy.start()
        info = {
            "service": "toolgate-proxy",
            "mode": mode.value,
            "proxy_url": proxy.base_url,
            "chat_completions_url": proxy.chat_completions_url,
            "upstream_url": upstream_url,
            "cassette_path": str(args.cassette) if args.cassette else None,
            "enforce_schema": args.enforce_schema,
            "enforce_policy": args.enforce_policy or args.policy is not None,
            "chaos_enabled": chaos_cfg is not None,
        }
        if args.format == "json":
            _write_output(json.dumps(info, indent=2), None)
        else:
            _write_output(
                f"ToolGate proxy listening on {proxy.base_url} "
                f"(mode={mode.value}, upstream={upstream_url})",
                None,
            )

        if on_ready is not None:
            res = on_ready(proxy, owned_upstream)
            if inspect.isawaitable(res):
                await res

        shutdown_evt = stop_event if stop_event is not None else asyncio.Event()
        if not shutdown_evt.is_set():
            await _wait_for_shutdown(shutdown_evt)
    finally:
        await proxy.stop()
        if owned_upstream is not None:
            await owned_upstream.stop()
    return 0


def _inspect_or_verify_cassettes(args: argparse.Namespace) -> int:
    cassette_path = Path(args.cassette)
    if not cassette_path.exists():
        raise FileNotFoundError(f"Cassette database not found: {cassette_path}")

    with CassetteStore(cassette_path) as store:
        if args.verify:
            summaries = (
                [store.get(args.key, strict=True)]
                if args.key is not None
                else store.list_cassettes(model=args.model)
            )
            verified: list[dict[str, Any]] = []
            failures: list[dict[str, str]] = []
            for item in summaries:
                key = item.cassette_key
                try:
                    record = store.get(key, strict=True)
                    assert record is not None
                    event_count = len(record.events()) if record.is_stream else 0
                    verified.append(
                        {
                            "cassette_key": key,
                            "model": record.model,
                            "is_stream": record.is_stream,
                            "status_code": record.status_code,
                            "chunk_count": len(record.chunks),
                            "event_count": event_count,
                            "total_bytes": record.total_bytes,
                            "ok": True,
                        }
                    )
                except (CassetteCorruptionError, CassetteError, SSEDecodeError) as exc:
                    failures.append({"cassette_key": key, "error": str(exc)})

            payload = {
                "cassette_path": str(cassette_path),
                "verified_count": len(verified),
                "failed_count": len(failures),
                "cassettes": verified,
                "failures": failures,
            }
            if args.format == "json":
                _write_output(json.dumps(payload, indent=2), None)
            elif args.format == "markdown":
                lines = [
                    "# Cassette Verification Summary",
                    "",
                    f"- **Database:** `{cassette_path}`",
                    f"- **Verified:** {len(verified)} | **Failed:** {len(failures)}",
                    "",
                    "| Key | Model | Stream | Status | Chunks | Events | Bytes |",
                    "| --- | --- | --- | ---: | ---: | ---: | ---: |",
                ]
                for row in verified:
                    lines.append(
                        f"| `{row['cassette_key'][:12]}...` | `{row['model'] or ''}` | "
                        f"{row['is_stream']} | {row['status_code']} | {row['chunk_count']} | "
                        f"{row['event_count']} | {row['total_bytes']} |"
                    )
                _write_output("\n".join(lines), None)
            else:
                _write_output(
                    f"Verified {len(verified)} cassette(s) in {cassette_path} "
                    f"({len(failures)} failed).",
                    None,
                )
            return 2 if failures else 0

        # --list
        summaries = store.list_cassettes(model=args.model)
        stats = store.stats()
        rows = [
            {
                "cassette_key": s.cassette_key,
                "model": s.model,
                "is_stream": s.is_stream,
                "status_code": s.status_code,
                "chunk_count": s.chunk_count,
                "total_bytes": s.total_bytes,
                "duration_ms": round(s.duration_ms, 3),
                "complete": s.complete,
                "created_at_utc": s.created_at_utc,
            }
            for s in summaries
        ]
        if args.format == "json":
            _write_output(
                json.dumps(
                    {
                        "cassette_path": str(cassette_path),
                        "stats": stats,
                        "cassettes": rows,
                    },
                    indent=2,
                ),
                None,
            )
        elif args.format == "markdown":
            lines = [
                "# ToolGate Cassettes",
                "",
                (
                    f"- **Database:** `{cassette_path}` | **Total:** {stats['total_cassettes']} | "
                    f"**Chunks:** {stats['total_chunks']} | **Bytes:** {stats['total_bytes']}"
                ),
                "",
                "| Key | Model | Stream | Status | Chunks | Bytes | Duration (ms) |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: |",
            ]
            for r in rows:
                lines.append(
                    f"| `{r['cassette_key'][:12]}...` | `{r['model'] or ''}` | "
                    f"{r['is_stream']} | {r['status_code']} | {r['chunk_count']} | "
                    f"{r['total_bytes']} | {r['duration_ms']:.3f} |"
                )
            _write_output("\n".join(lines), None)
        else:
            if not rows:
                _write_output(f"No cassettes stored in {cassette_path}.", None)
            else:
                lines = [
                    f"Cassettes in {cassette_path} (total={stats['total_cassettes']}, bytes={stats['total_bytes']}):"
                ]
                for r in rows:
                    lines.append(
                        f"  {r['cassette_key'][:16]}  model={r['model'] or '-'}  "
                        f"stream={r['is_stream']}  status={r['status_code']}  "
                        f"chunks={r['chunk_count']}  bytes={r['total_bytes']}"
                    )
                _write_output("\n".join(lines), None)
        return 0


async def run_replay(
    args: argparse.Namespace,
    *,
    stop_event: asyncio.Event | None = None,
    on_ready: Callable[[ToolGateProxy], Awaitable[None] | Any] | None = None,
) -> int:
    """Run offline cassette inspection/verification or launch the offline replay proxy."""
    if args.list or args.verify:
        return _inspect_or_verify_cassettes(args)

    cassette_path = Path(args.cassette)
    if not cassette_path.exists():
        raise FileNotFoundError(f"Cassette database not found: {cassette_path}")

    strict_replay = not args.allow_miss_fallback
    if not strict_replay and args.upstream_url is None:
        raise ValueError("--upstream-url is required when --allow-miss-fallback is set")

    proxy = ToolGateProxy(
        ProxyConfig(
            upstream_url=args.upstream_url,
            host=args.host,
            port=args.port,
            mode=ProxyMode.REPLAY,
            cassette_path=cassette_path,
            strict_replay=strict_replay,
            replay_timing_scale=args.timing_scale,
            policy_path=args.policy,
            enforce_schema=args.enforce_schema,
            enforce_policy=args.enforce_policy or args.policy is not None,
        )
    )

    try:
        await proxy.start()
        assert proxy.cassette_store is not None
        stats = proxy.cassette_store.stats()
        info = {
            "service": "toolgate-proxy",
            "mode": ProxyMode.REPLAY.value,
            "proxy_url": proxy.base_url,
            "chat_completions_url": proxy.chat_completions_url,
            "cassette_path": str(cassette_path),
            "strict_replay": strict_replay,
            "replay_timing_scale": args.timing_scale,
            "cassettes_loaded": stats["total_cassettes"],
        }
        if args.format == "json":
            _write_output(json.dumps(info, indent=2), None)
        else:
            _write_output(
                f"ToolGate offline replay proxy listening on {proxy.base_url} "
                f"(cassette={cassette_path}, records={stats['total_cassettes']}, strict={strict_replay})",
                None,
            )

        if on_ready is not None:
            res = on_ready(proxy)
            if inspect.isawaitable(res):
                await res

        shutdown_evt = stop_event if stop_event is not None else asyncio.Event()
        if not shutdown_evt.is_set():
            await _wait_for_shutdown(shutdown_evt)
    finally:
        await proxy.stop()
    return 0


async def run_chaos_command(args: argparse.Namespace) -> int:
    """Execute seeded chaos fault-injection profiling and emit formatted report."""
    chaos_cfg = ChaosConfig(
        seed=args.seed,
        enabled=True,
        rate_limit_prob=args.rate_limit_prob,
        stream_drop_prob=args.stream_drop_prob,
        corrupt_args_prob=args.corrupt_args_prob,
        latency_spike_prob=args.latency_spike_prob,
        latency_spike_ms=args.latency_spike_ms,
        canary_injection_prob=args.canary_prob,
    )
    metrics, traces = await run_chaos_profile(
        requests=args.requests,
        concurrency=args.concurrency,
        chaos_config=chaos_cfg,
        max_retries=args.max_retries,
        retry_backoff_ms=args.retry_backoff_ms,
        enforce_schema=not args.no_enforce_schema,
        enforce_policy=not args.no_enforce_policy,
        policy_path=args.policy,
        upstream_url=args.upstream_url,
        model=args.model,
        simulate_canary_hijack=args.simulate_canary_hijack,
    )

    if args.format == "json":
        payload = {
            "config": {
                "seed": chaos_cfg.seed,
                "requests": args.requests,
                "concurrency": args.concurrency,
                "max_retries": args.max_retries,
                "rate_limit_prob": chaos_cfg.rate_limit_prob,
                "stream_drop_prob": chaos_cfg.stream_drop_prob,
                "corrupt_args_prob": chaos_cfg.corrupt_args_prob,
                "latency_spike_prob": chaos_cfg.latency_spike_prob,
                "latency_spike_ms": chaos_cfg.latency_spike_ms,
                "canary_injection_prob": chaos_cfg.canary_injection_prob,
                "simulate_canary_hijack": args.simulate_canary_hijack,
            },
            "chaos": metrics.to_dict(),
            "traces": [t.to_dict() for t in traces],
        }
        rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    elif args.format == "mermaid":
        rendered = emit_mermaid_sequence_diagram("chaos", chaos=metrics)
    else:
        mermaid_src = emit_mermaid_sequence_diagram("chaos", chaos=metrics)
        rendered = "\n".join(
            [
                "# ToolGate Chaos Recovery Report",
                "",
                render_chaos_markdown(metrics, config=chaos_cfg),
                "",
                "## Chaos Recovery Sequence Diagram",
                "",
                "```mermaid",
                mermaid_src,
                "```",
            ]
        )

    _write_output(rendered, args.output)
    if (
        args.fail_below_pass_rate is not None
        and metrics.overall_pass_rate < args.fail_below_pass_rate
    ):
        return 2
    return 0


async def run_bench_command(args: argparse.Namespace) -> int:
    """Execute TTFT/TPOT/overhead/chaos benchmark and emit JSON, Markdown, or Mermaid."""
    cfg = BenchmarkConfig(
        requests=args.requests,
        concurrency=args.concurrency,
        warmup_requests=args.warmup,
        mode=ProxyMode(args.mode),
        workload=args.workload,
        upstream_url=args.upstream_url,
        model=args.model,
        ttft_delay_ms=args.mock_ttft_ms,
        chunk_delay_ms=args.mock_chunk_delay_ms,
        chunk_size=args.mock_chunk_size,
        cassette_path=args.cassette,
        replay_timing_scale=args.timing_scale,
        policy_path=args.policy,
        enforce_schema=not args.no_enforce_schema,
        enforce_policy=not args.no_enforce_policy,
        include_baseline=not args.no_baseline,
        chaos_requests=args.chaos_requests,
        chaos_seed=args.chaos_seed,
        max_retries=args.max_retries,
        retry_backoff_ms=args.retry_backoff_ms,
    )
    result = await run_benchmark(cfg)

    if args.json_out is not None:
        _write_output(result.to_json(), args.json_out)
    if args.mermaid_out is not None:
        _write_output(result.to_mermaid(), args.mermaid_out)

    if args.format == "json":
        rendered = result.to_json()
    elif args.format == "mermaid":
        rendered = result.to_mermaid()
    else:
        rendered = result.to_markdown()

    _write_output(rendered, args.output)
    return 0


async def run_diagram_command(args: argparse.Namespace) -> int:
    """Emit Mermaid, Markdown, or JSON sequence diagrams (optionally annotated with live metrics)."""
    benchmark_result: BenchmarkResult | None = None
    chaos_metrics: ChaosRecoveryMetrics | None = None

    if args.from_bench is not None:
        bench_path = Path(args.from_bench)
        if not bench_path.exists():
            raise FileNotFoundError(f"Benchmark JSON file not found: {bench_path}")
        raw_data = json.loads(bench_path.read_text(encoding="utf-8"))
        if not isinstance(raw_data, dict):
            raise ValueError("Benchmark JSON root must be an object")
        if "proxy" in raw_data and "overhead" in raw_data:
            benchmark_result = BenchmarkResult.from_dict(raw_data)
        elif "chaos" in raw_data and isinstance(raw_data["chaos"], dict):
            chaos_metrics = ChaosRecoveryMetrics.from_dict(raw_data["chaos"])
        else:
            raise ValueError(
                "JSON file does not contain recognized 'proxy'/'overhead' or 'chaos' fields"
            )
    elif args.live:
        benchmark_result = await run_benchmark(
            BenchmarkConfig(
                requests=12,
                concurrency=4,
                warmup_requests=2,
                chaos_requests=8 if args.scenario in ("full", "chaos") else 0,
            )
        )

    if args.format == "json":
        rendered = json.dumps(
            diagram_to_dict(
                args.scenario,
                benchmark=benchmark_result,
                chaos=chaos_metrics,
                title=args.title,
            ),
            indent=2,
            ensure_ascii=False,
        )
    elif args.format == "markdown":
        rendered = render_diagram_markdown(
            args.scenario,
            benchmark=benchmark_result,
            chaos=chaos_metrics,
            title=args.title,
        )
    else:
        rendered = emit_mermaid_sequence_diagram(
            args.scenario,
            benchmark=benchmark_result,
            chaos=chaos_metrics,
            title=args.title,
        )

    _write_output(rendered, args.output)
    return 0


def _add_chaos_prob_args(parser: argparse.ArgumentParser, *, defaults: dict[str, float]) -> None:
    parser.add_argument(
        "--rate-limit-prob",
        type=float,
        default=defaults["rate_limit_prob"],
        help="Probability of injecting a 429 rate-limit burst.",
    )
    parser.add_argument(
        "--stream-drop-prob",
        type=float,
        default=defaults["stream_drop_prob"],
        help="Probability of injecting a mid-stream SSE drop.",
    )
    parser.add_argument(
        "--corrupt-args-prob",
        type=float,
        default=defaults["corrupt_args_prob"],
        help="Probability of corrupting JSON tool arguments.",
    )
    parser.add_argument(
        "--latency-spike-prob",
        type=float,
        default=defaults["latency_spike_prob"],
        help="Probability of injecting a TTFT/tail latency spike.",
    )
    parser.add_argument(
        "--latency-spike-ms",
        type=float,
        default=defaults["latency_spike_ms"],
        help="Latency spike duration in milliseconds.",
    )
    parser.add_argument(
        "--canary-prob",
        type=float,
        default=defaults["canary_prob"],
        help="Probability of injecting a canary prompt-injection string in tool responses.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the root ToolGate CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="toolgate",
        description="Deterministic LLM tool-call proxy, schema firewall, and chaos replay harness.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. serve
    serve_p = subparsers.add_parser(
        "serve",
        help="Start ToolGate reverse proxy in passthrough or record mode.",
    )
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080, 0=ephemeral).")
    serve_p.add_argument("--upstream-url", default=None, help="Target OpenAI-compatible upstream URL.")
    serve_p.add_argument(
        "--mock-upstream",
        action="store_true",
        help="Start an in-process deterministic MockUpstreamServer automatically.",
    )
    serve_p.add_argument("--mock-ttft-ms", type=float, default=0.0, help="Mock upstream TTFT delay (ms).")
    serve_p.add_argument("--mock-chunk-delay-ms", type=float, default=0.0, help="Mock upstream chunk delay (ms).")
    serve_p.add_argument("--mock-chunk-size", type=int, default=8, help="Mock upstream SSE chunk slice size.")
    serve_p.add_argument(
        "--mode",
        choices=("passthrough", "record"),
        default="passthrough",
        help="Proxy operating mode (default: passthrough).",
    )
    serve_p.add_argument("--cassette", type=Path, default=None, help="SQLite WAL cassette path for record mode.")
    serve_p.add_argument("--policy", type=Path, default=None, help="YAML/JSON capability manifest path.")
    serve_p.add_argument("--enforce-schema", action="store_true", help="Enable streaming JSON Schema firewall.")
    serve_p.add_argument("--enforce-policy", action="store_true", help="Enable capability sandbox and budget breaker.")
    serve_p.add_argument("--no-redact", action="store_true", help="Disable secret redaction before cassette storage.")
    serve_p.add_argument("--chaos-seed", type=int, default=None, help="Enable seeded chaos injection with this seed.")
    _add_chaos_prob_args(
        serve_p,
        defaults={
            "rate_limit_prob": 0.0,
            "stream_drop_prob": 0.0,
            "corrupt_args_prob": 0.0,
            "latency_spike_prob": 0.0,
            "latency_spike_ms": 0.0,
            "canary_prob": 0.0,
        },
    )
    serve_p.add_argument("--format", choices=("text", "json"), default="text", help="Startup output format.")

    # 2. replay
    replay_p = subparsers.add_parser(
        "replay",
        help="Run offline replay proxy or list/verify stored SQLite cassettes.",
    )
    replay_p.add_argument("--cassette", type=Path, required=True, help="Path to SQLite WAL cassette database.")
    replay_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    replay_p.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080, 0=ephemeral).")
    replay_p.add_argument("--timing-scale", type=float, default=0.0, help="Recorded offset_ms replay scale.")
    replay_p.add_argument(
        "--allow-miss-fallback",
        action="store_true",
        help="Fallback to --upstream-url on cassette miss (disables strict offline replay).",
    )
    replay_p.add_argument("--upstream-url", default=None, help="Fallback upstream URL when --allow-miss-fallback is set.")
    replay_p.add_argument("--policy", type=Path, default=None, help="YAML/JSON capability manifest path.")
    replay_p.add_argument("--enforce-schema", action="store_true", help="Enforce JSON Schema validation during replay.")
    replay_p.add_argument("--enforce-policy", action="store_true", help="Enforce capability policy during replay.")
    replay_p.add_argument("--list", action="store_true", help="List stored cassettes and exit.")
    replay_p.add_argument("--verify", action="store_true", help="Verify cassette integrity and SSE frames, then exit.")
    replay_p.add_argument("--key", default=None, help="Specific SHA-256 cassette key for --verify.")
    replay_p.add_argument("--model", default=None, help="Filter cassettes by model name for --list/--verify.")
    replay_p.add_argument(
        "--format",
        choices=("text", "json", "markdown"),
        default="text",
        help="Output format for --list/--verify or startup banner.",
    )

    # 3. chaos
    chaos_p = subparsers.add_parser(
        "chaos",
        help="Run seeded chaos fault-injection and recovery pass-rate experiment.",
    )
    chaos_p.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed (default: 42).")
    chaos_p.add_argument("--requests", type=int, default=25, help="Logical requests to probe (default: 25).")
    chaos_p.add_argument("--concurrency", type=int, default=4, help="Concurrent worker count (default: 4).")
    _add_chaos_prob_args(
        chaos_p,
        defaults={
            "rate_limit_prob": 0.2,
            "stream_drop_prob": 0.2,
            "corrupt_args_prob": 0.2,
            "latency_spike_prob": 0.2,
            "latency_spike_ms": 10.0,
            "canary_prob": 0.2,
        },
    )
    chaos_p.add_argument("--max-retries", type=int, default=4, help="Max client retries per request (default: 4).")
    chaos_p.add_argument("--retry-backoff-ms", type=float, default=1.0, help="Delay between retries in ms.")
    chaos_p.add_argument("--upstream-url", default=None, help="Optional external upstream URL.")
    chaos_p.add_argument("--model", default="gpt-4o-mini", help="Model name in probe payloads.")
    chaos_p.add_argument("--policy", type=Path, default=None, help="YAML/JSON capability manifest path.")
    chaos_p.add_argument("--no-enforce-schema", action="store_true", help="Disable SchemaGuard during chaos run.")
    chaos_p.add_argument("--no-enforce-policy", action="store_true", help="Disable PolicyFirewall during chaos run.")
    chaos_p.add_argument(
        "--simulate-canary-hijack",
        action="store_true",
        help="Simulate upstream prompt-injection hijacks so PolicyFirewall blocks them.",
    )
    chaos_p.add_argument(
        "--fail-below-pass-rate",
        type=float,
        default=None,
        help="Exit with code 2 if overall_pass_rate is below this threshold (0.0..1.0).",
    )
    chaos_p.add_argument(
        "--format",
        choices=("markdown", "json", "mermaid"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    chaos_p.add_argument("-o", "--output", type=Path, default=None, help="Write output to file.")

    # 4. bench
    bench_p = subparsers.add_parser(
        "bench",
        help="Profile TTFT, TPOT, p50/p95/p99 proxy overhead, and chaos recovery pass rate.",
    )
    bench_p.add_argument("--requests", type=int, default=100, help="Number of benchmark requests (default: 100).")
    bench_p.add_argument("--concurrency", type=int, default=8, help="Concurrent request workers (default: 8).")
    bench_p.add_argument("--warmup", type=int, default=4, help="Warmup requests before timing (default: 4).")
    bench_p.add_argument(
        "--mode",
        choices=("passthrough", "record", "replay"),
        default="passthrough",
        help="Proxy mode to benchmark (default: passthrough).",
    )
    bench_p.add_argument(
        "--workload",
        choices=("tool_call", "text", "mixed"),
        default="tool_call",
        help="Request payload workload type (default: tool_call).",
    )
    bench_p.add_argument("--upstream-url", default=None, help="Optional external upstream URL (default: mock upstream).")
    bench_p.add_argument("--model", default="gpt-4o-mini", help="Model name in benchmark payloads.")
    bench_p.add_argument("--mock-ttft-ms", type=float, default=1.0, help="Mock upstream TTFT delay (ms).")
    bench_p.add_argument("--mock-chunk-delay-ms", type=float, default=0.5, help="Mock upstream inter-chunk delay (ms).")
    bench_p.add_argument("--mock-chunk-size", type=int, default=8, help="Mock upstream SSE chunk slice size.")
    bench_p.add_argument("--cassette", type=Path, default=None, help="SQLite WAL path for record/replay modes.")
    bench_p.add_argument("--timing-scale", type=float, default=0.0, help="Replay timing scale (replay mode).")
    bench_p.add_argument("--policy", type=Path, default=None, help="YAML/JSON capability manifest path.")
    bench_p.add_argument("--no-enforce-schema", action="store_true", help="Disable SchemaGuard during benchmark.")
    bench_p.add_argument("--no-enforce-policy", action="store_true", help="Disable PolicyFirewall during benchmark.")
    bench_p.add_argument("--no-baseline", action="store_true", help="Skip direct upstream baseline run.")
    bench_p.add_argument(
        "--chaos-requests",
        type=int,
        default=20,
        help="Chaos-recovery requests to profile (0 disables chaos phase, default: 20).",
    )
    bench_p.add_argument("--chaos-seed", type=int, default=42, help="Seed for chaos recovery phase.")
    bench_p.add_argument("--max-retries", type=int, default=4, help="Max client retries in chaos phase.")
    bench_p.add_argument("--retry-backoff-ms", type=float, default=1.0, help="Retry backoff in chaos phase (ms).")
    bench_p.add_argument(
        "--format",
        choices=("markdown", "json", "mermaid"),
        default="markdown",
        help="Primary stdout/output format (default: markdown).",
    )
    bench_p.add_argument("-o", "--output", type=Path, default=None, help="Write primary output to file.")
    bench_p.add_argument("--json-out", type=Path, default=None, help="Also write JSON report to path.")
    bench_p.add_argument("--mermaid-out", type=Path, default=None, help="Also write Mermaid diagram to path.")

    # 5. diagram
    diagram_p = subparsers.add_parser(
        "diagram",
        help="Emit Mermaid sequence diagrams, Markdown docs, or JSON specs.",
    )
    diagram_p.add_argument(
        "--scenario",
        choices=DIAGRAM_SCENARIOS,
        default="full",
        help="Sequence diagram scenario to emit (default: full).",
    )
    diagram_p.add_argument(
        "--format",
        choices=("mermaid", "markdown", "json"),
        default="mermaid",
        help="Output format (default: mermaid).",
    )
    diagram_p.add_argument(
        "--from-bench",
        type=Path,
        default=None,
        help="Annotate diagram using JSON output from 'toolgate bench' or 'toolgate chaos'.",
    )
    diagram_p.add_argument(
        "--live",
        action="store_true",
        help="Run a quick live local mock trace to populate measured annotations.",
    )
    diagram_p.add_argument("--title", default=None, help="Custom diagram title.")
    diagram_p.add_argument("-o", "--output", type=Path, default=None, help="Write output to file.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``toolgate`` CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "serve":
            return asyncio.run(run_serve(args))
        if args.command == "replay":
            if args.list or args.verify:
                return _inspect_or_verify_cassettes(args)
            return asyncio.run(run_replay(args))
        if args.command == "chaos":
            return asyncio.run(run_chaos_command(args))
        if args.command == "bench":
            return asyncio.run(run_bench_command(args))
        if args.command == "diagram":
            return asyncio.run(run_diagram_command(args))
        parser.error(f"Unknown command: {args.command}")
        return 2
    except KeyboardInterrupt:
        return 0
    except (
        ValueError,
        FileNotFoundError,
        OSError,
        CassetteError,
        PolicyFirewallError,
        SchemaGuardError,
        ChaosError,
        RuntimeError,
        json.JSONDecodeError,
    ) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
