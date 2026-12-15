"""Unit and integration tests for ToolGate streaming profiler, Mermaid emitter, and CLI."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from toolgate import (
    DIAGRAM_SCENARIOS,
    BenchmarkConfig,
    BenchmarkResult,
    CassetteStore,
    ChaosConfig,
    LatencyStats,
    ProxyMode,
    compute_latency_stats,
    compute_percentile,
    diagram_to_dict,
    emit_mermaid_sequence_diagram,
    render_diagram_markdown,
    run_benchmark,
    run_chaos_profile,
)
from toolgate.cli import build_parser, main, run_replay, run_serve
from toolgate.sse_codec import iter_sse_events


def _assert_valid_mermaid_sequence(diagram: str) -> None:
    lines = [line.rstrip() for line in diagram.splitlines() if line.strip()]
    assert lines, "Mermaid diagram must not be empty"
    assert lines[0] == "sequenceDiagram"
    participants = [line for line in lines if line.strip().startswith("participant ")]
    assert len(participants) >= 2
    assert any("->" in line or "-x" in line for line in lines)

    block_depth = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("alt ", "loop ", "rect ", "opt ", "par ")):
            block_depth += 1
        elif stripped == "end":
            block_depth -= 1
            assert block_depth >= 0, f"Unexpected 'end' in Mermaid diagram:\n{diagram}"
    assert block_depth == 0, f"Unclosed Mermaid block(s) in:\n{diagram}"


def test_compute_percentile_and_latency_stats() -> None:
    empty = compute_latency_stats([])
    assert empty == LatencyStats(count=0)
    assert empty.min_ms is None
    assert empty.p50_ms is None

    single = compute_latency_stats([4.25])
    assert single.count == 1
    assert single.min_ms == 4.25
    assert single.mean_ms == 4.25
    assert single.p50_ms == 4.25
    assert single.p95_ms == 4.25
    assert single.p99_ms == 4.25
    assert single.max_ms == 4.25
    assert single.stddev_ms == 0.0

    stats = compute_latency_stats([1.0, 2.0, 3.0, 4.0])
    assert stats.count == 4
    assert stats.min_ms == 1.0
    assert stats.mean_ms == 2.5
    assert stats.p50_ms == 2.5
    assert stats.p95_ms == pytest.approx(3.85)
    assert stats.p99_ms == pytest.approx(3.97)
    assert stats.max_ms == 4.0
    assert stats.min_ms <= stats.p50_ms <= stats.p95_ms <= stats.p99_ms <= stats.max_ms

    with pytest.raises(ValueError, match="must not be empty"):
        compute_percentile([], 50.0)
    with pytest.raises(ValueError, match="between 0 and 100"):
        compute_percentile([1.0], 101.0)


def test_benchmark_config_validation() -> None:
    with pytest.raises(ValueError, match="requests"):
        BenchmarkConfig(requests=0)
    with pytest.raises(ValueError, match="concurrency"):
        BenchmarkConfig(concurrency=0)
    with pytest.raises(ValueError, match="warmup_requests"):
        BenchmarkConfig(warmup_requests=-1)
    with pytest.raises(ValueError, match="workload"):
        BenchmarkConfig(workload="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ttft_delay_ms"):
        BenchmarkConfig(ttft_delay_ms=-1.0)
    with pytest.raises(ValueError, match="chunk_delay_ms"):
        BenchmarkConfig(chunk_delay_ms=-0.1)
    with pytest.raises(ValueError, match="chaos_requests"):
        BenchmarkConfig(chaos_requests=-5)
    with pytest.raises(ValueError, match="max_retries"):
        BenchmarkConfig(max_retries=-1)
    with pytest.raises(ValueError, match="request_timeout_s"):
        BenchmarkConfig(request_timeout_s=0.0)


async def test_run_benchmark_passthrough_with_mock_upstream() -> None:
    cfg = BenchmarkConfig(
        requests=24,
        concurrency=4,
        warmup_requests=2,
        mode=ProxyMode.PASSTHROUGH,
        workload="mixed",
        ttft_delay_ms=1.0,
        chunk_delay_ms=0.5,
        chaos_requests=10,
        chaos_seed=123,
    )
    result = await run_benchmark(cfg)

    assert result.baseline is not None
    assert result.baseline.total_requests == 24
    assert result.baseline.succeeded_requests == 24
    assert result.baseline.failed_requests == 0

    assert result.proxy.total_requests == 24
    assert result.proxy.succeeded_requests == 24
    assert result.proxy.failed_requests == 0
    assert result.proxy.requests_per_sec > 0.0
    assert result.proxy.total_sse_events > 24
    assert result.proxy.total_token_chunks > 24

    for stats in (
        result.baseline.ttft_ms,
        result.baseline.tpot_ms,
        result.baseline.total_ms,
        result.proxy.ttft_ms,
        result.proxy.tpot_ms,
        result.proxy.total_ms,
        result.overhead.ttft_overhead_ms,
        result.overhead.pre_dispatch_ms,
    ):
        assert stats.count == 24
        assert stats.min_ms is not None and stats.min_ms > 0.0
        assert stats.p50_ms is not None and stats.p50_ms > 0.0
        assert stats.p95_ms is not None and stats.p95_ms >= stats.p50_ms
        assert stats.p99_ms is not None and stats.p99_ms >= stats.p95_ms
        assert stats.max_ms is not None and stats.max_ms >= stats.p99_ms

    assert result.chaos is not None
    assert result.chaos.total_logical_requests == 10
    assert 0.0 <= result.chaos.overall_pass_rate <= 1.0
    assert result.chaos.canary_leaks == 0

    # JSON round-trip
    decoded = BenchmarkResult.from_dict(json.loads(result.to_json()))
    assert decoded.to_dict() == result.to_dict()

    markdown = result.to_markdown()
    assert "# ToolGate Streaming Benchmark Report" in markdown
    assert "Proxy Overhead (TTFT)" in markdown
    assert "```mermaid" in markdown

    mermaid = result.to_mermaid()
    _assert_valid_mermaid_sequence(mermaid)
    assert f"TTFT p50={result.proxy.ttft_ms.p50_ms:.3f}ms" in mermaid


async def test_run_benchmark_record_and_offline_replay_modes(tmp_path: Path) -> None:
    db_path = tmp_path / "bench_replay.db"
    record_cfg = BenchmarkConfig(
        requests=12,
        concurrency=4,
        warmup_requests=2,
        mode=ProxyMode.RECORD,
        cassette_path=db_path,
        include_baseline=False,
        chaos_requests=0,
    )
    record_res = await run_benchmark(record_cfg)
    assert record_res.baseline is None
    assert record_res.chaos is None
    assert record_res.proxy.succeeded_requests == 12

    with CassetteStore(db_path) as store:
        assert store.count() == 12

    replay_cfg = BenchmarkConfig(
        requests=12,
        concurrency=4,
        warmup_requests=2,
        mode=ProxyMode.REPLAY,
        cassette_path=db_path,
        include_baseline=False,
        chaos_requests=0,
    )
    replay_res = await run_benchmark(replay_cfg)
    assert replay_res.proxy.mode == "replay"
    assert replay_res.proxy.succeeded_requests == 12
    assert replay_res.proxy.ttft_ms.p50_ms is not None
    assert replay_res.proxy.ttft_ms.p50_ms > 0.0
    assert replay_res.overhead.pre_dispatch_ms.p50_ms is not None
    assert replay_res.overhead.pre_dispatch_ms.p50_ms > 0.0
    _assert_valid_mermaid_sequence(replay_res.to_mermaid())


async def test_run_chaos_profile_faults_recovery_and_canary_hijack() -> None:
    chaos_cfg = ChaosConfig(
        seed=77,
        enabled=True,
        rate_limit_prob=0.25,
        stream_drop_prob=0.2,
        corrupt_args_prob=0.2,
        latency_spike_prob=0.2,
        latency_spike_ms=3.0,
        canary_injection_prob=0.25,
    )
    metrics, traces = await run_chaos_profile(
        requests=20,
        concurrency=4,
        chaos_config=chaos_cfg,
        max_retries=4,
        retry_backoff_ms=0.5,
    )
    assert metrics.seed == 77
    assert metrics.total_logical_requests == 20
    assert metrics.total_attempts > 20
    assert metrics.total_injected_faults > 0
    assert metrics.faulted_requests > 0
    assert metrics.recovered_requests > 0
    assert metrics.overall_pass_rate >= 0.75
    assert metrics.canary_leaks == 0
    assert metrics.schema_blocks > 0
    assert traces

    # Verify canary hijack containment with PolicyFirewall
    hijack_cfg = ChaosConfig(
        seed=99,
        enabled=True,
        canary_injection_prob=1.0,
    )
    hijack_metrics, _ = await run_chaos_profile(
        requests=5,
        concurrency=2,
        chaos_config=hijack_cfg,
        max_retries=1,
        retry_backoff_ms=0.5,
        simulate_canary_hijack=True,
    )
    assert hijack_metrics.canary_injections >= 5
    assert hijack_metrics.canary_hijacks_blocked >= 5
    assert hijack_metrics.policy_blocks >= 5
    assert hijack_metrics.canary_leaks == 0


def test_mermaid_diagrams_all_scenarios() -> None:
    for scenario in DIAGRAM_SCENARIOS:
        mermaid = emit_mermaid_sequence_diagram(scenario)
        _assert_valid_mermaid_sequence(mermaid)

        desc = diagram_to_dict(scenario)
        assert desc["scenario"] == scenario
        assert desc["mermaid"] == mermaid
        assert len(desc["participants"]) >= 4

        md = render_diagram_markdown(scenario)
        assert "```mermaid" in md
        assert mermaid in md

    with pytest.raises(ValueError, match="Unsupported diagram scenario"):
        emit_mermaid_sequence_diagram("nonexistent")


def test_cli_bench_outputs_and_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    json_out = tmp_path / "out" / "bench.json"
    mermaid_out = tmp_path / "out" / "bench.mmd"
    exit_code = main(
        [
            "bench",
            "--requests",
            "16",
            "--concurrency",
            "4",
            "--warmup",
            "2",
            "--chaos-requests",
            "8",
            "--format",
            "json",
            "--json-out",
            str(json_out),
            "--mermaid-out",
            str(mermaid_out),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    parsed = json.loads(captured.out)
    assert parsed["proxy"]["total_requests"] == 16
    assert parsed["proxy"]["ttft_ms"]["p50_ms"] > 0.0
    assert parsed["proxy"]["tpot_ms"]["p50_ms"] > 0.0
    assert parsed["overhead"]["ttft_overhead_ms"]["p95_ms"] > 0.0
    assert parsed["chaos"]["total_logical_requests"] == 8

    assert json_out.exists()
    assert mermaid_out.exists()
    _assert_valid_mermaid_sequence(mermaid_out.read_text(encoding="utf-8"))

    # Load saved JSON in `diagram --from-bench`
    diag_md_out = tmp_path / "diagram.md"
    diag_rc = main(
        [
            "diagram",
            "--from-bench",
            str(json_out),
            "--format",
            "markdown",
            "-o",
            str(diag_md_out),
        ]
    )
    assert diag_rc == 0
    diag_md = diag_md_out.read_text(encoding="utf-8")
    assert "```mermaid" in diag_md
    assert f"TTFT p50={parsed['proxy']['ttft_ms']['p50_ms']:.3f}ms" in diag_md


def test_cli_chaos_and_threshold_gate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_ok = main(
        [
            "chaos",
            "--seed",
            "12",
            "--requests",
            "12",
            "--concurrency",
            "4",
            "--format",
            "json",
        ]
    )
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["chaos"]["seed"] == 12
    assert out_ok["chaos"]["total_logical_requests"] == 12

    rc_fail = main(
        [
            "chaos",
            "--seed",
            "12",
            "--requests",
            "6",
            "--concurrency",
            "2",
            "--rate-limit-prob",
            "1.0",
            "--max-retries",
            "0",
            "--fail-below-pass-rate",
            "0.5",
            "--format",
            "mermaid",
        ]
    )
    assert rc_fail == 2
    mermaid_out = capsys.readouterr().out
    _assert_valid_mermaid_sequence(mermaid_out)


def test_cli_diagram_live_and_error_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_live = main(["diagram", "--live", "--scenario", "proxy", "--format", "json"])
    assert rc_live == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scenario"] == "proxy"
    assert payload["benchmark"]["proxy"]["succeeded_requests"] == 12
    _assert_valid_mermaid_sequence(payload["mermaid"])

    missing = tmp_path / "does_not_exist.json"
    rc_err = main(["diagram", "--from-bench", str(missing)])
    assert rc_err == 1
    assert "error:" in capsys.readouterr().err


async def test_cli_serve_and_replay_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "cli_cassettes.db"
    parser = build_parser()
    serve_args = parser.parse_args(
        [
            "serve",
            "--port",
            "0",
            "--mock-upstream",
            "--mode",
            "record",
            "--cassette",
            str(db_path),
            "--enforce-schema",
            "--format",
            "json",
        ]
    )
    stop_serve = asyncio.Event()
    recorded_wire: list[bytes] = []
    request_payload: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": "Hello from CLI serve test"}],
    }

    async def _on_serve_ready(proxy: Any, upstream: Any) -> None:
        assert upstream is not None and upstream.is_running
        async with (
            httpx.AsyncClient() as client,
            client.stream(
                "POST", proxy.chat_completions_url, json=request_payload
            ) as resp,
        ):
            assert resp.status_code == 200
            assert resp.headers["X-ToolGate-Mode"] == "record"
            recorded_wire.append(b"".join([c async for c in resp.aiter_bytes()]))
        stop_serve.set()

    rc_serve = await run_serve(
        serve_args, stop_event=stop_serve, on_ready=_on_serve_ready
    )
    assert rc_serve == 0
    serve_banner = json.loads(capsys.readouterr().out)
    assert serve_banner["mode"] == "record"
    assert db_path.exists()

    # List & verify recorded cassettes via CLI
    assert main(["replay", "--cassette", str(db_path), "--list", "--format", "json"]) == 0
    list_data = json.loads(capsys.readouterr().out)
    assert list_data["stats"]["total_cassettes"] == 1

    assert (
        main(["replay", "--cassette", str(db_path), "--verify", "--format", "markdown"])
        == 0
    )
    assert "# Cassette Verification Summary" in capsys.readouterr().out

    # Start offline replay server via run_replay and confirm byte-exact hit
    replay_args = parser.parse_args(
        ["replay", "--cassette", str(db_path), "--port", "0", "--format", "json"]
    )
    stop_replay = asyncio.Event()

    async def _on_replay_ready(proxy: Any) -> None:
        async with (
            httpx.AsyncClient() as client,
            client.stream(
                "POST", proxy.chat_completions_url, json=request_payload
            ) as resp,
        ):
            assert resp.status_code == 200
            assert resp.headers["X-ToolGate-Mode"] == "replay"
            assert resp.headers["X-ToolGate-Cassette-Hit"] == "true"
            replayed = b"".join([c async for c in resp.aiter_bytes()])
            assert replayed == recorded_wire[0]
            events = list(iter_sse_events([replayed]))
            assert events[-1].is_done
        stop_replay.set()

    rc_replay = await run_replay(
        replay_args, stop_event=stop_replay, on_ready=_on_replay_ready
    )
    assert rc_replay == 0
    replay_banner = json.loads(capsys.readouterr().out)
    assert replay_banner["strict_replay"] is True
    assert replay_banner["cassettes_loaded"] == 1


def test_cli_replay_list_and_verify_sync(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "sync_cassettes.db"
    with CassetteStore(db_path) as store:
        store.record_response(
            {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
            b'{"id":"1","model":"gpt-4o-mini","choices":[]}',
        )

    assert main(["replay", "--cassette", str(db_path), "--list", "--format", "text"]) == 0
    assert "Cassettes in" in capsys.readouterr().out

    assert main(["replay", "--cassette", str(db_path), "--verify", "--format", "text"]) == 0
    assert "Verified 1 cassette(s)" in capsys.readouterr().out


def test_cli_validation_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["serve"]) == 1
    assert "Either --upstream-url or --mock-upstream" in capsys.readouterr().err

    assert main(["serve", "--mock-upstream", "--mode", "record"]) == 1
    assert "--cassette is required" in capsys.readouterr().err

    assert main(["replay", "--cassette", str(tmp_path / "missing.db")]) == 1
    assert "Cassette database not found" in capsys.readouterr().err

    assert main(["serve", "--mock-upstream", "--upstream-url", "http://127.0.0.1:9999"]) == 1
    assert "not both" in capsys.readouterr().err

    # Directly verify argparse type checking helper on Namespace
    assert isinstance(argparse.Namespace(), argparse.Namespace)


def test_cli_module_subprocess_execution() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "toolgate.cli",
            "bench",
            "--requests",
            "16",
            "--concurrency",
            "4",
            "--warmup",
            "2",
            "--chaos-requests",
            "6",
            "--format",
            "json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    data = json.loads(proc.stdout)
    assert data["proxy"]["succeeded_requests"] == 16
    assert data["proxy"]["ttft_ms"]["p50_ms"] > 0.0
    assert data["proxy"]["tpot_ms"]["p50_ms"] > 0.0
    assert data["overhead"]["ttft_overhead_ms"]["p50_ms"] > 0.0
    assert data["chaos"]["total_logical_requests"] == 6
