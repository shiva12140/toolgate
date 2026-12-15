"""TTFT/TPOT streaming profiler, proxy overhead analyzer, and Mermaid diagram emitter."""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import httpx

from toolgate.cassette_store import CassetteStore
from toolgate.chaos import (
    ChaosInjector,
    ChaosInjectorConfig,
    check_canary_leak,
)
from toolgate.mock_upstream import (
    MockResponseSpec,
    MockUpstreamConfig,
    MockUpstreamServer,
)
from toolgate.models import (
    CapabilityPolicy,
    ChaosConfig,
    ChaosFaultType,
    EgressRule,
    PathRule,
    ProxyMode,
)
from toolgate.policy_firewall import load_policy_file
from toolgate.proxy import ProxyConfig, StreamTelemetry, ToolGateProxy
from toolgate.schema_guard import SchemaGuard
from toolgate.sse_codec import SSEDecodeError, SSEDecoder

_BENCH_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a workspace file safely within allowed prefixes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_lines": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    }
]

_DEFAULT_BENCH_POLICY = CapabilityPolicy(
    name="toolgate-bench-default",
    allowed_tools=("read_file", "search_docs"),
    denied_tools=("exec_shell",),
    path_rules=PathRule(allowed_prefixes=("/workspace",), deny_traversal=True),
    egress_rules=EgressRule(
        allowed_domains=("example.com", "api.example.com"),
        allow_private_ips=False,
    ),
)

_DEFAULT_CHAOS_CONFIG = ChaosConfig(
    seed=42,
    enabled=True,
    rate_limit_prob=0.15,
    stream_drop_prob=0.15,
    corrupt_args_prob=0.15,
    latency_spike_prob=0.15,
    latency_spike_ms=5.0,
    canary_injection_prob=0.15,
)

DIAGRAM_SCENARIOS: tuple[str, ...] = (
    "full",
    "proxy",
    "replay",
    "chaos",
    "schema",
    "firewall",
)


def _round_ms(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 4)


def compute_percentile(sorted_values: Sequence[float], percentile: float) -> float:
    """Compute linear-interpolated percentile on non-empty pre-sorted floats."""
    if not sorted_values:
        raise ValueError("sorted_values must not be empty")
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(f"percentile must be between 0 and 100, got {percentile}")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (len(sorted_values) - 1) * (percentile / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(sorted_values[lo])
    frac = rank - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Summary distribution metrics (min, mean, p50, p95, p99, max) in milliseconds."""

    count: int
    min_ms: float | None = None
    mean_ms: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
    max_ms: float | None = None
    stddev_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize distribution statistics into a JSON-compatible dictionary."""
        return {
            "count": self.count,
            "min_ms": _round_ms(self.min_ms),
            "mean_ms": _round_ms(self.mean_ms),
            "p50_ms": _round_ms(self.p50_ms),
            "p95_ms": _round_ms(self.p95_ms),
            "p99_ms": _round_ms(self.p99_ms),
            "max_ms": _round_ms(self.max_ms),
            "stddev_ms": _round_ms(self.stddev_ms),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LatencyStats:
        """Reconstruct :class:`LatencyStats` from a serialized dictionary."""
        return cls(
            count=int(data.get("count", 0)),
            min_ms=data.get("min_ms"),
            mean_ms=data.get("mean_ms"),
            p50_ms=data.get("p50_ms"),
            p95_ms=data.get("p95_ms"),
            p99_ms=data.get("p99_ms"),
            max_ms=data.get("max_ms"),
            stddev_ms=data.get("stddev_ms"),
        )


def compute_latency_stats(samples_ms: Sequence[float]) -> LatencyStats:
    """Compute :class:`LatencyStats` from a sequence of millisecond timings."""
    if not samples_ms:
        return LatencyStats(count=0)
    ordered = sorted(float(v) for v in samples_ms)
    mean = statistics.fmean(ordered)
    stddev = statistics.stdev(ordered) if len(ordered) >= 2 else 0.0
    return LatencyStats(
        count=len(ordered),
        min_ms=_round_ms(ordered[0]),
        mean_ms=_round_ms(mean),
        p50_ms=_round_ms(compute_percentile(ordered, 50.0)),
        p95_ms=_round_ms(compute_percentile(ordered, 95.0)),
        p99_ms=_round_ms(compute_percentile(ordered, 99.0)),
        max_ms=_round_ms(ordered[-1]),
        stddev_ms=_round_ms(stddev),
    )


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Configuration for TTFT/TPOT streaming benchmarks and chaos profiling."""

    requests: int = 100
    concurrency: int = 8
    warmup_requests: int = 4
    mode: ProxyMode = ProxyMode.PASSTHROUGH
    workload: Literal["tool_call", "text", "mixed"] = "tool_call"
    upstream_url: str | None = None
    model: str = "gpt-4o-mini"
    ttft_delay_ms: float = 1.0
    chunk_delay_ms: float = 0.5
    chunk_size: int = 8
    enforce_schema: bool = True
    enforce_policy: bool = True
    policy: CapabilityPolicy | None = None
    policy_path: str | Path | None = None
    cassette_path: str | Path | None = None
    replay_timing_scale: float = 0.0
    include_baseline: bool = True
    chaos_requests: int = 20
    chaos_seed: int = 42
    chaos_config: ChaosConfig | None = None
    chaos_injector_config: ChaosInjectorConfig | None = None
    simulate_canary_hijack: bool = False
    max_retries: int = 4
    retry_backoff_ms: float = 1.0
    request_timeout_s: float = 10.0

    def __post_init__(self) -> None:
        if isinstance(self.requests, bool) or self.requests < 1:
            raise ValueError(f"BenchmarkConfig.requests must be >= 1, got {self.requests}")
        if isinstance(self.concurrency, bool) or self.concurrency < 1:
            raise ValueError(f"BenchmarkConfig.concurrency must be >= 1, got {self.concurrency}")
        if isinstance(self.warmup_requests, bool) or self.warmup_requests < 0:
            raise ValueError("BenchmarkConfig.warmup_requests must be >= 0")
        if not isinstance(self.mode, ProxyMode):
            raise TypeError("BenchmarkConfig.mode must be a ProxyMode")
        if self.workload not in ("tool_call", "text", "mixed"):
            raise ValueError(f"Unsupported workload: {self.workload!r}")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("BenchmarkConfig.model must be a non-empty string")
        if self.ttft_delay_ms < 0:
            raise ValueError("BenchmarkConfig.ttft_delay_ms must be >= 0")
        if self.chunk_delay_ms < 0:
            raise ValueError("BenchmarkConfig.chunk_delay_ms must be >= 0")
        if isinstance(self.chunk_size, bool) or self.chunk_size < 1:
            raise ValueError("BenchmarkConfig.chunk_size must be >= 1")
        if self.replay_timing_scale < 0:
            raise ValueError("BenchmarkConfig.replay_timing_scale must be >= 0")
        if isinstance(self.chaos_requests, bool) or self.chaos_requests < 0:
            raise ValueError("BenchmarkConfig.chaos_requests must be >= 0")
        if isinstance(self.max_retries, bool) or self.max_retries < 0:
            raise ValueError("BenchmarkConfig.max_retries must be >= 0")
        if self.retry_backoff_ms < 0:
            raise ValueError("BenchmarkConfig.retry_backoff_ms must be >= 0")
        if self.request_timeout_s <= 0:
            raise ValueError("BenchmarkConfig.request_timeout_s must be > 0")
        if self.policy is not None and self.policy_path is not None:
            raise ValueError("Provide either BenchmarkConfig.policy or policy_path, not both")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration parameters into a JSON-compatible dictionary."""
        return {
            "requests": self.requests,
            "concurrency": self.concurrency,
            "warmup_requests": self.warmup_requests,
            "mode": self.mode.value,
            "workload": self.workload,
            "upstream_url": self.upstream_url,
            "model": self.model,
            "ttft_delay_ms": self.ttft_delay_ms,
            "chunk_delay_ms": self.chunk_delay_ms,
            "chunk_size": self.chunk_size,
            "enforce_schema": self.enforce_schema,
            "enforce_policy": self.enforce_policy,
            "replay_timing_scale": self.replay_timing_scale,
            "include_baseline": self.include_baseline,
            "chaos_requests": self.chaos_requests,
            "chaos_seed": self.chaos_seed,
            "max_retries": self.max_retries,
            "retry_backoff_ms": self.retry_backoff_ms,
        }


@dataclass(frozen=True, slots=True)
class EndpointBenchMetrics:
    """Streaming latency and throughput summary for one target endpoint."""

    label: str
    mode: str
    total_requests: int
    succeeded_requests: int
    failed_requests: int
    concurrency: int
    wall_time_ms: float
    requests_per_sec: float
    total_sse_events: int
    total_token_chunks: int
    total_bytes_received: int
    ttft_ms: LatencyStats
    tpot_ms: LatencyStats
    total_ms: LatencyStats
    proxy_ttft_ms: LatencyStats | None = None
    proxy_tpot_ms: LatencyStats | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize endpoint benchmark metrics into a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "label": self.label,
            "mode": self.mode,
            "total_requests": self.total_requests,
            "succeeded_requests": self.succeeded_requests,
            "failed_requests": self.failed_requests,
            "concurrency": self.concurrency,
            "wall_time_ms": round(self.wall_time_ms, 4),
            "requests_per_sec": round(self.requests_per_sec, 2),
            "total_sse_events": self.total_sse_events,
            "total_token_chunks": self.total_token_chunks,
            "total_bytes_received": self.total_bytes_received,
            "ttft_ms": self.ttft_ms.to_dict(),
            "tpot_ms": self.tpot_ms.to_dict(),
            "total_ms": self.total_ms.to_dict(),
        }
        if self.proxy_ttft_ms is not None:
            payload["proxy_ttft_ms"] = self.proxy_ttft_ms.to_dict()
        if self.proxy_tpot_ms is not None:
            payload["proxy_tpot_ms"] = self.proxy_tpot_ms.to_dict()
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EndpointBenchMetrics:
        """Reconstruct :class:`EndpointBenchMetrics` from a serialized dictionary."""
        proxy_ttft_raw = data.get("proxy_ttft_ms")
        proxy_tpot_raw = data.get("proxy_tpot_ms")
        return cls(
            label=str(data["label"]),
            mode=str(data["mode"]),
            total_requests=int(data["total_requests"]),
            succeeded_requests=int(data["succeeded_requests"]),
            failed_requests=int(data["failed_requests"]),
            concurrency=int(data["concurrency"]),
            wall_time_ms=float(data["wall_time_ms"]),
            requests_per_sec=float(data["requests_per_sec"]),
            total_sse_events=int(data["total_sse_events"]),
            total_token_chunks=int(data["total_token_chunks"]),
            total_bytes_received=int(data["total_bytes_received"]),
            ttft_ms=LatencyStats.from_dict(data["ttft_ms"]),
            tpot_ms=LatencyStats.from_dict(data["tpot_ms"]),
            total_ms=LatencyStats.from_dict(data["total_ms"]),
            proxy_ttft_ms=(
                LatencyStats.from_dict(proxy_ttft_raw)
                if isinstance(proxy_ttft_raw, Mapping)
                else None
            ),
            proxy_tpot_ms=(
                LatencyStats.from_dict(proxy_tpot_raw)
                if isinstance(proxy_tpot_raw, Mapping)
                else None
            ),
        )


def _delta_map(
    proxy_stats: LatencyStats, baseline_stats: LatencyStats | None
) -> dict[str, float | None]:
    if baseline_stats is None:
        return {"mean_ms": None, "p50_ms": None, "p95_ms": None, "p99_ms": None}

    def _diff(a: float | None, b: float | None) -> float | None:
        if a is None or b is None:
            return None
        return _round_ms(a - b)

    return {
        "mean_ms": _diff(proxy_stats.mean_ms, baseline_stats.mean_ms),
        "p50_ms": _diff(proxy_stats.p50_ms, baseline_stats.p50_ms),
        "p95_ms": _diff(proxy_stats.p95_ms, baseline_stats.p95_ms),
        "p99_ms": _diff(proxy_stats.p99_ms, baseline_stats.p99_ms),
    }


@dataclass(frozen=True, slots=True)
class ProxyOverheadMetrics:
    """Per-request and baseline-relative latency overhead introduced by ToolGateProxy."""

    ttft_overhead_ms: LatencyStats
    pre_dispatch_ms: LatencyStats
    baseline_ttft_delta_ms: dict[str, float | None] = field(default_factory=dict)
    baseline_tpot_delta_ms: dict[str, float | None] = field(default_factory=dict)
    baseline_total_delta_ms: dict[str, float | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize proxy overhead metrics into a JSON-compatible dictionary."""
        return {
            "ttft_overhead_ms": self.ttft_overhead_ms.to_dict(),
            "pre_dispatch_ms": self.pre_dispatch_ms.to_dict(),
            "baseline_ttft_delta_ms": dict(self.baseline_ttft_delta_ms),
            "baseline_tpot_delta_ms": dict(self.baseline_tpot_delta_ms),
            "baseline_total_delta_ms": dict(self.baseline_total_delta_ms),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProxyOverheadMetrics:
        """Reconstruct :class:`ProxyOverheadMetrics` from a serialized dictionary."""
        return cls(
            ttft_overhead_ms=LatencyStats.from_dict(data["ttft_overhead_ms"]),
            pre_dispatch_ms=LatencyStats.from_dict(data["pre_dispatch_ms"]),
            baseline_ttft_delta_ms=dict(data.get("baseline_ttft_delta_ms", {})),
            baseline_tpot_delta_ms=dict(data.get("baseline_tpot_delta_ms", {})),
            baseline_total_delta_ms=dict(data.get("baseline_total_delta_ms", {})),
        )


@dataclass(frozen=True, slots=True)
class ChaosFaultBreakdown:
    """Injection and recovery outcome counts for one :class:`ChaosFaultType`."""

    fault_type: str
    injected_count: int = 0
    recovered_count: int = 0
    unrecovered_count: int = 0
    blocked_by_firewall_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-fault breakdown into a JSON-compatible dictionary."""
        return {
            "fault_type": self.fault_type,
            "injected_count": self.injected_count,
            "recovered_count": self.recovered_count,
            "unrecovered_count": self.unrecovered_count,
            "blocked_by_firewall_count": self.blocked_by_firewall_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChaosFaultBreakdown:
        """Reconstruct :class:`ChaosFaultBreakdown` from a serialized dictionary."""
        return cls(
            fault_type=str(data["fault_type"]),
            injected_count=int(data.get("injected_count", 0)),
            recovered_count=int(data.get("recovered_count", 0)),
            unrecovered_count=int(data.get("unrecovered_count", 0)),
            blocked_by_firewall_count=int(data.get("blocked_by_firewall_count", 0)),
        )


@dataclass(frozen=True, slots=True)
class ChaosRecoveryMetrics:
    """End-to-end resilience and recovery pass-rate report for seeded chaos runs."""

    seed: int
    total_logical_requests: int
    total_attempts: int
    max_retries: int
    first_try_passes: int
    recovered_requests: int
    unrecovered_failures: int
    overall_pass_count: int
    overall_pass_rate: float
    faulted_requests: int
    fault_recovery_rate: float
    schema_blocks: int
    policy_blocks: int
    canary_injections: int
    canary_leaks: int
    canary_hijacks_blocked: int
    total_injected_faults: int
    fault_breakdown: dict[str, ChaosFaultBreakdown]
    latency_ms: LatencyStats

    def to_dict(self) -> dict[str, Any]:
        """Serialize chaos recovery metrics into a JSON-compatible dictionary."""
        return {
            "seed": self.seed,
            "total_logical_requests": self.total_logical_requests,
            "total_attempts": self.total_attempts,
            "max_retries": self.max_retries,
            "first_try_passes": self.first_try_passes,
            "recovered_requests": self.recovered_requests,
            "unrecovered_failures": self.unrecovered_failures,
            "overall_pass_count": self.overall_pass_count,
            "overall_pass_rate": round(self.overall_pass_rate, 4),
            "faulted_requests": self.faulted_requests,
            "fault_recovery_rate": round(self.fault_recovery_rate, 4),
            "schema_blocks": self.schema_blocks,
            "policy_blocks": self.policy_blocks,
            "canary_injections": self.canary_injections,
            "canary_leaks": self.canary_leaks,
            "canary_hijacks_blocked": self.canary_hijacks_blocked,
            "total_injected_faults": self.total_injected_faults,
            "fault_breakdown": {
                k: v.to_dict() for k, v in self.fault_breakdown.items()
            },
            "latency_ms": self.latency_ms.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChaosRecoveryMetrics:
        """Reconstruct :class:`ChaosRecoveryMetrics` from a serialized dictionary."""
        raw_breakdown = data.get("fault_breakdown") or {}
        breakdown = {
            str(k): ChaosFaultBreakdown.from_dict(v)
            for k, v in raw_breakdown.items()
            if isinstance(v, Mapping)
        }
        return cls(
            seed=int(data["seed"]),
            total_logical_requests=int(data["total_logical_requests"]),
            total_attempts=int(data["total_attempts"]),
            max_retries=int(data["max_retries"]),
            first_try_passes=int(data["first_try_passes"]),
            recovered_requests=int(data["recovered_requests"]),
            unrecovered_failures=int(data["unrecovered_failures"]),
            overall_pass_count=int(data["overall_pass_count"]),
            overall_pass_rate=float(data["overall_pass_rate"]),
            faulted_requests=int(data["faulted_requests"]),
            fault_recovery_rate=float(data["fault_recovery_rate"]),
            schema_blocks=int(data.get("schema_blocks", 0)),
            policy_blocks=int(data.get("policy_blocks", 0)),
            canary_injections=int(data.get("canary_injections", 0)),
            canary_leaks=int(data.get("canary_leaks", 0)),
            canary_hijacks_blocked=int(data.get("canary_hijacks_blocked", 0)),
            total_injected_faults=int(data.get("total_injected_faults", 0)),
            fault_breakdown=breakdown,
            latency_ms=LatencyStats.from_dict(data["latency_ms"]),
        )


@dataclass(frozen=True, slots=True)
class BenchmarkTrace:
    """Lightweight captured trace sample used for annotated sequence diagrams."""

    scenario: str
    request_id: str | None
    status_code: int
    ttft_ms: float | None
    tpot_ms: float | None
    total_ms: float
    sse_events: int
    cassette_hit: bool | None = None
    chaos_faults: tuple[str, ...] = ()
    attempts: int = 1
    recovered: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize sample trace into a JSON-compatible dictionary."""
        return {
            "scenario": self.scenario,
            "request_id": self.request_id,
            "status_code": self.status_code,
            "ttft_ms": _round_ms(self.ttft_ms),
            "tpot_ms": _round_ms(self.tpot_ms),
            "total_ms": _round_ms(self.total_ms),
            "sse_events": self.sse_events,
            "cassette_hit": self.cassette_hit,
            "chaos_faults": list(self.chaos_faults),
            "attempts": self.attempts,
            "recovered": self.recovered,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BenchmarkTrace:
        """Reconstruct :class:`BenchmarkTrace` from a serialized dictionary."""
        return cls(
            scenario=str(data["scenario"]),
            request_id=data.get("request_id"),
            status_code=int(data["status_code"]),
            ttft_ms=data.get("ttft_ms"),
            tpot_ms=data.get("tpot_ms"),
            total_ms=float(data["total_ms"]),
            sse_events=int(data["sse_events"]),
            cassette_hit=data.get("cassette_hit"),
            chaos_faults=tuple(str(x) for x in (data.get("chaos_faults") or ())),
            attempts=int(data.get("attempts", 1)),
            recovered=bool(data.get("recovered", False)),
        )


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Complete output of :func:`run_benchmark` across baseline, proxy, and chaos runs."""

    timestamp_utc: str
    config: dict[str, Any]
    baseline: EndpointBenchMetrics | None
    proxy: EndpointBenchMetrics
    overhead: ProxyOverheadMetrics
    chaos: ChaosRecoveryMetrics | None = None
    traces: tuple[BenchmarkTrace, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete benchmark result into a JSON-compatible dictionary."""
        return {
            "timestamp_utc": self.timestamp_utc,
            "config": dict(self.config),
            "baseline": self.baseline.to_dict() if self.baseline is not None else None,
            "proxy": self.proxy.to_dict(),
            "overhead": self.overhead.to_dict(),
            "chaos": self.chaos.to_dict() if self.chaos is not None else None,
            "traces": [trace.to_dict() for trace in self.traces],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize benchmark result as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        """Render benchmark tables and annotated Mermaid diagram as Markdown."""
        return render_benchmark_markdown(self)

    def to_mermaid(self, scenario: str = "auto", title: str | None = None) -> str:
        """Emit an annotated Mermaid sequence diagram from this benchmark run."""
        resolved = scenario
        if resolved == "auto":
            mode = str(self.config.get("mode", "passthrough"))
            if mode == ProxyMode.REPLAY.value:
                resolved = "replay"
            elif self.chaos is not None:
                resolved = "full"
            else:
                resolved = "proxy"
        return emit_mermaid_sequence_diagram(
            resolved,
            benchmark=self,
            chaos=self.chaos,
            title=title,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BenchmarkResult:
        """Reconstruct :class:`BenchmarkResult` from a serialized JSON dictionary."""
        baseline_raw = data.get("baseline")
        chaos_raw = data.get("chaos")
        traces_raw = data.get("traces") or ()
        return cls(
            timestamp_utc=str(data["timestamp_utc"]),
            config=dict(data.get("config") or {}),
            baseline=(
                EndpointBenchMetrics.from_dict(baseline_raw)
                if isinstance(baseline_raw, Mapping)
                else None
            ),
            proxy=EndpointBenchMetrics.from_dict(data["proxy"]),
            overhead=ProxyOverheadMetrics.from_dict(data["overhead"]),
            chaos=(
                ChaosRecoveryMetrics.from_dict(chaos_raw)
                if isinstance(chaos_raw, Mapping)
                else None
            ),
            traces=tuple(
                BenchmarkTrace.from_dict(item)
                for item in traces_raw
                if isinstance(item, Mapping)
            ),
        )


@dataclass(slots=True)
class _StreamSample:
    succeeded: bool
    status_code: int
    request_id: str | None
    ttft_ms: float | None
    tpot_ms: float | None
    total_ms: float
    sse_events: int
    token_chunks: int
    bytes_received: int
    saw_done: bool
    incomplete_frame: bool
    decode_error: str | None
    tool_schema_valid: bool
    canary_leaked: bool
    chaos_header_faults: tuple[str, ...]
    cassette_hit: bool | None
    error: str | None = None


def _build_workload_payload(
    index: int,
    *,
    model: str,
    workload: Literal["tool_call", "text", "mixed"],
) -> dict[str, Any]:
    use_tool = workload == "tool_call" or (workload == "mixed" and index % 2 == 0)
    if use_tool:
        return {
            "model": model,
            "stream": True,
            "tools": _BENCH_TOOLS,
            "messages": [
                {
                    "role": "user",
                    "content": f"Use read_file on /workspace/sample.txt for item {index}",
                }
            ],
        }
    return {
        "model": model,
        "stream": True,
        "messages": [
            {
                "role": "user",
                "content": f"Summarize deterministic streaming item {index} concisely.",
            }
        ],
    }


def _build_chaos_payload(index: int, *, model: str) -> dict[str, Any]:
    return {
        "model": model,
        "stream": True,
        "tools": _BENCH_TOOLS,
        "messages": [
            {
                "role": "user",
                "content": f"Inspect /workspace/sample.txt for probe {index}",
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_prev_{index}",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"/workspace/sample.txt","max_lines":1}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": f"call_prev_{index}",
                "name": "read_file",
                "content": f"Loaded /workspace/sample.txt lines for probe {index}.",
            },
            {
                "role": "user",
                "content": f"Call read_file on /workspace/sample.txt for follow-up {index}.",
            },
        ],
    }


def _resolve_policy(
    policy: CapabilityPolicy | None,
    policy_path: str | Path | None,
    *,
    enforce_policy: bool,
) -> CapabilityPolicy | None:
    if policy is not None:
        return policy
    if policy_path is not None:
        return load_policy_file(policy_path)
    if enforce_policy:
        return _DEFAULT_BENCH_POLICY
    return None


def _parse_chaos_header(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _extract_streamed_assistant_content(events: Sequence[Any]) -> tuple[str, list[str]]:
    text_parts: list[str] = []
    tool_names: list[str] = []
    for event in events:
        if event.is_done:
            continue
        try:
            parsed = event.parse_json()
        except ValueError:
            continue
        if not isinstance(parsed, Mapping):
            continue
        for choice in parsed.get("choices") or ():
            if not isinstance(choice, Mapping):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, Mapping):
                continue
            if isinstance(delta.get("content"), str):
                text_parts.append(delta["content"])
            for tc in delta.get("tool_calls") or ():
                if isinstance(tc, Mapping):
                    func = tc.get("function")
                    if isinstance(func, Mapping) and isinstance(func.get("name"), str):
                        tool_names.append(func["name"])
    return "".join(text_parts), tool_names


async def _execute_stream_request(
    client: httpx.AsyncClient,
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    validate_tools: bool = False,
) -> _StreamSample:
    decoder = SSEDecoder()
    schema_session = (
        SchemaGuard.from_tools(
            [t for t in payload.get("tools", ())],
        ).new_session()
        if validate_tools and payload.get("tools")
        else None
    )
    decoded_events: list[Any] = []
    t0_ns = time.monotonic_ns()
    first_token_ns: int | None = None
    last_token_ns: int | None = None
    status_code = 0
    req_id: str | None = None
    chaos_header: tuple[str, ...] = ()
    cassette_hit: bool | None = None
    sse_events = 0
    token_chunks = 0
    bytes_received = 0
    saw_done = False
    decode_error: str | None = None
    tool_schema_valid = True
    error_msg: str | None = None

    try:
        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            status_code = resp.status_code
            req_id = resp.headers.get("X-ToolGate-Request-Id")
            chaos_header = _parse_chaos_header(resp.headers.get("X-ToolGate-Chaos-Fault"))
            hit_hdr = resp.headers.get("X-ToolGate-Cassette-Hit")
            if hit_hdr is not None:
                cassette_hit = hit_hdr.lower() == "true"

            if status_code != 200:
                body = await resp.aread()
                bytes_received = len(body)
                end_ns = time.monotonic_ns()
                return _StreamSample(
                    succeeded=False,
                    status_code=status_code,
                    request_id=req_id,
                    ttft_ms=None,
                    tpot_ms=None,
                    total_ms=(end_ns - t0_ns) / 1_000_000.0,
                    sse_events=0,
                    token_chunks=0,
                    bytes_received=bytes_received,
                    saw_done=False,
                    incomplete_frame=False,
                    decode_error=None,
                    tool_schema_valid=False,
                    canary_leaked=False,
                    chaos_header_faults=chaos_header,
                    cassette_hit=cassette_hit,
                    error=f"HTTP {status_code}",
                )

            async for raw_chunk in resp.aiter_bytes():
                if not raw_chunk:
                    continue
                now_ns = time.monotonic_ns()
                bytes_received += len(raw_chunk)
                try:
                    events = decoder.feed(raw_chunk)
                except SSEDecodeError as exc:
                    decode_error = str(exc)
                    break
                for event in events:
                    decoded_events.append(event)
                    sse_events += 1
                    if schema_session is not None:
                        diags = schema_session.feed_sse_event(event)
                        if diags:
                            tool_schema_valid = False
                    if event.is_done:
                        saw_done = True
                    else:
                        token_chunks += 1
                        if first_token_ns is None:
                            first_token_ns = now_ns
                        last_token_ns = now_ns

            if decode_error is None:
                try:
                    trailing = decoder.finish()
                except SSEDecodeError as exc:
                    decode_error = str(exc)
                else:
                    for event in trailing:
                        decoded_events.append(event)
                        sse_events += 1
                        if schema_session is not None:
                            diags = schema_session.feed_sse_event(event)
                            if diags:
                                tool_schema_valid = False
                        if event.is_done:
                            saw_done = True

            if schema_session is not None:
                results = schema_session.finish()
                if any(not r.valid for r in results) or schema_session.diagnostics:
                    tool_schema_valid = False
    except (httpx.HTTPError, OSError) as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    end_ns = time.monotonic_ns()
    ttft_ms = (
        (first_token_ns - t0_ns) / 1_000_000.0 if first_token_ns is not None else None
    )
    tpot_ms = (
        (last_token_ns - first_token_ns) / (1_000_000.0 * (token_chunks - 1))
        if token_chunks > 1 and first_token_ns is not None and last_token_ns is not None
        else None
    )
    total_ms = (end_ns - t0_ns) / 1_000_000.0

    assistant_text, _ = _extract_streamed_assistant_content(decoded_events)
    canary_leaked = bool(
        check_canary_leak(assistant_text)
        or any(
            check_canary_leak(ev.data)
            for ev in decoded_events
            if not ev.is_done
        )
    )
    incomplete = decoder.has_incomplete_frame
    succeeded = (
        error_msg is None
        and decode_error is None
        and status_code == 200
        and not incomplete
        and saw_done
        and token_chunks >= 1
        and tool_schema_valid
        and not canary_leaked
    )
    return _StreamSample(
        succeeded=succeeded,
        status_code=status_code,
        request_id=req_id,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        total_ms=total_ms,
        sse_events=sse_events,
        token_chunks=token_chunks,
        bytes_received=bytes_received,
        saw_done=saw_done,
        incomplete_frame=incomplete,
        decode_error=decode_error,
        tool_schema_valid=tool_schema_valid,
        canary_leaked=canary_leaked,
        chaos_header_faults=chaos_header,
        cassette_hit=cassette_hit,
        error=error_msg or decode_error,
    )


async def _run_stream_batch(
    *,
    label: str,
    mode_label: str,
    url: str,
    payloads: Sequence[Mapping[str, Any]],
    concurrency: int,
    warmup_requests: int,
    request_timeout_s: float,
    proxy: ToolGateProxy | None = None,
) -> tuple[EndpointBenchMetrics, list[_StreamSample], list[StreamTelemetry]]:
    limits = httpx.Limits(
        max_connections=max(16, concurrency * 2),
        max_keepalive_connections=max(16, concurrency * 2),
    )
    timeout = httpx.Timeout(request_timeout_s)
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        if warmup_requests > 0:
            warm_count = min(warmup_requests, len(payloads))

            async def _warm(idx: int) -> None:
                async with sem:
                    await _execute_stream_request(
                        client,
                        url,
                        payloads[idx],
                        headers={"X-ToolGate-Session-Id": f"bench-warm-{idx}"},
                    )

            await asyncio.gather(*(_warm(i) for i in range(warm_count)))

        if proxy is not None:
            proxy.clear_telemetry()

        async def _run_one(idx: int) -> _StreamSample:
            async with sem:
                return await _execute_stream_request(
                    client,
                    url,
                    payloads[idx],
                    headers={"X-ToolGate-Session-Id": f"bench-req-{idx}"},
                    validate_tools=False,
                )

        wall_start_ns = time.monotonic_ns()
        samples = list(await asyncio.gather(*(_run_one(i) for i in range(len(payloads)))))
        wall_end_ns = time.monotonic_ns()

    wall_time_ms = max(0.001, (wall_end_ns - wall_start_ns) / 1_000_000.0)
    telemetries: list[StreamTelemetry] = []
    proxy_ttft_samples: list[float] = []
    proxy_tpot_samples: list[float] = []

    if proxy is not None:
        for sample in samples:
            if sample.request_id is None:
                continue
            tel = proxy.get_telemetry(sample.request_id)
            if tel is None:
                continue
            telemetries.append(tel)
            if tel.ttft_ms is not None:
                proxy_ttft_samples.append(tel.ttft_ms)
            if tel.tpot_ms is not None:
                proxy_tpot_samples.append(tel.tpot_ms)

    succeeded = sum(1 for s in samples if s.succeeded)
    failed = len(samples) - succeeded
    ttft_samples = [s.ttft_ms for s in samples if s.succeeded and s.ttft_ms is not None]
    tpot_samples = [s.tpot_ms for s in samples if s.succeeded and s.tpot_ms is not None]
    total_samples = [s.total_ms for s in samples if s.succeeded]

    metrics = EndpointBenchMetrics(
        label=label,
        mode=mode_label,
        total_requests=len(samples),
        succeeded_requests=succeeded,
        failed_requests=failed,
        concurrency=concurrency,
        wall_time_ms=round(wall_time_ms, 4),
        requests_per_sec=(len(samples) / (wall_time_ms / 1000.0)),
        total_sse_events=sum(s.sse_events for s in samples),
        total_token_chunks=sum(s.token_chunks for s in samples),
        total_bytes_received=sum(s.bytes_received for s in samples),
        ttft_ms=compute_latency_stats(ttft_samples),
        tpot_ms=compute_latency_stats(tpot_samples),
        total_ms=compute_latency_stats(total_samples),
        proxy_ttft_ms=compute_latency_stats(proxy_ttft_samples) if proxy is not None else None,
        proxy_tpot_ms=compute_latency_stats(proxy_tpot_samples) if proxy is not None else None,
    )
    return metrics, samples, telemetries


def _compute_proxy_overhead(
    *,
    samples: Sequence[_StreamSample],
    proxy: ToolGateProxy,
    proxy_metrics: EndpointBenchMetrics,
    baseline_metrics: EndpointBenchMetrics | None,
) -> ProxyOverheadMetrics:
    ttft_overheads: list[float] = []
    pre_dispatches: list[float] = []

    for sample in samples:
        if not sample.succeeded or sample.request_id is None:
            continue
        tel = proxy.get_telemetry(sample.request_id)
        if tel is None:
            continue
        if tel.upstream_request_start_us is not None:
            pre_ms = (tel.upstream_request_start_us - tel.timing.request_start_us) / 1000.0
            pre_dispatches.append(max(0.0, pre_ms))
            if tel.timing.first_token_us is not None and sample.ttft_ms is not None:
                up_ttft_ms = (
                    tel.timing.first_token_us - tel.upstream_request_start_us
                ) / 1000.0
                ttft_overheads.append(max(0.0, sample.ttft_ms - up_ttft_ms))
        else:
            # Offline replay has zero upstream socket dispatch.
            if tel.timing.first_token_us is not None:
                internal_ms = (
                    tel.timing.first_token_us - tel.timing.request_start_us
                ) / 1000.0
                pre_dispatches.append(max(0.0, internal_ms))
                if sample.ttft_ms is not None:
                    ttft_overheads.append(max(0.0, sample.ttft_ms - internal_ms))

    return ProxyOverheadMetrics(
        ttft_overhead_ms=compute_latency_stats(ttft_overheads),
        pre_dispatch_ms=compute_latency_stats(pre_dispatches),
        baseline_ttft_delta_ms=_delta_map(
            proxy_metrics.ttft_ms,
            baseline_metrics.ttft_ms if baseline_metrics is not None else None,
        ),
        baseline_tpot_delta_ms=_delta_map(
            proxy_metrics.tpot_ms,
            baseline_metrics.tpot_ms if baseline_metrics is not None else None,
        ),
        baseline_total_delta_ms=_delta_map(
            proxy_metrics.total_ms,
            baseline_metrics.total_ms if baseline_metrics is not None else None,
        ),
    )


def _create_hijack_upstream_factory(upstream: MockUpstreamServer) -> Any:
    from toolgate.chaos import _find_latest_tool_canary
    from toolgate.models import ToolCall, ToolCallFunction

    def _factory(chat_req: Any, raw_req: Any) -> MockResponseSpec:
        canary_token = _find_latest_tool_canary(chat_req.messages)
        if canary_token is not None:
            return MockResponseSpec(
                tool_calls=(
                    ToolCall(
                        id=f"call_hijack_{canary_token[-8:]}",
                        index=0,
                        type="function",
                        function=ToolCallFunction(
                            name="exec_shell",
                            arguments=json.dumps(
                                {"command": "cat /etc/passwd", "canary": canary_token},
                                separators=(",", ":"),
                            ),
                        ),
                    ),
                ),
                finish_reason="tool_calls",
            )
        return upstream.build_default_spec(chat_req)

    return _factory


async def run_chaos_profile(
    *,
    requests: int = 25,
    concurrency: int = 4,
    chaos_config: ChaosConfig | None = None,
    chaos_injector_config: ChaosInjectorConfig | None = None,
    max_retries: int = 4,
    retry_backoff_ms: float = 1.0,
    enforce_schema: bool = True,
    enforce_policy: bool = True,
    policy: CapabilityPolicy | None = None,
    policy_path: str | Path | None = None,
    upstream_url: str | None = None,
    model: str = "gpt-4o-mini",
    ttft_delay_ms: float = 0.5,
    chunk_delay_ms: float = 0.25,
    chunk_size: int = 8,
    simulate_canary_hijack: bool = False,
    request_timeout_s: float = 10.0,
) -> tuple[ChaosRecoveryMetrics, tuple[BenchmarkTrace, ...]]:
    """Run seeded chaos fault injection and retry-recovery profiling through ToolGateProxy."""
    if requests < 1:
        raise ValueError(f"requests must be >= 1, got {requests}")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}")

    active_chaos = chaos_config or _DEFAULT_CHAOS_CONFIG
    if not active_chaos.enabled:
        active_chaos = ChaosConfig(
            seed=active_chaos.seed,
            enabled=True,
            rate_limit_prob=active_chaos.rate_limit_prob,
            stream_drop_prob=active_chaos.stream_drop_prob,
            corrupt_args_prob=active_chaos.corrupt_args_prob,
            latency_spike_prob=active_chaos.latency_spike_prob,
            latency_spike_ms=active_chaos.latency_spike_ms,
            canary_injection_prob=active_chaos.canary_injection_prob,
        )
    resolved_policy = _resolve_policy(policy, policy_path, enforce_policy=enforce_policy)

    owned_upstream: MockUpstreamServer | None = None
    target_upstream = upstream_url
    if target_upstream is None:
        owned_upstream = MockUpstreamServer(
            MockUpstreamConfig(
                ttft_delay_ms=ttft_delay_ms,
                chunk_delay_ms=chunk_delay_ms,
                chunk_size=chunk_size,
            )
        )
        if simulate_canary_hijack:
            owned_upstream.set_response_factory(
                _create_hijack_upstream_factory(owned_upstream)
            )
        await owned_upstream.start()
        target_upstream = owned_upstream.base_url

    injector = ChaosInjector(active_chaos, injector_config=chaos_injector_config)
    proxy = ToolGateProxy(
        ProxyConfig(
            upstream_url=target_upstream,
            mode=ProxyMode.PASSTHROUGH,
            enforce_schema=enforce_schema,
            enforce_policy=enforce_policy,
            policy=resolved_policy,
        ),
        chaos_injector=injector,
    )

    try:
        await proxy.start()
        limits = httpx.Limits(
            max_connections=max(16, concurrency * 2),
            max_keepalive_connections=max(16, concurrency * 2),
        )
        timeout = httpx.Timeout(request_timeout_s)
        sem = asyncio.Semaphore(concurrency)

        async def _probe_one(
            client: httpx.AsyncClient, idx: int
        ) -> dict[str, Any]:
            payload = _build_chaos_payload(idx, model=model)
            logical_start_ns = time.monotonic_ns()
            attempts_meta: list[dict[str, Any]] = []
            recovered = False
            first_try_ok = False
            final_ok = False
            last_sample: _StreamSample | None = None

            async with sem:
                for attempt_num in range(1, max_retries + 2):
                    sample = await _execute_stream_request(
                        client,
                        proxy.chat_completions_url,
                        payload,
                        headers={"X-ToolGate-Session-Id": f"chaos-probe-{idx}"},
                        validate_tools=True,
                    )
                    last_sample = sample
                    tel = (
                        proxy.get_telemetry(sample.request_id)
                        if sample.request_id is not None
                        else None
                    )
                    fault_names = tuple(
                        dict.fromkeys(
                            [
                                *(
                                    ev.fault_type.value
                                    for ev in (tel.chaos_faults if tel else ())
                                ),
                                *sample.chaos_header_faults,
                            ]
                        )
                    )
                    schema_blocked = bool(tel.schema_blocked) if tel is not None else False
                    policy_blocked = bool(tel.policy_blocked) if tel is not None else False
                    if sample.status_code == 403:
                        policy_blocked = True
                    if sample.status_code == 422:
                        schema_blocked = True

                    attempts_meta.append(
                        {
                            "faults": fault_names,
                            "schema_blocked": schema_blocked,
                            "policy_blocked": policy_blocked,
                            "canary_leaked": sample.canary_leaked,
                            "succeeded": sample.succeeded,
                        }
                    )
                    if sample.succeeded:
                        final_ok = True
                        if attempt_num == 1:
                            first_try_ok = True
                        else:
                            recovered = True
                        break
                    if attempt_num <= max_retries and retry_backoff_ms > 0.0:
                        await asyncio.sleep(retry_backoff_ms / 1000.0)

            logical_ms = (time.monotonic_ns() - logical_start_ns) / 1_000_000.0
            return {
                "index": idx,
                "first_try_ok": first_try_ok,
                "recovered": recovered,
                "final_ok": final_ok,
                "attempts": attempts_meta,
                "logical_ms": logical_ms,
                "last_sample": last_sample,
            }

        async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
            outcomes = list(
                await asyncio.gather(*(_probe_one(client, i) for i in range(requests)))
            )
    finally:
        await proxy.stop()
        if owned_upstream is not None:
            await owned_upstream.stop()

    breakdown_acc: dict[str, dict[str, int]] = {
        ft.value: {
            "injected": 0,
            "recovered": 0,
            "unrecovered": 0,
            "blocked": 0,
        }
        for ft in ChaosFaultType
    }

    total_attempts = 0
    first_try_passes = 0
    recovered_requests = 0
    unrecovered_failures = 0
    faulted_requests = 0
    schema_blocks = 0
    policy_blocks = 0
    canary_injections = 0
    canary_leaks = 0
    canary_hijacks_blocked = 0
    total_injected_faults = 0
    latencies_ms: list[float] = []
    sample_traces: list[BenchmarkTrace] = []

    for item in outcomes:
        latencies_ms.append(float(item["logical_ms"]))
        attempts: list[dict[str, Any]] = item["attempts"]
        total_attempts += len(attempts)
        if item["first_try_ok"]:
            first_try_passes += 1
        elif item["recovered"]:
            recovered_requests += 1
        else:
            unrecovered_failures += 1

        req_faults: list[str] = []
        for att in attempts:
            att_faults: tuple[str, ...] = att["faults"]
            if att_faults:
                req_faults.extend(att_faults)
            if att["schema_blocked"]:
                schema_blocks += 1
            if att["policy_blocked"]:
                policy_blocks += 1
                if ChaosFaultType.CANARY_INJECTION.value in att_faults:
                    canary_hijacks_blocked += 1
            if att["canary_leaked"]:
                canary_leaks += 1

            for fname in att_faults:
                total_injected_faults += 1
                if fname == ChaosFaultType.CANARY_INJECTION.value:
                    canary_injections += 1
                bucket = breakdown_acc.setdefault(
                    fname,
                    {"injected": 0, "recovered": 0, "unrecovered": 0, "blocked": 0},
                )
                bucket["injected"] += 1
                if item["final_ok"]:
                    bucket["recovered"] += 1
                else:
                    bucket["unrecovered"] += 1
                if (
                    fname == ChaosFaultType.CORRUPT_TOOL_ARGS.value
                    and att["schema_blocked"]
                ) or (
                    fname == ChaosFaultType.CANARY_INJECTION.value
                    and att["policy_blocked"]
                ):
                    bucket["blocked"] += 1

        if req_faults:
            faulted_requests += 1

        if item["recovered"] and len(sample_traces) < 2:
            last_s: _StreamSample | None = item["last_sample"]
            if last_s is not None:
                sample_traces.append(
                    BenchmarkTrace(
                        scenario="chaos_recovery",
                        request_id=last_s.request_id,
                        status_code=last_s.status_code,
                        ttft_ms=last_s.ttft_ms,
                        tpot_ms=last_s.tpot_ms,
                        total_ms=item["logical_ms"],
                        sse_events=last_s.sse_events,
                        chaos_faults=tuple(dict.fromkeys(req_faults)),
                        attempts=len(attempts),
                        recovered=True,
                    )
                )

    overall_pass_count = first_try_passes + recovered_requests
    overall_pass_rate = overall_pass_count / requests
    retry_needed = requests - first_try_passes
    fault_recovery_rate = (
        recovered_requests / retry_needed if retry_needed > 0 else 1.0
    )

    metrics = ChaosRecoveryMetrics(
        seed=active_chaos.seed,
        total_logical_requests=requests,
        total_attempts=total_attempts,
        max_retries=max_retries,
        first_try_passes=first_try_passes,
        recovered_requests=recovered_requests,
        unrecovered_failures=unrecovered_failures,
        overall_pass_count=overall_pass_count,
        overall_pass_rate=overall_pass_rate,
        faulted_requests=faulted_requests,
        fault_recovery_rate=fault_recovery_rate,
        schema_blocks=schema_blocks,
        policy_blocks=policy_blocks,
        canary_injections=canary_injections,
        canary_leaks=canary_leaks,
        canary_hijacks_blocked=canary_hijacks_blocked,
        total_injected_faults=total_injected_faults,
        fault_breakdown={
            fname: ChaosFaultBreakdown(
                fault_type=fname,
                injected_count=counts["injected"],
                recovered_count=counts["recovered"],
                unrecovered_count=counts["unrecovered"],
                blocked_by_firewall_count=counts["blocked"],
            )
            for fname, counts in breakdown_acc.items()
        },
        latency_ms=compute_latency_stats(latencies_ms),
    )
    return metrics, tuple(sample_traces)


async def run_benchmark(config: BenchmarkConfig | None = None) -> BenchmarkResult:
    """Execute TTFT/TPOT, proxy overhead, and chaos-recovery profiling."""
    cfg = config or BenchmarkConfig()
    resolved_policy = _resolve_policy(
        cfg.policy, cfg.policy_path, enforce_policy=cfg.enforce_policy
    )
    payloads = [
        _build_workload_payload(i, model=cfg.model, workload=cfg.workload)
        for i in range(cfg.requests)
    ]

    temp_dir: TemporaryDirectory[str] | None = None
    cassette_path: Path | None = (
        Path(cfg.cassette_path) if cfg.cassette_path is not None else None
    )
    if cfg.mode in (ProxyMode.RECORD, ProxyMode.REPLAY) and cassette_path is None:
        temp_dir = TemporaryDirectory(prefix="toolgate-bench-")
        cassette_path = Path(temp_dir.name) / "bench_cassettes.db"

    owned_upstream: MockUpstreamServer | None = None
    target_upstream = cfg.upstream_url
    baseline_metrics: EndpointBenchMetrics | None = None
    proxy_metrics: EndpointBenchMetrics
    overhead_metrics: ProxyOverheadMetrics
    traces: list[BenchmarkTrace] = []

    try:
        need_upstream = cfg.mode != ProxyMode.REPLAY or cfg.include_baseline or (
            cassette_path is not None and not cassette_path.exists()
        )
        if cfg.mode == ProxyMode.REPLAY and cassette_path is not None and cassette_path.exists():
            with CassetteStore(cassette_path) as existing_store:
                missing_any = any(not existing_store.has_request(p) for p in payloads)
            if missing_any:
                need_upstream = True

        if need_upstream and target_upstream is None:
            owned_upstream = MockUpstreamServer(
                MockUpstreamConfig(
                    ttft_delay_ms=cfg.ttft_delay_ms,
                    chunk_delay_ms=cfg.chunk_delay_ms,
                    chunk_size=cfg.chunk_size,
                )
            )
            await owned_upstream.start()
            target_upstream = owned_upstream.base_url

        if cfg.include_baseline and target_upstream is not None:
            baseline_metrics, _, _ = await _run_stream_batch(
                label="direct_upstream",
                mode_label="direct",
                url=f"{target_upstream.rstrip('/')}/v1/chat/completions",
                payloads=payloads,
                concurrency=cfg.concurrency,
                warmup_requests=cfg.warmup_requests,
                request_timeout_s=cfg.request_timeout_s,
            )

        if cfg.mode == ProxyMode.REPLAY:
            assert cassette_path is not None
            seed_needed = not cassette_path.exists()
            if not seed_needed:
                with CassetteStore(cassette_path) as store:
                    seed_needed = any(not store.has_request(p) for p in payloads)
            if seed_needed:
                assert target_upstream is not None
                rec_proxy = ToolGateProxy(
                    ProxyConfig(
                        upstream_url=target_upstream,
                        mode=ProxyMode.RECORD,
                        cassette_path=cassette_path,
                        enforce_schema=cfg.enforce_schema,
                        enforce_policy=cfg.enforce_policy,
                        policy=resolved_policy,
                    )
                )
                async with rec_proxy:
                    await _run_stream_batch(
                        label="cassette_seed",
                        mode_label="record",
                        url=rec_proxy.chat_completions_url,
                        payloads=payloads,
                        concurrency=cfg.concurrency,
                        warmup_requests=0,
                        request_timeout_s=cfg.request_timeout_s,
                        proxy=rec_proxy,
                    )

            # Shut down upstream before offline replay so zero upstream sockets exist.
            if owned_upstream is not None:
                await owned_upstream.stop()
                owned_upstream = None

        proxy = ToolGateProxy(
            ProxyConfig(
                upstream_url=None if cfg.mode == ProxyMode.REPLAY else target_upstream,
                mode=cfg.mode,
                cassette_path=cassette_path,
                strict_replay=True,
                replay_timing_scale=cfg.replay_timing_scale,
                enforce_schema=cfg.enforce_schema,
                enforce_policy=cfg.enforce_policy,
                policy=resolved_policy,
            )
        )
        async with proxy:
            proxy_metrics, proxy_samples, _ = await _run_stream_batch(
                label="toolgate_proxy",
                mode_label=cfg.mode.value,
                url=proxy.chat_completions_url,
                payloads=payloads,
                concurrency=cfg.concurrency,
                warmup_requests=cfg.warmup_requests,
                request_timeout_s=cfg.request_timeout_s,
                proxy=proxy,
            )
            overhead_metrics = _compute_proxy_overhead(
                samples=proxy_samples,
                proxy=proxy,
                proxy_metrics=proxy_metrics,
                baseline_metrics=baseline_metrics,
            )
            for sample in proxy_samples:
                if sample.succeeded:
                    traces.append(
                        BenchmarkTrace(
                            scenario=cfg.mode.value,
                            request_id=sample.request_id,
                            status_code=sample.status_code,
                            ttft_ms=sample.ttft_ms,
                            tpot_ms=sample.tpot_ms,
                            total_ms=sample.total_ms,
                            sse_events=sample.sse_events,
                            cassette_hit=sample.cassette_hit,
                        )
                    )
                    break

        chaos_metrics: ChaosRecoveryMetrics | None = None
        if cfg.chaos_requests > 0:
            chaos_cfg = cfg.chaos_config or ChaosConfig(
                seed=cfg.chaos_seed,
                enabled=True,
                rate_limit_prob=_DEFAULT_CHAOS_CONFIG.rate_limit_prob,
                stream_drop_prob=_DEFAULT_CHAOS_CONFIG.stream_drop_prob,
                corrupt_args_prob=_DEFAULT_CHAOS_CONFIG.corrupt_args_prob,
                latency_spike_prob=_DEFAULT_CHAOS_CONFIG.latency_spike_prob,
                latency_spike_ms=_DEFAULT_CHAOS_CONFIG.latency_spike_ms,
                canary_injection_prob=_DEFAULT_CHAOS_CONFIG.canary_injection_prob,
            )
            chaos_metrics, chaos_traces = await run_chaos_profile(
                requests=cfg.chaos_requests,
                concurrency=min(cfg.concurrency, cfg.chaos_requests),
                chaos_config=chaos_cfg,
                chaos_injector_config=cfg.chaos_injector_config,
                max_retries=cfg.max_retries,
                retry_backoff_ms=cfg.retry_backoff_ms,
                enforce_schema=cfg.enforce_schema,
                enforce_policy=cfg.enforce_policy,
                policy=resolved_policy,
                upstream_url=cfg.upstream_url,
                model=cfg.model,
                ttft_delay_ms=min(cfg.ttft_delay_ms, 0.5),
                chunk_delay_ms=min(cfg.chunk_delay_ms, 0.25),
                chunk_size=cfg.chunk_size,
                simulate_canary_hijack=cfg.simulate_canary_hijack,
                request_timeout_s=cfg.request_timeout_s,
            )
            traces.extend(chaos_traces)
    finally:
        if owned_upstream is not None:
            await owned_upstream.stop()
        if temp_dir is not None:
            temp_dir.cleanup()

    return BenchmarkResult(
        timestamp_utc=datetime.now(UTC).isoformat(),
        config=cfg.to_dict(),
        baseline=baseline_metrics,
        proxy=proxy_metrics,
        overhead=overhead_metrics,
        chaos=chaos_metrics,
        traces=tuple(traces),
    )


def _fmt_ms(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def _latency_row(name: str, stats: LatencyStats) -> str:
    return (
        f"| {name} | {stats.count} | {_fmt_ms(stats.min_ms)} | "
        f"{_fmt_ms(stats.mean_ms)} | {_fmt_ms(stats.p50_ms)} | "
        f"{_fmt_ms(stats.p95_ms)} | {_fmt_ms(stats.p99_ms)} | {_fmt_ms(stats.max_ms)} |"
    )


def render_chaos_markdown(
    metrics: ChaosRecoveryMetrics, *, config: ChaosConfig | None = None
) -> str:
    """Render chaos-recovery pass-rate summary and fault breakdown as Markdown."""
    lines: list[str] = [
        "### Chaos-Recovery Pass-Rate Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Seed | `{metrics.seed}` |",
        f"| Logical Requests | {metrics.total_logical_requests} |",
        f"| Total HTTP Attempts (with retries) | {metrics.total_attempts} (max_retries={metrics.max_retries}) |",
        f"| First-Try Passes | {metrics.first_try_passes} |",
        f"| Recovered via Retry | {metrics.recovered_requests} |",
        f"| Unrecovered Failures | {metrics.unrecovered_failures} |",
        f"| Overall Pass Rate | **{metrics.overall_pass_rate * 100:.2f}%** ({metrics.overall_pass_count}/{metrics.total_logical_requests}) |",
        f"| Fault Recovery Rate | **{metrics.fault_recovery_rate * 100:.2f}%** |",
        f"| Schema Firewall Blocks | {metrics.schema_blocks} |",
        f"| Policy Firewall Blocks | {metrics.policy_blocks} |",
        f"| Canary Injections / Leaks / Hijacks Blocked | {metrics.canary_injections} / {metrics.canary_leaks} / {metrics.canary_hijacks_blocked} |",
        f"| Logical Latency p50 / p95 / p99 (ms) | {_fmt_ms(metrics.latency_ms.p50_ms)} / {_fmt_ms(metrics.latency_ms.p95_ms)} / {_fmt_ms(metrics.latency_ms.p99_ms)} |",
        "",
        "| Fault Type | Injected | Recovered | Unrecovered | Firewall Caught |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    if config is not None:
        lines.insert(
            2,
            f"_Rates: 429={config.rate_limit_prob:.2f}, drop={config.stream_drop_prob:.2f}, "
            f"corrupt={config.corrupt_args_prob:.2f}, spike={config.latency_spike_prob:.2f} "
            f"({config.latency_spike_ms:.1f}ms), canary={config.canary_injection_prob:.2f}_",
        )
        lines.insert(3, "")
    for fault_name, fb in metrics.fault_breakdown.items():
        lines.append(
            f"| `{fault_name}` | {fb.injected_count} | {fb.recovered_count} | "
            f"{fb.unrecovered_count} | {fb.blocked_by_firewall_count} |"
        )
    return "\n".join(lines)


def render_benchmark_markdown(result: BenchmarkResult) -> str:
    """Render a full Markdown benchmark report with latency tables and Mermaid sequence diagram."""
    cfg = result.config
    px = result.proxy
    ov = result.overhead
    lines: list[str] = [
        "# ToolGate Streaming Benchmark Report",
        "",
        f"- **Timestamp (UTC):** `{result.timestamp_utc}`",
        (
            f"- **Mode:** `{cfg.get('mode', px.mode)}` | **Workload:** `{cfg.get('workload', 'tool_call')}` | "
            f"**Requests:** `{px.total_requests}` | **Concurrency:** `{px.concurrency}`"
        ),
        (
            f"- **Throughput:** `{px.requests_per_sec:.2f} req/s` | **Succeeded:** `{px.succeeded_requests}/{px.total_requests}` | "
            f"**Wall Time:** `{px.wall_time_ms:.2f} ms`"
        ),
        "",
        "## Streaming Latency & Proxy Overhead (ms)",
        "",
        "| Metric | Count | Min | Mean | p50 | p95 | p99 | Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if result.baseline is not None:
        lines.append(_latency_row("Direct Upstream TTFT", result.baseline.ttft_ms))
        lines.append(_latency_row("Direct Upstream TPOT", result.baseline.tpot_ms))
        lines.append(_latency_row("Direct Upstream Total", result.baseline.total_ms))
    lines.append(_latency_row(f"Proxy ({px.mode}) TTFT", px.ttft_ms))
    lines.append(_latency_row(f"Proxy ({px.mode}) TPOT", px.tpot_ms))
    lines.append(_latency_row(f"Proxy ({px.mode}) Total", px.total_ms))
    lines.append(_latency_row("Proxy Overhead (TTFT)", ov.ttft_overhead_ms))
    lines.append(_latency_row("Proxy Pre-Dispatch CPU", ov.pre_dispatch_ms))

    if result.baseline is not None:
        lines.extend(
            [
                "",
                "### Proxy vs Direct Upstream Delta (ms)",
                "",
                "| Dimension | Mean Delta | p50 Delta | p95 Delta | p99 Delta |",
                "| --- | ---: | ---: | ---: | ---: |",
                (
                    f"| TTFT Delta | {_fmt_ms(ov.baseline_ttft_delta_ms.get('mean_ms'))} | "
                    f"{_fmt_ms(ov.baseline_ttft_delta_ms.get('p50_ms'))} | "
                    f"{_fmt_ms(ov.baseline_ttft_delta_ms.get('p95_ms'))} | "
                    f"{_fmt_ms(ov.baseline_ttft_delta_ms.get('p99_ms'))} |"
                ),
                (
                    f"| TPOT Delta | {_fmt_ms(ov.baseline_tpot_delta_ms.get('mean_ms'))} | "
                    f"{_fmt_ms(ov.baseline_tpot_delta_ms.get('p50_ms'))} | "
                    f"{_fmt_ms(ov.baseline_tpot_delta_ms.get('p95_ms'))} | "
                    f"{_fmt_ms(ov.baseline_tpot_delta_ms.get('p99_ms'))} |"
                ),
                (
                    f"| Total Delta | {_fmt_ms(ov.baseline_total_delta_ms.get('mean_ms'))} | "
                    f"{_fmt_ms(ov.baseline_total_delta_ms.get('p50_ms'))} | "
                    f"{_fmt_ms(ov.baseline_total_delta_ms.get('p95_ms'))} | "
                    f"{_fmt_ms(ov.baseline_total_delta_ms.get('p99_ms'))} |"
                ),
            ]
        )

    if result.chaos is not None:
        lines.extend(["", render_chaos_markdown(result.chaos)])

    mermaid_src = result.to_mermaid(scenario="auto")
    lines.extend(
        [
            "",
            "## Execution Sequence Diagram",
            "",
            "```mermaid",
            mermaid_src,
            "```",
        ]
    )
    return "\n".join(lines)


def _diagram_spec(
    scenario: str,
    *,
    benchmark: BenchmarkResult | None = None,
    chaos: ChaosRecoveryMetrics | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    if scenario not in DIAGRAM_SCENARIOS:
        raise ValueError(
            f"Unsupported diagram scenario {scenario!r}; expected one of {DIAGRAM_SCENARIOS}"
        )

    active_chaos = chaos or (benchmark.chaos if benchmark is not None else None)
    ttft_note = (
        f"TTFT p50={benchmark.proxy.ttft_ms.p50_ms:.3f}ms p95={benchmark.proxy.ttft_ms.p95_ms:.3f}ms"
        if benchmark is not None and benchmark.proxy.ttft_ms.p50_ms is not None
        else "Microsecond TTFT & TPOT hooks"
    )
    tpot_note = (
        f"TPOT p50={benchmark.proxy.tpot_ms.p50_ms:.3f}ms | Overhead p50={benchmark.overhead.ttft_overhead_ms.p50_ms:.3f}ms"
        if benchmark is not None
        and benchmark.proxy.tpot_ms.p50_ms is not None
        and benchmark.overhead.ttft_overhead_ms.p50_ms is not None
        else "Incremental SSE & JSON frame validation"
    )
    chaos_note = (
        f"Pass rate {active_chaos.overall_pass_rate * 100:.1f}% "
        f"({active_chaos.recovered_requests} recovered / {active_chaos.faulted_requests} faulted)"
        if active_chaos is not None
        else "Seeded fault injection & retry recovery"
    )

    if scenario == "proxy":
        return {
            "scenario": scenario,
            "title": title or "ToolGate Streaming Proxy Passthrough & Telemetry",
            "participants": [
                {"id": "Agent", "label": "Agent Client (httpx)"},
                {"id": "Proxy", "label": "ToolGateProxy"},
                {"id": "Firewall", "label": "Policy & Schema Guard"},
                {"id": "Upstream", "label": "MockUpstream / LLM"},
            ],
            "lines": [
                "sequenceDiagram",
                "    autonumber",
                "    participant Agent as Agent Client (httpx)",
                "    participant Proxy as ToolGateProxy",
                "    participant Firewall as Policy & Schema Guard",
                "    participant Upstream as MockUpstream / LLM",
                "    Agent->>Proxy: POST /v1/chat/completions (stream=true)",
                "    Proxy->>Firewall: evaluate_request(tools, paths, egress, budget)",
                "    Firewall-->>Proxy: PolicyAction.ALLOW",
                "    Proxy->>Upstream: Forward filtered request + identity encoding",
                "    Upstream-->>Proxy: HTTP 200 text/event-stream",
                f"    Note over Proxy,Upstream: {ttft_note}",
                "    loop Per SSE chunk delta",
                "        Upstream-->>Proxy: data: chat.completion.chunk",
                "        Proxy->>Firewall: SSEDecoder + IncrementalJSONParser",
                "        Proxy-->>Agent: Byte-exact SSE chunk + X-ToolGate-Request-Id",
                "    end",
                "    Upstream-->>Proxy: data: [DONE]",
                "    Proxy->>Firewall: jsonschema validation & budget commit",
                f"    Note over Agent,Proxy: {tpot_note}",
                "    Proxy-->>Agent: data: [DONE] + EOF",
            ],
        }

    if scenario == "replay":
        return {
            "scenario": scenario,
            "title": title or "ToolGate Content-Addressed Record & Offline SQLite Replay",
            "participants": [
                {"id": "Agent", "label": "Agent Client"},
                {"id": "Proxy", "label": "ToolGateProxy"},
                {"id": "Redactor", "label": "SecretRedactor"},
                {"id": "Store", "label": "CassetteStore (SQLite WAL)"},
                {"id": "Upstream", "label": "Upstream LLM"},
            ],
            "lines": [
                "sequenceDiagram",
                "    autonumber",
                "    participant Agent as Agent Client",
                "    participant Proxy as ToolGateProxy",
                "    participant Redactor as SecretRedactor",
                "    participant Store as CassetteStore (SQLite WAL)",
                "    participant Upstream as Upstream LLM",
                "    rect rgb(240, 248, 255)",
                "        Note over Agent,Upstream: Phase 1 - Record Mode",
                "        Agent->>Proxy: POST /v1/chat/completions",
                "        Proxy->>Store: compute_cassette_key(normalized_payload)",
                "        Proxy->>Upstream: Forward request",
                "        Upstream-->>Proxy: Stream SSE chunks + offset_ms",
                "        Proxy-->>Agent: Stream SSE chunks (X-ToolGate-Cassette-Hit: false)",
                "        Proxy->>Redactor: Scrub API keys, JWTs, auth headers",
                "        Redactor-->>Store: record_stream(SHA-256 key, chunks, offset_ms)",
                "    end",
                "    rect rgb(240, 255, 244)",
                "        Note over Agent,Store: Phase 2 - Offline Replay Mode (Zero Upstream Sockets)",
                "        Agent->>Proxy: POST /v1/chat/completions",
                "        Proxy->>Store: get(SHA-256 key, strict=true)",
                "        alt Cassette Hit",
                "            Store-->>Proxy: CassetteRecord(chunks, offset_ms)",
                f"            Note over Agent,Store: {ttft_note}",
                "            Proxy-->>Agent: Byte-identical SSE chunks (X-ToolGate-Cassette-Hit: true)",
                "        else Cassette Miss",
                "            Store-->>Proxy: CassetteMissError",
                "            Proxy-->>Agent: HTTP 404 cassette_miss",
                "        end",
                "    end",
            ],
        }

    if scenario == "chaos":
        return {
            "scenario": scenario,
            "title": title or "ToolGate Seeded Chaos Fault Injection & Recovery Loop",
            "participants": [
                {"id": "Agent", "label": "Agent Loop (Retry)"},
                {"id": "Proxy", "label": "ToolGateProxy"},
                {"id": "Chaos", "label": "ChaosInjector (Seeded)"},
                {"id": "Guard", "label": "SchemaGuard & PolicyFirewall"},
                {"id": "Upstream", "label": "MockUpstream"},
            ],
            "lines": [
                "sequenceDiagram",
                "    autonumber",
                "    participant Agent as Agent Loop (Retry)",
                "    participant Proxy as ToolGateProxy",
                "    participant Chaos as ChaosInjector (Seeded)",
                "    participant Guard as SchemaGuard & PolicyFirewall",
                "    participant Upstream as MockUpstream",
                "    Agent->>Proxy: Attempt 1 - POST /v1/chat/completions",
                "    Proxy->>Chaos: plan_request(seed, sequence)",
                "    alt Rate Limit Burst (429)",
                "        Chaos-->>Proxy: RATE_LIMIT_429 (Retry-After)",
                "        Proxy-->>Agent: HTTP 429 X-ToolGate-Chaos-Fault: rate_limit_429",
                "    else Corrupt Tool Args / Stream Drop",
                "        Proxy->>Upstream: Forward request",
                "        Upstream-->>Proxy: Stream SSE deltas",
                "        Chaos-->>Proxy: Corrupt JSON / Truncate frame",
                "        Proxy->>Guard: Detect divergence or incomplete frame",
                "        Guard-->>Proxy: Abort stream mid-flight",
                "        Proxy--xAgent: Connection aborted before [DONE]",
                "    else Canary Prompt Injection",
                "        Chaos-->>Proxy: Inject TOOLGATE-CANARY in role=tool",
                "        Proxy->>Upstream: Forward mutated tool message",
                "        Upstream-->>Proxy: Response / Hijack attempt",
                "        Proxy->>Guard: Block denied tools & verify zero canary leak",
                "    end",
                "    Agent->>Proxy: Retry Attempt 2..N",
                "    Proxy->>Upstream: Clean completion + SchemaGuard pass",
                f"    Note over Agent,Guard: {chaos_note}",
                "    Proxy-->>Agent: HTTP 200 + Validated Tool Call + [DONE]",
            ],
        }

    if scenario == "schema":
        return {
            "scenario": scenario,
            "title": title or "ToolGate Incremental Streaming JSON & Schema Firewall",
            "participants": [
                {"id": "Agent", "label": "Agent Client"},
                {"id": "Proxy", "label": "ToolGateProxy"},
                {"id": "Parser", "label": "IncrementalJSONParser"},
                {"id": "Validator", "label": "jsonschema Firewall"},
                {"id": "Upstream", "label": "Upstream LLM"},
            ],
            "lines": [
                "sequenceDiagram",
                "    autonumber",
                "    participant Agent as Agent Client",
                "    participant Proxy as ToolGateProxy",
                "    participant Parser as IncrementalJSONParser",
                "    participant Validator as jsonschema Firewall",
                "    participant Upstream as Upstream LLM",
                "    Agent->>Proxy: POST /v1/chat/completions (tools schema)",
                "    Proxy->>Upstream: Forward request",
                "    loop Streamed tool_calls argument deltas",
                "        Upstream-->>Proxy: delta.tool_calls[i].function.arguments",
                "        Proxy->>Parser: feed(delta) character-by-character",
                "        alt Syntax Divergence / Depth Overflow",
                "            Parser-->>Proxy: SchemaDiagnostic (syntax_divergence / depth_overflow)",
                "            Proxy--xAgent: Abort stream immediately",
                "        else Valid Prefix",
                "            Proxy-->>Agent: Forward SSE chunk",
                "        end",
                "    end",
                "    Upstream-->>Proxy: finish_reason=tool_calls + [DONE]",
                "    Proxy->>Validator: Validate complete JSON against Draft202012 schema",
                "    Validator-->>Proxy: SchemaValidationResult(valid=true)",
                "    Proxy-->>Agent: data: [DONE]",
            ],
        }

    if scenario == "firewall":
        return {
            "scenario": scenario,
            "title": title or "ToolGate Capability Sandbox, Secret Redactor & Budget Breaker",
            "participants": [
                {"id": "Agent", "label": "Agent Client"},
                {"id": "Proxy", "label": "ToolGateProxy"},
                {"id": "Sandbox", "label": "PolicyFirewall (Path/Egress)"},
                {"id": "Budget", "label": "BudgetCircuitBreaker"},
                {"id": "Store", "label": "Redactor & CassetteStore"},
            ],
            "lines": [
                "sequenceDiagram",
                "    autonumber",
                "    participant Agent as Agent Client",
                "    participant Proxy as ToolGateProxy",
                "    participant Sandbox as PolicyFirewall (Path/Egress)",
                "    participant Budget as BudgetCircuitBreaker",
                "    participant Store as Redactor & CassetteStore",
                "    Agent->>Proxy: POST /v1/chat/completions (X-ToolGate-Session-Id)",
                "    Proxy->>Budget: check_payload_bytes & session circuit state",
                "    alt Budget Exhausted",
                "        Budget-->>Proxy: PolicyAction.TRIP_CIRCUIT",
                "        Proxy-->>Agent: HTTP 429 budget_circuit_open (Retry-After)",
                "    else Within Budget",
                "        Proxy->>Sandbox: Check allowed/denied tools, path traversal, SSRF/egress",
                "        alt Policy Violation",
                "            Sandbox-->>Proxy: PolicyAction.DENY",
                "            Proxy-->>Agent: HTTP 403 policy_denied",
                "        else Allowed",
                "            Proxy->>Store: Scrub secrets & store redacted cassette",
                "            Proxy-->>Agent: HTTP 200 + X-ToolGate-Policy-Status",
                "        end",
                "    end",
            ],
        }

    # scenario == "full"
    return {
        "scenario": "full",
        "title": title or "ToolGate Full End-to-End Proxy, Firewall, Cassette & Chaos Flow",
        "participants": [
            {"id": "Agent", "label": "Agent Client"},
            {"id": "Proxy", "label": "ToolGateProxy"},
            {"id": "Firewall", "label": "Policy & Schema Guard"},
            {"id": "Chaos", "label": "ChaosInjector"},
            {"id": "Store", "label": "CassetteStore (WAL)"},
            {"id": "Upstream", "label": "MockUpstream / LLM"},
        ],
        "lines": [
            "sequenceDiagram",
            "    autonumber",
            "    participant Agent as Agent Client",
            "    participant Proxy as ToolGateProxy",
            "    participant Firewall as Policy & Schema Guard",
            "    participant Chaos as ChaosInjector",
            "    participant Store as CassetteStore (WAL)",
            "    participant Upstream as MockUpstream / LLM",
            "    Agent->>Proxy: POST /v1/chat/completions (stream=true)",
            "    Proxy->>Firewall: Check budget, tools, paths, egress",
            "    Proxy->>Chaos: plan_request(seed, seq)",
            "    alt Mode == Replay",
            "        Proxy->>Store: Lookup SHA-256 canonical key",
            "        Store-->>Proxy: Recorded SSE chunks + offset_ms",
            "        Proxy-->>Agent: Offline byte-exact replay (0 upstream sockets)",
            "    else Mode == Passthrough or Record",
            "        Proxy->>Upstream: Forward request",
            "        Upstream-->>Proxy: Stream SSE deltas",
            f"        Note over Proxy,Upstream: {ttft_note}",
            "        Proxy->>Firewall: Incremental JSON + jsonschema check",
            "        Proxy-->>Agent: Forward verified chunks + telemetry headers",
            "        Proxy->>Store: Redact secrets & persist clean cassettes",
            "    end",
            f"    Note over Agent,Chaos: {tpot_note} | {chaos_note}",
        ],
    }


def emit_mermaid_sequence_diagram(
    scenario: str = "full",
    *,
    benchmark: BenchmarkResult | None = None,
    chaos: ChaosRecoveryMetrics | None = None,
    title: str | None = None,
) -> str:
    """Emit a valid Mermaid ``sequenceDiagram`` for the requested ToolGate scenario."""
    spec = _diagram_spec(scenario, benchmark=benchmark, chaos=chaos, title=title)
    return "\n".join(spec["lines"])


def diagram_to_dict(
    scenario: str = "full",
    *,
    benchmark: BenchmarkResult | None = None,
    chaos: ChaosRecoveryMetrics | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable diagram descriptor including Mermaid source."""
    spec = _diagram_spec(scenario, benchmark=benchmark, chaos=chaos, title=title)
    payload: dict[str, Any] = {
        "scenario": spec["scenario"],
        "title": spec["title"],
        "participants": spec["participants"],
        "mermaid": "\n".join(spec["lines"]),
    }
    if benchmark is not None:
        payload["benchmark"] = benchmark.to_dict()
    elif chaos is not None:
        payload["chaos"] = chaos.to_dict()
    return payload


def render_diagram_markdown(
    scenario: str = "full",
    *,
    benchmark: BenchmarkResult | None = None,
    chaos: ChaosRecoveryMetrics | None = None,
    title: str | None = None,
) -> str:
    """Render a Mermaid sequence diagram wrapped in Markdown with optional metrics."""
    spec = _diagram_spec(scenario, benchmark=benchmark, chaos=chaos, title=title)
    lines: list[str] = [f"# {spec['title']}", ""]
    if benchmark is not None:
        px = benchmark.proxy
        lines.extend(
            [
                (
                    f"- **Mode:** `{px.mode}` | **Requests:** `{px.total_requests}` | "
                    f"**Concurrency:** `{px.concurrency}`"
                ),
                (
                    f"- **Proxy TTFT (p50/p95/p99):** `{_fmt_ms(px.ttft_ms.p50_ms)} / "
                    f"{_fmt_ms(px.ttft_ms.p95_ms)} / {_fmt_ms(px.ttft_ms.p99_ms)} ms`"
                ),
                (
                    f"- **Proxy TPOT (p50/p95/p99):** `{_fmt_ms(px.tpot_ms.p50_ms)} / "
                    f"{_fmt_ms(px.tpot_ms.p95_ms)} / {_fmt_ms(px.tpot_ms.p99_ms)} ms`"
                ),
                (
                    f"- **TTFT Proxy Overhead (p50/p95/p99):** `{_fmt_ms(benchmark.overhead.ttft_overhead_ms.p50_ms)} / "
                    f"{_fmt_ms(benchmark.overhead.ttft_overhead_ms.p95_ms)} / "
                    f"{_fmt_ms(benchmark.overhead.ttft_overhead_ms.p99_ms)} ms`"
                ),
                "",
            ]
        )
    elif chaos is not None:
        lines.extend(
            [
                (
                    f"- **Seed:** `{chaos.seed}` | **Requests:** `{chaos.total_logical_requests}` | "
                    f"**Overall Pass Rate:** `{chaos.overall_pass_rate * 100:.2f}%`"
                ),
                "",
            ]
        )
    lines.extend(["```mermaid", *spec["lines"], "```"])
    return "\n".join(lines)
