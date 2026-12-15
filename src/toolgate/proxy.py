"""Async aiohttp streaming reverse proxy with microsecond TTFT/TPOT timing hooks."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web
from multidict import CIMultiDict, CIMultiDictProxy

from toolgate.cassette_store import CassetteRecord, CassetteStore
from toolgate.chaos import (
    ChaosFaultEvent,
    ChaosInjector,
    ChaosInjectorConfig,
    ChaosRequestPlan,
    ChaosStreamStep,
    build_rate_limit_headers,
    chaos_fault_to_dict,
)
from toolgate.models import (
    CapabilityPolicy,
    CassetteChunk,
    ChaosConfig,
    ChaosFaultType,
    ChatCompletionRequest,
    ChatCompletionResponse,
    PolicyAction,
    PolicyDecision,
    ProxyMode,
    SchemaDiagnostic,
    SchemaValidationResult,
    SSEEvent,
    TimingMetrics,
)
from toolgate.policy_firewall import (
    PolicyFirewall,
    PolicyFirewallConfig,
    PolicyFirewallSession,
    policy_decision_to_dict,
)
from toolgate.schema_guard import (
    SchemaGuard,
    SchemaGuardConfig,
    SchemaGuardSession,
    diagnostic_to_dict,
    validation_result_to_dict,
)
from toolgate.sse_codec import SSEDecodeError, SSEDecoder, SSEFrameTooLargeError

_HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "proxy-connection",
    }
)


def _now_us() -> int:
    """Return current monotonic timestamp in microseconds."""
    return time.monotonic_ns() // 1000


def _validate_upstream_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ValueError("ProxyConfig.upstream_url must be a non-empty URL string")
    parsed = urlsplit(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"ProxyConfig.upstream_url must be an http(s) URL with host, got {url!r}"
        )
    return url.strip().rstrip("/")


def _extract_connection_tokens(headers: Mapping[str, str]) -> set[str]:
    tokens: set[str] = set()
    raw = headers.get("Connection")
    if not raw:
        return tokens
    for part in raw.split(","):
        token = part.strip().lower()
        if token:
            tokens.add(token)
    return tokens


def _filter_request_headers(
    headers: CIMultiDictProxy[str], *, force_identity_encoding: bool = False
) -> CIMultiDict[str]:
    skip = _HOP_BY_HOP_HEADERS | _extract_connection_tokens(headers) | {"host", "content-length"}
    filtered: CIMultiDict[str] = CIMultiDict()
    for name, value in headers.items():
        if name.lower() in skip:
            continue
        filtered.add(name, value)
    if force_identity_encoding:
        filtered["Accept-Encoding"] = "identity"
    return filtered


def _strip_upstream_response_headers(
    headers: Mapping[str, str] | CIMultiDictProxy[str] | Sequence[tuple[str, str]],
    *,
    strip_content_length: bool = True,
) -> list[tuple[str, str]]:
    items = list(headers.items()) if isinstance(headers, Mapping) else list(headers)
    conn_tokens: set[str] = set()
    for name, value in items:
        if name.lower() == "connection":
            for part in value.split(","):
                token = part.strip().lower()
                if token:
                    conn_tokens.add(token)
    skip = _HOP_BY_HOP_HEADERS | conn_tokens | {"content-encoding"}
    if strip_content_length:
        skip = skip | {"content-length"}
    return [
        (name, value)
        for name, value in items
        if name.lower() not in skip and not name.lower().startswith("x-toolgate-")
    ]


def _apply_proxy_headers(
    filtered: CIMultiDict[str],
    *,
    request_id: str | None,
    mode: ProxyMode | None,
    expose_proxy_headers: bool,
    cassette_key: str | None = None,
    cassette_hit: bool | None = None,
    schema_status: str | None = None,
    policy_status: str | None = None,
    policy_action: str | None = None,
    policy_rule: str | None = None,
    circuit_state: str | None = None,
    chaos_fault: str | None = None,
) -> None:
    if not expose_proxy_headers:
        return
    if request_id is not None:
        filtered["X-ToolGate-Request-Id"] = request_id
    if mode is not None:
        filtered["X-ToolGate-Mode"] = mode.value
    if cassette_key is not None:
        filtered["X-ToolGate-Cassette-Key"] = cassette_key
    if cassette_hit is not None:
        filtered["X-ToolGate-Cassette-Hit"] = "true" if cassette_hit else "false"
    if schema_status is not None:
        filtered["X-ToolGate-Schema-Status"] = schema_status
    if policy_status is not None:
        filtered["X-ToolGate-Policy-Status"] = policy_status
    if policy_action is not None:
        filtered["X-ToolGate-Policy-Action"] = policy_action
    if policy_rule is not None:
        filtered["X-ToolGate-Policy-Rule"] = policy_rule
    if circuit_state is not None:
        filtered["X-ToolGate-Circuit-State"] = circuit_state
    if chaos_fault is not None:
        filtered["X-ToolGate-Chaos-Fault"] = chaos_fault


def _filter_response_headers(
    headers: Mapping[str, str] | CIMultiDictProxy[str] | Sequence[tuple[str, str]],
    *,
    request_id: str,
    mode: ProxyMode,
    expose_proxy_headers: bool,
    strip_content_length: bool,
    cassette_key: str | None = None,
    cassette_hit: bool | None = None,
    schema_status: str | None = None,
    policy_status: str | None = None,
    policy_action: str | None = None,
    policy_rule: str | None = None,
    circuit_state: str | None = None,
    chaos_fault: str | None = None,
) -> CIMultiDict[str]:
    filtered: CIMultiDict[str] = CIMultiDict()
    for name, value in _strip_upstream_response_headers(
        headers, strip_content_length=strip_content_length
    ):
        filtered.add(name, value)
    _apply_proxy_headers(
        filtered,
        request_id=request_id,
        mode=mode,
        expose_proxy_headers=expose_proxy_headers,
        cassette_key=cassette_key,
        cassette_hit=cassette_hit,
        schema_status=schema_status,
        policy_status=policy_status,
        policy_action=policy_action,
        policy_rule=policy_rule,
        circuit_state=circuit_state,
        chaos_fault=chaos_fault,
    )
    return filtered


def _json_error(
    message: str,
    *,
    status: int,
    code: str,
    error_type: str = "proxy_error",
    request_id: str | None = None,
    mode: ProxyMode | None = None,
    expose_proxy_headers: bool = True,
    cassette_key: str | None = None,
    cassette_hit: bool | None = None,
    schema_status: str | None = None,
    policy_status: str | None = None,
    policy_action: str | None = None,
    policy_rule: str | None = None,
    circuit_state: str | None = None,
    chaos_fault: str | None = None,
    extra_headers: Mapping[str, str] | None = None,
    extra_error_fields: Mapping[str, Any] | None = None,
) -> web.Response:
    headers: CIMultiDict[str] = CIMultiDict()
    _apply_proxy_headers(
        headers,
        request_id=request_id,
        mode=mode,
        expose_proxy_headers=expose_proxy_headers,
        cassette_key=cassette_key,
        cassette_hit=cassette_hit,
        schema_status=schema_status,
        policy_status=policy_status,
        policy_action=policy_action,
        policy_rule=policy_rule,
        circuit_state=circuit_state,
        chaos_fault=chaos_fault,
    )
    if extra_headers:
        for hdr_name, hdr_val in extra_headers.items():
            headers[hdr_name] = hdr_val
    error_body: dict[str, Any] = {
        "message": message,
        "type": error_type,
        "code": code,
    }
    if extra_error_fields:
        error_body.update(extra_error_fields)
    return web.json_response(
        {"error": error_body},
        status=status,
        headers=headers,
    )


def _format_chaos_header(events: Sequence[ChaosFaultEvent]) -> str | None:
    if not events:
        return None
    names: list[str] = []
    for ev in events:
        if ev.fault_type.value not in names:
            names.append(ev.fault_type.value)
    return ",".join(names)


async def _invoke_hook(hook: Callable[..., Any] | None, *args: Any) -> None:
    if hook is None:
        return
    result = hook(*args)
    if inspect.isawaitable(result):
        await result


@dataclass(frozen=True, slots=True)
class ProxyConfig:
    """Configuration for :class:`ToolGateProxy`."""

    upstream_url: str | None = None
    host: str = "127.0.0.1"
    port: int = 0
    mode: ProxyMode = ProxyMode.PASSTHROUGH
    cassette_path: str | Path | None = None
    strict_replay: bool = True
    replay_timing_scale: float = 0.0
    record_error_responses: bool = False
    connect_timeout_s: float = 10.0
    read_timeout_s: float | None = 300.0
    total_timeout_s: float | None = None
    max_frame_bytes: int | None = 16 * 1024 * 1024
    max_telemetry_history: int = 1000
    expose_proxy_headers: bool = True
    enforce_schema: bool = False
    schema_guard_config: SchemaGuardConfig | None = None
    policy: CapabilityPolicy | None = None
    policy_path: str | Path | None = None
    enforce_policy: bool = False
    policy_firewall_config: PolicyFirewallConfig | None = None
    redact_cassettes: bool = True
    chaos: ChaosConfig | None = None
    chaos_injector_config: ChaosInjectorConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mode, ProxyMode):
            raise ValueError("ProxyConfig.mode must be a ProxyMode")
        if self.upstream_url is None:
            if self.mode != ProxyMode.REPLAY:
                raise ValueError(
                    "ProxyConfig.upstream_url is required unless mode is 'replay'"
                )
        else:
            normalized_url = _validate_upstream_url(self.upstream_url)
            object.__setattr__(self, "upstream_url", normalized_url)
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("ProxyConfig.host must be a non-empty string")
        if isinstance(self.port, bool) or not (0 <= self.port <= 65535):
            raise ValueError(f"ProxyConfig.port must be 0..65535, got {self.port}")
        if self.cassette_path is not None and isinstance(self.cassette_path, str):
            if not self.cassette_path.strip():
                raise ValueError("ProxyConfig.cassette_path must not be empty")
        if not isinstance(self.strict_replay, bool):
            raise ValueError("ProxyConfig.strict_replay must be a bool")
        if not isinstance(self.record_error_responses, bool):
            raise ValueError("ProxyConfig.record_error_responses must be a bool")
        if isinstance(self.replay_timing_scale, bool) or self.replay_timing_scale < 0:
            raise ValueError("ProxyConfig.replay_timing_scale must be >= 0")
        if self.connect_timeout_s <= 0:
            raise ValueError("ProxyConfig.connect_timeout_s must be > 0")
        if self.read_timeout_s is not None and self.read_timeout_s <= 0:
            raise ValueError("ProxyConfig.read_timeout_s must be > 0")
        if self.total_timeout_s is not None and self.total_timeout_s <= 0:
            raise ValueError("ProxyConfig.total_timeout_s must be > 0")
        if self.max_frame_bytes is not None and self.max_frame_bytes <= 0:
            raise ValueError("ProxyConfig.max_frame_bytes must be > 0")
        if self.max_telemetry_history < 0:
            raise ValueError("ProxyConfig.max_telemetry_history must be >= 0")
        if not isinstance(self.enforce_schema, bool):
            raise ValueError("ProxyConfig.enforce_schema must be a bool")
        if self.schema_guard_config is not None and not isinstance(
            self.schema_guard_config, SchemaGuardConfig
        ):
            raise ValueError(
                "ProxyConfig.schema_guard_config must be SchemaGuardConfig or None"
            )
        if self.policy is not None and not isinstance(self.policy, CapabilityPolicy):
            raise ValueError("ProxyConfig.policy must be CapabilityPolicy or None")
        if self.policy_path is not None and isinstance(self.policy_path, str):
            if not self.policy_path.strip():
                raise ValueError("ProxyConfig.policy_path must not be empty")
        if self.policy is not None and self.policy_path is not None:
            raise ValueError(
                "Provide either ProxyConfig.policy or ProxyConfig.policy_path, not both"
            )
        if not isinstance(self.enforce_policy, bool):
            raise ValueError("ProxyConfig.enforce_policy must be a bool")
        if not isinstance(self.redact_cassettes, bool):
            raise ValueError("ProxyConfig.redact_cassettes must be a bool")
        if self.policy_firewall_config is not None and not isinstance(
            self.policy_firewall_config, PolicyFirewallConfig
        ):
            raise ValueError(
                "ProxyConfig.policy_firewall_config must be PolicyFirewallConfig or None"
            )
        if self.chaos is not None and not isinstance(self.chaos, ChaosConfig):
            raise ValueError("ProxyConfig.chaos must be ChaosConfig or None")
        if self.chaos_injector_config is not None and not isinstance(
            self.chaos_injector_config, ChaosInjectorConfig
        ):
            raise ValueError(
                "ProxyConfig.chaos_injector_config must be ChaosInjectorConfig or None"
            )


@dataclass(slots=True)
class StreamTelemetry:
    """Microsecond-resolution timing and byte/event counters for one proxied request."""

    request_id: str
    method: str
    path: str
    mode: ProxyMode
    stream: bool
    timing: TimingMetrics = field(default_factory=TimingMetrics)
    status_code: int | None = None
    upstream_request_start_us: int | None = None
    upstream_headers_us: int | None = None
    stream_end_us: int | None = None
    sse_event_count: int = 0
    token_chunk_count: int = 0
    bytes_in: int = 0
    bytes_out: int = 0
    done_received: bool = False
    incomplete_frame: bool = False
    error: str | None = None
    cassette_key: str | None = None
    cassette_hit: bool | None = None
    schema_blocked: bool = False
    schema_results: list[SchemaValidationResult] = field(default_factory=list)
    schema_diagnostics: list[SchemaDiagnostic] = field(default_factory=list)
    session_id: str | None = None
    policy_blocked: bool = False
    policy_decisions: list[PolicyDecision] = field(default_factory=list)
    redacted_fields: list[str] = field(default_factory=list)
    chaos_faults: list[ChaosFaultEvent] = field(default_factory=list)

    @property
    def ttft_ms(self) -> float | None:
        """Time to first non-`[DONE]` SSE token chunk in milliseconds."""
        return self.timing.ttft_ms

    @property
    def tpot_ms(self) -> float | None:
        """Mean inter-chunk latency across streamed token chunks in milliseconds."""
        return self.timing.tpot_ms

    @property
    def total_ms(self) -> float | None:
        """End-to-end request duration in milliseconds."""
        if self.stream_end_us is not None:
            return (self.stream_end_us - self.timing.request_start_us) / 1000.0
        return self.timing.total_ms

    @property
    def upstream_header_ms(self) -> float | None:
        """Elapsed milliseconds from upstream dispatch to upstream response headers."""
        if self.upstream_request_start_us is None or self.upstream_headers_us is None:
            return None
        return (self.upstream_headers_us - self.upstream_request_start_us) / 1000.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize telemetry into a JSON-compatible dictionary."""
        return {
            "request_id": self.request_id,
            "method": self.method,
            "path": self.path,
            "mode": self.mode.value,
            "stream": self.stream,
            "status_code": self.status_code,
            "ttft_ms": self.ttft_ms,
            "tpot_ms": self.tpot_ms,
            "total_ms": self.total_ms,
            "upstream_header_ms": self.upstream_header_ms,
            "sse_event_count": self.sse_event_count,
            "token_chunk_count": self.token_chunk_count,
            "bytes_in": self.bytes_in,
            "bytes_out": self.bytes_out,
            "done_received": self.done_received,
            "incomplete_frame": self.incomplete_frame,
            "error": self.error,
            "cassette_key": self.cassette_key,
            "cassette_hit": self.cassette_hit,
            "schema_blocked": self.schema_blocked,
            "schema_results": [
                validation_result_to_dict(res) for res in self.schema_results
            ],
            "schema_diagnostics": [
                diagnostic_to_dict(diag) for diag in self.schema_diagnostics
            ],
            "session_id": self.session_id,
            "policy_blocked": self.policy_blocked,
            "policy_decisions": [
                policy_decision_to_dict(dec) for dec in self.policy_decisions
            ],
            "redacted_fields": list(self.redacted_fields),
            "chaos_faults": [chaos_fault_to_dict(ev) for ev in self.chaos_faults],
        }


@dataclass(frozen=True, slots=True)
class TimingHooks:
    """Sync or async callbacks invoked at microsecond-timed proxy milestones."""

    on_request_start: Callable[[StreamTelemetry], Any] | None = None
    on_upstream_headers: Callable[[StreamTelemetry, int], Any] | None = None
    on_first_token: Callable[[StreamTelemetry, SSEEvent, int], Any] | None = None
    on_chunk: Callable[[StreamTelemetry, SSEEvent, int], Any] | None = None
    on_complete: Callable[[StreamTelemetry], Any] | None = None
    on_schema_violation: Callable[[StreamTelemetry, tuple[SchemaDiagnostic, ...]], Any] | None = None
    on_policy_violation: Callable[[StreamTelemetry, PolicyDecision], Any] | None = None
    on_chaos_fault: Callable[[StreamTelemetry, ChaosFaultEvent], Any] | None = None


class ToolGateProxy:
    """Async aiohttp reverse proxy with streaming SSE passthrough and telemetry hooks."""

    def __init__(
        self,
        config: ProxyConfig,
        *,
        hooks: TimingHooks | None = None,
        cassette_store: CassetteStore | None = None,
        schema_guard: SchemaGuard | None = None,
        policy_firewall: PolicyFirewall | None = None,
        chaos_injector: ChaosInjector | None = None,
    ) -> None:
        if cassette_store is not None and config.cassette_path is not None:
            raise ValueError(
                "Provide either ProxyConfig.cassette_path or cassette_store, not both"
            )
        if policy_firewall is not None and (
            config.policy is not None or config.policy_path is not None
        ):
            raise ValueError(
                "Provide either ProxyConfig.policy/policy_path or policy_firewall, not both"
            )
        if chaos_injector is not None and (
            config.chaos is not None or config.chaos_injector_config is not None
        ):
            raise ValueError(
                "Provide either ProxyConfig.chaos/chaos_injector_config or chaos_injector, not both"
            )
        self.config = config
        self.hooks = hooks or TimingHooks()
        self._external_cassette_store = cassette_store
        self._owned_cassette_store: CassetteStore | None = None
        self._external_schema_guard = schema_guard
        if chaos_injector is not None:
            self._chaos_injector: ChaosInjector | None = chaos_injector
        elif config.chaos is not None:
            self._chaos_injector = ChaosInjector(
                config.chaos, injector_config=config.chaos_injector_config
            )
        else:
            self._chaos_injector = None
        if policy_firewall is not None:
            self._policy_firewall: PolicyFirewall | None = policy_firewall
        elif config.policy is not None:
            self._policy_firewall = PolicyFirewall(
                config.policy, config=config.policy_firewall_config
            )
        elif config.policy_path is not None:
            self._policy_firewall = PolicyFirewall.from_file(
                config.policy_path, config=config.policy_firewall_config
            )
        elif config.enforce_policy:
            self._policy_firewall = PolicyFirewall(
                CapabilityPolicy(), config=config.policy_firewall_config
            )
        else:
            self._policy_firewall = None
        self._app = self._build_app()
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._bound_port: int | None = None
        self._client_session: aiohttp.ClientSession | None = None
        self._telemetry_history: deque[StreamTelemetry] = deque()
        self._telemetry_by_id: dict[str, StreamTelemetry] = {}

    @property
    def cassette_store(self) -> CassetteStore | None:
        """Active :class:`CassetteStore` bound to this proxy, if any."""
        return self._external_cassette_store or self._owned_cassette_store

    @property
    def schema_guard(self) -> SchemaGuard | None:
        """Pre-configured :class:`SchemaGuard` bound to this proxy, if any."""
        return self._external_schema_guard

    @property
    def policy_firewall(self) -> PolicyFirewall | None:
        """Active :class:`PolicyFirewall` bound to this proxy, if any."""
        return self._policy_firewall

    @property
    def chaos_injector(self) -> ChaosInjector | None:
        """Active :class:`ChaosInjector` bound to this proxy, if any."""
        return self._chaos_injector

    @property
    def app(self) -> web.Application:
        """Underlying aiohttp web application."""
        return self._app

    @property
    def host(self) -> str:
        return self.config.host

    @property
    def port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("ToolGateProxy is not running; call start() first")
        return self._bound_port

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def chat_completions_url(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    @property
    def is_running(self) -> bool:
        return self._runner is not None and self._bound_port is not None

    @property
    def telemetry(self) -> list[StreamTelemetry]:
        """Return recorded :class:`StreamTelemetry` entries in completion order."""
        return list(self._telemetry_history)

    def get_telemetry(self, request_id: str) -> StreamTelemetry | None:
        """Look up telemetry by the ``X-ToolGate-Request-Id`` header value."""
        return self._telemetry_by_id.get(request_id)

    def clear_telemetry(self) -> None:
        """Clear stored telemetry records."""
        self._telemetry_history.clear()
        self._telemetry_by_id.clear()

    async def start(self) -> None:
        """Start the reverse proxy HTTP server on the configured host and port."""
        if self.is_running:
            return
        if (
            self._external_cassette_store is None
            and self.config.cassette_path is not None
        ):
            self._owned_cassette_store = CassetteStore(self.config.cassette_path)
        runner = web.AppRunner(self._app, access_log=None)
        await runner.setup()
        try:
            site = web.TCPSite(runner, self.config.host, self.config.port)
            await site.start()
            addresses = runner.addresses
            if not addresses:
                raise RuntimeError("ToolGateProxy failed to bind a listening socket")
            self._runner = runner
            self._site = site
            self._bound_port = int(addresses[0][1])
        except Exception:
            await runner.cleanup()
            if self._owned_cassette_store is not None:
                self._owned_cassette_store.close()
                self._owned_cassette_store = None
            raise

    async def stop(self) -> None:
        """Gracefully shut down the proxy server and upstream HTTP client session."""
        runner = self._runner
        self._runner = None
        self._site = None
        self._bound_port = None
        if runner is not None:
            await runner.cleanup()
        if self._client_session is not None:
            await self._client_session.close()
            self._client_session = None
        if self._owned_cassette_store is not None:
            self._owned_cassette_store.close()
            self._owned_cassette_store = None

    async def __aenter__(self) -> ToolGateProxy:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.stop()

    def _build_app(self) -> web.Application:
        app = web.Application()
        app.on_startup.append(self._on_app_startup)
        app.on_cleanup.append(self._on_app_cleanup)
        app.router.add_get("/health", self._handle_health)
        app.router.add_post("/v1/chat/completions", self._handle_chat_completions)
        app.router.add_route("*", "/{tail:.*}", self._handle_passthrough)
        return app

    async def _on_app_startup(self, app: web.Application) -> None:
        if self._should_init_upstream_session():
            self._ensure_client_session()

    def _should_init_upstream_session(self) -> bool:
        if self.config.mode != ProxyMode.REPLAY:
            return True
        return not self.config.strict_replay and self.config.upstream_url is not None

    async def _on_app_cleanup(self, app: web.Application) -> None:
        if self._client_session is not None and not self._client_session.closed:
            await self._client_session.close()
        self._client_session = None

    def _ensure_client_session(self) -> aiohttp.ClientSession:
        if self._client_session is None or self._client_session.closed:
            timeout = aiohttp.ClientTimeout(
                total=self.config.total_timeout_s,
                connect=self.config.connect_timeout_s,
                sock_read=self.config.read_timeout_s,
            )
            self._client_session = aiohttp.ClientSession(timeout=timeout)
        return self._client_session

    def _record_telemetry(self, entry: StreamTelemetry) -> None:
        limit = self.config.max_telemetry_history
        if limit <= 0:
            return
        while len(self._telemetry_history) >= limit:
            evicted = self._telemetry_history.popleft()
            self._telemetry_by_id.pop(evicted.request_id, None)
        self._telemetry_history.append(entry)
        self._telemetry_by_id[entry.request_id] = entry

    def _build_target_url(self, request: web.Request) -> str:
        base = f"{self.config.upstream_url}{request.path}"
        if request.query_string:
            return f"{base}?{request.query_string}"
        return base

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "service": "toolgate-proxy",
                "mode": self.config.mode.value,
                "upstream_url": self.config.upstream_url,
            }
        )

    async def _handle_passthrough(self, request: web.Request) -> web.Response:
        request_id = f"tg-{uuid.uuid4().hex[:16]}"
        if (
            self.config.mode == ProxyMode.REPLAY
            and (self.config.strict_replay or self.config.upstream_url is None)
        ):
            return _json_error(
                "Upstream HTTP requests are disabled in offline replay mode",
                status=503,
                code="offline_replay_mode",
                request_id=request_id,
                mode=self.config.mode,
                expose_proxy_headers=self.config.expose_proxy_headers,
            )
        session = self._ensure_client_session()
        raw_body = await request.read()
        fwd_headers = _filter_request_headers(request.headers)
        target_url = self._build_target_url(request)
        try:
            async with session.request(
                method=request.method,
                url=target_url,
                headers=fwd_headers,
                data=raw_body if raw_body else None,
            ) as upstream_resp:
                body = await upstream_resp.read()
                resp_headers = _filter_response_headers(
                    upstream_resp.headers,
                    request_id=request_id,
                    mode=self.config.mode,
                    expose_proxy_headers=self.config.expose_proxy_headers,
                    strip_content_length=True,
                )
                return web.Response(
                    status=upstream_resp.status,
                    reason=upstream_resp.reason,
                    headers=resp_headers,
                    body=body,
                )
        except asyncio.TimeoutError:
            return _json_error(
                "Upstream request timed out",
                status=504,
                code="upstream_timeout",
                request_id=request_id,
                mode=self.config.mode,
                expose_proxy_headers=self.config.expose_proxy_headers,
            )
        except aiohttp.ClientError as exc:
            return _json_error(
                f"Upstream request failed: {exc}",
                status=502,
                code="upstream_unavailable",
                request_id=request_id,
                mode=self.config.mode,
                expose_proxy_headers=self.config.expose_proxy_headers,
            )

    async def _finalize_telemetry(
        self, telemetry: StreamTelemetry, *, invoke_complete: bool = True
    ) -> None:
        self._record_telemetry(telemetry)
        if invoke_complete:
            await _invoke_hook(self.hooks.on_complete, telemetry)

    async def _error_response(
        self,
        telemetry: StreamTelemetry,
        *,
        status: int,
        message: str,
        code: str,
        error_type: str = "proxy_error",
    ) -> web.Response:
        telemetry.status_code = status
        telemetry.error = message
        telemetry.stream_end_us = _now_us()
        await self._finalize_telemetry(telemetry)
        return _json_error(
            message,
            status=status,
            code=code,
            error_type=error_type,
            request_id=telemetry.request_id,
            mode=self.config.mode,
            expose_proxy_headers=self.config.expose_proxy_headers,
            cassette_key=telemetry.cassette_key,
            cassette_hit=telemetry.cassette_hit,
        )

    async def _handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        request_start_us = _now_us()
        request_id = f"tg-{uuid.uuid4().hex[:16]}"
        raw_body = await request.read()
        session_id = (
            request.headers.get("X-ToolGate-Session-Id")
            or request.headers.get("X-Session-Id")
            or "default"
        ).strip() or "default"
        firewall = self._policy_firewall
        telemetry = StreamTelemetry(
            request_id=request_id,
            method=request.method,
            path=request.path,
            mode=self.config.mode,
            stream=False,
            timing=TimingMetrics(request_start_us=request_start_us),
            bytes_in=len(raw_body),
            session_id=session_id if firewall is not None else None,
        )

        store = self.cassette_store
        if self.config.mode != ProxyMode.PASSTHROUGH and store is None:
            return await self._error_response(
                telemetry,
                status=501,
                message=f"Unsupported proxy mode '{self.config.mode.value}'",
                code="unsupported_mode",
            )

        if firewall is not None:
            size_dec = firewall.budget_breaker.check_payload_bytes(
                len(raw_body), context="request"
            )
            if not size_dec.allowed:
                return await self._policy_error_response(
                    telemetry, size_dec, session_id=session_id
                )

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return await self._error_response(
                telemetry,
                status=400,
                message=f"Invalid JSON payload: {exc}",
                code="invalid_json",
                error_type="invalid_request_error",
            )

        try:
            chat_req = ChatCompletionRequest.from_dict(payload)
        except ValueError as exc:
            return await self._error_response(
                telemetry,
                status=400,
                message=str(exc),
                code="invalid_request",
                error_type="invalid_request_error",
            )

        telemetry.stream = chat_req.stream
        if store is not None and self.config.mode in (
            ProxyMode.RECORD,
            ProxyMode.REPLAY,
        ):
            telemetry.cassette_key = store.key_for(payload)

        await _invoke_hook(self.hooks.on_request_start, telemetry)

        if firewall is not None:
            req_dec = firewall.evaluate_request(
                chat_req, raw_bytes_len=len(raw_body), session_id=session_id
            )
            if not req_dec.allowed:
                return await self._policy_error_response(
                    telemetry, req_dec, session_id=session_id
                )

        active_guard = self._resolve_schema_guard(chat_req)
        active_chaos = (
            self._chaos_injector
            if self._chaos_injector is not None and self._chaos_injector.enabled
            else None
        )
        chaos_plan: ChaosRequestPlan | None = None
        if active_chaos is not None:
            has_tool_msgs = any(msg.role == "tool" for msg in chat_req.messages)
            chaos_plan = active_chaos.plan_request(
                request_id=request_id,
                is_stream=chat_req.stream,
                has_tool_messages=has_tool_msgs,
                record_event=True,
            )
            if chaos_plan.rate_limit_event is not None:
                return await self._chaos_rate_limit_response(
                    telemetry, chaos_plan.rate_limit_event
                )

        if self.config.mode == ProxyMode.REPLAY:
            assert store is not None and telemetry.cassette_key is not None
            record = store.get(telemetry.cassette_key, strict=False)
            if record is not None:
                telemetry.cassette_hit = True
                return await self._serve_replayed_record(
                    request,
                    record,
                    telemetry,
                    chat_req=chat_req,
                    schema_guard=active_guard,
                    policy_firewall=firewall,
                    chaos_injector=active_chaos,
                    chaos_plan=chaos_plan,
                )

            telemetry.cassette_hit = False
            if self.config.strict_replay or self.config.upstream_url is None:
                return await self._error_response(
                    telemetry,
                    status=404,
                    message=(
                        f"Cassette miss in strict replay mode for key "
                        f"'{telemetry.cassette_key}'"
                    ),
                    code="cassette_miss",
                    error_type="cassette_error",
                )
        elif self.config.mode == ProxyMode.RECORD:
            telemetry.cassette_hit = False

        upstream_body = raw_body
        if (
            active_chaos is not None
            and chaos_plan is not None
            and chaos_plan.canary_event is not None
        ):
            mutated_messages, canary_res = active_chaos.inject_tool_messages(
                payload["messages"], canary_event=chaos_plan.canary_event
            )
            if canary_res is not None and canary_res.injected:
                mutated_payload = dict(payload)
                mutated_payload["messages"] = mutated_messages
                upstream_body = json.dumps(
                    mutated_payload, separators=(",", ":"), ensure_ascii=False
                ).encode("utf-8")
                await self._record_chaos_fault(telemetry, chaos_plan.canary_event)

        session = self._ensure_client_session()
        fwd_headers = _filter_request_headers(
            request.headers, force_identity_encoding=True
        )
        target_url = self._build_target_url(request)

        telemetry.upstream_request_start_us = _now_us()
        try:
            async with session.post(
                target_url, headers=fwd_headers, data=upstream_body
            ) as upstream_resp:
                telemetry.upstream_headers_us = _now_us()
                telemetry.status_code = upstream_resp.status
                await _invoke_hook(
                    self.hooks.on_upstream_headers, telemetry, upstream_resp.status
                )

                content_type = upstream_resp.headers.get("Content-Type", "").lower()
                is_sse = "text/event-stream" in content_type and upstream_resp.status < 400
                should_record = (
                    self.config.mode == ProxyMode.RECORD
                    and store is not None
                    and (
                        200 <= upstream_resp.status < 300
                        or self.config.record_error_responses
                    )
                )
                if is_sse:
                    recorded_chunks: list[CassetteChunk] | None = (
                        [] if should_record else None
                    )
                    proxy_resp = await self._stream_upstream_sse(
                        request,
                        upstream_resp,
                        telemetry,
                        chat_req=chat_req,
                        recorded_chunks=recorded_chunks,
                        schema_guard=active_guard,
                        policy_firewall=firewall,
                        chaos_injector=active_chaos,
                        chaos_plan=chaos_plan,
                    )
                    has_mutating_chaos = any(
                        ev.fault_type != ChaosFaultType.LATENCY_SPIKE
                        for ev in telemetry.chaos_faults
                    )
                    if (
                        should_record
                        and store is not None
                        and recorded_chunks is not None
                        and not telemetry.incomplete_frame
                        and telemetry.error is None
                        and not telemetry.schema_blocked
                        and not telemetry.policy_blocked
                        and not has_mutating_chaos
                    ):
                        self._persist_stream_cassette(
                            store=store,
                            firewall=firewall,
                            payload=payload,
                            chunks=recorded_chunks,
                            status_code=upstream_resp.status,
                            content_type=upstream_resp.headers.get(
                                "Content-Type", "text/event-stream; charset=utf-8"
                            ),
                            headers=_strip_upstream_response_headers(
                                upstream_resp.headers, strip_content_length=True
                            ),
                            telemetry=telemetry,
                        )
                    await self._finalize_telemetry(telemetry)
                    return proxy_resp

                body = await upstream_resp.read()
                if (
                    active_chaos is not None
                    and chaos_plan is not None
                    and 200 <= upstream_resp.status < 300
                ):
                    body = await self._apply_non_streaming_chaos(
                        body=body,
                        telemetry=telemetry,
                        chaos_injector=active_chaos,
                        chaos_plan=chaos_plan,
                    )
                telemetry.bytes_out = len(body)
                telemetry.stream_end_us = _now_us()
                blocked_resp = await self._enforce_non_streaming_firewalls(
                    firewall=firewall,
                    schema_guard=active_guard,
                    status_code=upstream_resp.status,
                    body=body,
                    chat_req=chat_req,
                    session_id=session_id,
                    telemetry=telemetry,
                )
                if blocked_resp is not None:
                    return blocked_resp

                has_mutating_chaos = any(
                    ev.fault_type != ChaosFaultType.LATENCY_SPIKE
                    for ev in telemetry.chaos_faults
                )
                if should_record and store is not None and not has_mutating_chaos:
                    self._persist_response_cassette(
                        store=store,
                        firewall=firewall,
                        payload=payload,
                        body=body,
                        status_code=upstream_resp.status,
                        content_type=upstream_resp.headers.get(
                            "Content-Type", "application/json; charset=utf-8"
                        ),
                        headers=_strip_upstream_response_headers(
                            upstream_resp.headers, strip_content_length=True
                        ),
                        telemetry=telemetry,
                    )
                policy_status, circuit_state = self._policy_response_meta(
                    firewall, telemetry, session_id
                )
                resp_headers = _filter_response_headers(
                    upstream_resp.headers,
                    request_id=request_id,
                    mode=self.config.mode,
                    expose_proxy_headers=self.config.expose_proxy_headers,
                    strip_content_length=True,
                    cassette_key=telemetry.cassette_key,
                    cassette_hit=telemetry.cassette_hit,
                    schema_status="passed" if active_guard is not None else None,
                    policy_status=policy_status,
                    circuit_state=circuit_state,
                    chaos_fault=_format_chaos_header(telemetry.chaos_faults),
                )
                await self._finalize_telemetry(telemetry)
                return web.Response(
                    status=upstream_resp.status,
                    reason=upstream_resp.reason,
                    headers=resp_headers,
                    body=body,
                )
        except asyncio.TimeoutError:
            return await self._error_response(
                telemetry,
                status=telemetry.status_code or 504,
                message="Upstream request timed out",
                code="upstream_timeout",
            )
        except aiohttp.ClientError as exc:
            return await self._error_response(
                telemetry,
                status=telemetry.status_code or 502,
                message=f"Upstream request failed: {exc}",
                code="upstream_unavailable",
            )

    def _resolve_schema_guard(
        self, chat_req: ChatCompletionRequest
    ) -> SchemaGuard | None:
        if self._external_schema_guard is not None:
            return self._external_schema_guard
        if self.config.enforce_schema:
            if self._policy_firewall is not None:
                return SchemaGuard.from_policy(
                    chat_req.tools,
                    self._policy_firewall.policy,
                    config=self.config.schema_guard_config,
                )
            return SchemaGuard.from_tools(
                chat_req.tools, config=self.config.schema_guard_config
            )
        return None

    def _policy_response_meta(
        self,
        firewall: PolicyFirewall | None,
        telemetry: StreamTelemetry,
        session_id: str,
    ) -> tuple[str | None, str | None]:
        if firewall is None:
            return None, None
        policy_status = "redacted" if telemetry.redacted_fields else "allowed"
        circuit_state = (
            "open" if firewall.session_state(session_id).circuit_open else "closed"
        )
        return policy_status, circuit_state

    def _record_redaction_telemetry(
        self,
        telemetry: StreamTelemetry,
        redacted_fields: Sequence[str],
        matched_rules: Sequence[str],
    ) -> None:
        if not redacted_fields and not matched_rules:
            return
        for field_path in redacted_fields:
            if field_path not in telemetry.redacted_fields:
                telemetry.redacted_fields.append(field_path)
        telemetry.policy_decisions.append(
            PolicyDecision(
                allowed=True,
                action=PolicyAction.REDACT,
                reason=f"Redacted {len(telemetry.redacted_fields)} sensitive field(s) before cassette storage",
                rule=",".join(matched_rules) if matched_rules else "redaction_rules",
                redacted_fields=tuple(redacted_fields),
            )
        )

    def _persist_stream_cassette(
        self,
        *,
        store: CassetteStore,
        firewall: PolicyFirewall | None,
        payload: Mapping[str, Any],
        chunks: Sequence[CassetteChunk],
        status_code: int,
        content_type: str,
        headers: Sequence[tuple[str, str]],
        telemetry: StreamTelemetry,
    ) -> None:
        target_payload: Mapping[str, Any] = payload
        target_chunks: Sequence[CassetteChunk] = chunks
        target_headers: Sequence[tuple[str, str]] = headers
        target_metadata: dict[str, Any] = {
            "done_received": telemetry.done_received,
            "sse_event_count": telemetry.sse_event_count,
        }
        if firewall is not None and self.config.redact_cassettes:
            req_res = firewall.redact_request_payload(payload)
            chunk_res = firewall.redact_sse_chunks(chunks)
            hdr_res = firewall.redact_headers(headers)
            meta_res = firewall.redactor.redact_json_value(
                target_metadata, field_path="$.metadata"
            )
            target_payload = req_res.value
            target_chunks = chunk_res.value
            target_headers = hdr_res.value
            target_metadata = meta_res.value
            combined_fields = (
                *req_res.redacted_fields,
                *chunk_res.redacted_fields,
                *hdr_res.redacted_fields,
                *meta_res.redacted_fields,
            )
            combined_rules = (
                *req_res.matched_rules,
                *chunk_res.matched_rules,
                *hdr_res.matched_rules,
                *meta_res.matched_rules,
            )
            self._record_redaction_telemetry(
                telemetry, combined_fields, combined_rules
            )
        store.record_stream(
            target_payload,
            target_chunks,
            status_code=status_code,
            content_type=content_type,
            headers=target_headers,
            duration_ms=telemetry.total_ms or 0.0,
            metadata=target_metadata,
            cassette_key=telemetry.cassette_key,
        )

    def _persist_response_cassette(
        self,
        *,
        store: CassetteStore,
        firewall: PolicyFirewall | None,
        payload: Mapping[str, Any],
        body: bytes,
        status_code: int,
        content_type: str,
        headers: Sequence[tuple[str, str]],
        telemetry: StreamTelemetry,
    ) -> None:
        target_payload: Mapping[str, Any] = payload
        target_body = body
        target_headers: Sequence[tuple[str, str]] = headers
        if firewall is not None and self.config.redact_cassettes:
            req_res = firewall.redact_request_payload(payload)
            body_res = firewall.redact_body(body, content_type=content_type)
            hdr_res = firewall.redact_headers(headers)
            target_payload = req_res.value
            target_body = body_res.value
            target_headers = hdr_res.value
            combined_fields = (
                *req_res.redacted_fields,
                *body_res.redacted_fields,
                *hdr_res.redacted_fields,
            )
            combined_rules = (
                *req_res.matched_rules,
                *body_res.matched_rules,
                *hdr_res.matched_rules,
            )
            self._record_redaction_telemetry(
                telemetry, combined_fields, combined_rules
            )
        store.record_response(
            target_payload,
            target_body,
            status_code=status_code,
            content_type=content_type,
            headers=target_headers,
            duration_ms=telemetry.total_ms or 0.0,
            cassette_key=telemetry.cassette_key,
        )

    async def _policy_error_response(
        self,
        telemetry: StreamTelemetry,
        decision: PolicyDecision,
        *,
        session_id: str,
    ) -> web.Response:
        firewall = self._policy_firewall
        is_circuit = decision.action == PolicyAction.TRIP_CIRCUIT
        status = (
            firewall.config.circuit_breaker_status_code
            if is_circuit and firewall is not None
            else 403
        )
        code = "budget_circuit_open" if is_circuit else "policy_denied"
        error_type = "budget_limit_error" if is_circuit else "policy_firewall_error"
        extra_headers: dict[str, str] | None = None
        if is_circuit and status == 429 and firewall is not None:
            extra_headers = {"Retry-After": str(firewall.config.retry_after_seconds)}

        telemetry.policy_blocked = True
        telemetry.policy_decisions.append(decision)
        telemetry.status_code = status
        telemetry.error = decision.reason
        telemetry.stream_end_us = _now_us()
        await _invoke_hook(self.hooks.on_policy_violation, telemetry, decision)
        await self._finalize_telemetry(telemetry)
        circuit_state = (
            "open"
            if firewall is not None and firewall.session_state(session_id).circuit_open
            else ("open" if is_circuit else "closed")
        )
        return _json_error(
            decision.reason,
            status=status,
            code=code,
            error_type=error_type,
            request_id=telemetry.request_id,
            mode=self.config.mode,
            expose_proxy_headers=self.config.expose_proxy_headers,
            cassette_key=telemetry.cassette_key,
            cassette_hit=telemetry.cassette_hit,
            policy_status="blocked",
            policy_action=decision.action.value,
            policy_rule=decision.rule,
            circuit_state=circuit_state,
            extra_headers=extra_headers,
            extra_error_fields={
                "rule": decision.rule,
                "decision": policy_decision_to_dict(decision),
            },
        )

    async def _enforce_non_streaming_firewalls(
        self,
        *,
        firewall: PolicyFirewall | None,
        schema_guard: SchemaGuard | None,
        status_code: int,
        body: bytes,
        chat_req: ChatCompletionRequest,
        session_id: str,
        telemetry: StreamTelemetry,
    ) -> web.Response | None:
        if not (200 <= status_code < 300):
            return None
        if firewall is None and schema_guard is None:
            return None
        try:
            decoded = json.loads(body.decode("utf-8"))
            chat_resp = ChatCompletionResponse.from_dict(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            if firewall is not None:
                size_dec = firewall.budget_breaker.check_payload_bytes(
                    len(body), context="response"
                )
                if not size_dec.allowed:
                    return await self._policy_error_response(
                        telemetry, size_dec, session_id=session_id
                    )
            return None

        if firewall is not None:
            size_dec = firewall.budget_breaker.check_payload_bytes(
                len(body), context="response"
            )
            if not size_dec.allowed:
                return await self._policy_error_response(
                    telemetry, size_dec, session_id=session_id
                )
            call_idx = 0
            for choice in chat_resp.choices:
                if choice.message is None:
                    continue
                for tc in choice.message.tool_calls:
                    name_dec = firewall.check_tool_name(tc.function.name or "")
                    if not name_dec.allowed:
                        return await self._policy_error_response(
                            telemetry, name_dec, session_id=session_id
                        )
                    call_idx += 1
                    budget_dec = firewall.budget_breaker.check_tool_call(
                        session_id,
                        additional_calls=call_idx,
                        payload_bytes=len(tc.function.arguments.encode("utf-8")),
                    )
                    if not budget_dec.allowed:
                        return await self._policy_error_response(
                            telemetry, budget_dec, session_id=session_id
                        )

        schema_resp = await self._enforce_non_streaming_schema(
            schema_guard,
            status_code,
            body,
            telemetry,
            parsed_response=chat_resp,
        )
        if schema_resp is not None:
            return schema_resp

        if firewall is not None:
            resp_dec = firewall.evaluate_response(
                chat_resp,
                request=chat_req,
                session_id=session_id,
                commit_budget=True,
            )
            if not resp_dec.allowed:
                return await self._policy_error_response(
                    telemetry, resp_dec, session_id=session_id
                )
            state = firewall.session_state(session_id)
            if state.circuit_open:
                telemetry.policy_decisions.append(
                    PolicyDecision(
                        allowed=False,
                        action=PolicyAction.TRIP_CIRCUIT,
                        reason=state.tripped_reason
                        or f"Session '{session_id}' budget circuit tripped",
                        rule=state.tripped_rule or "budget.circuit_open",
                    )
                )
        return None

    async def _enforce_non_streaming_schema(
        self,
        guard: SchemaGuard | None,
        status_code: int,
        body: bytes,
        telemetry: StreamTelemetry,
        *,
        parsed_response: ChatCompletionResponse | None = None,
    ) -> web.Response | None:
        if guard is None or not (200 <= status_code < 300):
            return None
        if parsed_response is None:
            try:
                decoded = json.loads(body.decode("utf-8"))
                chat_resp = ChatCompletionResponse.from_dict(decoded)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                return None
        else:
            chat_resp = parsed_response

        results = guard.validate_response(chat_resp)
        telemetry.schema_results = list(results)
        diags = tuple(diag for res in results for diag in res.diagnostics)
        if not diags and all(res.valid for res in results):
            return None

        telemetry.schema_blocked = True
        telemetry.schema_diagnostics = list(diags)
        telemetry.status_code = 422
        telemetry.error = (
            diags[0].message if diags else "Tool call failed schema validation"
        )
        telemetry.stream_end_us = _now_us()
        await _invoke_hook(self.hooks.on_schema_violation, telemetry, diags)
        await self._finalize_telemetry(telemetry)
        return _json_error(
            telemetry.error,
            status=422,
            code="schema_validation_failed",
            error_type="schema_firewall_error",
            request_id=telemetry.request_id,
            mode=self.config.mode,
            expose_proxy_headers=self.config.expose_proxy_headers,
            cassette_key=telemetry.cassette_key,
            cassette_hit=telemetry.cassette_hit,
            schema_status="blocked",
            extra_error_fields={
                "diagnostics": [diagnostic_to_dict(diag) for diag in diags]
            },
        )

    async def _abort_on_schema_violation(
        self,
        request: web.Request,
        proxy_resp: web.StreamResponse,
        telemetry: StreamTelemetry,
        schema_session: SchemaGuardSession,
        diagnostics: tuple[SchemaDiagnostic, ...],
    ) -> web.StreamResponse:
        telemetry.schema_blocked = True
        telemetry.schema_diagnostics = list(schema_session.diagnostics)
        telemetry.schema_results = list(schema_session.results)
        message = (
            diagnostics[0].message
            if diagnostics
            else "Tool call failed streaming schema validation"
        )
        await _invoke_hook(self.hooks.on_schema_violation, telemetry, diagnostics)
        return self._abort_stream(request, proxy_resp, telemetry, message)

    async def _abort_on_policy_violation(
        self,
        request: web.Request,
        proxy_resp: web.StreamResponse,
        telemetry: StreamTelemetry,
        decision: PolicyDecision,
    ) -> web.StreamResponse:
        telemetry.policy_blocked = True
        telemetry.policy_decisions.append(decision)
        await _invoke_hook(self.hooks.on_policy_violation, telemetry, decision)
        return self._abort_stream(
            request,
            proxy_resp,
            telemetry,
            decision.reason or "Tool call blocked by policy firewall",
        )

    def _abort_stream(
        self,
        request: web.Request,
        proxy_resp: web.StreamResponse,
        telemetry: StreamTelemetry,
        message: str,
        *,
        force_close: bool = True,
    ) -> web.StreamResponse:
        telemetry.error = message
        telemetry.incomplete_frame = True
        telemetry.stream_end_us = _now_us()
        if force_close:
            proxy_resp.force_close()
            if request.transport is not None:
                request.transport.close()
        return proxy_resp

    async def _process_sse_chunk(
        self,
        decoder: SSEDecoder,
        raw_chunk: bytes,
        chunk_us: int,
        telemetry: StreamTelemetry,
        *,
        schema_session: SchemaGuardSession | None = None,
        policy_session: PolicyFirewallSession | None = None,
    ) -> tuple[tuple[SchemaDiagnostic, ...], PolicyDecision | None]:
        events = decoder.feed(raw_chunk)
        schema_diags: list[SchemaDiagnostic] = []
        policy_block: PolicyDecision | None = None
        for event in events:
            telemetry.sse_event_count += 1
            if policy_session is not None and policy_block is None:
                decision = policy_session.feed_sse_event(event)
                if not decision.allowed and policy_session.is_blocked:
                    policy_block = decision
            if schema_session is not None:
                diags = schema_session.feed_sse_event(event)
                if diags:
                    schema_diags.extend(diags)
            if event.is_done:
                telemetry.done_received = True
                continue
            telemetry.token_chunk_count += 1
            is_first = telemetry.timing.first_token_us is None
            telemetry.timing.record_chunk(chunk_us)
            if is_first:
                await _invoke_hook(
                    self.hooks.on_first_token, telemetry, event, chunk_us
                )
            await _invoke_hook(self.hooks.on_chunk, telemetry, event, chunk_us)
        return tuple(schema_diags), policy_block

    def _finalize_sse_decoder(
        self,
        decoder: SSEDecoder,
        telemetry: StreamTelemetry,
        *,
        schema_session: SchemaGuardSession | None = None,
        policy_session: PolicyFirewallSession | None = None,
    ) -> tuple[tuple[SchemaDiagnostic, ...], PolicyDecision | None]:
        trailing = decoder.finish()
        schema_diags: list[SchemaDiagnostic] = []
        policy_block: PolicyDecision | None = None
        for event in trailing:
            telemetry.sse_event_count += 1
            if policy_session is not None and policy_block is None:
                decision = policy_session.feed_sse_event(event)
                if not decision.allowed and policy_session.is_blocked:
                    policy_block = decision
            if schema_session is not None:
                diags = schema_session.feed_sse_event(event)
                if diags:
                    schema_diags.extend(diags)
            if event.is_done:
                telemetry.done_received = True
        if schema_session is not None:
            results = schema_session.finish()
            telemetry.schema_results = list(results)
            for res in results:
                if not res.valid:
                    schema_diags.extend(res.diagnostics)
            for diag in schema_session.diagnostics:
                if diag not in schema_diags:
                    schema_diags.append(diag)
        telemetry.incomplete_frame = decoder.has_incomplete_frame
        telemetry.stream_end_us = _now_us()
        if (
            policy_session is not None
            and policy_block is None
            and not telemetry.incomplete_frame
            and not schema_diags
        ):
            final_dec = policy_session.finish()
            if policy_session.is_blocked:
                policy_block = final_dec
            elif final_dec.action == PolicyAction.TRIP_CIRCUIT:
                telemetry.policy_decisions.append(final_dec)
        return tuple(schema_diags), policy_block

    async def _record_chaos_fault(
        self, telemetry: StreamTelemetry, event: ChaosFaultEvent
    ) -> None:
        if event not in telemetry.chaos_faults:
            telemetry.chaos_faults.append(event)
            await _invoke_hook(self.hooks.on_chaos_fault, telemetry, event)

    async def _chaos_rate_limit_response(
        self, telemetry: StreamTelemetry, event: ChaosFaultEvent
    ) -> web.Response:
        await self._record_chaos_fault(telemetry, event)
        status = event.status_code or 429
        telemetry.status_code = status
        telemetry.error = event.detail
        telemetry.stream_end_us = _now_us()
        await self._finalize_telemetry(telemetry)
        return _json_error(
            event.detail,
            status=status,
            code="rate_limit_exceeded",
            error_type="rate_limit_error",
            request_id=telemetry.request_id,
            mode=self.config.mode,
            expose_proxy_headers=self.config.expose_proxy_headers,
            cassette_key=telemetry.cassette_key,
            cassette_hit=telemetry.cassette_hit,
            chaos_fault=event.fault_type.value,
            extra_headers=build_rate_limit_headers(event),
            extra_error_fields={"chaos": chaos_fault_to_dict(event)},
        )

    async def _apply_non_streaming_chaos(
        self,
        *,
        body: bytes,
        telemetry: StreamTelemetry,
        chaos_injector: ChaosInjector,
        chaos_plan: ChaosRequestPlan,
    ) -> bytes:
        if chaos_plan.latency_spike_event is not None:
            delay_ms = chaos_plan.latency_spike_event.delay_ms or 0.0
            if delay_ms > 0.0:
                await asyncio.sleep(delay_ms / 1000.0)
            await self._record_chaos_fault(telemetry, chaos_plan.latency_spike_event)

        if chaos_plan.corrupt_args_event is not None:
            try:
                decoded = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                decoded = None
            if isinstance(decoded, Mapping):
                updated_dict, applied = chaos_injector.apply_to_response_dict(
                    decoded, chaos_plan
                )
                if applied:
                    for ev in applied:
                        await self._record_chaos_fault(telemetry, ev)
                    return json.dumps(
                        updated_dict, separators=(",", ":"), ensure_ascii=False
                    ).encode("utf-8")
        return body

    async def _emit_sse_bytes(
        self,
        request: web.Request,
        proxy_resp: web.StreamResponse,
        raw_bytes: bytes,
        decoder: SSEDecoder,
        telemetry: StreamTelemetry,
        *,
        schema_session: SchemaGuardSession | None,
        policy_session: PolicyFirewallSession | None,
        recorded_chunks: list[CassetteChunk] | None = None,
    ) -> bool:
        """Process, optionally record, and forward one SSE byte chunk.

        Returns True if the stream was aborted and the caller should stop immediately.
        """
        chunk_us = _now_us()
        try:
            diags, policy_block = await self._process_sse_chunk(
                decoder,
                raw_bytes,
                chunk_us,
                telemetry,
                schema_session=schema_session,
                policy_session=policy_session,
            )
        except (SSEDecodeError, SSEFrameTooLargeError) as exc:
            self._abort_stream(request, proxy_resp, telemetry, str(exc))
            return True
        if policy_block is not None:
            await self._abort_on_policy_violation(
                request, proxy_resp, telemetry, policy_block
            )
            return True
        if diags and schema_session is not None:
            await self._abort_on_schema_violation(
                request, proxy_resp, telemetry, schema_session, diags
            )
            return True

        if recorded_chunks is not None:
            offset_ms = max(
                0.0, (chunk_us - telemetry.timing.request_start_us) / 1000.0
            )
            recorded_chunks.append(
                CassetteChunk(
                    index=len(recorded_chunks),
                    offset_ms=offset_ms,
                    raw_sse=raw_bytes,
                )
            )

        await proxy_resp.write(raw_bytes)
        telemetry.bytes_out += len(raw_bytes)
        return False

    async def _apply_chaos_stream_step(
        self,
        request: web.Request,
        proxy_resp: web.StreamResponse,
        step: ChaosStreamStep,
        decoder: SSEDecoder,
        telemetry: StreamTelemetry,
        *,
        schema_session: SchemaGuardSession | None,
        policy_session: PolicyFirewallSession | None,
        recorded_chunks: list[CassetteChunk] | None = None,
    ) -> tuple[bool, bool]:
        """Apply one ``ChaosStreamStep``, returning ``(stop_loop, finalize_decoder)``."""
        for ev in step.applied_events:
            await self._record_chaos_fault(telemetry, ev)

        if step.sleep_before_first_ms > 0.0:
            await asyncio.sleep(step.sleep_before_first_ms / 1000.0)

        chunks = step.chunks_to_emit
        if step.sleep_before_tail_ms > 0.0 and len(chunks) <= 1:
            await asyncio.sleep(step.sleep_before_tail_ms / 1000.0)

        for idx, out_chunk in enumerate(chunks):
            if (
                step.sleep_before_tail_ms > 0.0
                and len(chunks) > 1
                and idx == len(chunks) - 1
            ):
                await asyncio.sleep(step.sleep_before_tail_ms / 1000.0)
            aborted = await self._emit_sse_bytes(
                request,
                proxy_resp,
                out_chunk,
                decoder,
                telemetry,
                schema_session=schema_session,
                policy_session=policy_session,
                recorded_chunks=recorded_chunks,
            )
            if aborted:
                return True, False

        if step.dropped:
            if step.abort_force_close:
                self._abort_stream(
                    request,
                    proxy_resp,
                    telemetry,
                    "Chaos injected mid-stream SSE drop",
                    force_close=True,
                )
                return True, False
            return True, True

        return False, False

    async def _serve_replayed_record(
        self,
        request: web.Request,
        record: CassetteRecord,
        telemetry: StreamTelemetry,
        *,
        chat_req: ChatCompletionRequest | None = None,
        schema_guard: SchemaGuard | None = None,
        policy_firewall: PolicyFirewall | None = None,
        chaos_injector: ChaosInjector | None = None,
        chaos_plan: ChaosRequestPlan | None = None,
    ) -> web.StreamResponse:
        telemetry.status_code = record.status_code
        session_id = telemetry.session_id or "default"
        if not record.is_stream:
            body = record.body
            if (
                chaos_injector is not None
                and chaos_plan is not None
                and 200 <= record.status_code < 300
            ):
                body = await self._apply_non_streaming_chaos(
                    body=body,
                    telemetry=telemetry,
                    chaos_injector=chaos_injector,
                    chaos_plan=chaos_plan,
                )
            telemetry.bytes_out = len(body)
            telemetry.stream_end_us = _now_us()
            if chat_req is not None:
                blocked_resp = await self._enforce_non_streaming_firewalls(
                    firewall=policy_firewall,
                    schema_guard=schema_guard,
                    status_code=record.status_code,
                    body=body,
                    chat_req=chat_req,
                    session_id=session_id,
                    telemetry=telemetry,
                )
            else:
                blocked_resp = await self._enforce_non_streaming_schema(
                    schema_guard,
                    record.status_code,
                    body,
                    telemetry,
                )
            if blocked_resp is not None:
                return blocked_resp
            policy_status, circuit_state = self._policy_response_meta(
                policy_firewall, telemetry, session_id
            )
            resp_headers = _filter_response_headers(
                record.headers,
                request_id=telemetry.request_id,
                mode=self.config.mode,
                expose_proxy_headers=self.config.expose_proxy_headers,
                strip_content_length=True,
                cassette_key=telemetry.cassette_key,
                cassette_hit=telemetry.cassette_hit,
                schema_status="passed" if schema_guard is not None else None,
                policy_status=policy_status,
                circuit_state=circuit_state,
                chaos_fault=_format_chaos_header(telemetry.chaos_faults),
            )
            if "Content-Type" not in resp_headers and record.content_type:
                resp_headers["Content-Type"] = record.content_type
            await self._finalize_telemetry(telemetry)
            return web.Response(
                status=record.status_code,
                headers=resp_headers,
                body=body,
            )

        chaos_header = (
            chaos_plan.fault_header_value
            if chaos_plan is not None and chaos_plan.has_faults
            else _format_chaos_header(telemetry.chaos_faults)
        )
        resp_headers = _filter_response_headers(
            record.headers,
            request_id=telemetry.request_id,
            mode=self.config.mode,
            expose_proxy_headers=self.config.expose_proxy_headers,
            strip_content_length=True,
            cassette_key=telemetry.cassette_key,
            cassette_hit=telemetry.cassette_hit,
            chaos_fault=chaos_header,
        )
        if "Content-Type" not in resp_headers and record.content_type:
            resp_headers["Content-Type"] = record.content_type

        proxy_resp = web.StreamResponse(
            status=record.status_code,
            headers=resp_headers,
        )
        await proxy_resp.prepare(request)

        decoder = SSEDecoder(max_frame_bytes=self.config.max_frame_bytes)
        schema_session = (
            schema_guard.new_session() if schema_guard is not None else None
        )
        policy_session = (
            policy_firewall.new_session(session_id=session_id, request=chat_req)
            if policy_firewall is not None
            else None
        )
        transformer = (
            chaos_injector.create_stream_transformer(chaos_plan)
            if chaos_injector is not None and chaos_plan is not None and chaos_plan.has_faults
            else None
        )
        scale = self.config.replay_timing_scale
        origin_us = telemetry.timing.request_start_us
        dropped_cleanly = False
        try:
            for chunk in record.chunks:
                if scale > 0.0 and chunk.offset_ms > 0.0:
                    target_us = origin_us + int(chunk.offset_ms * scale * 1000.0)
                    remaining_us = target_us - _now_us()
                    if remaining_us > 0:
                        await asyncio.sleep(remaining_us / 1_000_000.0)
                if transformer is not None:
                    step = transformer.feed(chunk.raw_sse)
                    stop_loop, finalize_dec = await self._apply_chaos_stream_step(
                        request,
                        proxy_resp,
                        step,
                        decoder,
                        telemetry,
                        schema_session=schema_session,
                        policy_session=policy_session,
                    )
                    if stop_loop:
                        if not finalize_dec:
                            await self._finalize_telemetry(telemetry)
                            return proxy_resp
                        dropped_cleanly = True
                        break
                else:
                    aborted = await self._emit_sse_bytes(
                        request,
                        proxy_resp,
                        chunk.raw_sse,
                        decoder,
                        telemetry,
                        schema_session=schema_session,
                        policy_session=policy_session,
                    )
                    if aborted:
                        await self._finalize_telemetry(telemetry)
                        return proxy_resp

            if transformer is not None and not dropped_cleanly:
                finish_step = transformer.finish()
                stop_loop, finalize_dec = await self._apply_chaos_stream_step(
                    request,
                    proxy_resp,
                    finish_step,
                    decoder,
                    telemetry,
                    schema_session=schema_session,
                    policy_session=policy_session,
                )
                if stop_loop and not finalize_dec:
                    await self._finalize_telemetry(telemetry)
                    return proxy_resp

            try:
                eof_diags, eof_policy_block = self._finalize_sse_decoder(
                    decoder,
                    telemetry,
                    schema_session=schema_session,
                    policy_session=policy_session,
                )
            except SSEDecodeError as exc:
                self._abort_stream(request, proxy_resp, telemetry, str(exc))
                await self._finalize_telemetry(telemetry)
                return proxy_resp
            if eof_policy_block is not None:
                await self._abort_on_policy_violation(
                    request, proxy_resp, telemetry, eof_policy_block
                )
                await self._finalize_telemetry(telemetry)
                return proxy_resp
            if eof_diags and schema_session is not None:
                await self._abort_on_schema_violation(
                    request, proxy_resp, telemetry, schema_session, eof_diags
                )
                await self._finalize_telemetry(telemetry)
                return proxy_resp

            await proxy_resp.write_eof()
            await self._finalize_telemetry(telemetry)
            return proxy_resp
        except ConnectionResetError:
            self._abort_stream(
                request,
                proxy_resp,
                telemetry,
                "Client disconnected during stream",
                force_close=False,
            )
            await self._finalize_telemetry(telemetry)
            return proxy_resp

    async def _stream_upstream_sse(
        self,
        request: web.Request,
        upstream_resp: aiohttp.ClientResponse,
        telemetry: StreamTelemetry,
        *,
        chat_req: ChatCompletionRequest | None = None,
        recorded_chunks: list[CassetteChunk] | None = None,
        schema_guard: SchemaGuard | None = None,
        policy_firewall: PolicyFirewall | None = None,
        chaos_injector: ChaosInjector | None = None,
        chaos_plan: ChaosRequestPlan | None = None,
    ) -> web.StreamResponse:
        chaos_header = (
            chaos_plan.fault_header_value
            if chaos_plan is not None and chaos_plan.has_faults
            else _format_chaos_header(telemetry.chaos_faults)
        )
        resp_headers = _filter_response_headers(
            upstream_resp.headers,
            request_id=telemetry.request_id,
            mode=self.config.mode,
            expose_proxy_headers=self.config.expose_proxy_headers,
            strip_content_length=True,
            cassette_key=telemetry.cassette_key,
            cassette_hit=telemetry.cassette_hit,
            chaos_fault=chaos_header,
        )
        proxy_resp = web.StreamResponse(
            status=upstream_resp.status,
            reason=upstream_resp.reason,
            headers=resp_headers,
        )
        await proxy_resp.prepare(request)

        decoder = SSEDecoder(max_frame_bytes=self.config.max_frame_bytes)
        schema_session = (
            schema_guard.new_session() if schema_guard is not None else None
        )
        session_id = telemetry.session_id or "default"
        policy_session = (
            policy_firewall.new_session(session_id=session_id, request=chat_req)
            if policy_firewall is not None
            else None
        )
        transformer = (
            chaos_injector.create_stream_transformer(chaos_plan)
            if chaos_injector is not None and chaos_plan is not None and chaos_plan.has_faults
            else None
        )
        dropped_cleanly = False
        try:
            async for raw_chunk in upstream_resp.content.iter_any():
                if not raw_chunk:
                    continue
                if transformer is not None:
                    step = transformer.feed(raw_chunk)
                    stop_loop, finalize_dec = await self._apply_chaos_stream_step(
                        request,
                        proxy_resp,
                        step,
                        decoder,
                        telemetry,
                        schema_session=schema_session,
                        policy_session=policy_session,
                        recorded_chunks=recorded_chunks,
                    )
                    if stop_loop:
                        if not finalize_dec:
                            return proxy_resp
                        dropped_cleanly = True
                        break
                else:
                    aborted = await self._emit_sse_bytes(
                        request,
                        proxy_resp,
                        raw_chunk,
                        decoder,
                        telemetry,
                        schema_session=schema_session,
                        policy_session=policy_session,
                        recorded_chunks=recorded_chunks,
                    )
                    if aborted:
                        return proxy_resp

            if transformer is not None and not dropped_cleanly:
                finish_step = transformer.finish()
                stop_loop, finalize_dec = await self._apply_chaos_stream_step(
                    request,
                    proxy_resp,
                    finish_step,
                    decoder,
                    telemetry,
                    schema_session=schema_session,
                    policy_session=policy_session,
                    recorded_chunks=recorded_chunks,
                )
                if stop_loop and not finalize_dec:
                    return proxy_resp

            try:
                eof_diags, eof_policy_block = self._finalize_sse_decoder(
                    decoder,
                    telemetry,
                    schema_session=schema_session,
                    policy_session=policy_session,
                )
            except SSEDecodeError as exc:
                return self._abort_stream(request, proxy_resp, telemetry, str(exc))
            if eof_policy_block is not None:
                return await self._abort_on_policy_violation(
                    request, proxy_resp, telemetry, eof_policy_block
                )
            if eof_diags and schema_session is not None:
                return await self._abort_on_schema_violation(
                    request, proxy_resp, telemetry, schema_session, eof_diags
                )

            await proxy_resp.write_eof()
            return proxy_resp
        except asyncio.TimeoutError:
            return self._abort_stream(
                request, proxy_resp, telemetry, "Upstream stream timed out"
            )
        except aiohttp.ClientError as exc:
            return self._abort_stream(
                request, proxy_resp, telemetry, f"Upstream stream interrupted: {exc}"
            )
        except ConnectionResetError:
            return self._abort_stream(
                request,
                proxy_resp,
                telemetry,
                "Client disconnected during stream",
                force_close=False,
            )
