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
from toolgate.models import (
    CassetteChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ProxyMode,
    SchemaDiagnostic,
    SchemaValidationResult,
    SSEEvent,
    TimingMetrics,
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
    )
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


class ToolGateProxy:
    """Async aiohttp reverse proxy with streaming SSE passthrough and telemetry hooks."""

    def __init__(
        self,
        config: ProxyConfig,
        *,
        hooks: TimingHooks | None = None,
        cassette_store: CassetteStore | None = None,
        schema_guard: SchemaGuard | None = None,
    ) -> None:
        if cassette_store is not None and config.cassette_path is not None:
            raise ValueError(
                "Provide either ProxyConfig.cassette_path or cassette_store, not both"
            )
        self.config = config
        self.hooks = hooks or TimingHooks()
        self._external_cassette_store = cassette_store
        self._owned_cassette_store: CassetteStore | None = None
        self._external_schema_guard = schema_guard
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
        telemetry = StreamTelemetry(
            request_id=request_id,
            method=request.method,
            path=request.path,
            mode=self.config.mode,
            stream=False,
            timing=TimingMetrics(request_start_us=request_start_us),
            bytes_in=len(raw_body),
        )

        store = self.cassette_store
        if self.config.mode != ProxyMode.PASSTHROUGH and store is None:
            return await self._error_response(
                telemetry,
                status=501,
                message=f"Unsupported proxy mode '{self.config.mode.value}'",
                code="unsupported_mode",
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
        active_guard = self._resolve_schema_guard(chat_req)

        if self.config.mode == ProxyMode.REPLAY:
            assert store is not None and telemetry.cassette_key is not None
            record = store.get(telemetry.cassette_key, strict=False)
            if record is not None:
                telemetry.cassette_hit = True
                return await self._serve_replayed_record(
                    request, record, telemetry, schema_guard=active_guard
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

        session = self._ensure_client_session()
        fwd_headers = _filter_request_headers(
            request.headers, force_identity_encoding=True
        )
        target_url = self._build_target_url(request)

        telemetry.upstream_request_start_us = _now_us()
        try:
            async with session.post(
                target_url, headers=fwd_headers, data=raw_body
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
                        recorded_chunks=recorded_chunks,
                        schema_guard=active_guard,
                    )
                    if (
                        should_record
                        and store is not None
                        and recorded_chunks is not None
                        and not telemetry.incomplete_frame
                        and telemetry.error is None
                        and not telemetry.schema_blocked
                    ):
                        store.record_stream(
                            payload,
                            recorded_chunks,
                            status_code=upstream_resp.status,
                            content_type=upstream_resp.headers.get(
                                "Content-Type", "text/event-stream; charset=utf-8"
                            ),
                            headers=_strip_upstream_response_headers(
                                upstream_resp.headers, strip_content_length=True
                            ),
                            duration_ms=telemetry.total_ms or 0.0,
                            metadata={
                                "done_received": telemetry.done_received,
                                "sse_event_count": telemetry.sse_event_count,
                            },
                        )
                    await self._finalize_telemetry(telemetry)
                    return proxy_resp

                body = await upstream_resp.read()
                telemetry.bytes_out = len(body)
                telemetry.stream_end_us = _now_us()
                blocked_resp = await self._enforce_non_streaming_schema(
                    active_guard,
                    upstream_resp.status,
                    body,
                    telemetry,
                )
                if blocked_resp is not None:
                    return blocked_resp

                if should_record and store is not None:
                    store.record_response(
                        payload,
                        body,
                        status_code=upstream_resp.status,
                        content_type=upstream_resp.headers.get(
                            "Content-Type", "application/json; charset=utf-8"
                        ),
                        headers=_strip_upstream_response_headers(
                            upstream_resp.headers, strip_content_length=True
                        ),
                        duration_ms=telemetry.total_ms or 0.0,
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
            return SchemaGuard.from_tools(
                chat_req.tools, config=self.config.schema_guard_config
            )
        return None

    async def _enforce_non_streaming_schema(
        self,
        guard: SchemaGuard | None,
        status_code: int,
        body: bytes,
        telemetry: StreamTelemetry,
    ) -> web.Response | None:
        if guard is None or not (200 <= status_code < 300):
            return None
        try:
            decoded = json.loads(body.decode("utf-8"))
            chat_resp = ChatCompletionResponse.from_dict(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return None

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
    ) -> tuple[SchemaDiagnostic, ...]:
        events = decoder.feed(raw_chunk)
        schema_diags: list[SchemaDiagnostic] = []
        for event in events:
            telemetry.sse_event_count += 1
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
        return tuple(schema_diags)

    def _finalize_sse_decoder(
        self,
        decoder: SSEDecoder,
        telemetry: StreamTelemetry,
        *,
        schema_session: SchemaGuardSession | None = None,
    ) -> tuple[SchemaDiagnostic, ...]:
        trailing = decoder.finish()
        schema_diags: list[SchemaDiagnostic] = []
        for event in trailing:
            telemetry.sse_event_count += 1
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
        return tuple(schema_diags)

    async def _serve_replayed_record(
        self,
        request: web.Request,
        record: CassetteRecord,
        telemetry: StreamTelemetry,
        *,
        schema_guard: SchemaGuard | None = None,
    ) -> web.StreamResponse:
        telemetry.status_code = record.status_code
        if not record.is_stream:
            telemetry.bytes_out = len(record.body)
            telemetry.stream_end_us = _now_us()
            blocked_resp = await self._enforce_non_streaming_schema(
                schema_guard,
                record.status_code,
                record.body,
                telemetry,
            )
            if blocked_resp is not None:
                return blocked_resp
            resp_headers = _filter_response_headers(
                record.headers,
                request_id=telemetry.request_id,
                mode=self.config.mode,
                expose_proxy_headers=self.config.expose_proxy_headers,
                strip_content_length=True,
                cassette_key=telemetry.cassette_key,
                cassette_hit=telemetry.cassette_hit,
                schema_status="passed" if schema_guard is not None else None,
            )
            if "Content-Type" not in resp_headers and record.content_type:
                resp_headers["Content-Type"] = record.content_type
            await self._finalize_telemetry(telemetry)
            return web.Response(
                status=record.status_code,
                headers=resp_headers,
                body=record.body,
            )

        resp_headers = _filter_response_headers(
            record.headers,
            request_id=telemetry.request_id,
            mode=self.config.mode,
            expose_proxy_headers=self.config.expose_proxy_headers,
            strip_content_length=True,
            cassette_key=telemetry.cassette_key,
            cassette_hit=telemetry.cassette_hit,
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
        scale = self.config.replay_timing_scale
        origin_us = telemetry.timing.request_start_us
        try:
            for chunk in record.chunks:
                if scale > 0.0 and chunk.offset_ms > 0.0:
                    target_us = origin_us + int(chunk.offset_ms * scale * 1000.0)
                    remaining_us = target_us - _now_us()
                    if remaining_us > 0:
                        await asyncio.sleep(remaining_us / 1_000_000.0)
                chunk_us = _now_us()
                try:
                    diags = await self._process_sse_chunk(
                        decoder,
                        chunk.raw_sse,
                        chunk_us,
                        telemetry,
                        schema_session=schema_session,
                    )
                except (SSEDecodeError, SSEFrameTooLargeError) as exc:
                    self._abort_stream(request, proxy_resp, telemetry, str(exc))
                    await self._finalize_telemetry(telemetry)
                    return proxy_resp
                if diags and schema_session is not None:
                    await self._abort_on_schema_violation(
                        request, proxy_resp, telemetry, schema_session, diags
                    )
                    await self._finalize_telemetry(telemetry)
                    return proxy_resp

                await proxy_resp.write(chunk.raw_sse)
                telemetry.bytes_out += len(chunk.raw_sse)

            try:
                eof_diags = self._finalize_sse_decoder(
                    decoder, telemetry, schema_session=schema_session
                )
            except SSEDecodeError as exc:
                self._abort_stream(request, proxy_resp, telemetry, str(exc))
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
        recorded_chunks: list[CassetteChunk] | None = None,
        schema_guard: SchemaGuard | None = None,
    ) -> web.StreamResponse:
        resp_headers = _filter_response_headers(
            upstream_resp.headers,
            request_id=telemetry.request_id,
            mode=self.config.mode,
            expose_proxy_headers=self.config.expose_proxy_headers,
            strip_content_length=True,
            cassette_key=telemetry.cassette_key,
            cassette_hit=telemetry.cassette_hit,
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
        try:
            async for raw_chunk in upstream_resp.content.iter_any():
                if not raw_chunk:
                    continue
                chunk_us = _now_us()
                try:
                    diags = await self._process_sse_chunk(
                        decoder,
                        raw_chunk,
                        chunk_us,
                        telemetry,
                        schema_session=schema_session,
                    )
                except (SSEDecodeError, SSEFrameTooLargeError) as exc:
                    return self._abort_stream(request, proxy_resp, telemetry, str(exc))
                if diags and schema_session is not None:
                    return await self._abort_on_schema_violation(
                        request, proxy_resp, telemetry, schema_session, diags
                    )

                if recorded_chunks is not None:
                    offset_ms = max(
                        0.0, (chunk_us - telemetry.timing.request_start_us) / 1000.0
                    )
                    recorded_chunks.append(
                        CassetteChunk(
                            index=len(recorded_chunks),
                            offset_ms=offset_ms,
                            raw_sse=raw_chunk,
                        )
                    )

                await proxy_resp.write(raw_chunk)
                telemetry.bytes_out += len(raw_chunk)

            try:
                eof_diags = self._finalize_sse_decoder(
                    decoder, telemetry, schema_session=schema_session
                )
            except SSEDecodeError as exc:
                return self._abort_stream(request, proxy_resp, telemetry, str(exc))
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
