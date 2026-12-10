"""Async aiohttp streaming reverse proxy with microsecond TTFT/TPOT timing hooks."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web
from multidict import CIMultiDict, CIMultiDictProxy

from toolgate.models import ChatCompletionRequest, ProxyMode, SSEEvent, TimingMetrics
from toolgate.sse_codec import SSEDecoder, SSEDecodeError, SSEFrameTooLargeError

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


def _filter_response_headers(
    headers: CIMultiDictProxy[str],
    *,
    request_id: str,
    mode: ProxyMode,
    expose_proxy_headers: bool,
    strip_content_length: bool,
) -> CIMultiDict[str]:
    skip = _HOP_BY_HOP_HEADERS | _extract_connection_tokens(headers) | {"content-encoding"}
    if strip_content_length:
        skip = skip | {"content-length"}
    filtered: CIMultiDict[str] = CIMultiDict()
    for name, value in headers.items():
        if name.lower() in skip:
            continue
        filtered.add(name, value)
    if expose_proxy_headers:
        filtered["X-ToolGate-Request-Id"] = request_id
        filtered["X-ToolGate-Mode"] = mode.value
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
) -> web.Response:
    headers: dict[str, str] = {}
    if expose_proxy_headers and request_id is not None:
        headers["X-ToolGate-Request-Id"] = request_id
    if expose_proxy_headers and mode is not None:
        headers["X-ToolGate-Mode"] = mode.value
    return web.json_response(
        {"error": {"message": message, "type": error_type, "code": code}},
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

    upstream_url: str
    host: str = "127.0.0.1"
    port: int = 0
    mode: ProxyMode = ProxyMode.PASSTHROUGH
    connect_timeout_s: float = 10.0
    read_timeout_s: float | None = 300.0
    total_timeout_s: float | None = None
    max_frame_bytes: int | None = 16 * 1024 * 1024
    max_telemetry_history: int = 1000
    expose_proxy_headers: bool = True

    def __post_init__(self) -> None:
        normalized_url = _validate_upstream_url(self.upstream_url)
        object.__setattr__(self, "upstream_url", normalized_url)
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("ProxyConfig.host must be a non-empty string")
        if isinstance(self.port, bool) or not (0 <= self.port <= 65535):
            raise ValueError(f"ProxyConfig.port must be 0..65535, got {self.port}")
        if not isinstance(self.mode, ProxyMode):
            raise ValueError("ProxyConfig.mode must be a ProxyMode")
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
        }


@dataclass(frozen=True, slots=True)
class TimingHooks:
    """Sync or async callbacks invoked at microsecond-timed proxy milestones."""

    on_request_start: Callable[[StreamTelemetry], Any] | None = None
    on_upstream_headers: Callable[[StreamTelemetry, int], Any] | None = None
    on_first_token: Callable[[StreamTelemetry, SSEEvent, int], Any] | None = None
    on_chunk: Callable[[StreamTelemetry, SSEEvent, int], Any] | None = None
    on_complete: Callable[[StreamTelemetry], Any] | None = None


class ToolGateProxy:
    """Async aiohttp reverse proxy with streaming SSE passthrough and telemetry hooks."""

    def __init__(
        self,
        config: ProxyConfig,
        *,
        hooks: TimingHooks | None = None,
    ) -> None:
        self.config = config
        self.hooks = hooks or TimingHooks()
        self._app = self._build_app()
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._bound_port: int | None = None
        self._client_session: aiohttp.ClientSession | None = None
        self._telemetry_history: deque[StreamTelemetry] = deque()
        self._telemetry_by_id: dict[str, StreamTelemetry] = {}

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
        self._ensure_client_session()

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
        session = self._ensure_client_session()
        request_id = f"tg-{uuid.uuid4().hex[:16]}"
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

        if self.config.mode != ProxyMode.PASSTHROUGH:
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
        await _invoke_hook(self.hooks.on_request_start, telemetry)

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
                if is_sse:
                    proxy_resp = await self._stream_upstream_sse(
                        request, upstream_resp, telemetry
                    )
                    await self._finalize_telemetry(telemetry)
                    return proxy_resp

                body = await upstream_resp.read()
                telemetry.bytes_out = len(body)
                telemetry.stream_end_us = _now_us()
                resp_headers = _filter_response_headers(
                    upstream_resp.headers,
                    request_id=request_id,
                    mode=self.config.mode,
                    expose_proxy_headers=self.config.expose_proxy_headers,
                    strip_content_length=True,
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

    async def _stream_upstream_sse(
        self,
        request: web.Request,
        upstream_resp: aiohttp.ClientResponse,
        telemetry: StreamTelemetry,
    ) -> web.StreamResponse:
        resp_headers = _filter_response_headers(
            upstream_resp.headers,
            request_id=telemetry.request_id,
            mode=self.config.mode,
            expose_proxy_headers=self.config.expose_proxy_headers,
            strip_content_length=True,
        )
        proxy_resp = web.StreamResponse(
            status=upstream_resp.status,
            reason=upstream_resp.reason,
            headers=resp_headers,
        )
        await proxy_resp.prepare(request)

        decoder = SSEDecoder(max_frame_bytes=self.config.max_frame_bytes)
        try:
            async for raw_chunk in upstream_resp.content.iter_any():
                if not raw_chunk:
                    continue
                chunk_us = _now_us()
                try:
                    events = decoder.feed(raw_chunk)
                except (SSEDecodeError, SSEFrameTooLargeError) as exc:
                    return self._abort_stream(request, proxy_resp, telemetry, str(exc))

                for event in events:
                    telemetry.sse_event_count += 1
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

                await proxy_resp.write(raw_chunk)
                telemetry.bytes_out += len(raw_chunk)

            try:
                trailing = decoder.finish()
            except SSEDecodeError as exc:
                return self._abort_stream(request, proxy_resp, telemetry, str(exc))

            for event in trailing:
                telemetry.sse_event_count += 1
                if event.is_done:
                    telemetry.done_received = True

            telemetry.incomplete_frame = decoder.has_incomplete_frame
            telemetry.stream_end_us = _now_us()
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
