"""Deterministic in-process async OpenAI-compatible mock upstream server."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from aiohttp import web

from toolgate.models import (
    ChatChoice,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    StreamChoice,
    StreamChunkDelta,
    TokenUsage,
    ToolCall,
    ToolCallFunction,
    ToolDefinition,
)
from toolgate.sse_codec import SSECodec

_DEFAULT_MODELS: tuple[str, ...] = ("gpt-4o-mini", "gpt-4o", "gpt-4.1-mini")


@dataclass(frozen=True, slots=True)
class RecordedRequest:
    """Captured HTTP request received by :class:`MockUpstreamServer`."""

    method: str
    path: str
    query_string: str
    headers: dict[str, str]
    body: bytes
    json_body: Any | None
    received_at_us: int


@dataclass(frozen=True, slots=True)
class MockResponseSpec:
    """Declarative response blueprint for :class:`MockUpstreamServer`."""

    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None
    usage: TokenUsage | None = None
    chunks: tuple[ChatCompletionChunk, ...] | None = None
    raw_sse_chunks: tuple[bytes, ...] | None = None
    json_body: dict[str, Any] | None = None
    ttft_delay_ms: float | None = None
    chunk_delay_ms: float | None = None
    tail_delay_ms: float | None = None
    chunk_size: int | None = None
    include_done: bool = True
    drop_after_chunks: int | None = None
    force_close_on_drop: bool = False

    def __post_init__(self) -> None:
        if self.status < 100 or self.status > 599:
            raise ValueError(f"MockResponseSpec.status must be 100..599, got {self.status}")
        if self.ttft_delay_ms is not None and self.ttft_delay_ms < 0:
            raise ValueError("MockResponseSpec.ttft_delay_ms must be >= 0")
        if self.chunk_delay_ms is not None and self.chunk_delay_ms < 0:
            raise ValueError("MockResponseSpec.chunk_delay_ms must be >= 0")
        if self.tail_delay_ms is not None and self.tail_delay_ms < 0:
            raise ValueError("MockResponseSpec.tail_delay_ms must be >= 0")
        if self.chunk_size is not None and self.chunk_size < 1:
            raise ValueError("MockResponseSpec.chunk_size must be >= 1")
        if self.drop_after_chunks is not None and self.drop_after_chunks < 0:
            raise ValueError("MockResponseSpec.drop_after_chunks must be >= 0")


@dataclass(frozen=True, slots=True)
class MockUpstreamConfig:
    """Configuration for :class:`MockUpstreamServer`."""

    host: str = "127.0.0.1"
    port: int = 0
    ttft_delay_ms: float = 0.0
    chunk_delay_ms: float = 0.0
    chunk_size: int = 8
    line_ending: str = "\n"
    created_timestamp: int = 1700000000
    system_fingerprint: str = "fp_toolgate_mock"

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ValueError("MockUpstreamConfig.host must be a non-empty string")
        if isinstance(self.port, bool) or not (0 <= self.port <= 65535):
            raise ValueError(f"MockUpstreamConfig.port must be 0..65535, got {self.port}")
        if self.ttft_delay_ms < 0:
            raise ValueError("MockUpstreamConfig.ttft_delay_ms must be >= 0")
        if self.chunk_delay_ms < 0:
            raise ValueError("MockUpstreamConfig.chunk_delay_ms must be >= 0")
        if self.chunk_size < 1:
            raise ValueError("MockUpstreamConfig.chunk_size must be >= 1")


ResponseFactory = Callable[
    [ChatCompletionRequest, web.Request],
    MockResponseSpec | Awaitable[MockResponseSpec],
]


def _extract_message_text(message: ChatMessage) -> str:
    """Extract deterministic plain text from a message's string or block content."""
    if isinstance(message.content, str):
        return message.content
    if isinstance(message.content, list):
        parts: list[str] = []
        for item in message.content:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return " ".join(parts)
    return ""


def _synthesize_schema_value(name: str, prop: Mapping[str, Any], seed_hex: str) -> Any:
    """Synthesize a deterministic JSON value satisfying basic JSON Schema constraints."""
    if "const" in prop:
        return prop["const"]
    if isinstance(prop.get("enum"), Sequence) and not isinstance(
        prop["enum"], (str, bytes)
    ):
        enum_values = prop["enum"]
        if enum_values:
            return enum_values[0]
    if "default" in prop:
        return prop["default"]

    raw_type = prop.get("type", "string")
    if isinstance(raw_type, Sequence) and not isinstance(raw_type, str):
        candidates = [t for t in raw_type if t != "null"]
        json_type = candidates[0] if candidates else "string"
    else:
        json_type = raw_type

    if json_type == "string":
        lowered = name.lower()
        if "path" in lowered or "file" in lowered:
            return "/workspace/sample.txt"
        if "url" in lowered or "uri" in lowered:
            return "https://example.com"
        return f"{name}-{seed_hex[:6]}"
    if json_type == "integer":
        minimum = prop.get("minimum", 1)
        val = int(minimum) if isinstance(minimum, (int, float)) else 1
        maximum = prop.get("maximum")
        if isinstance(maximum, (int, float)) and val > maximum:
            val = int(maximum)
        return val
    if json_type == "number":
        minimum = prop.get("minimum", 1.0)
        val_f = float(minimum) if isinstance(minimum, (int, float)) else 1.0
        maximum = prop.get("maximum")
        if isinstance(maximum, (int, float)) and val_f > maximum:
            val_f = float(maximum)
        return val_f
    if json_type == "boolean":
        return True
    if json_type == "array":
        min_items = prop.get("minItems", 0)
        items_schema = prop.get("items")
        if isinstance(min_items, int) and min_items > 0 and isinstance(items_schema, Mapping):
            return [
                _synthesize_schema_value(f"{name}_item", items_schema, seed_hex)
                for _ in range(min_items)
            ]
        return []
    if json_type == "object":
        nested_props = prop.get("properties")
        if isinstance(nested_props, Mapping):
            return {
                str(k): _synthesize_schema_value(str(k), v, seed_hex)
                for k, v in nested_props.items()
                if isinstance(v, Mapping)
            }
        return {}
    return f"{name}-{seed_hex[:6]}"


def _synthesize_tool_arguments(tool: ToolDefinition, seed_hex: str) -> str:
    """Build deterministic JSON arguments matching a tool's parameter schema."""
    params = tool.function.parameters
    props = params.get("properties")
    if not isinstance(props, Mapping) or not props:
        return "{}"
    args = {
        str(prop_name): _synthesize_schema_value(str(prop_name), prop_schema, seed_hex)
        for prop_name, prop_schema in props.items()
        if isinstance(prop_schema, Mapping)
    }
    return json.dumps(args, separators=(",", ":"), ensure_ascii=False)


def _select_tool(
    request: ChatCompletionRequest, prompt_text: str
) -> tuple[ToolDefinition | None, MockResponseSpec | None]:
    """Choose a deterministic tool from request declarations or return an error spec."""
    if not request.tools or request.tool_choice == "none":
        return None, None

    if isinstance(request.tool_choice, Mapping):
        func = request.tool_choice.get("function")
        target_name = func.get("name") if isinstance(func, Mapping) else None
        if isinstance(target_name, str):
            for tool in request.tools:
                if tool.function.name == target_name:
                    return tool, None
            return None, MockResponseSpec(
                status=400,
                json_body={
                    "error": {
                        "message": f"Unknown tool '{target_name}' in tool_choice",
                        "type": "invalid_request_error",
                        "code": "unknown_tool",
                    }
                },
            )

    if request.messages[-1].role == "tool":
        return None, None

    lowered_prompt = prompt_text.lower()
    for tool in request.tools:
        if tool.function.name.lower() in lowered_prompt:
            return tool, None
    return request.tools[0], None


def _slice_text(text: str, chunk_size: int) -> list[str]:
    """Split text into fixed-size deterministic slices."""
    if not text:
        return []
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _openai_error(
    message: str, *, status: int = 400, error_type: str = "invalid_request_error", code: str = "invalid_request"
) -> web.Response:
    return web.json_response(
        {"error": {"message": message, "type": error_type, "code": code}},
        status=status,
    )


class MockUpstreamServer:
    """Deterministic in-process async OpenAI-style HTTP upstream server."""

    def __init__(
        self,
        config: MockUpstreamConfig | None = None,
        *,
        response_factory: ResponseFactory | None = None,
    ) -> None:
        self.config = config or MockUpstreamConfig()
        self._response_factory = response_factory
        self._queued_responses: deque[MockResponseSpec] = deque()
        self._requests: list[RecordedRequest] = []
        self._codec = SSECodec(line_ending=self.config.line_ending)
        self._app = self._build_app()
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._bound_port: int | None = None

    @property
    def host(self) -> str:
        return self.config.host

    @property
    def port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("MockUpstreamServer is not running; call start() first")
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
    def requests(self) -> list[RecordedRequest]:
        """Return a shallow copy of captured requests in arrival order."""
        return list(self._requests)

    def clear_requests(self) -> None:
        """Clear recorded request history."""
        self._requests.clear()

    def enqueue_response(self, spec: MockResponseSpec) -> None:
        """Queue a scripted :class:`MockResponseSpec` for the next completion request."""
        self._queued_responses.append(spec)

    def enqueue_responses(self, *specs: MockResponseSpec) -> None:
        """Queue multiple scripted responses in FIFO order."""
        self._queued_responses.extend(specs)

    def clear_responses(self) -> None:
        """Remove all queued scripted responses."""
        self._queued_responses.clear()

    def set_response_factory(self, factory: ResponseFactory | None) -> None:
        """Install or replace the dynamic response factory for completion requests."""
        self._response_factory = factory

    async def start(self) -> None:
        """Start listening on the configured host and port."""
        if self.is_running:
            return
        runner = web.AppRunner(self._app, access_log=None)
        await runner.setup()
        try:
            site = web.TCPSite(runner, self.config.host, self.config.port)
            await site.start()
            addresses = runner.addresses
            if not addresses:
                raise RuntimeError("MockUpstreamServer failed to bind a listening socket")
            self._runner = runner
            self._site = site
            self._bound_port = int(addresses[0][1])
        except Exception:
            await runner.cleanup()
            raise

    async def stop(self) -> None:
        """Stop the HTTP server and release listening sockets."""
        runner = self._runner
        self._runner = None
        self._site = None
        self._bound_port = None
        if runner is not None:
            await runner.cleanup()

    async def __aenter__(self) -> MockUpstreamServer:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.stop()

    def _build_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/health", self._handle_health)
        app.router.add_get("/v1/models", self._handle_models)
        app.router.add_post("/v1/chat/completions", self._handle_chat_completions)
        return app

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "service": "toolgate-mock-upstream"})

    async def _handle_models(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {"id": model_id, "object": "model", "owned_by": "toolgate-mock"}
                    for model_id in _DEFAULT_MODELS
                ],
            }
        )

    def _record_request(
        self, request: web.Request, body: bytes, json_body: Any | None
    ) -> None:
        self._requests.append(
            RecordedRequest(
                method=request.method,
                path=request.path,
                query_string=request.query_string,
                headers=dict(request.headers),
                body=body,
                json_body=json_body,
                received_at_us=time.monotonic_ns() // 1000,
            )
        )

    def _request_digest(self, chat_req: ChatCompletionRequest) -> str:
        canonical = json.dumps(
            chat_req.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def build_default_spec(self, chat_req: ChatCompletionRequest) -> MockResponseSpec:
        """Synthesize a deterministic :class:`MockResponseSpec` from a request."""
        digest = self._request_digest(chat_req)
        last_text = _extract_message_text(chat_req.messages[-1])
        selected_tool, error_spec = _select_tool(chat_req, last_text)
        if error_spec is not None:
            return error_spec

        prompt_tokens = max(
            1, sum(len(_extract_message_text(msg)) for msg in chat_req.messages) // 4 + 4
        )
        if selected_tool is not None:
            args_json = _synthesize_tool_arguments(selected_tool, digest)
            tool_call = ToolCall(
                id=f"call_{digest[:12]}",
                type="function",
                index=0,
                function=ToolCallFunction(
                    name=selected_tool.function.name, arguments=args_json
                ),
            )
            completion_tokens = max(1, len(args_json) // 4)
            return MockResponseSpec(
                tool_calls=(tool_call,),
                finish_reason="tool_calls",
                usage=TokenUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                ),
            )

        content = f"Echo[{chat_req.model}:{digest[:8]}]: {last_text}"
        completion_tokens = max(1, len(content) // 4)
        return MockResponseSpec(
            content=content,
            finish_reason="stop",
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    def build_completion_response(
        self, chat_req: ChatCompletionRequest, spec: MockResponseSpec
    ) -> ChatCompletionResponse:
        """Build a non-streaming :class:`ChatCompletionResponse` from a spec."""
        digest = self._request_digest(chat_req)
        finish_reason = spec.finish_reason or (
            "tool_calls" if spec.tool_calls else "stop"
        )
        message = ChatMessage(
            role="assistant",
            content=None if spec.tool_calls and spec.content is None else (spec.content or ""),
            tool_calls=spec.tool_calls,
        )
        return ChatCompletionResponse(
            id=f"chatcmpl-{digest[:16]}",
            model=chat_req.model,
            created=self.config.created_timestamp,
            choices=(ChatChoice(index=0, message=message, finish_reason=finish_reason),),
            usage=spec.usage,
            system_fingerprint=self.config.system_fingerprint,
        )

    def _make_chunk(
        self,
        *,
        cmpl_id: str,
        model: str,
        delta: StreamChunkDelta = StreamChunkDelta(),
        finish_reason: str | None = None,
        choices_empty: bool = False,
        usage: TokenUsage | None = None,
    ) -> ChatCompletionChunk:
        choices: tuple[StreamChoice, ...] = (
            ()
            if choices_empty
            else (StreamChoice(index=0, delta=delta, finish_reason=finish_reason),)
        )
        return ChatCompletionChunk(
            id=cmpl_id,
            model=model,
            created=self.config.created_timestamp,
            system_fingerprint=self.config.system_fingerprint,
            choices=choices,
            usage=usage,
        )

    def _build_tool_call_chunks(
        self,
        *,
        cmpl_id: str,
        model: str,
        digest: str,
        tool_calls: tuple[ToolCall, ...],
        chunk_size: int,
    ) -> list[ChatCompletionChunk]:
        chunks: list[ChatCompletionChunk] = []
        for tc_idx, tc in enumerate(tool_calls):
            resolved_idx = tc.index if tc.index is not None else tc_idx
            chunks.append(
                self._make_chunk(
                    cmpl_id=cmpl_id,
                    model=model,
                    delta=StreamChunkDelta(
                        role="assistant" if tc_idx == 0 else None,
                        tool_calls=(
                            ToolCall(
                                index=resolved_idx,
                                id=tc.id or f"call_{digest[:12]}_{tc_idx}",
                                type=tc.type or "function",
                                function=ToolCallFunction(
                                    name=tc.function.name, arguments=""
                                ),
                            ),
                        ),
                    ),
                )
            )
            for arg_slice in _slice_text(tc.function.arguments, chunk_size):
                chunks.append(
                    self._make_chunk(
                        cmpl_id=cmpl_id,
                        model=model,
                        delta=StreamChunkDelta(
                            tool_calls=(
                                ToolCall(
                                    index=resolved_idx,
                                    id="",
                                    type="",
                                    function=ToolCallFunction(
                                        name=None, arguments=arg_slice
                                    ),
                                ),
                            )
                        ),
                    )
                )
        return chunks

    def _build_text_chunks(
        self,
        *,
        cmpl_id: str,
        model: str,
        content: str,
        chunk_size: int,
    ) -> list[ChatCompletionChunk]:
        chunks = [
            self._make_chunk(
                cmpl_id=cmpl_id,
                model=model,
                delta=StreamChunkDelta(role="assistant", content=""),
            )
        ]
        for piece in _slice_text(content, chunk_size):
            chunks.append(
                self._make_chunk(
                    cmpl_id=cmpl_id,
                    model=model,
                    delta=StreamChunkDelta(content=piece),
                )
            )
        return chunks

    def build_stream_frames(
        self, chat_req: ChatCompletionRequest, spec: MockResponseSpec
    ) -> list[bytes]:
        """Materialize deterministic wire SSE byte chunks for a streaming request."""
        if spec.raw_sse_chunks is not None:
            return list(spec.raw_sse_chunks)

        if spec.chunks is not None:
            frames = [self._codec.encode_json(chunk) for chunk in spec.chunks]
            if spec.include_done:
                frames.append(self._codec.encode_done())
            return frames

        digest = self._request_digest(chat_req)
        cmpl_id = f"chatcmpl-{digest[:16]}"
        chunk_size = spec.chunk_size or self.config.chunk_size

        if spec.tool_calls:
            finish_reason = spec.finish_reason or "tool_calls"
            chunks = self._build_tool_call_chunks(
                cmpl_id=cmpl_id,
                model=chat_req.model,
                digest=digest,
                tool_calls=spec.tool_calls,
                chunk_size=chunk_size,
            )
        else:
            finish_reason = spec.finish_reason or "stop"
            chunks = self._build_text_chunks(
                cmpl_id=cmpl_id,
                model=chat_req.model,
                content=spec.content or "",
                chunk_size=chunk_size,
            )

        chunks.append(
            self._make_chunk(
                cmpl_id=cmpl_id, model=chat_req.model, finish_reason=finish_reason
            )
        )

        stream_options = chat_req.extra.get("stream_options")
        include_usage = isinstance(stream_options, Mapping) and bool(
            stream_options.get("include_usage", False)
        )
        if include_usage and spec.usage is not None:
            chunks.append(
                self._make_chunk(
                    cmpl_id=cmpl_id,
                    model=chat_req.model,
                    choices_empty=True,
                    usage=spec.usage,
                )
            )

        frames = [self._codec.encode_json(chunk) for chunk in chunks]
        if spec.include_done:
            frames.append(self._codec.encode_done())
        return frames

    async def _resolve_spec(
        self, chat_req: ChatCompletionRequest, request: web.Request
    ) -> MockResponseSpec:
        if self._queued_responses:
            return self._queued_responses.popleft()
        if self._response_factory is not None:
            produced = self._response_factory(chat_req, request)
            if inspect.isawaitable(produced):
                return await produced
            return produced
        return self.build_default_spec(chat_req)

    async def _handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        raw_body = await request.read()
        try:
            parsed_json = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._record_request(request, raw_body, None)
            return _openai_error(f"Invalid JSON payload: {exc}", code="invalid_json")

        self._record_request(request, raw_body, parsed_json)
        try:
            chat_req = ChatCompletionRequest.from_dict(parsed_json)
        except ValueError as exc:
            return _openai_error(str(exc), code="invalid_request")

        spec = await self._resolve_spec(chat_req, request)
        ttft_delay_ms = (
            spec.ttft_delay_ms
            if spec.ttft_delay_ms is not None
            else self.config.ttft_delay_ms
        )
        chunk_delay_ms = (
            spec.chunk_delay_ms
            if spec.chunk_delay_ms is not None
            else self.config.chunk_delay_ms
        )
        tail_delay_ms = spec.tail_delay_ms or 0.0

        if spec.status >= 400:
            if ttft_delay_ms > 0:
                await asyncio.sleep(ttft_delay_ms / 1000.0)
            error_payload = spec.json_body or {
                "error": {
                    "message": f"Mock upstream error ({spec.status})",
                    "type": "upstream_error",
                    "code": f"http_{spec.status}",
                }
            }
            return web.json_response(
                error_payload, status=spec.status, headers=spec.headers
            )

        if not chat_req.stream:
            total_delay_ms = (ttft_delay_ms or 0.0) + tail_delay_ms
            if total_delay_ms > 0:
                await asyncio.sleep(total_delay_ms / 1000.0)
            body = spec.json_body or self.build_completion_response(chat_req, spec).to_dict()
            return web.json_response(body, status=spec.status, headers=spec.headers)

        frames = self.build_stream_frames(chat_req, spec)
        headers = {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            **spec.headers,
        }
        stream_resp = web.StreamResponse(status=spec.status, headers=headers)
        await stream_resp.prepare(request)

        if ttft_delay_ms > 0:
            await asyncio.sleep(ttft_delay_ms / 1000.0)

        tail_target_idx = (
            len(frames) - 2
            if spec.include_done and len(frames) >= 2
            else max(0, len(frames) - 1)
        )
        sent = 0
        try:
            for idx, frame in enumerate(frames):
                if spec.drop_after_chunks is not None and sent >= spec.drop_after_chunks:
                    if spec.force_close_on_drop:
                        stream_resp.force_close()
                        if request.transport is not None:
                            request.transport.close()
                        return stream_resp
                    break
                if idx > 0 and chunk_delay_ms > 0:
                    await asyncio.sleep(chunk_delay_ms / 1000.0)
                if idx == tail_target_idx and tail_delay_ms > 0:
                    await asyncio.sleep(tail_delay_ms / 1000.0)
                await stream_resp.write(frame)
                sent += 1

            if (
                spec.drop_after_chunks is not None
                and sent >= spec.drop_after_chunks
                and spec.force_close_on_drop
            ):
                stream_resp.force_close()
                if request.transport is not None:
                    request.transport.close()
                return stream_resp

            await stream_resp.write_eof()
        except ConnectionResetError:
            return stream_resp
        return stream_resp
