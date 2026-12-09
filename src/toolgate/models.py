"""Core domain models for ToolGate requests, responses, SSE frames, and policies."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


def _require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a mapping, got {type(value).__name__}")
    return value


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _optional_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string or None")
    return value


def _optional_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer or None")
    return value


def _optional_non_negative_int(value: Any, field_name: str) -> int | None:
    parsed = _optional_int(value, field_name)
    if parsed is not None and parsed < 0:
        raise ValueError(f"{field_name} must be >= 0, got {parsed}")
    return parsed


def _optional_float(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number or None")
    return float(value)


def _str_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{field_name} must be a sequence of strings")
    items: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            raise ValueError(f"{field_name}[{idx}] must be a string")
        items.append(item)
    return tuple(items)


def _validate_probability(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a float between 0.0 and 1.0")
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0, got {value}")


class ProxyMode(StrEnum):
    """Operating mode of the ToolGate proxy."""

    PASSTHROUGH = "passthrough"
    RECORD = "record"
    REPLAY = "replay"


class SchemaDiagnosticCode(StrEnum):
    """Structured diagnostic codes produced by incremental schema validation."""

    PREMATURE_TRUNCATION = "premature_truncation"
    SYNTAX_DIVERGENCE = "syntax_divergence"
    DEPTH_OVERFLOW = "depth_overflow"
    SCHEMA_MISMATCH = "schema_mismatch"
    UNKNOWN_TOOL = "unknown_tool"


class PolicyAction(StrEnum):
    """Outcome action returned by capability policy evaluation."""

    ALLOW = "allow"
    DENY = "deny"
    REDACT = "redact"
    TRIP_CIRCUIT = "trip_circuit"


class ChaosFaultType(StrEnum):
    """Fault classes supported by the seeded chaos injector."""

    RATE_LIMIT_429 = "rate_limit_429"
    MID_STREAM_DROP = "mid_stream_drop"
    CORRUPT_TOOL_ARGS = "corrupt_tool_args"
    LATENCY_SPIKE = "latency_spike"
    CANARY_INJECTION = "canary_injection"


@dataclass(frozen=True, slots=True)
class SSEEvent:
    """Single Server-Sent Events (`text/event-stream`) frame."""

    data: str
    event: str | None = None
    id: str | None = None
    retry: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.data, str):
            raise ValueError("SSEEvent.data must be a str")
        if self.event is not None and not isinstance(self.event, str):
            raise ValueError("SSEEvent.event must be a str or None")
        if self.id is not None and not isinstance(self.id, str):
            raise ValueError("SSEEvent.id must be a str or None")
        if self.retry is not None:
            if isinstance(self.retry, bool) or not isinstance(self.retry, int):
                raise ValueError("SSEEvent.retry must be an int or None")
            if self.retry < 0:
                raise ValueError(f"SSEEvent.retry must be >= 0, got {self.retry}")

    @property
    def is_done(self) -> bool:
        """Return True if this event carries the OpenAI stream terminator."""
        return self.data == "[DONE]"

    @property
    def event_type(self) -> str:
        """Effective WHATWG SSE event type (defaults to 'message')."""
        return self.event if self.event else "message"

    def parse_json(self) -> Any:
        """Decode the event data payload as JSON, rejecting `[DONE]` markers."""
        if self.is_done:
            raise ValueError("Cannot parse JSON from '[DONE]' termination frame")
        try:
            return json.loads(self.data)
        except json.JSONDecodeError as exc:
            raise ValueError(f"SSEEvent data is not valid JSON: {exc}") from exc

    @classmethod
    def done(cls, *, event: str | None = None, id: str | None = None) -> SSEEvent:
        """Construct an OpenAI `[DONE]` termination SSE frame."""
        return cls(data="[DONE]", event=event, id=id)

    @classmethod
    def from_json(
        cls,
        payload: Any,
        *,
        event: str | None = None,
        id: str | None = None,
        retry: int | None = None,
    ) -> SSEEvent:
        """Serialize a JSON-compatible payload into an SSE frame."""
        if isinstance(payload, ChatCompletionChunk):
            raw: Any = payload.to_dict()
        else:
            raw = payload
        return cls(
            data=json.dumps(raw, separators=(",", ":"), ensure_ascii=False),
            event=event,
            id=id,
            retry=retry,
        )


@dataclass(frozen=True, slots=True)
class ToolFunctionSpec:
    """Function declaration schema inside an OpenAI tool definition."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    strict: bool | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "ToolFunctionSpec.name")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolFunctionSpec:
        mapping = _require_mapping(data, "tool.function")
        raw_params = mapping.get("parameters")
        if raw_params is None:
            params: dict[str, Any] = {}
        else:
            params = dict(_require_mapping(raw_params, "tool.function.parameters"))
        strict = mapping.get("strict")
        if strict is not None and not isinstance(strict, bool):
            raise ValueError("tool.function.strict must be a bool or None")
        description = mapping.get("description", "")
        if not isinstance(description, str):
            raise ValueError("tool.function.description must be a str")
        return cls(
            name=_require_non_empty_str(mapping.get("name"), "tool.function.name"),
            description=description,
            parameters=params,
            strict=strict,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "parameters": dict(self.parameters),
        }
        if self.description:
            payload["description"] = self.description
        if self.strict is not None:
            payload["strict"] = self.strict
        return payload


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """OpenAI-compatible tool declaration."""

    function: ToolFunctionSpec
    type: str = "function"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolDefinition:
        mapping = _require_mapping(data, "tool")
        tool_type = mapping.get("type", "function")
        _require_non_empty_str(tool_type, "tool.type")
        func_raw = mapping.get("function")
        return cls(
            type=tool_type,
            function=ToolFunctionSpec.from_dict(_require_mapping(func_raw, "tool.function")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "function": self.function.to_dict()}


@dataclass(frozen=True, slots=True)
class ToolCallFunction:
    """Function name and serialized JSON arguments inside a tool call or delta."""

    name: str | None = None
    arguments: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCallFunction:
        mapping = _require_mapping(data, "tool_call.function")
        args_raw = mapping.get("arguments", "")
        if args_raw is None:
            args = ""
        elif isinstance(args_raw, str):
            args = args_raw
        else:
            raise ValueError("tool_call.function.arguments must be a string")
        return cls(
            name=_optional_str(mapping.get("name"), "tool_call.function.name"),
            arguments=args,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.name is not None:
            payload["name"] = self.name
        if self.arguments != "":
            payload["arguments"] = self.arguments
        return payload


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Tool invocation emitted in a completion message or streaming chunk delta."""

    id: str = ""
    function: ToolCallFunction = field(default_factory=ToolCallFunction)
    type: str = "function"
    index: int | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCall:
        mapping = _require_mapping(data, "tool_call")
        call_id = mapping.get("id", "")
        if not isinstance(call_id, str):
            raise ValueError("tool_call.id must be a string")
        call_type = mapping.get("type", "function")
        if call_type is not None and not isinstance(call_type, str):
            raise ValueError("tool_call.type must be a string")
        index = _optional_non_negative_int(mapping.get("index"), "tool_call.index")
        func_raw = mapping.get("function")
        function = (
            ToolCallFunction.from_dict(func_raw)
            if func_raw is not None
            else ToolCallFunction()
        )
        return cls(
            id=call_id,
            type=call_type or "function",
            function=function,
            index=index,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"function": self.function.to_dict()}
        if self.index is not None:
            payload["index"] = self.index
        if self.id:
            payload["id"] = self.id
        if self.type:
            payload["type"] = self.type
        return payload


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """Message in a chat completion request or response."""

    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN_KEYS = frozenset({"role", "content", "name", "tool_calls", "tool_call_id"})

    def __post_init__(self) -> None:
        _require_non_empty_str(self.role, "ChatMessage.role")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChatMessage:
        mapping = _require_mapping(data, "message")
        role = _require_non_empty_str(mapping.get("role"), "message.role")
        content = mapping.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise ValueError("message.content must be a str, list, or None")
        raw_tool_calls = mapping.get("tool_calls") or ()
        if isinstance(raw_tool_calls, (str, bytes)) or not isinstance(
            raw_tool_calls, Sequence
        ):
            raise ValueError("message.tool_calls must be a sequence")
        tool_calls = tuple(ToolCall.from_dict(item) for item in raw_tool_calls)
        extra = {k: v for k, v in mapping.items() if k not in cls._KNOWN_KEYS}
        return cls(
            role=role,
            content=list(content) if isinstance(content, list) else content,
            name=_optional_str(mapping.get("name"), "message.name"),
            tool_calls=tool_calls,
            tool_call_id=_optional_str(mapping.get("tool_call_id"), "message.tool_call_id"),
            extra=extra,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            payload["content"] = (
                list(self.content) if isinstance(self.content, list) else self.content
            )
        if self.name is not None:
            payload["name"] = self.name
        if self.tool_calls:
            payload["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        payload.update(self.extra)
        return payload


@dataclass(frozen=True, slots=True)
class ChatCompletionRequest:
    """OpenAI-compatible `/v1/chat/completions` request payload."""

    model: str
    messages: tuple[ChatMessage, ...]
    stream: bool = False
    tools: tuple[ToolDefinition, ...] = ()
    tool_choice: str | dict[str, Any] | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    seed: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN_KEYS = frozenset(
        {
            "model",
            "messages",
            "stream",
            "tools",
            "tool_choice",
            "temperature",
            "max_tokens",
            "seed",
        }
    )

    def __post_init__(self) -> None:
        _require_non_empty_str(self.model, "ChatCompletionRequest.model")
        if not self.messages:
            raise ValueError("ChatCompletionRequest.messages must not be empty")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChatCompletionRequest:
        mapping = _require_mapping(data, "request")
        model = _require_non_empty_str(mapping.get("model"), "request.model")
        raw_messages = mapping.get("messages")
        if (
            raw_messages is None
            or isinstance(raw_messages, (str, bytes))
            or not isinstance(raw_messages, Sequence)
            or len(raw_messages) == 0
        ):
            raise ValueError("request.messages must be a non-empty sequence")
        messages = tuple(ChatMessage.from_dict(item) for item in raw_messages)

        stream = mapping.get("stream", False)
        if not isinstance(stream, bool):
            raise ValueError("request.stream must be a bool")

        raw_tools = mapping.get("tools") or ()
        if isinstance(raw_tools, (str, bytes)) or not isinstance(raw_tools, Sequence):
            raise ValueError("request.tools must be a sequence")
        tools = tuple(ToolDefinition.from_dict(item) for item in raw_tools)

        tool_choice = mapping.get("tool_choice")
        if tool_choice is not None and not isinstance(tool_choice, (str, Mapping)):
            raise ValueError("request.tool_choice must be a str, mapping, or None")

        extra = {k: v for k, v in mapping.items() if k not in cls._KNOWN_KEYS}
        return cls(
            model=model,
            messages=messages,
            stream=stream,
            tools=tools,
            tool_choice=dict(tool_choice)
            if isinstance(tool_choice, Mapping)
            else tool_choice,
            temperature=_optional_float(mapping.get("temperature"), "request.temperature"),
            max_tokens=_optional_non_negative_int(
                mapping.get("max_tokens"), "request.max_tokens"
            ),
            seed=_optional_int(mapping.get("seed"), "request.seed"),
            extra=extra,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [msg.to_dict() for msg in self.messages],
            "stream": self.stream,
        }
        if self.tools:
            payload["tools"] = [tool.to_dict() for tool in self.tools]
        if self.tool_choice is not None:
            payload["tool_choice"] = (
                dict(self.tool_choice)
                if isinstance(self.tool_choice, Mapping)
                else self.tool_choice
            )
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if self.seed is not None:
            payload["seed"] = self.seed
        payload.update(self.extra)
        return payload


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Token accounting reported by an LLM upstream."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __post_init__(self) -> None:
        _optional_non_negative_int(self.prompt_tokens, "TokenUsage.prompt_tokens")
        _optional_non_negative_int(
            self.completion_tokens, "TokenUsage.completion_tokens"
        )
        _optional_non_negative_int(self.total_tokens, "TokenUsage.total_tokens")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TokenUsage:
        mapping = _require_mapping(data, "usage")
        prompt = _optional_non_negative_int(
            mapping.get("prompt_tokens", 0), "usage.prompt_tokens"
        )
        completion = _optional_non_negative_int(
            mapping.get("completion_tokens", 0), "usage.completion_tokens"
        )
        total = _optional_non_negative_int(
            mapping.get("total_tokens", (prompt or 0) + (completion or 0)),
            "usage.total_tokens",
        )
        return cls(
            prompt_tokens=prompt or 0,
            completion_tokens=completion or 0,
            total_tokens=total or 0,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(frozen=True, slots=True)
class ChatChoice:
    """Single choice in a non-streaming chat completion response."""

    index: int = 0
    message: ChatMessage | None = None
    finish_reason: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChatChoice:
        mapping = _require_mapping(data, "choice")
        idx = _optional_non_negative_int(mapping.get("index", 0), "choice.index")
        msg_raw = mapping.get("message")
        return cls(
            index=idx or 0,
            message=ChatMessage.from_dict(msg_raw) if msg_raw is not None else None,
            finish_reason=_optional_str(
                mapping.get("finish_reason"), "choice.finish_reason"
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "index": self.index,
            "finish_reason": self.finish_reason,
        }
        if self.message is not None:
            payload["message"] = self.message.to_dict()
        return payload


@dataclass(frozen=True, slots=True)
class ChatCompletionResponse:
    """Non-streaming OpenAI-compatible chat completion response."""

    id: str
    model: str
    choices: tuple[ChatChoice, ...]
    created: int = 0
    object: str = "chat.completion"
    usage: TokenUsage | None = None
    system_fingerprint: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChatCompletionResponse:
        mapping = _require_mapping(data, "response")
        raw_choices = mapping.get("choices") or ()
        if isinstance(raw_choices, (str, bytes)) or not isinstance(
            raw_choices, Sequence
        ):
            raise ValueError("response.choices must be a sequence")
        usage_raw = mapping.get("usage")
        return cls(
            id=_require_non_empty_str(mapping.get("id"), "response.id"),
            model=_require_non_empty_str(mapping.get("model"), "response.model"),
            choices=tuple(ChatChoice.from_dict(item) for item in raw_choices),
            created=_optional_non_negative_int(
                mapping.get("created", 0), "response.created"
            )
            or 0,
            object=_optional_str(mapping.get("object"), "response.object")
            or "chat.completion",
            usage=TokenUsage.from_dict(usage_raw) if usage_raw is not None else None,
            system_fingerprint=_optional_str(
                mapping.get("system_fingerprint"), "response.system_fingerprint"
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "object": self.object,
            "created": self.created,
            "model": self.model,
            "choices": [choice.to_dict() for choice in self.choices],
        }
        if self.usage is not None:
            payload["usage"] = self.usage.to_dict()
        if self.system_fingerprint is not None:
            payload["system_fingerprint"] = self.system_fingerprint
        return payload


@dataclass(frozen=True, slots=True)
class StreamChunkDelta:
    """Delta payload carried inside a streaming chat completion choice."""

    role: str | None = None
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN_KEYS = frozenset({"role", "content", "tool_calls"})

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StreamChunkDelta:
        mapping = _require_mapping(data, "delta")
        raw_tool_calls = mapping.get("tool_calls") or ()
        if isinstance(raw_tool_calls, (str, bytes)) or not isinstance(
            raw_tool_calls, Sequence
        ):
            raise ValueError("delta.tool_calls must be a sequence")
        extra = {k: v for k, v in mapping.items() if k not in cls._KNOWN_KEYS}
        return cls(
            role=_optional_str(mapping.get("role"), "delta.role"),
            content=_optional_str(mapping.get("content"), "delta.content"),
            tool_calls=tuple(ToolCall.from_dict(item) for item in raw_tool_calls),
            extra=extra,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.role is not None:
            payload["role"] = self.role
        if self.content is not None:
            payload["content"] = self.content
        if self.tool_calls:
            payload["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        payload.update(self.extra)
        return payload


@dataclass(frozen=True, slots=True)
class StreamChoice:
    """Single choice in a streaming SSE `chat.completion.chunk` payload."""

    index: int = 0
    delta: StreamChunkDelta = field(default_factory=StreamChunkDelta)
    finish_reason: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StreamChoice:
        mapping = _require_mapping(data, "chunk.choice")
        idx = _optional_non_negative_int(mapping.get("index", 0), "chunk.choice.index")
        delta_raw = mapping.get("delta")
        delta = (
            StreamChunkDelta.from_dict(delta_raw)
            if delta_raw is not None
            else StreamChunkDelta()
        )
        return cls(
            index=idx or 0,
            delta=delta,
            finish_reason=_optional_str(
                mapping.get("finish_reason"), "chunk.choice.finish_reason"
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "delta": self.delta.to_dict(),
            "finish_reason": self.finish_reason,
        }


@dataclass(frozen=True, slots=True)
class ChatCompletionChunk:
    """Streaming OpenAI-compatible `chat.completion.chunk` SSE payload."""

    id: str
    model: str
    choices: tuple[StreamChoice, ...] = ()
    created: int = 0
    object: str = "chat.completion.chunk"
    usage: TokenUsage | None = None
    system_fingerprint: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChatCompletionChunk:
        mapping = _require_mapping(data, "chunk")
        raw_choices = mapping.get("choices") or ()
        if isinstance(raw_choices, (str, bytes)) or not isinstance(
            raw_choices, Sequence
        ):
            raise ValueError("chunk.choices must be a sequence")
        usage_raw = mapping.get("usage")
        return cls(
            id=_require_non_empty_str(mapping.get("id"), "chunk.id"),
            model=_require_non_empty_str(mapping.get("model"), "chunk.model"),
            choices=tuple(StreamChoice.from_dict(item) for item in raw_choices),
            created=_optional_non_negative_int(
                mapping.get("created", 0), "chunk.created"
            )
            or 0,
            object=_optional_str(mapping.get("object"), "chunk.object")
            or "chat.completion.chunk",
            usage=TokenUsage.from_dict(usage_raw) if usage_raw is not None else None,
            system_fingerprint=_optional_str(
                mapping.get("system_fingerprint"), "chunk.system_fingerprint"
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "object": self.object,
            "created": self.created,
            "model": self.model,
            "choices": [choice.to_dict() for choice in self.choices],
        }
        if self.usage is not None:
            payload["usage"] = self.usage.to_dict()
        if self.system_fingerprint is not None:
            payload["system_fingerprint"] = self.system_fingerprint
        return payload


@dataclass(slots=True)
class TimingMetrics:
    """Microsecond-resolution TTFT and TPOT telemetry for a single stream."""

    request_start_us: int = 0
    first_token_us: int | None = None
    last_token_us: int | None = None
    chunk_count: int = 0

    def record_chunk(self, timestamp_us: int) -> None:
        """Record arrival of a response chunk at a monotonic microsecond timestamp."""
        if self.first_token_us is None:
            self.first_token_us = timestamp_us
        self.last_token_us = timestamp_us
        self.chunk_count += 1

    @property
    def ttft_ms(self) -> float | None:
        """Time to first token in milliseconds, or None if no chunk arrived."""
        if self.first_token_us is None:
            return None
        return (self.first_token_us - self.request_start_us) / 1000.0

    @property
    def tpot_ms(self) -> float | None:
        """Mean inter-chunk latency (time per output token/chunk) in milliseconds."""
        if (
            self.first_token_us is None
            or self.last_token_us is None
            or self.chunk_count <= 1
        ):
            return None
        return (self.last_token_us - self.first_token_us) / (
            1000.0 * (self.chunk_count - 1)
        )

    @property
    def total_ms(self) -> float | None:
        """Total elapsed stream duration in milliseconds."""
        if self.last_token_us is None:
            return None
        return (self.last_token_us - self.request_start_us) / 1000.0


@dataclass(frozen=True, slots=True)
class SchemaDiagnostic:
    """Structured diagnostic emitted by incremental or final schema validation."""

    code: SchemaDiagnosticCode
    message: str
    tool_name: str | None = None
    tool_call_id: str | None = None
    json_path: str = "$"
    offset: int | None = None
    expected: str | None = None
    actual: str | None = None


@dataclass(frozen=True, slots=True)
class SchemaValidationResult:
    """Aggregate validation status for a completed or interrupted tool call."""

    valid: bool
    tool_name: str
    tool_call_id: str | None = None
    diagnostics: tuple[SchemaDiagnostic, ...] = ()
    parsed_arguments: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class PathRule:
    """Filesystem sandbox policy for path arguments."""

    allowed_prefixes: tuple[str, ...] = ()
    deny_traversal: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PathRule:
        mapping = _require_mapping(data, "path_rules")
        deny_traversal = mapping.get("deny_traversal", True)
        if not isinstance(deny_traversal, bool):
            raise ValueError("path_rules.deny_traversal must be a bool")
        return cls(
            allowed_prefixes=_str_tuple(
                mapping.get("allowed_prefixes"), "path_rules.allowed_prefixes"
            ),
            deny_traversal=deny_traversal,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed_prefixes": list(self.allowed_prefixes),
            "deny_traversal": self.deny_traversal,
        }


@dataclass(frozen=True, slots=True)
class EgressRule:
    """Network egress sandbox policy for URL/domain arguments."""

    allowed_domains: tuple[str, ...] = ()
    blocked_domains: tuple[str, ...] = ()
    allow_private_ips: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EgressRule:
        mapping = _require_mapping(data, "egress_rules")
        allow_private = mapping.get("allow_private_ips", False)
        if not isinstance(allow_private, bool):
            raise ValueError("egress_rules.allow_private_ips must be a bool")
        return cls(
            allowed_domains=_str_tuple(
                mapping.get("allowed_domains"), "egress_rules.allowed_domains"
            ),
            blocked_domains=_str_tuple(
                mapping.get("blocked_domains"), "egress_rules.blocked_domains"
            ),
            allow_private_ips=allow_private,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed_domains": list(self.allowed_domains),
            "blocked_domains": list(self.blocked_domains),
            "allow_private_ips": self.allow_private_ips,
        }


@dataclass(frozen=True, slots=True)
class RedactionRule:
    """Regex rule used to mask secrets before cassette persistence."""

    name: str
    pattern: str
    replacement: str = "[REDACTED]"

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "RedactionRule.name")
        _require_non_empty_str(self.pattern, "RedactionRule.pattern")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RedactionRule:
        mapping = _require_mapping(data, "redaction_rule")
        replacement = mapping.get("replacement", "[REDACTED]")
        if not isinstance(replacement, str):
            raise ValueError("redaction_rule.replacement must be a string")
        return cls(
            name=_require_non_empty_str(mapping.get("name"), "redaction_rule.name"),
            pattern=_require_non_empty_str(
                mapping.get("pattern"), "redaction_rule.pattern"
            ),
            replacement=replacement,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "pattern": self.pattern,
            "replacement": self.replacement,
        }


@dataclass(frozen=True, slots=True)
class BudgetPolicy:
    """Per-session token, tool-call, and payload size limits."""

    max_prompt_tokens: int | None = None
    max_completion_tokens: int | None = None
    max_total_tokens: int | None = None
    max_tool_calls: int | None = None
    max_payload_bytes: int | None = None

    def __post_init__(self) -> None:
        _optional_non_negative_int(
            self.max_prompt_tokens, "BudgetPolicy.max_prompt_tokens"
        )
        _optional_non_negative_int(
            self.max_completion_tokens, "BudgetPolicy.max_completion_tokens"
        )
        _optional_non_negative_int(
            self.max_total_tokens, "BudgetPolicy.max_total_tokens"
        )
        _optional_non_negative_int(self.max_tool_calls, "BudgetPolicy.max_tool_calls")
        _optional_non_negative_int(
            self.max_payload_bytes, "BudgetPolicy.max_payload_bytes"
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BudgetPolicy:
        mapping = _require_mapping(data, "budget")
        return cls(
            max_prompt_tokens=_optional_non_negative_int(
                mapping.get("max_prompt_tokens"), "budget.max_prompt_tokens"
            ),
            max_completion_tokens=_optional_non_negative_int(
                mapping.get("max_completion_tokens"), "budget.max_completion_tokens"
            ),
            max_total_tokens=_optional_non_negative_int(
                mapping.get("max_total_tokens"), "budget.max_total_tokens"
            ),
            max_tool_calls=_optional_non_negative_int(
                mapping.get("max_tool_calls"), "budget.max_tool_calls"
            ),
            max_payload_bytes=_optional_non_negative_int(
                mapping.get("max_payload_bytes"), "budget.max_payload_bytes"
            ),
        )

    def to_dict(self) -> dict[str, int | None]:
        return {
            "max_prompt_tokens": self.max_prompt_tokens,
            "max_completion_tokens": self.max_completion_tokens,
            "max_total_tokens": self.max_total_tokens,
            "max_tool_calls": self.max_tool_calls,
            "max_payload_bytes": self.max_payload_bytes,
        }


@dataclass(frozen=True, slots=True)
class CapabilityPolicy:
    """Declarative capability manifest governing tool execution and redaction."""

    name: str = "default"
    allowed_tools: tuple[str, ...] = ()
    denied_tools: tuple[str, ...] = ()
    path_rules: PathRule = field(default_factory=PathRule)
    egress_rules: EgressRule = field(default_factory=EgressRule)
    redaction_rules: tuple[RedactionRule, ...] = ()
    budget: BudgetPolicy = field(default_factory=BudgetPolicy)
    max_json_depth: int = 32

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "CapabilityPolicy.name")
        if isinstance(self.max_json_depth, bool) or not isinstance(
            self.max_json_depth, int
        ):
            raise ValueError("CapabilityPolicy.max_json_depth must be an integer")
        if self.max_json_depth < 1:
            raise ValueError(
                f"CapabilityPolicy.max_json_depth must be >= 1, got {self.max_json_depth}"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CapabilityPolicy:
        mapping = _require_mapping(data, "policy")
        raw_redactions = mapping.get("redaction_rules") or ()
        if isinstance(raw_redactions, (str, bytes)) or not isinstance(
            raw_redactions, Sequence
        ):
            raise ValueError("policy.redaction_rules must be a sequence")
        redactions = tuple(RedactionRule.from_dict(item) for item in raw_redactions)
        path_raw = mapping.get("path_rules")
        egress_raw = mapping.get("egress_rules")
        budget_raw = mapping.get("budget")
        max_depth_raw = mapping.get("max_json_depth")
        resolved_max_depth = (
            32
            if max_depth_raw is None
            else _optional_int(max_depth_raw, "policy.max_json_depth")
        )
        assert resolved_max_depth is not None
        return cls(
            name=_require_non_empty_str(
                mapping.get("name", "default"), "policy.name"
            ),
            allowed_tools=_str_tuple(
                mapping.get("allowed_tools"), "policy.allowed_tools"
            ),
            denied_tools=_str_tuple(
                mapping.get("denied_tools"), "policy.denied_tools"
            ),
            path_rules=PathRule.from_dict(path_raw) if path_raw is not None else PathRule(),
            egress_rules=EgressRule.from_dict(egress_raw)
            if egress_raw is not None
            else EgressRule(),
            redaction_rules=redactions,
            budget=BudgetPolicy.from_dict(budget_raw)
            if budget_raw is not None
            else BudgetPolicy(),
            max_json_depth=resolved_max_depth,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "allowed_tools": list(self.allowed_tools),
            "denied_tools": list(self.denied_tools),
            "path_rules": self.path_rules.to_dict(),
            "egress_rules": self.egress_rules.to_dict(),
            "redaction_rules": [rule.to_dict() for rule in self.redaction_rules],
            "budget": self.budget.to_dict(),
            "max_json_depth": self.max_json_depth,
        }


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Audit decision returned when evaluating a request or tool call."""

    allowed: bool
    action: PolicyAction
    reason: str = ""
    rule: str | None = None
    redacted_fields: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CassetteChunk:
    """Recorded raw SSE chunk and its relative playback offset in milliseconds."""

    index: int
    offset_ms: float
    raw_sse: bytes

    def __post_init__(self) -> None:
        _optional_non_negative_int(self.index, "CassetteChunk.index")
        if self.offset_ms < 0:
            raise ValueError(
                f"CassetteChunk.offset_ms must be >= 0, got {self.offset_ms}"
            )
        if not isinstance(self.raw_sse, bytes):
            raise ValueError("CassetteChunk.raw_sse must be bytes")


@dataclass(frozen=True, slots=True)
class ChaosConfig:
    """Seeded fault-injection probabilities and spike parameters."""

    seed: int = 0
    enabled: bool = False
    rate_limit_prob: float = 0.0
    stream_drop_prob: float = 0.0
    corrupt_args_prob: float = 0.0
    latency_spike_prob: float = 0.0
    latency_spike_ms: float = 0.0
    canary_injection_prob: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("ChaosConfig.seed must be an integer")
        _validate_probability(self.rate_limit_prob, "ChaosConfig.rate_limit_prob")
        _validate_probability(self.stream_drop_prob, "ChaosConfig.stream_drop_prob")
        _validate_probability(self.corrupt_args_prob, "ChaosConfig.corrupt_args_prob")
        _validate_probability(
            self.latency_spike_prob, "ChaosConfig.latency_spike_prob"
        )
        _validate_probability(
            self.canary_injection_prob, "ChaosConfig.canary_injection_prob"
        )
        if isinstance(self.latency_spike_ms, bool) or not isinstance(
            self.latency_spike_ms, (int, float)
        ):
            raise ValueError("ChaosConfig.latency_spike_ms must be a number")
        if self.latency_spike_ms < 0:
            raise ValueError(
                f"ChaosConfig.latency_spike_ms must be >= 0, got {self.latency_spike_ms}"
            )
