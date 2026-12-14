"""Content-addressed SQLite WAL cassette recorder and offline replay store."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from toolgate.models import (
    CassetteChunk,
    ChatCompletionRequest,
    ChatMessage,
    SSEEvent,
    ToolCall,
    ToolDefinition,
)
from toolgate.sse_codec import iter_sse_events

_SCHEMA_VERSION = 1

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cassette_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cassettes (
    cassette_key TEXT PRIMARY KEY,
    request_json TEXT NOT NULL,
    model TEXT,
    is_stream INTEGER NOT NULL CHECK (is_stream IN (0, 1)),
    status_code INTEGER NOT NULL,
    content_type TEXT NOT NULL,
    headers_json TEXT NOT NULL,
    body BLOB NOT NULL DEFAULT X'',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    total_bytes INTEGER NOT NULL DEFAULT 0,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    complete INTEGER NOT NULL DEFAULT 1 CHECK (complete IN (0, 1)),
    created_at_utc TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS cassette_chunks (
    cassette_key TEXT NOT NULL REFERENCES cassettes(cassette_key) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    offset_ms REAL NOT NULL CHECK (offset_ms >= 0.0),
    raw_sse BLOB NOT NULL,
    PRIMARY KEY (cassette_key, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_cassettes_created_at
    ON cassettes (created_at_utc DESC);
CREATE INDEX IF NOT EXISTS idx_cassettes_model
    ON cassettes (model);
"""


class CassetteError(Exception):
    """Base exception for cassette store errors."""


class CassetteMissError(CassetteError):
    """Raised when a cassette key is missing during strict offline replay."""

    def __init__(self, cassette_key: str, message: str | None = None) -> None:
        self.cassette_key = cassette_key
        detail = message or f"Cassette miss for key '{cassette_key}'"
        super().__init__(detail)


class CassetteCorruptionError(CassetteError):
    """Raised when stored SQLite cassette rows fail structural integrity checks."""


@dataclass(frozen=True, slots=True)
class CassetteRecord:
    """Full recorded LLM response (streaming chunk deltas or non-streaming body)."""

    cassette_key: str
    request_json: str
    model: str | None
    is_stream: bool
    status_code: int
    content_type: str
    headers: tuple[tuple[str, str], ...] = ()
    body: bytes = b""
    chunks: tuple[CassetteChunk, ...] = ()
    duration_ms: float = 0.0
    complete: bool = True
    created_at_utc: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_bytes(self) -> int:
        """Total raw payload bytes across all chunks or non-streaming body."""
        if self.is_stream:
            return sum(len(chunk.raw_sse) for chunk in self.chunks)
        return len(self.body)

    def raw_stream_bytes(self) -> bytes:
        """Concatenate all recorded SSE chunks into exact wire bytes."""
        return b"".join(chunk.raw_sse for chunk in self.chunks)

    def events(self, *, max_frame_bytes: int | None = None) -> list[SSEEvent]:
        """Decode recorded SSE chunks into :class:`SSEEvent` objects."""
        if not self.is_stream:
            raise CassetteError("Cannot decode SSE events from a non-streaming cassette")
        return list(
            iter_sse_events(
                (chunk.raw_sse for chunk in self.chunks),
                max_frame_bytes=max_frame_bytes,
            )
        )

    def headers_dict(self) -> dict[str, str]:
        """Return stored response headers as a dictionary."""
        return dict(self.headers)


@dataclass(frozen=True, slots=True)
class CassetteSummary:
    """Lightweight metadata view of a stored cassette without response BLOBs."""

    cassette_key: str
    model: str | None
    is_stream: bool
    status_code: int
    chunk_count: int
    total_bytes: int
    duration_ms: float
    complete: bool
    created_at_utc: str


def _sort_json_preserving_nulls(value: Any) -> Any:
    """Recursively sort mapping keys while keeping explicit ``None`` values intact."""
    if isinstance(value, Mapping):
        return {
            str(k): _sort_json_preserving_nulls(value[k])
            for k in sorted(value.keys(), key=str)
        }
    if isinstance(value, (list, tuple)):
        return [_sort_json_preserving_nulls(item) for item in value]
    return value


def _canonicalize_tool_arguments(raw_args: str) -> str:
    """Canonicalize valid JSON object/array tool argument strings deterministically."""
    if not raw_args:
        return ""
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError:
        return raw_args
    if isinstance(parsed, (dict, list)):
        return json.dumps(
            _sort_json_preserving_nulls(parsed),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    return raw_args


def _normalize_tool_call(raw_call: ToolCall | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(raw_call, ToolCall):
        call_map = raw_call.to_dict()
    elif isinstance(raw_call, Mapping):
        call_map = dict(raw_call)
    else:
        raise TypeError(f"tool_call must be a mapping or ToolCall, got {type(raw_call).__name__}")

    out: dict[str, Any] = {}
    call_type = call_map.get("type")
    out["type"] = call_type if isinstance(call_type, str) and call_type else "function"

    call_id = call_map.get("id")
    if isinstance(call_id, str) and call_id:
        out["id"] = call_id

    if call_map.get("index") is not None:
        out["index"] = call_map["index"]

    func_raw = call_map.get("function")
    if isinstance(func_raw, Mapping):
        func_out: dict[str, Any] = {}
        if func_raw.get("name") is not None:
            func_out["name"] = func_raw["name"]
        args = func_raw.get("arguments")
        if isinstance(args, str) and args != "":
            func_out["arguments"] = _canonicalize_tool_arguments(args)
        elif args is not None and args != "":
            func_out["arguments"] = _sort_json_preserving_nulls(args)
        for key, val in func_raw.items():
            if key not in ("name", "arguments") and val is not None:
                func_out[key] = _sort_json_preserving_nulls(val)
        out["function"] = {k: func_out[k] for k in sorted(func_out)}

    for key, val in call_map.items():
        if key not in ("id", "type", "index", "function") and val is not None:
            out[key] = _sort_json_preserving_nulls(val)

    return {k: out[k] for k in sorted(out)}


def _normalize_message(raw_msg: ChatMessage | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(raw_msg, ChatMessage):
        msg_map = raw_msg.to_dict()
    elif isinstance(raw_msg, Mapping):
        msg_map = dict(raw_msg)
    else:
        raise TypeError(f"message must be a mapping or ChatMessage, got {type(raw_msg).__name__}")

    out: dict[str, Any] = {}
    if msg_map.get("role") is not None:
        out["role"] = msg_map["role"]

    content = msg_map.get("content")
    if content is not None:
        if isinstance(content, (list, tuple)):
            out["content"] = [_sort_json_preserving_nulls(item) for item in content]
        else:
            out["content"] = content

    if msg_map.get("name") is not None:
        out["name"] = msg_map["name"]

    raw_tool_calls = msg_map.get("tool_calls")
    if raw_tool_calls:
        if isinstance(raw_tool_calls, (str, bytes)) or not isinstance(raw_tool_calls, Sequence):
            raise ValueError("message.tool_calls must be a sequence")
        out["tool_calls"] = [_normalize_tool_call(tc) for tc in raw_tool_calls]

    if msg_map.get("tool_call_id") is not None:
        out["tool_call_id"] = msg_map["tool_call_id"]

    known = {"role", "content", "name", "tool_calls", "tool_call_id"}
    for key, val in msg_map.items():
        if key not in known and val is not None:
            out[key] = _sort_json_preserving_nulls(val)

    return {k: out[k] for k in sorted(out)}


def _normalize_tool_definition(raw_tool: ToolDefinition | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(raw_tool, ToolDefinition):
        tool_map = raw_tool.to_dict()
    elif isinstance(raw_tool, Mapping):
        tool_map = dict(raw_tool)
    else:
        raise TypeError(f"tool must be a mapping or ToolDefinition, got {type(raw_tool).__name__}")

    out: dict[str, Any] = {}
    tool_type = tool_map.get("type")
    out["type"] = tool_type if isinstance(tool_type, str) and tool_type else "function"

    func_raw = tool_map.get("function")
    if isinstance(func_raw, Mapping):
        func_out: dict[str, Any] = {}
        if func_raw.get("name") is not None:
            func_out["name"] = func_raw["name"]
        desc = func_raw.get("description")
        if isinstance(desc, str) and desc:
            func_out["description"] = desc
        params = func_raw.get("parameters")
        func_out["parameters"] = (
            _sort_json_preserving_nulls(params) if params is not None else {}
        )
        if func_raw.get("strict") is not None:
            func_out["strict"] = func_raw["strict"]
        for key, val in func_raw.items():
            if key not in ("name", "description", "parameters", "strict") and val is not None:
                func_out[key] = _sort_json_preserving_nulls(val)
        out["function"] = {k: func_out[k] for k in sorted(func_out)}

    for key, val in tool_map.items():
        if key not in ("type", "function") and val is not None:
            out[key] = _sort_json_preserving_nulls(val)

    return {k: out[k] for k in sorted(out)}


def normalize_request_payload(
    payload: ChatCompletionRequest | Mapping[str, Any],
    *,
    ignore_fields: Iterable[str] = (),
) -> dict[str, Any]:
    """Normalize a chat completion request payload into canonical deterministic form.

    Normalizes key ordering recursively, omits unset ``None`` fields and empty
    ``tools``/``tool_calls`` collections, coerces numeric ``temperature`` to
    ``float``, canonicalizes valid JSON strings inside assistant
    ``tool_calls[].function.arguments``, and preserves explicit ``null`` values
    inside JSON Schema ``parameters``.
    """
    if isinstance(payload, ChatCompletionRequest):
        raw: Mapping[str, Any] = payload.to_dict()
    elif isinstance(payload, Mapping):
        raw = payload
    else:
        raise TypeError(
            "payload must be a ChatCompletionRequest or Mapping, "
            f"got {type(payload).__name__}"
        )

    if not raw:
        raise ValueError("Cannot normalize an empty request payload")

    ignored = frozenset(ignore_fields)
    out: dict[str, Any] = {}

    if "model" not in ignored and raw.get("model") is not None:
        out["model"] = raw["model"]

    if "stream" not in ignored:
        stream_val = raw.get("stream", False)
        if not isinstance(stream_val, bool):
            raise ValueError("request.stream must be a bool")
        out["stream"] = stream_val

    if "messages" not in ignored and raw.get("messages") is not None:
        raw_messages = raw["messages"]
        if isinstance(raw_messages, (str, bytes)) or not isinstance(raw_messages, Sequence):
            raise ValueError("request.messages must be a sequence")
        out["messages"] = [_normalize_message(msg) for msg in raw_messages]

    if "tools" not in ignored and raw.get("tools"):
        raw_tools = raw["tools"]
        if isinstance(raw_tools, (str, bytes)) or not isinstance(raw_tools, Sequence):
            raise ValueError("request.tools must be a sequence")
        out["tools"] = [_normalize_tool_definition(tool) for tool in raw_tools]

    if "tool_choice" not in ignored and raw.get("tool_choice") is not None:
        out["tool_choice"] = _sort_json_preserving_nulls(raw["tool_choice"])

    if "temperature" not in ignored and raw.get("temperature") is not None:
        temp = raw["temperature"]
        if isinstance(temp, bool) or not isinstance(temp, (int, float)):
            raise ValueError("request.temperature must be a number or None")
        out["temperature"] = float(temp)

    for scalar_field in ("max_tokens", "seed"):
        if scalar_field not in ignored and raw.get(scalar_field) is not None:
            out[scalar_field] = raw[scalar_field]

    known = {
        "model",
        "stream",
        "messages",
        "tools",
        "tool_choice",
        "temperature",
        "max_tokens",
        "seed",
    }
    for key, val in raw.items():
        if key in known or key in ignored or val is None:
            continue
        out[str(key)] = _sort_json_preserving_nulls(val)

    return {k: out[k] for k in sorted(out)}


def canonical_request_json(
    payload: ChatCompletionRequest | Mapping[str, Any],
    *,
    ignore_fields: Iterable[str] = (),
) -> str:
    """Serialize a normalized request payload into compact canonical JSON."""
    normalized = normalize_request_payload(payload, ignore_fields=ignore_fields)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def compute_cassette_key(
    payload: ChatCompletionRequest | Mapping[str, Any],
    *,
    ignore_fields: Iterable[str] = (),
) -> str:
    """Compute the canonical SHA-256 content-addressed key for a request payload."""
    canonical = canonical_request_json(payload, ignore_fields=ignore_fields)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_headers(
    headers: Mapping[str, str] | Sequence[tuple[str, str]],
) -> tuple[tuple[str, str], ...]:
    if isinstance(headers, Mapping):
        return tuple((str(k), str(v)) for k, v in headers.items())
    return tuple((str(k), str(v)) for k, v in headers)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _is_memory_db(db_path: str | Path) -> bool:
    raw = str(db_path)
    return raw == ":memory:" or raw.startswith("file::memory:")


class CassetteStore:
    """Content-addressed SQLite WAL store for LLM HTTP/SSE recordings and offline replay."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        ignore_fields: Iterable[str] = (),
        busy_timeout_ms: int = 5000,
        overwrite: bool = True,
        redactor: Any | None = None,
    ) -> None:
        if isinstance(busy_timeout_ms, bool) or busy_timeout_ms < 0:
            raise ValueError("busy_timeout_ms must be >= 0")
        self._db_path: str | Path = (
            db_path if isinstance(db_path, Path) else str(db_path)
        )
        if isinstance(self._db_path, str) and not self._db_path.strip():
            raise ValueError("db_path must not be empty")
        self.ignore_fields = tuple(ignore_fields)
        self.busy_timeout_ms = busy_timeout_ms
        self.overwrite = overwrite
        self.redactor = redactor
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._journal_mode = ""
        self.open()

    @property
    def db_path(self) -> str | Path:
        """Filesystem path or ``:memory:`` backing this SQLite store."""
        return self._db_path

    @property
    def is_open(self) -> bool:
        """Return True if the SQLite connection is currently open."""
        return self._conn is not None

    @property
    def journal_mode(self) -> str:
        """Active SQLite journal mode (e.g., ``'wal'`` for disk-backed databases)."""
        with self._lock:
            conn = self._require_open()
            row = conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row is not None else self._journal_mode

    def open(self) -> None:
        """Open the SQLite database in WAL mode and initialize tables if needed."""
        with self._lock:
            if self._conn is not None:
                return
            if not _is_memory_db(self._db_path):
                path = Path(self._db_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                target: str | Path = path
            else:
                target = str(self._db_path)

            conn = sqlite3.connect(
                target,
                isolation_level=None,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            try:
                conn.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
                conn.execute("PRAGMA foreign_keys = ON")
                mode_row = conn.execute("PRAGMA journal_mode = WAL").fetchone()
                self._journal_mode = str(mode_row[0]).lower() if mode_row else ""
                conn.execute("PRAGMA synchronous = NORMAL")
                conn.executescript(_SCHEMA_SQL)
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT OR IGNORE INTO cassette_meta (key, value) VALUES (?, ?)",
                    ("schema_version", str(_SCHEMA_VERSION)),
                )
                conn.commit()
            except Exception:
                conn.close()
                raise
            self._conn = conn

    def close(self) -> None:
        """Close the SQLite connection cleanly (idempotent)."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> CassetteStore:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    async def __aenter__(self) -> CassetteStore:
        self.open()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _require_open(self) -> sqlite3.Connection:
        if self._conn is None:
            raise CassetteError("CassetteStore is closed; call open() before accessing it")
        return self._conn

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._require_open()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.rollback()
                raise
            else:
                conn.commit()

    def key_for(self, payload: ChatCompletionRequest | Mapping[str, Any]) -> str:
        """Compute canonical SHA-256 cassette key using this store's normalization rules."""
        return compute_cassette_key(payload, ignore_fields=self.ignore_fields)

    def has(self, cassette_key: str) -> bool:
        """Return True if a cassette with ``cassette_key`` is stored."""
        with self._lock:
            conn = self._require_open()
            row = conn.execute(
                "SELECT 1 FROM cassettes WHERE cassette_key = ? LIMIT 1",
                (cassette_key,),
            ).fetchone()
            return row is not None

    def has_request(self, payload: ChatCompletionRequest | Mapping[str, Any]) -> bool:
        """Return True if a cassette matching the normalized request payload exists."""
        return self.has(self.key_for(payload))

    def record_stream(
        self,
        payload: ChatCompletionRequest | Mapping[str, Any],
        chunks: Sequence[CassetteChunk],
        *,
        status_code: int = 200,
        content_type: str = "text/event-stream; charset=utf-8",
        headers: Mapping[str, str] | Sequence[tuple[str, str]] = (),
        duration_ms: float | None = None,
        complete: bool = True,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool | None = None,
        cassette_key: str | None = None,
    ) -> CassetteRecord:
        """Persist a streaming SSE response as ordered chunk deltas with relative offsets."""
        normalized = normalize_request_payload(payload, ignore_fields=self.ignore_fields)
        canonical_json = json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        resolved_key = (
            cassette_key
            if cassette_key is not None
            else hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
        )
        model = normalized.get("model") if isinstance(normalized.get("model"), str) else None

        chunk_tuple = tuple(chunks)
        for expected_idx, chunk in enumerate(chunk_tuple):
            if not isinstance(chunk, CassetteChunk):
                raise TypeError(
                    f"chunks[{expected_idx}] must be CassetteChunk, got {type(chunk).__name__}"
                )
            if chunk.index != expected_idx:
                raise ValueError(
                    f"Chunk indices must be contiguous starting at 0; "
                    f"expected {expected_idx}, got {chunk.index}"
                )

        resolved_duration = (
            float(duration_ms)
            if duration_ms is not None
            else (chunk_tuple[-1].offset_ms if chunk_tuple else 0.0)
        )
        if resolved_duration < 0:
            raise ValueError(f"duration_ms must be >= 0, got {resolved_duration}")

        record = CassetteRecord(
            cassette_key=resolved_key,
            request_json=canonical_json,
            model=model,
            is_stream=True,
            status_code=status_code,
            content_type=content_type,
            headers=_normalize_headers(headers),
            body=b"",
            chunks=chunk_tuple,
            duration_ms=resolved_duration,
            complete=complete,
            created_at_utc=_utc_now_iso(),
            metadata=dict(metadata) if metadata is not None else {},
        )
        return self.put_record(record, overwrite=overwrite)

    def record_response(
        self,
        payload: ChatCompletionRequest | Mapping[str, Any],
        body: bytes,
        *,
        status_code: int = 200,
        content_type: str = "application/json; charset=utf-8",
        headers: Mapping[str, str] | Sequence[tuple[str, str]] = (),
        duration_ms: float = 0.0,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool | None = None,
        cassette_key: str | None = None,
    ) -> CassetteRecord:
        """Persist a non-streaming HTTP response body under its canonical SHA-256 key."""
        if not isinstance(body, (bytes, bytearray)):
            raise TypeError(f"body must be bytes, got {type(body).__name__}")
        if duration_ms < 0:
            raise ValueError(f"duration_ms must be >= 0, got {duration_ms}")

        normalized = normalize_request_payload(payload, ignore_fields=self.ignore_fields)
        canonical_json = json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        resolved_key = (
            cassette_key
            if cassette_key is not None
            else hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
        )
        model = normalized.get("model") if isinstance(normalized.get("model"), str) else None

        record = CassetteRecord(
            cassette_key=resolved_key,
            request_json=canonical_json,
            model=model,
            is_stream=False,
            status_code=status_code,
            content_type=content_type,
            headers=_normalize_headers(headers),
            body=bytes(body),
            chunks=(),
            duration_ms=float(duration_ms),
            complete=True,
            created_at_utc=_utc_now_iso(),
            metadata=dict(metadata) if metadata is not None else {},
        )
        return self.put_record(record, overwrite=overwrite)

    def put_record(
        self,
        record: CassetteRecord,
        *,
        overwrite: bool | None = None,
    ) -> CassetteRecord:
        """Atomically insert or replace a :class:`CassetteRecord` and its chunks."""
        if self.redactor is not None:
            record, _ = self.redactor.redact_cassette_record(record)
        allow_overwrite = self.overwrite if overwrite is None else overwrite
        created_at = record.created_at_utc or _utc_now_iso()
        headers_json = json.dumps(
            [[k, v] for k, v in record.headers],
            separators=(",", ":"),
            ensure_ascii=False,
        )
        metadata_json = json.dumps(
            record.metadata,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        chunk_count = len(record.chunks) if record.is_stream else 0
        total_bytes = record.total_bytes

        with self._write_tx() as conn:
            existing = conn.execute(
                "SELECT 1 FROM cassettes WHERE cassette_key = ? LIMIT 1",
                (record.cassette_key,),
            ).fetchone()
            if existing is not None:
                if not allow_overwrite:
                    raise CassetteError(
                        f"Cassette '{record.cassette_key}' already exists and overwrite=False"
                    )
                conn.execute(
                    "DELETE FROM cassettes WHERE cassette_key = ?",
                    (record.cassette_key,),
                )

            conn.execute(
                """
                INSERT INTO cassettes (
                    cassette_key, request_json, model, is_stream, status_code,
                    content_type, headers_json, body, chunk_count, total_bytes,
                    duration_ms, complete, created_at_utc, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.cassette_key,
                    record.request_json,
                    record.model,
                    1 if record.is_stream else 0,
                    record.status_code,
                    record.content_type,
                    headers_json,
                    sqlite3.Binary(b"" if record.is_stream else record.body),
                    chunk_count,
                    total_bytes,
                    float(record.duration_ms),
                    1 if record.complete else 0,
                    created_at,
                    metadata_json,
                ),
            )

            if record.is_stream and record.chunks:
                conn.executemany(
                    """
                    INSERT INTO cassette_chunks (
                        cassette_key, chunk_index, offset_ms, raw_sse
                    ) VALUES (?, ?, ?, ?)
                    """,
                    [
                        (
                            record.cassette_key,
                            chunk.index,
                            float(chunk.offset_ms),
                            sqlite3.Binary(chunk.raw_sse),
                        )
                        for chunk in record.chunks
                    ],
                )

        if created_at == record.created_at_utc:
            return record
        return CassetteRecord(
            cassette_key=record.cassette_key,
            request_json=record.request_json,
            model=record.model,
            is_stream=record.is_stream,
            status_code=record.status_code,
            content_type=record.content_type,
            headers=record.headers,
            body=record.body,
            chunks=record.chunks,
            duration_ms=record.duration_ms,
            complete=record.complete,
            created_at_utc=created_at,
            metadata=dict(record.metadata),
        )

    def get(
        self,
        cassette_key: str,
        *,
        strict: bool = False,
    ) -> CassetteRecord | None:
        """Retrieve a cassette record by SHA-256 key.

        When ``strict=True``, raises :class:`CassetteMissError` on cache misses.
        """
        with self._lock:
            conn = self._require_open()
            row = conn.execute(
                """
                SELECT cassette_key, request_json, model, is_stream, status_code,
                       content_type, headers_json, body, chunk_count, total_bytes,
                       duration_ms, complete, created_at_utc, metadata_json
                FROM cassettes
                WHERE cassette_key = ?
                """,
                (cassette_key,),
            ).fetchone()
            if row is None:
                if strict:
                    raise CassetteMissError(cassette_key)
                return None

            is_stream = bool(row["is_stream"])
            chunks: tuple[CassetteChunk, ...] = ()
            if is_stream:
                chunk_rows = conn.execute(
                    """
                    SELECT chunk_index, offset_ms, raw_sse
                    FROM cassette_chunks
                    WHERE cassette_key = ?
                    ORDER BY chunk_index ASC
                    """,
                    (cassette_key,),
                ).fetchall()
                if len(chunk_rows) != int(row["chunk_count"]):
                    raise CassetteCorruptionError(
                        f"Cassette '{cassette_key}' expected {row['chunk_count']} chunks, "
                        f"found {len(chunk_rows)}"
                    )
                loaded_chunks: list[CassetteChunk] = []
                for expected_idx, chunk_row in enumerate(chunk_rows):
                    idx = int(chunk_row["chunk_index"])
                    if idx != expected_idx:
                        raise CassetteCorruptionError(
                            f"Cassette '{cassette_key}' has non-contiguous chunk index "
                            f"{idx} (expected {expected_idx})"
                        )
                    loaded_chunks.append(
                        CassetteChunk(
                            index=idx,
                            offset_ms=float(chunk_row["offset_ms"]),
                            raw_sse=bytes(chunk_row["raw_sse"]),
                        )
                    )
                chunks = tuple(loaded_chunks)

        try:
            raw_headers = json.loads(row["headers_json"])
            headers = tuple((str(pair[0]), str(pair[1])) for pair in raw_headers)
            metadata = json.loads(row["metadata_json"])
            if not isinstance(metadata, dict):
                raise ValueError("metadata_json must decode to an object")
        except (TypeError, ValueError, IndexError, json.JSONDecodeError) as exc:
            raise CassetteCorruptionError(
                f"Cassette '{cassette_key}' contains corrupted JSON metadata: {exc}"
            ) from exc

        return CassetteRecord(
            cassette_key=str(row["cassette_key"]),
            request_json=str(row["request_json"]),
            model=row["model"],
            is_stream=is_stream,
            status_code=int(row["status_code"]),
            content_type=str(row["content_type"]),
            headers=headers,
            body=b"" if is_stream else bytes(row["body"]),
            chunks=chunks,
            duration_ms=float(row["duration_ms"]),
            complete=bool(row["complete"]),
            created_at_utc=str(row["created_at_utc"]),
            metadata=metadata,
        )

    def get_for_request(
        self,
        payload: ChatCompletionRequest | Mapping[str, Any],
        *,
        strict: bool = False,
    ) -> CassetteRecord | None:
        """Compute canonical SHA-256 key for ``payload`` and fetch its cassette."""
        key = self.key_for(payload)
        return self.get(key, strict=strict)

    async def iter_replay_chunks(
        self,
        payload_or_key: str | ChatCompletionRequest | Mapping[str, Any],
        *,
        strict: bool = True,
        timing_scale: float = 0.0,
    ) -> AsyncIterator[CassetteChunk]:
        """Yield recorded SSE chunks offline, optionally pacing playback by ``offset_ms``."""
        if timing_scale < 0:
            raise ValueError(f"timing_scale must be >= 0, got {timing_scale}")

        if isinstance(payload_or_key, str):
            record = self.get(payload_or_key, strict=strict)
        else:
            record = self.get_for_request(payload_or_key, strict=strict)

        if record is None:
            return
        if not record.is_stream:
            raise CassetteError(
                f"Cassette '{record.cassette_key}' is non-streaming and has no SSE chunks"
            )

        origin_s = time.monotonic()
        for chunk in record.chunks:
            if timing_scale > 0.0 and chunk.offset_ms > 0.0:
                target_elapsed_s = (chunk.offset_ms * timing_scale) / 1000.0
                remaining_s = target_elapsed_s - (time.monotonic() - origin_s)
                if remaining_s > 0.0:
                    await asyncio.sleep(remaining_s)
            yield chunk

    def delete(self, cassette_key: str) -> bool:
        """Delete a cassette and its chunks by key, returning True if a row was removed."""
        with self._write_tx() as conn:
            cursor = conn.execute(
                "DELETE FROM cassettes WHERE cassette_key = ?",
                (cassette_key,),
            )
            return cursor.rowcount > 0

    def clear(self) -> int:
        """Delete all stored cassettes and return the number of deleted cassettes."""
        with self._write_tx() as conn:
            cursor = conn.execute("DELETE FROM cassettes")
            return cursor.rowcount

    def count(self) -> int:
        """Return total number of recorded cassettes."""
        with self._lock:
            conn = self._require_open()
            row = conn.execute("SELECT COUNT(*) FROM cassettes").fetchone()
            return int(row[0]) if row is not None else 0

    def list_cassettes(
        self,
        *,
        model: str | None = None,
        limit: int | None = None,
    ) -> list[CassetteSummary]:
        """List stored cassette summaries ordered newest-first."""
        query = (
            "SELECT cassette_key, model, is_stream, status_code, chunk_count, "
            "total_bytes, duration_ms, complete, created_at_utc "
            "FROM cassettes"
        )
        params: list[Any] = []
        if model is not None:
            query += " WHERE model = ?"
            params.append(model)
        query += " ORDER BY created_at_utc DESC, rowid DESC"
        if limit is not None:
            if limit < 0:
                raise ValueError(f"limit must be >= 0, got {limit}")
            query += " LIMIT ?"
            params.append(limit)

        with self._lock:
            conn = self._require_open()
            rows = conn.execute(query, params).fetchall()

        return [
            CassetteSummary(
                cassette_key=str(row["cassette_key"]),
                model=row["model"],
                is_stream=bool(row["is_stream"]),
                status_code=int(row["status_code"]),
                chunk_count=int(row["chunk_count"]),
                total_bytes=int(row["total_bytes"]),
                duration_ms=float(row["duration_ms"]),
                complete=bool(row["complete"]),
                created_at_utc=str(row["created_at_utc"]),
            )
            for row in rows
        ]

    def stats(self) -> dict[str, int]:
        """Return aggregate counts of cassettes, chunks, and stored bytes."""
        with self._lock:
            conn = self._require_open()
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_cassettes,
                    COALESCE(SUM(CASE WHEN is_stream = 1 THEN 1 ELSE 0 END), 0) AS streaming_cassettes,
                    COALESCE(SUM(CASE WHEN is_stream = 0 THEN 1 ELSE 0 END), 0) AS non_streaming_cassettes,
                    COALESCE(SUM(chunk_count), 0) AS total_chunks,
                    COALESCE(SUM(total_bytes), 0) AS total_bytes
                FROM cassettes
                """
            ).fetchone()
        assert row is not None
        return {
            "total_cassettes": int(row["total_cassettes"]),
            "streaming_cassettes": int(row["streaming_cassettes"]),
            "non_streaming_cassettes": int(row["non_streaming_cassettes"]),
            "total_chunks": int(row["total_chunks"]),
            "total_bytes": int(row["total_bytes"]),
        }
