"""Incremental WHATWG-compliant Server-Sent Events (`text/event-stream`) codec.

Handles arbitrary byte chunk boundaries, multi-byte UTF-8 sequences split across
chunks, mixed/split ``\\r\\n`` / ``\\r`` / ``\\n`` line endings, optional leading
UTF-8 BOM, multi-line ``data:`` payloads, and OpenAI ``[DONE]`` termination.
"""

from __future__ import annotations

import codecs
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping
from typing import Any, Literal

from toolgate.models import ChatCompletionChunk, SSEEvent

_DEFAULT_MAX_FRAME_BYTES = 16 * 1024 * 1024
_VALID_LINE_ENDINGS = ("\n", "\r\n", "\r")


class SSECodecError(ValueError):
    """Base exception for SSE encoding and decoding failures."""


class SSEDecodeError(SSECodecError):
    """Raised when an incoming `text/event-stream` byte stream is malformed."""


class SSEFrameTooLargeError(SSEDecodeError):
    """Raised when a single un-terminated frame exceeds `max_frame_bytes`."""


class SSEEncodeError(SSECodecError):
    """Raised when an `SSEEvent` cannot be serialized safely on the wire."""


def _validate_line_ending(line_ending: str) -> None:
    if line_ending not in _VALID_LINE_ENDINGS:
        raise SSEEncodeError(
            f"line_ending must be one of {_VALID_LINE_ENDINGS!r}, got {line_ending!r}"
        )


def _format_field(name: str, value: str) -> str:
    return f"{name}:" if value == "" else f"{name}: {value}"


def encode_sse_event(event: SSEEvent, *, line_ending: str = "\n") -> bytes:
    """Serialize an :class:`SSEEvent` into wire-format ``text/event-stream`` bytes."""
    _validate_line_ending(line_ending)
    if event.event is not None and ("\n" in event.event or "\r" in event.event):
        raise SSEEncodeError("SSEEvent.event must not contain CR or LF characters")
    if event.id is not None and (
        "\n" in event.id or "\r" in event.id or "\x00" in event.id
    ):
        raise SSEEncodeError(
            "SSEEvent.id must not contain CR, LF, or NUL characters"
        )
    if "\r" in event.data:
        raise SSEEncodeError(
            "SSEEvent.data must not contain raw CR ('\\r') characters"
        )

    lines: list[str] = []
    if event.event is not None:
        lines.append(_format_field("event", event.event))
    if event.id is not None:
        lines.append(_format_field("id", event.id))
    if event.retry is not None:
        lines.append(f"retry: {event.retry}")
    for data_line in event.data.split("\n"):
        lines.append(_format_field("data", data_line))
    lines.append("")
    return (line_ending.join(lines) + line_ending).encode("utf-8")


def encode_sse_comment(comment: str, *, line_ending: str = "\n") -> bytes:
    """Serialize an SSE keep-alive/comment block."""
    _validate_line_ending(line_ending)
    if "\r" in comment:
        raise SSEEncodeError("SSE comment must not contain raw CR ('\\r') characters")
    lines = [
        ":" if line == "" else f": {line}"
        for line in comment.split("\n")
    ]
    lines.append("")
    return (line_ending.join(lines) + line_ending).encode("utf-8")


def encode_sse_json(
    payload: Mapping[str, Any] | ChatCompletionChunk | Any,
    *,
    event: str | None = None,
    id: str | None = None,
    retry: int | None = None,
    line_ending: str = "\n",
) -> bytes:
    """Encode a JSON payload or :class:`ChatCompletionChunk` as an SSE frame."""
    return encode_sse_event(
        SSEEvent.from_json(payload, event=event, id=id, retry=retry),
        line_ending=line_ending,
    )


def encode_sse_done(*, line_ending: str = "\n") -> bytes:
    """Encode the standard OpenAI ``data: [DONE]`` stream terminator."""
    return encode_sse_event(SSEEvent.done(), line_ending=line_ending)


class SSEDecoder:
    """Incremental stateful parser for ``text/event-stream`` byte streams."""

    def __init__(
        self,
        *,
        max_frame_bytes: int | None = _DEFAULT_MAX_FRAME_BYTES,
        utf8_errors: Literal["strict", "replace"] = "strict",
    ) -> None:
        if max_frame_bytes is not None:
            if isinstance(max_frame_bytes, bool) or not isinstance(
                max_frame_bytes, int
            ):
                raise ValueError("max_frame_bytes must be an int or None")
            if max_frame_bytes <= 0:
                raise ValueError(
                    f"max_frame_bytes must be > 0, got {max_frame_bytes}"
                )
        if utf8_errors not in ("strict", "replace"):
            raise ValueError("utf8_errors must be 'strict' or 'replace'")

        self.max_frame_bytes = max_frame_bytes
        self.utf8_errors = utf8_errors
        self._utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors=utf8_errors)
        self._bom_checked = False
        self._skip_next_lf = False
        self._line_parts: list[str] = []
        self._pending_line_chars = 0
        self._frame_bytes = 0
        self._data_lines: list[str] = []
        self._has_data = False
        self._event_type: str | None = None
        self._frame_id: str | None = None
        self._frame_retry: int | None = None
        self._last_event_id = ""
        self._last_retry_ms: int | None = None

    @property
    def last_event_id(self) -> str:
        """Sticky WHATWG `last_event_id` seen across the stream."""
        return self._last_event_id

    @property
    def last_retry_ms(self) -> int | None:
        """Most recent valid `retry:` value in milliseconds, if any."""
        return self._last_retry_ms

    @property
    def has_incomplete_frame(self) -> bool:
        """True if buffered bytes, an un-terminated line, or buffered fields remain."""
        pending_utf8 = bool(self._utf8_decoder.getstate()[0])
        return (
            pending_utf8
            or bool(self._line_parts)
            or self._has_data
            or self._event_type is not None
            or self._frame_id is not None
            or self._frame_retry is not None
        )

    def reset(self) -> None:
        """Clear all parser and UTF-8 decoder state for reuse on a new stream."""
        self._utf8_decoder.reset()
        self._bom_checked = False
        self._skip_next_lf = False
        self._clear_frame_buffers()
        self._line_parts.clear()
        self._pending_line_chars = 0
        self._last_event_id = ""
        self._last_retry_ms = None

    def feed(self, chunk: bytes | bytearray | memoryview) -> list[SSEEvent]:
        """Feed an arbitrary byte slice and return any completed :class:`SSEEvent` items."""
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise TypeError(
                f"Expected bytes-like object, got {type(chunk).__name__}"
            )
        raw = bytes(chunk) if isinstance(chunk, memoryview) else chunk
        if not raw:
            return []
        try:
            text = self._utf8_decoder.decode(raw, final=False)
        except UnicodeDecodeError as exc:
            raise SSEDecodeError(f"Invalid UTF-8 sequence in SSE stream: {exc}") from exc
        if not text:
            return []
        return self._consume_text(text)

    def finish(self) -> list[SSEEvent]:
        """Finalize UTF-8 decoding at EOF and validate there is no truncated multi-byte tail.

        Per the WHATWG SSE specification, an un-terminated trailing block without a
        blank line is not dispatched as an event; callers can inspect
        :attr:`has_incomplete_frame` to detect mid-stream drops.
        """
        try:
            trailing = self._utf8_decoder.decode(b"", final=True)
        except UnicodeDecodeError as exc:
            raise SSEDecodeError(
                f"Truncated UTF-8 sequence at end of SSE stream: {exc}"
            ) from exc
        if not trailing:
            return []
        return self._consume_text(trailing)

    def _clear_frame_buffers(self) -> None:
        self._frame_bytes = 0
        self._data_lines.clear()
        self._has_data = False
        self._event_type = None
        self._frame_id = None
        self._frame_retry = None

    def _check_budget(self, extra_bytes: int = 0) -> None:
        if self.max_frame_bytes is None:
            return
        total = self._frame_bytes + extra_bytes
        if total > self.max_frame_bytes:
            raise SSEFrameTooLargeError(
                f"SSE frame exceeded limit of {self.max_frame_bytes} bytes"
            )
        if not self._line_parts:
            return
        if total + self._pending_line_chars > self.max_frame_bytes:
            raise SSEFrameTooLargeError(
                f"SSE frame exceeded limit of {self.max_frame_bytes} bytes"
            )
        if total + self._pending_line_chars * 4 > self.max_frame_bytes:
            pending_bytes = sum(len(part.encode("utf-8")) for part in self._line_parts)
            if total + pending_bytes > self.max_frame_bytes:
                raise SSEFrameTooLargeError(
                    f"SSE frame exceeded limit of {self.max_frame_bytes} bytes"
                )

    def _consume_text(self, text: str) -> list[SSEEvent]:
        if not self._bom_checked:
            self._bom_checked = True
            if text.startswith("\ufeff"):
                text = text[1:]
                if not text:
                    return []

        if self._skip_next_lf:
            self._skip_next_lf = False
            if text.startswith("\n"):
                text = text[1:]
                if not text:
                    return []

        events: list[SSEEvent] = []
        pos = 0
        length = len(text)
        while pos < length:
            idx_n = text.find("\n", pos)
            idx_r = text.find("\r", pos)
            if idx_n == -1 and idx_r == -1:
                tail = text[pos:]
                self._line_parts.append(tail)
                self._pending_line_chars += len(tail)
                self._check_budget()
                break

            if idx_n == -1:
                eol = idx_r
            elif idx_r == -1:
                eol = idx_n
            else:
                eol = min(idx_r, idx_n)

            segment = text[pos:eol]
            if self._line_parts:
                self._line_parts.append(segment)
                line = "".join(self._line_parts)
                self._line_parts.clear()
                self._pending_line_chars = 0
            else:
                line = segment

            self._process_line(line, events)

            if text[eol] == "\r":
                if eol + 1 < length:
                    pos = eol + 2 if text[eol + 1] == "\n" else eol + 1
                else:
                    self._skip_next_lf = True
                    pos = eol + 1
            else:
                pos = eol + 1

        return events

    def _process_line(self, line: str, events: list[SSEEvent]) -> None:
        if line == "":
            if self._has_data:
                events.append(
                    SSEEvent(
                        data="\n".join(self._data_lines),
                        event=self._event_type,
                        id=self._frame_id,
                        retry=self._frame_retry,
                    )
                )
            self._clear_frame_buffers()
            return

        line_bytes = len(line.encode("utf-8")) + 1
        self._frame_bytes += line_bytes
        self._check_budget()

        if line.startswith(":"):
            return

        if ":" in line:
            field_name, value = line.split(":", 1)
            value = value.removeprefix(" ")
        else:
            field_name, value = line, ""

        if field_name == "data":
            self._data_lines.append(value)
            self._has_data = True
        elif field_name == "event":
            self._event_type = value
        elif field_name == "id":
            if "\x00" not in value:
                self._frame_id = value
                self._last_event_id = value
        elif field_name == "retry" and value and value.isascii() and value.isdigit():
            retry_ms = int(value)
            self._frame_retry = retry_ms
            self._last_retry_ms = retry_ms


class SSECodec:
    """Combined incremental SSE decoder and wire-format encoder."""

    def __init__(
        self,
        *,
        line_ending: str = "\n",
        max_frame_bytes: int | None = _DEFAULT_MAX_FRAME_BYTES,
        utf8_errors: Literal["strict", "replace"] = "strict",
    ) -> None:
        _validate_line_ending(line_ending)
        self.line_ending = line_ending
        self.decoder = SSEDecoder(
            max_frame_bytes=max_frame_bytes,
            utf8_errors=utf8_errors,
        )

    def decode_chunk(self, chunk: bytes | bytearray | memoryview) -> list[SSEEvent]:
        """Feed a chunk of bytes and return completed events."""
        return self.decoder.feed(chunk)

    def finish(self) -> list[SSEEvent]:
        """Finalize decoding at stream EOF."""
        return self.decoder.finish()

    def encode(self, event: SSEEvent) -> bytes:
        """Encode an :class:`SSEEvent` using the codec's line ending."""
        return encode_sse_event(event, line_ending=self.line_ending)

    def encode_json(
        self,
        payload: Mapping[str, Any] | ChatCompletionChunk | Any,
        *,
        event: str | None = None,
        id: str | None = None,
        retry: int | None = None,
    ) -> bytes:
        """Encode a JSON object or completion chunk as an SSE frame."""
        return encode_sse_json(
            payload,
            event=event,
            id=id,
            retry=retry,
            line_ending=self.line_ending,
        )

    def encode_done(self) -> bytes:
        """Encode an OpenAI `[DONE]` frame."""
        return encode_sse_done(line_ending=self.line_ending)

    def encode_comment(self, comment: str) -> bytes:
        """Encode an SSE comment block."""
        return encode_sse_comment(comment, line_ending=self.line_ending)

    def iter_events(self, chunks: Iterable[bytes]) -> Iterator[SSEEvent]:
        """Synchronously yield decoded events from an iterable of byte chunks."""
        self.decoder.reset()
        for chunk in chunks:
            yield from self.decoder.feed(chunk)
        yield from self.decoder.finish()

    async def aiter_events(
        self, chunks: AsyncIterator[bytes]
    ) -> AsyncIterator[SSEEvent]:
        """Asynchronously yield decoded events from an async iterator of byte chunks."""
        self.decoder.reset()
        async for chunk in chunks:
            for event in self.decoder.feed(chunk):
                yield event
        for event in self.decoder.finish():
            yield event


def iter_sse_events(
    chunks: Iterable[bytes],
    *,
    max_frame_bytes: int | None = _DEFAULT_MAX_FRAME_BYTES,
    utf8_errors: Literal["strict", "replace"] = "strict",
) -> Iterator[SSEEvent]:
    """Decode an iterable of raw byte chunks into :class:`SSEEvent` objects."""
    decoder = SSEDecoder(max_frame_bytes=max_frame_bytes, utf8_errors=utf8_errors)
    for chunk in chunks:
        yield from decoder.feed(chunk)
    yield from decoder.finish()


async def aiter_sse_events(
    chunks: AsyncIterator[bytes],
    *,
    max_frame_bytes: int | None = _DEFAULT_MAX_FRAME_BYTES,
    utf8_errors: Literal["strict", "replace"] = "strict",
) -> AsyncIterator[SSEEvent]:
    """Asynchronously decode a byte-chunk stream into :class:`SSEEvent` objects."""
    decoder = SSEDecoder(max_frame_bytes=max_frame_bytes, utf8_errors=utf8_errors)
    async for chunk in chunks:
        for event in decoder.feed(chunk):
            yield event
    for event in decoder.finish():
        yield event
