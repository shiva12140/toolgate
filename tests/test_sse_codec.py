"""Unit tests for ToolGate's incremental SSE codec."""

from __future__ import annotations

import random
from collections.abc import AsyncIterator

import pytest

from toolgate.models import (
    ChatCompletionChunk,
    SSEEvent,
    StreamChoice,
    StreamChunkDelta,
    ToolCall,
    ToolCallFunction,
)
from toolgate.sse_codec import (
    SSECodec,
    SSEDecodeError,
    SSEDecoder,
    SSEEncodeError,
    SSEFrameTooLargeError,
    aiter_sse_events,
    encode_sse_comment,
    encode_sse_done,
    encode_sse_event,
    encode_sse_json,
    iter_sse_events,
)


def test_decode_openai_stream_with_done_termination() -> None:
    raw = (
        b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
        b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":" hello"},"finish_reason":null}]}\n\n'
        b"data: [DONE]\n\n"
    )
    decoder = SSEDecoder()
    events = decoder.feed(raw)
    events.extend(decoder.finish())

    assert len(events) == 3
    assert not events[0].is_done
    assert events[0].event_type == "message"
    first_chunk = ChatCompletionChunk.from_dict(events[0].parse_json())
    assert first_chunk.choices[0].delta.role == "assistant"

    second_chunk = ChatCompletionChunk.from_dict(events[1].parse_json())
    assert second_chunk.choices[0].delta.content == " hello"

    assert events[2].is_done
    assert events[2].data == "[DONE]"
    with pytest.raises(ValueError, match="\\[DONE\\]"):
        events[2].parse_json()
    assert not decoder.has_incomplete_frame


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 7, 13])
def test_chunked_split_frame_reassembly_fixed_slices(chunk_size: int) -> None:
    events_in = [
        SSEEvent(data='{"token":"alpha"}', event="delta", id="evt-1", retry=1500),
        SSEEvent(data=" line1\nline2\n", id="evt-2"),
        SSEEvent(data="🚀 multi-byte UTF-8 日本語 €"),
        SSEEvent.done(),
    ]
    wire = b"".join(encode_sse_event(ev) for ev in events_in)
    slices = [wire[i : i + chunk_size] for i in range(0, len(wire), chunk_size)]

    decoded = list(iter_sse_events(slices))
    assert decoded == events_in


def test_chunked_split_frame_reassembly_seeded_random_slices() -> None:
    rng = random.Random(42)
    events_in = [
        SSEEvent(data=f"chunk-{idx}: 🚀 café", event="token" if idx % 2 else None, id=str(idx))
        for idx in range(25)
    ]
    events_in.append(SSEEvent.done())
    wire = b"".join(encode_sse_event(ev, line_ending="\r\n") for ev in events_in)

    slices: list[bytes] = []
    pos = 0
    while pos < len(wire):
        step = rng.randint(1, 11)
        slices.append(wire[pos : pos + step])
        pos += step

    decoder = SSEDecoder()
    decoded: list[SSEEvent] = []
    for piece in slices:
        decoded.extend(decoder.feed(piece))
    decoded.extend(decoder.finish())

    assert decoded == events_in
    assert not decoder.has_incomplete_frame


def test_split_utf8_sequences_across_every_byte_boundary() -> None:
    # Mix 1-byte ASCII, 2-byte Latin, 3-byte CJK/Euro, and 4-byte emoji.
    payload = "Aé€中🚀"
    raw = f"data: {payload}\n\n".encode("utf-8")

    # Split at every single byte boundary to force mid-codepoint chunks.
    decoder = SSEDecoder()
    events: list[SSEEvent] = []
    for idx in range(len(raw)):
        events.extend(decoder.feed(raw[idx : idx + 1]))
    events.extend(decoder.finish())

    assert events == [SSEEvent(data=payload)]


def test_split_utf8_bom_handling() -> None:
    # Leading BOM split across 3 single-byte chunks must be stripped once;
    # interior BOM inside data must be preserved.
    bom = b"\xef\xbb\xbf"
    stream = bom + "data: \ufeffhello\n\n".encode("utf-8")
    events = list(iter_sse_events(stream[i : i + 1] for i in range(len(stream))))
    assert events == [SSEEvent(data="\ufeffhello")]


def test_crlf_and_cr_line_endings_split_across_chunks() -> None:
    decoder = SSEDecoder()

    # Split \r\n right between \r and \n, both inside an event and at the blank line.
    chunks = [
        b"data: line1\r",
        b"\ndata: line2\r\n\r",
        b"\ndata: bare_cr\r",
        b"\r",
    ]
    out: list[SSEEvent] = []
    for chunk in chunks:
        out.extend(decoder.feed(chunk))
    out.extend(decoder.finish())

    assert out == [
        SSEEvent(data="line1\nline2"),
        SSEEvent(data="bare_cr"),
    ]


def test_whatwg_field_parsing_rules() -> None:
    raw = (
        b": leading keepalive comment\n"
        b"\n"
        b"event: ignored-without-data\n"
        b"\n"
        b"unknown: field\n"
        b"id: bad\x00id\n"
        b"retry: not-a-number\n"
        b"retry: +100\n"
        b"data\n"
        b"data:\n"
        b"data:  two-leading-spaces-keeps-one\n"
        b"\n"
        b"id: 42\n"
        b"retry: 2500\n"
        b"data: next\n"
        b"\n"
        b"data: inherits-last-id-in-decoder-only\n"
        b"\n"
    )
    decoder = SSEDecoder()
    events = decoder.feed(raw) + decoder.finish()

    assert len(events) == 3
    assert events[0] == SSEEvent(
        data="\n\n two-leading-spaces-keeps-one",
        event=None,
        id=None,
        retry=None,
    )
    assert events[1] == SSEEvent(data="next", id="42", retry=2500)
    assert events[2] == SSEEvent(data="inherits-last-id-in-decoder-only", id=None)
    assert decoder.last_event_id == "42"
    assert decoder.last_retry_ms == 2500


def test_empty_id_resets_last_event_id() -> None:
    decoder = SSEDecoder()
    events = decoder.feed(b"id: 99\ndata: a\n\nid:\ndata: b\n\n")
    assert [ev.id for ev in events] == ["99", ""]
    assert decoder.last_event_id == ""


def test_incomplete_frame_detection_at_eof() -> None:
    decoder = SSEDecoder()
    assert decoder.feed(b'data: {"partial": true}\n') == []
    assert decoder.has_incomplete_frame
    assert decoder.finish() == []
    assert decoder.has_incomplete_frame

    decoder.reset()
    assert not decoder.has_incomplete_frame


def test_invalid_utf8_and_truncated_utf8_handling() -> None:
    # Mid-stream invalid byte in strict mode raises SSEDecodeError.
    strict_decoder = SSEDecoder(utf8_errors="strict")
    with pytest.raises(SSEDecodeError, match="Invalid UTF-8"):
        strict_decoder.feed(b"data: \xff\n\n")

    # Truncated multi-byte UTF-8 sequence at EOF raises on finish().
    trunc_decoder = SSEDecoder(utf8_errors="strict")
    assert trunc_decoder.feed(b"data: \xf0\x9f") == []
    assert trunc_decoder.has_incomplete_frame
    with pytest.raises(SSEDecodeError, match="Truncated UTF-8"):
        trunc_decoder.finish()

    # Replace mode substitutes replacement character cleanly.
    replace_decoder = SSEDecoder(utf8_errors="replace")
    events = replace_decoder.feed(b"data: \xff\n\n") + replace_decoder.finish()
    assert events == [SSEEvent(data="\ufffd")]


def test_max_frame_bytes_enforcement_and_reset_between_frames() -> None:
    # Each small event is under 40 bytes, even though total stream > 40 bytes.
    decoder = SSEDecoder(max_frame_bytes=40)
    ok_stream = b"data: short-1\n\ndata: short-2\n\ndata: short-3\n\n"
    events = decoder.feed(ok_stream) + decoder.finish()
    assert len(events) == 3

    # Single un-terminated line exceeding budget fails immediately.
    with pytest.raises(SSEFrameTooLargeError, match="exceeded limit"):
        decoder.feed(b"data: " + b"x" * 50)

    # Multi-line frame exceeding cumulative budget fails too.
    decoder.reset()
    decoder.feed(b"data: 12345678901234567890\n")
    with pytest.raises(SSEFrameTooLargeError, match="exceeded limit"):
        decoder.feed(b"data: 12345678901234567890\n")


@pytest.mark.parametrize("line_ending", ["\n", "\r\n", "\r"])
def test_round_trip_fidelity(line_ending: str) -> None:
    chunk = ChatCompletionChunk(
        id="chatcmpl-rt",
        model="gpt-4o-mini",
        created=123456,
        choices=(
            StreamChoice(
                index=0,
                delta=StreamChunkDelta(
                    tool_calls=(
                        ToolCall(
                            index=0,
                            id="call_1",
                            function=ToolCallFunction(
                                name="read_file",
                                arguments='{"path":"src/app.py"}',
                            ),
                        ),
                    )
                ),
            ),
        ),
    )
    originals = [
        SSEEvent(data=""),
        SSEEvent(data=" leading space"),
        SSEEvent(data="multi\nline\n\ntrailing\n", event="delta", id="id-1", retry=0),
        SSEEvent.from_json(chunk, event="chunk", id="id-2", retry=500),
        SSEEvent.done(id="id-done"),
    ]

    codec = SSECodec(line_ending=line_ending)
    encoded = b"".join(codec.encode(ev) for ev in originals)

    # Verify byte-level chunking fidelity at 1-byte granularity.
    one_byte_chunks = [encoded[i : i + 1] for i in range(len(encoded))]
    decoded = list(codec.iter_events(one_byte_chunks))
    assert decoded == originals


def test_encode_validation_and_helpers() -> None:
    with pytest.raises(SSEEncodeError, match="event"):
        encode_sse_event(SSEEvent(data="x", event="bad\nevent"))
    with pytest.raises(SSEEncodeError, match="id"):
        encode_sse_event(SSEEvent(data="x", id="bad\x00id"))
    with pytest.raises(SSEEncodeError, match="CR"):
        encode_sse_event(SSEEvent(data="bad\rdata"))
    with pytest.raises(SSEEncodeError, match="line_ending"):
        encode_sse_event(SSEEvent(data="x"), line_ending="\t")
    with pytest.raises(SSEEncodeError, match="CR"):
        encode_sse_comment("bad\rcomment")

    comment_bytes = encode_sse_comment("keepalive\nline2")
    assert comment_bytes == b": keepalive\n: line2\n\n"
    assert list(iter_sse_events([comment_bytes])) == []

    json_bytes = encode_sse_json({"ok": True}, event="meta", id="1")
    assert list(iter_sse_events([json_bytes])) == [
        SSEEvent(data='{"ok":true}', event="meta", id="1")
    ]
    assert list(iter_sse_events([encode_sse_done()])) == [SSEEvent.done()]


def test_bytearray_memoryview_and_type_checks() -> None:
    decoder = SSEDecoder()
    raw = bytearray(b"data: mem\n\n")
    assert decoder.feed(memoryview(raw)[:5]) == []
    assert decoder.feed(raw[5:]) == [SSEEvent(data="mem")]

    with pytest.raises(TypeError, match="bytes-like"):
        decoder.feed("not-bytes")  # type: ignore[arg-type]


async def test_async_sse_event_iteration() -> None:
    codec = SSECodec()
    payload = (
        codec.encode_comment("heartbeat")
        + codec.encode_json({"step": 1})
        + codec.encode_done()
    )

    async def byte_stream() -> AsyncIterator[bytes]:
        for idx in range(0, len(payload), 4):
            yield payload[idx : idx + 4]

    events = [event async for event in aiter_sse_events(byte_stream())]
    assert events == [
        SSEEvent(data='{"step":1}'),
        SSEEvent.done(),
    ]

    codec_events = [event async for event in codec.aiter_events(byte_stream())]
    assert codec_events == events
