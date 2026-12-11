"""Unit and integration tests for SQLite WAL cassette recording and offline replay."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path

import httpx
import pytest

from toolgate import (
    CassetteChunk,
    CassetteCorruptionError,
    CassetteError,
    CassetteMissError,
    CassetteStore,
    ChatCompletionChunk,
    ChatCompletionRequest,
    MockResponseSpec,
    MockUpstreamConfig,
    MockUpstreamServer,
    ProxyConfig,
    ProxyMode,
    SSEEvent,
    TimingHooks,
    ToolGateProxy,
    compute_cassette_key,
    iter_sse_events,
    normalize_request_payload,
)


async def _collect_stream(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, object],
) -> tuple[int, httpx.Headers, list[bytes]]:
    chunks: list[bytes] = []
    async with client.stream("POST", url, json=payload) as resp:
        async for chunk in resp.aiter_bytes():
            chunks.append(chunk)
        return resp.status_code, resp.headers, chunks


def test_canonical_normalization_and_sha256_equivalence() -> None:
    payload_a = {
        "messages": [
            {"content": "You are terse.", "role": "system"},
            {"role": "user", "content": "Read README.md"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {
                            "arguments": '{\n  "max_lines" : 20,\n  "path": "README.md"\n}',
                            "name": "read_file",
                        },
                    }
                ],
            },
        ],
        "model": "gpt-4o-mini",
        "temperature": 0,
        "seed": None,
        "tools": [
            {
                "function": {
                    "parameters": {
                        "properties": {
                            "path": {"type": "string"},
                            "max_lines": {"minimum": 1, "type": "integer"},
                        },
                        "required": ["path"],
                        "type": "object",
                    },
                    "name": "read_file",
                    "description": "",
                    "strict": None,
                }
            }
        ],
    }

    payload_b = {
        "model": "gpt-4o-mini",
        "stream": False,
        "temperature": 0.0,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "required": ["path"],
                        "properties": {
                            "max_lines": {"type": "integer", "minimum": 1},
                            "path": {"type": "string"},
                        },
                    },
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Read README.md"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_1",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"README.md","max_lines":20}',
                        },
                    }
                ],
            },
        ],
    }

    key_a = compute_cassette_key(payload_a)
    key_b = compute_cassette_key(payload_b)
    key_model = compute_cassette_key(ChatCompletionRequest.from_dict(payload_b))
    assert len(key_a) == 64
    assert key_a == key_b == key_model

    # Empty vs omitted tools normalize identically
    base = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}
    with_empty_tools = {**base, "tools": [], "tool_choice": None, "stream": False}
    assert compute_cassette_key(base) == compute_cassette_key(with_empty_tools)

    # Stream=True vs Stream=False must produce distinct keys
    assert compute_cassette_key({**base, "stream": True}) != compute_cassette_key(base)

    # Explicit null inside JSON Schema parameters must be preserved (not dropped)
    schema_with_null = {
        **base,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "fn",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": ["string", "null"], "default": None}},
                    },
                },
            }
        ],
    }
    schema_without_null = {
        **base,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "fn",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": ["string", "null"]}},
                    },
                },
            }
        ],
    }
    assert compute_cassette_key(schema_with_null) != compute_cassette_key(
        schema_without_null
    )

    # ignore_fields strips volatile fields deterministically
    req_u1 = {**base, "user": "u1", "trace_id": "t1"}
    req_u2 = {**base, "user": "u2", "trace_id": "t2"}
    assert compute_cassette_key(req_u1) != compute_cassette_key(req_u2)
    assert compute_cassette_key(
        req_u1, ignore_fields=("user", "trace_id")
    ) == compute_cassette_key(req_u2, ignore_fields=("user", "trace_id"))

    # Invalid JSON in historical tool arguments is preserved without crashing
    bad_args = {
        "model": "gpt-4o-mini",
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "f", "arguments": '{"a":'}}
                ],
            }
        ],
    }
    normalized_bad = normalize_request_payload(bad_args)
    assert normalized_bad["messages"][0]["tool_calls"][0]["function"]["arguments"] == '{"a":'

    with pytest.raises(ValueError, match="empty"):
        normalize_request_payload({})
    with pytest.raises(TypeError, match="Mapping"):
        normalize_request_payload("not-a-dict")  # type: ignore[arg-type]


async def test_sqlite_wal_store_persistence_crud_and_integrity(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "cassettes.db"
    req_stream = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": "stream test"}],
    }
    req_json = {
        "model": "gpt-4o",
        "stream": False,
        "messages": [{"role": "user", "content": "non-stream test"}],
    }

    chunks = (
        CassetteChunk(index=0, offset_ms=5.0, raw_sse=b'data: {"n":1}\n\n'),
        CassetteChunk(index=1, offset_ms=15.0, raw_sse=b'data: {"n":2}\n\n'),
        CassetteChunk(index=2, offset_ms=20.0, raw_sse=b"data: [DONE]\n\n"),
    )

    with CassetteStore(db_path) as store:
        assert store.is_open
        assert store.journal_mode == "wal"

        rec_stream = store.record_stream(
            req_stream,
            chunks,
            headers={"Content-Type": "text/event-stream; charset=utf-8", "X-Test": "1"},
            metadata={"done_received": True},
        )
        rec_json = store.record_response(
            req_json,
            b'{"id":"resp-1","choices":[]}',
            headers={"Content-Type": "application/json"},
            duration_ms=4.5,
        )

        assert store.count() == 2
        assert store.has(rec_stream.cassette_key)
        assert store.has_request(req_stream)
        assert rec_stream.raw_stream_bytes() == b"".join(c.raw_sse for c in chunks)
        assert [ev.data for ev in rec_stream.events()] == ['{"n":1}', '{"n":2}', "[DONE]"]

        # Concurrent reader on same WAL file
        with CassetteStore(db_path) as reader:
            fetched = reader.get_for_request(req_stream, strict=True)
            assert fetched is not None
            assert fetched.chunks == chunks
            assert fetched.headers_dict()["X-Test"] == "1"
            assert fetched.metadata == {"done_received": True}

            fetched_json = reader.get_for_request(req_json, strict=True)
            assert fetched_json is not None
            assert not fetched_json.is_stream
            assert fetched_json.body == b'{"id":"resp-1","choices":[]}'

        # Strict vs non-strict miss behavior
        missing_key = compute_cassette_key(
            {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "missing"}]}
        )
        assert store.get(missing_key, strict=False) is None
        with pytest.raises(CassetteMissError) as miss_exc:
            store.get(missing_key, strict=True)
        assert miss_exc.value.cassette_key == missing_key

        # overwrite=False guard
        with pytest.raises(CassetteError, match="already exists"):
            store.record_stream(req_stream, chunks, overwrite=False)

        # Stats & listing
        stats = store.stats()
        assert stats["total_cassettes"] == 2
        assert stats["streaming_cassettes"] == 1
        assert stats["non_streaming_cassettes"] == 1
        assert stats["total_chunks"] == 3
        assert len(store.list_cassettes(model="gpt-4o-mini")) == 1

        # Paced offline async chunk iterator
        t0 = time.monotonic()
        replayed = [
            c
            async for c in store.iter_replay_chunks(
                req_stream, strict=True, timing_scale=1.0
            )
        ]
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert replayed == list(chunks)
        assert elapsed_ms >= 15.0

        # Non-streaming cassette cannot be stream-replayed
        with pytest.raises(CassetteError, match="non-streaming"):
            async for _ in store.iter_replay_chunks(req_json, strict=True):
                pass

        # Deleting cassette cascades to chunks
        assert store.delete(rec_json.cassette_key)
        assert not store.has(rec_json.cassette_key)
        assert store.count() == 1

    # Re-open from disk and test corruption detection
    raw_conn = sqlite3.connect(db_path)
    raw_conn.execute(
        "DELETE FROM cassette_chunks WHERE cassette_key = ? AND chunk_index = 1",
        (rec_stream.cassette_key,),
    )
    raw_conn.commit()
    raw_conn.close()

    with CassetteStore(db_path) as reopened:
        with pytest.raises(CassetteCorruptionError, match="expected 3 chunks"):
            reopened.get(rec_stream.cassette_key, strict=True)
        assert reopened.clear() == 1
        assert reopened.count() == 0


async def test_proxy_record_shutdown_upstream_and_offline_byte_accurate_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "replay_cassettes.db"

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 5},
                    },
                    "required": ["path"],
                },
            },
        }
    ]
    turn1_req = {
        "model": "gpt-4o-mini",
        "stream": True,
        "tools": tools,
        "messages": [{"role": "user", "content": "Please read_file README.md"}],
    }
    utf8_req = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": "split utf8 & crlf"}],
    }
    raw_utf8_chunks = (
        b": keepalive\r\n\r\n",
        b'data: {"id":"u1","delta":"A\xf0\x9f',
        b'\x9a\x80\xe6\x97\xa5"}\r\n\r\n',
        b"data: [DONE]\r\n\r\n",
    )
    non_stream_req = {
        "model": "gpt-4o",
        "stream": False,
        "seed": 7,
        "messages": [{"role": "user", "content": "non-stream record"}],
    }

    # Phase 1: Record live requests against MockUpstreamServer
    async with MockUpstreamServer(
        MockUpstreamConfig(chunk_size=6, ttft_delay_ms=10.0, chunk_delay_ms=3.0)
    ) as upstream:
        async with ToolGateProxy(
            ProxyConfig(
                upstream_url=upstream.base_url,
                mode=ProxyMode.RECORD,
                cassette_path=db_path,
            )
        ) as record_proxy:
            async with httpx.AsyncClient() as client:
                # 1. Tool-call Turn 1
                st1, hdr1, rec_chunks_1 = await _collect_stream(
                    client, record_proxy.chat_completions_url, turn1_req
                )
                assert st1 == 200
                assert hdr1["X-ToolGate-Mode"] == "record"
                assert hdr1["X-ToolGate-Cassette-Hit"] == "false"
                key1 = hdr1["X-ToolGate-Cassette-Key"]
                rec_wire_1 = b"".join(rec_chunks_1)

                # Extract tool call to construct Turn 2
                events_1 = list(iter_sse_events(rec_chunks_1))
                assert events_1[-1].is_done
                parsed_1 = [
                    ChatCompletionChunk.from_dict(ev.parse_json())
                    for ev in events_1[:-1]
                ]
                call_id = next(
                    tc.id
                    for ch in parsed_1
                    for tc in ch.choices[0].delta.tool_calls
                    if tc.id
                )
                args_str = "".join(
                    tc.function.arguments
                    for ch in parsed_1
                    for tc in ch.choices[0].delta.tool_calls
                )
                turn2_req = {
                    "model": "gpt-4o-mini",
                    "stream": True,
                    "tools": tools,
                    "messages": [
                        {"role": "user", "content": "Please read_file README.md"},
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": args_str,
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": "ToolGate README body",
                        },
                    ],
                }
                st2, hdr2, rec_chunks_2 = await _collect_stream(
                    client, record_proxy.chat_completions_url, turn2_req
                )
                assert st2 == 200
                rec_wire_2 = b"".join(rec_chunks_2)
                assert hdr2["X-ToolGate-Cassette-Key"] != key1

                # 2. Split UTF-8, CRLF, and SSE comments
                upstream.enqueue_response(
                    MockResponseSpec(raw_sse_chunks=raw_utf8_chunks)
                )
                st3, _, rec_chunks_3 = await _collect_stream(
                    client, record_proxy.chat_completions_url, utf8_req
                )
                assert st3 == 200
                rec_wire_3 = b"".join(rec_chunks_3)
                assert rec_wire_3 == b"".join(raw_utf8_chunks)

                # 3. Non-streaming JSON completion
                ns_resp = await client.post(
                    record_proxy.chat_completions_url, json=non_stream_req
                )
                assert ns_resp.status_code == 200
                rec_ns_bytes = ns_resp.content

        assert len(upstream.requests) == 4

    # Phase 2: Upstream is completely shut down!
    assert not upstream.is_running

    # Inspect stored WAL DB and verify relative chunk offsets were captured
    with CassetteStore(db_path) as inspect_store:
        assert inspect_store.journal_mode == "wal"
        assert inspect_store.count() == 4
        stored_turn1 = inspect_store.get(key1, strict=True)
        assert stored_turn1 is not None
        assert len(stored_turn1.chunks) >= 3
        assert stored_turn1.chunks[0].offset_ms >= 8.0
        offsets = [c.offset_ms for c in stored_turn1.chunks]
        assert offsets == sorted(offsets)

    # Phase 3: Offline Replay Mode with zero upstream sockets and strict cache misses
    hook_events: list[str] = []
    hooks = TimingHooks(
        on_request_start=lambda t: hook_events.append(f"start:{t.cassette_key}"),
        on_upstream_headers=lambda t, s: hook_events.append(f"upstream:{s}"),
        on_first_token=lambda t, e, ts: hook_events.append("first"),
        on_complete=lambda t: hook_events.append(f"complete:{t.cassette_hit}"),
    )

    async with ToolGateProxy(
        ProxyConfig(
            upstream_url=None,
            mode=ProxyMode.REPLAY,
            cassette_path=db_path,
            strict_replay=True,
        ),
        hooks=hooks,
    ) as replay_proxy:
        # Prove zero upstream aiohttp ClientSession is allocated or ever called
        assert replay_proxy._client_session is None

        def _forbid_upstream_socket(*args: object, **kwargs: object) -> object:
            raise AssertionError("Upstream ClientSession must never be invoked in replay mode")

        monkeypatch.setattr(
            replay_proxy, "_ensure_client_session", _forbid_upstream_socket
        )

        # Equivalent request with reordered keys, explicit stream=True, and reordered args
        turn1_reordered = {
            "stream": True,
            "tools": [
                {
                    "function": {
                        "strict": None,
                        "parameters": {
                            "required": ["path"],
                            "properties": {
                                "limit": {"minimum": 5, "type": "integer"},
                                "path": {"type": "string"},
                            },
                            "type": "object",
                        },
                        "description": "Read a workspace file",
                        "name": "read_file",
                    },
                    "type": "function",
                }
            ],
            "messages": [{"content": "Please read_file README.md", "role": "user"}],
            "model": "gpt-4o-mini",
        }
        turn2_reordered = {
            **turn2_req,
            "messages": [
                turn2_req["messages"][0],
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps(
                                    json.loads(args_str), indent=2, sort_keys=False
                                ),
                            },
                        }
                    ],
                },
                turn2_req["messages"][2],
            ],
        }

        async with httpx.AsyncClient() as client:
            # 1. Replay Turn 1 & Turn 2 byte-for-byte
            rep_st1, rep_hdr1, rep_chunks_1 = await _collect_stream(
                client, replay_proxy.chat_completions_url, turn1_reordered
            )
            assert rep_st1 == 200
            assert rep_hdr1["X-ToolGate-Mode"] == "replay"
            assert rep_hdr1["X-ToolGate-Cassette-Hit"] == "true"
            assert rep_hdr1["X-ToolGate-Cassette-Key"] == key1
            assert b"".join(rep_chunks_1) == rec_wire_1

            rep_st2, rep_hdr2, rep_chunks_2 = await _collect_stream(
                client, replay_proxy.chat_completions_url, turn2_reordered
            )
            assert rep_st2 == 200
            assert rep_hdr2["X-ToolGate-Cassette-Hit"] == "true"
            assert b"".join(rep_chunks_2) == rec_wire_2

            # 2. Replay split UTF-8 + CRLF + comments stream byte-for-byte
            rep_st3, rep_hdr3, rep_chunks_3 = await _collect_stream(
                client, replay_proxy.chat_completions_url, utf8_req
            )
            assert rep_st3 == 200
            assert rep_hdr3["X-ToolGate-Cassette-Hit"] == "true"
            assert b"".join(rep_chunks_3) == rec_wire_3
            assert list(iter_sse_events(rep_chunks_3)) == [
                SSEEvent(data='{"id":"u1","delta":"A🚀日"}'),
                SSEEvent.done(),
            ]

            # 3. Replay non-streaming response byte-for-byte
            rep_ns = await client.post(
                replay_proxy.chat_completions_url, json=non_stream_req
            )
            assert rep_ns.status_code == 200
            assert rep_ns.headers["X-ToolGate-Cassette-Hit"] == "true"
            assert rep_ns.content == rec_ns_bytes

            # 4. Strict cache miss fails loudly with 404 cassette_miss
            miss_payload = {
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "never recorded prompt"}],
            }
            miss_resp = await client.post(
                replay_proxy.chat_completions_url, json=miss_payload
            )
            assert miss_resp.status_code == 404
            assert miss_resp.headers["X-ToolGate-Mode"] == "replay"
            assert miss_resp.headers["X-ToolGate-Cassette-Hit"] == "false"
            miss_body = miss_resp.json()
            assert miss_body["error"]["code"] == "cassette_miss"
            assert compute_cassette_key(miss_payload) in miss_body["error"]["message"]
            miss_tel = replay_proxy.get_telemetry(miss_resp.headers["X-ToolGate-Request-Id"])
            assert miss_tel is not None
            assert miss_tel.cassette_hit is False
            assert miss_tel.status_code == 404

            # 5. Non-cassette upstream passthrough routes blocked offline in strict replay
            models_resp = await client.get(f"{replay_proxy.base_url}/v1/models")
            assert models_resp.status_code == 503
            assert models_resp.json()["error"]["code"] == "offline_replay_mode"

            # 6. Local /health endpoint remains operational
            health_resp = await client.get(f"{replay_proxy.base_url}/health")
            assert health_resp.status_code == 200
            assert health_resp.json()["mode"] == "replay"

        # Upstream headers hook never fired during offline replay
        assert not any(ev.startswith("upstream:") for ev in hook_events)
        assert "first" in hook_events
        assert "complete:True" in hook_events


async def test_paced_replay_timing_and_concurrent_offline_replay(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "paced.db"
    payload_a = {
        "model": "gpt-4o-mini",
        "stream": True,
        "seed": 11,
        "messages": [{"role": "user", "content": "paced stream"}],
    }
    payload_b = {
        "model": "gpt-4o-mini",
        "stream": True,
        "seed": 22,
        "messages": [{"role": "user", "content": "concurrent stream"}],
    }

    with CassetteStore(db_path) as store:
        async with MockUpstreamServer(
            MockUpstreamConfig(ttft_delay_ms=25.0, chunk_delay_ms=10.0, chunk_size=5)
        ) as upstream:
            upstream.enqueue_response(MockResponseSpec(content="hello paced replay"))
            upstream.enqueue_response(MockResponseSpec(content="hello second stream"))
            async with ToolGateProxy(
                ProxyConfig(upstream_url=upstream.base_url, mode=ProxyMode.RECORD),
                cassette_store=store,
            ) as rec_proxy:
                async with httpx.AsyncClient() as client:
                    _, _, rec_a_chunks = await _collect_stream(
                        client, rec_proxy.chat_completions_url, payload_a
                    )
                    await _collect_stream(client, rec_proxy.chat_completions_url, payload_b)

        # Upstream stopped; replay with timing_scale=1.0
        async with ToolGateProxy(
            ProxyConfig(
                mode=ProxyMode.REPLAY,
                strict_replay=True,
                replay_timing_scale=1.0,
            ),
            cassette_store=store,
        ) as replay_proxy:
            async with httpx.AsyncClient() as client:
                status, headers, chunks = await _collect_stream(
                    client, replay_proxy.chat_completions_url, payload_a
                )
                assert status == 200
                assert b"".join(chunks) == b"".join(rec_a_chunks)
                tel = replay_proxy.get_telemetry(headers["X-ToolGate-Request-Id"])
                assert tel is not None
                assert tel.ttft_ms is not None and tel.ttft_ms >= 20.0
                assert tel.tpot_ms is not None and tel.tpot_ms >= 5.0
                assert tel.done_received

                # Concurrent offline replay requests
                results = await asyncio.gather(
                    _collect_stream(client, replay_proxy.chat_completions_url, payload_a),
                    _collect_stream(client, replay_proxy.chat_completions_url, payload_b),
                    _collect_stream(client, replay_proxy.chat_completions_url, payload_a),
                )
                for st, hdr, body_chunks in results:
                    assert st == 200
                    assert hdr["X-ToolGate-Cassette-Hit"] == "true"
                    assert list(iter_sse_events(body_chunks))[-1].is_done


async def test_record_skips_errors_and_incomplete_streams_and_non_strict_fallback(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "edge.db"
    err_payload = {
        "model": "gpt-4o-mini",
        "stream": False,
        "messages": [{"role": "user", "content": "rate-limit"}],
    }
    drop_payload = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": "drop-stream"}],
    }
    good_payload = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": "cached-ok"}],
    }
    miss_payload = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": "uncached-fallback"}],
    }

    with CassetteStore(db_path) as store:
        async with MockUpstreamServer() as upstream:
            async with ToolGateProxy(
                ProxyConfig(upstream_url=upstream.base_url, mode=ProxyMode.RECORD),
                cassette_store=store,
            ) as rec_proxy:
                async with httpx.AsyncClient() as client:
                    # 1. Upstream 429 is NOT recorded by default
                    upstream.enqueue_response(MockResponseSpec(status=429))
                    r429 = await client.post(rec_proxy.chat_completions_url, json=err_payload)
                    assert r429.status_code == 429
                    assert not store.has_request(err_payload)

                    # 2. Truncated SSE stream is NOT recorded
                    upstream.enqueue_response(
                        MockResponseSpec(raw_sse_chunks=(b'data: {"partial":1}\n',))
                    )
                    await _collect_stream(client, rec_proxy.chat_completions_url, drop_payload)
                    assert not store.has_request(drop_payload)

                    # 3. Healthy stream IS recorded
                    st_ok, _, _ = await _collect_stream(
                        client, rec_proxy.chat_completions_url, good_payload
                    )
                    assert st_ok == 200
                    assert store.has_request(good_payload)

            # Non-strict replay: hit stays offline; miss falls back to upstream
            upstream.clear_requests()
            async with ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    mode=ProxyMode.REPLAY,
                    strict_replay=False,
                ),
                cassette_store=store,
            ) as non_strict_proxy:
                async with httpx.AsyncClient() as client:
                    st_hit, hdr_hit, _ = await _collect_stream(
                        client, non_strict_proxy.chat_completions_url, good_payload
                    )
                    assert st_hit == 200
                    assert hdr_hit["X-ToolGate-Cassette-Hit"] == "true"
                    assert len(upstream.requests) == 0

                    st_miss, hdr_miss, miss_chunks = await _collect_stream(
                        client, non_strict_proxy.chat_completions_url, miss_payload
                    )
                    assert st_miss == 200
                    assert hdr_miss["X-ToolGate-Cassette-Hit"] == "false"
                    assert len(upstream.requests) == 1
                    assert list(iter_sse_events(miss_chunks))[-1].is_done


def test_proxy_cassette_config_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="upstream_url"):
        ProxyConfig(mode=ProxyMode.RECORD)
    with pytest.raises(ValueError, match="upstream_url"):
        ProxyConfig(mode=ProxyMode.PASSTHROUGH)
    with pytest.raises(ValueError, match="cassette_path"):
        ProxyConfig(mode=ProxyMode.REPLAY, cassette_path="   ")
    with pytest.raises(ValueError, match="replay_timing_scale"):
        ProxyConfig(mode=ProxyMode.REPLAY, replay_timing_scale=-1.0)

    with CassetteStore(":memory:") as store:
        with pytest.raises(ValueError, match="not both"):
            ToolGateProxy(
                ProxyConfig(mode=ProxyMode.REPLAY, cassette_path=tmp_path / "a.db"),
                cassette_store=store,
            )
