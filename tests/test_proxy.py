"""Integration and unit tests for ToolGate mock upstream and async streaming proxy."""

from __future__ import annotations

import asyncio
import json
import socket

import httpx
import pytest

from toolgate.mock_upstream import (
    MockResponseSpec,
    MockUpstreamConfig,
    MockUpstreamServer,
)
from toolgate.models import (
    ChatCompletionChunk,
    ChatCompletionResponse,
    ProxyMode,
    SSEEvent,
)
from toolgate.proxy import ProxyConfig, StreamTelemetry, TimingHooks, ToolGateProxy
from toolgate.sse_codec import iter_sse_events


def _find_unused_localhost_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _collect_stream_bytes(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, object],
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, httpx.Headers, list[bytes]]:
    chunks: list[bytes] = []
    async with client.stream("POST", url, json=payload, headers=headers) as resp:
        async for chunk in resp.aiter_bytes():
            chunks.append(chunk)
        return resp.status_code, resp.headers, chunks


async def test_ephemeral_ports_and_health_endpoints() -> None:
    async with MockUpstreamServer() as upstream:
        async with ToolGateProxy(ProxyConfig(upstream_url=upstream.base_url)) as proxy:
            assert upstream.is_running
            assert proxy.is_running
            assert upstream.port > 0
            assert proxy.port > 0
            assert upstream.port != proxy.port

            async with httpx.AsyncClient() as client:
                up_health = await client.get(f"{upstream.base_url}/health")
                px_health = await client.get(f"{proxy.base_url}/health")
                models_resp = await client.get(f"{proxy.base_url}/v1/models")

            assert up_health.status_code == 200
            assert up_health.json()["service"] == "toolgate-mock-upstream"
            assert px_health.status_code == 200
            assert px_health.json() == {
                "status": "ok",
                "service": "toolgate-proxy",
                "mode": "passthrough",
                "upstream_url": upstream.base_url,
            }
            assert models_resp.status_code == 200
            model_ids = [item["id"] for item in models_resp.json()["data"]]
            assert "gpt-4o-mini" in model_ids


async def test_streaming_text_exact_chunk_equivalence() -> None:
    payload = {
        "model": "gpt-4o-mini",
        "stream": True,
        "seed": 42,
        "stream_options": {"include_usage": True},
        "messages": [
            {"role": "system", "content": "Be deterministic."},
            {"role": "user", "content": "Explain SSE streaming concisely."},
        ],
    }

    async with MockUpstreamServer(MockUpstreamConfig(chunk_size=6)) as upstream:
        async with ToolGateProxy(ProxyConfig(upstream_url=upstream.base_url)) as proxy:
            async with httpx.AsyncClient() as client:
                up_status, _, up_chunks = await _collect_stream_bytes(
                    client, upstream.chat_completions_url, payload
                )
                px_status, px_headers, px_chunks = await _collect_stream_bytes(
                    client, proxy.chat_completions_url, payload
                )

            assert up_status == 200
            assert px_status == 200
            assert px_headers["X-ToolGate-Mode"] == "passthrough"
            req_id = px_headers["X-ToolGate-Request-Id"]
            assert req_id.startswith("tg-")

            up_wire = b"".join(up_chunks)
            px_wire = b"".join(px_chunks)
            assert px_wire == up_wire

            up_events = list(iter_sse_events(up_chunks))
            px_events = list(iter_sse_events(px_chunks))
            assert px_events == up_events
            assert len(px_events) >= 4
            assert px_events[-1].is_done

            decoded_chunks = [
                ChatCompletionChunk.from_dict(ev.parse_json())
                for ev in px_events[:-1]
            ]
            assembled_text = "".join(
                ch.choices[0].delta.content or ""
                for ch in decoded_chunks
                if ch.choices
            )
            assert "Explain SSE streaming concisely." in assembled_text
            assert decoded_chunks[-2].choices[0].finish_reason == "stop"
            assert decoded_chunks[-1].usage is not None
            assert decoded_chunks[-1].usage.total_tokens > 0

            telemetry = proxy.get_telemetry(req_id)
            assert telemetry is not None
            assert telemetry.done_received
            assert not telemetry.incomplete_frame
            assert telemetry.token_chunk_count == len(px_events) - 1
            assert telemetry.sse_event_count == len(px_events)
            assert telemetry.bytes_out == len(px_wire)


async def test_streaming_tool_call_and_multiturn_equivalence() -> None:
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
                        "max_lines": {"type": "integer", "minimum": 10},
                    },
                    "required": ["path"],
                },
            },
        }
    ]
    turn1_payload = {
        "model": "gpt-4o-mini",
        "stream": True,
        "tools": tools,
        "messages": [{"role": "user", "content": "Please read_file on README.md"}],
    }

    async with MockUpstreamServer(MockUpstreamConfig(chunk_size=7)) as upstream:
        async with ToolGateProxy(ProxyConfig(upstream_url=upstream.base_url)) as proxy:
            async with httpx.AsyncClient() as client:
                _, _, up_chunks_1 = await _collect_stream_bytes(
                    client, upstream.chat_completions_url, turn1_payload
                )
                _, _, px_chunks_1 = await _collect_stream_bytes(
                    client, proxy.chat_completions_url, turn1_payload
                )

                assert b"".join(px_chunks_1) == b"".join(up_chunks_1)
                events_1 = list(iter_sse_events(px_chunks_1))
                assert events_1[-1].is_done

                parsed_1 = [
                    ChatCompletionChunk.from_dict(ev.parse_json())
                    for ev in events_1[:-1]
                ]
                arg_fragments: list[str] = []
                tool_name: str | None = None
                call_id: str = ""
                for chunk in parsed_1:
                    for tc in chunk.choices[0].delta.tool_calls:
                        if tc.id:
                            call_id = tc.id
                        if tc.function.name:
                            tool_name = tc.function.name
                        arg_fragments.append(tc.function.arguments)

                assert tool_name == "read_file"
                assert call_id.startswith("call_")
                parsed_args = json.loads("".join(arg_fragments))
                assert parsed_args["path"] == "/workspace/sample.txt"
                assert parsed_args["max_lines"] == 10
                assert parsed_1[-1].choices[0].finish_reason == "tool_calls"

                turn2_payload = {
                    "model": "gpt-4o-mini",
                    "stream": True,
                    "tools": tools,
                    "messages": [
                        {"role": "user", "content": "Please read_file on README.md"},
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": "".join(arg_fragments),
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": "ToolGate README content",
                        },
                    ],
                }
                _, _, up_chunks_2 = await _collect_stream_bytes(
                    client, upstream.chat_completions_url, turn2_payload
                )
                _, _, px_chunks_2 = await _collect_stream_bytes(
                    client, proxy.chat_completions_url, turn2_payload
                )

                assert b"".join(px_chunks_2) == b"".join(up_chunks_2)
                events_2 = list(iter_sse_events(px_chunks_2))
                parsed_2 = [
                    ChatCompletionChunk.from_dict(ev.parse_json())
                    for ev in events_2[:-1]
                ]
                reply = "".join(ch.choices[0].delta.content or "" for ch in parsed_2)
                assert "ToolGate README content" in reply
                assert parsed_2[-1].choices[0].finish_reason == "stop"


async def test_non_streaming_equivalence_and_header_forwarding() -> None:
    payload = {
        "model": "gpt-4o",
        "stream": False,
        "seed": 99,
        "messages": [{"role": "user", "content": "Non-streaming check"}],
    }

    async with MockUpstreamServer() as upstream:
        async with ToolGateProxy(ProxyConfig(upstream_url=upstream.base_url)) as proxy:
            async with httpx.AsyncClient() as client:
                direct_resp = await client.post(
                    upstream.chat_completions_url, json=payload
                )
                proxy_resp = await client.post(
                    f"{proxy.chat_completions_url}?trace=1",
                    json=payload,
                    headers={
                        "Authorization": "Bearer local-test-token",
                        "X-Custom-Client": "toolgate-test",
                        "Connection": "keep-alive, X-Hop-Secret",
                        "X-Hop-Secret": "should-strip",
                    },
                )

            assert direct_resp.status_code == 200
            assert proxy_resp.status_code == 200
            assert proxy_resp.json() == direct_resp.json()
            parsed = ChatCompletionResponse.from_dict(proxy_resp.json())
            assert parsed.choices[0].finish_reason == "stop"

            recorded = upstream.requests[-1]
            assert recorded.query_string == "trace=1"
            assert recorded.headers["Authorization"] == "Bearer local-test-token"
            assert recorded.headers["X-Custom-Client"] == "toolgate-test"
            assert "X-Hop-Secret" not in recorded.headers
            assert recorded.headers["Host"] == f"{upstream.host}:{upstream.port}"

            telemetry = proxy.get_telemetry(proxy_resp.headers["X-ToolGate-Request-Id"])
            assert telemetry is not None
            assert not telemetry.stream
            assert telemetry.ttft_ms is None
            assert telemetry.tpot_ms is None
            assert telemetry.total_ms is not None and telemetry.total_ms >= 0.0


async def test_split_utf8_crlf_and_comments_stream_equivalence() -> None:
    raw_chunks = (
        b": keepalive\r\n\r\n",
        b'data: {"id":"c1","delta":"A\xf0\x9f',
        b'\x9a\x80\xe6\x97\xa5"}\r',
        b'\n\rdata: {"id":"c2","delta":"ok"}\r\n\r\n',
        b"data: [DONE]\r\n\r\n",
    )
    payload = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": "utf8 test"}],
    }

    async with MockUpstreamServer() as upstream:
        upstream.enqueue_response(MockResponseSpec(raw_sse_chunks=raw_chunks))
        async with ToolGateProxy(ProxyConfig(upstream_url=upstream.base_url)) as proxy:
            async with httpx.AsyncClient() as client:
                status, headers, received = await _collect_stream_bytes(
                    client, proxy.chat_completions_url, payload
                )

            assert status == 200
            wire = b"".join(received)
            assert wire == b"".join(raw_chunks)

            events = list(iter_sse_events(received))
            assert events == [
                SSEEvent(data='{"id":"c1","delta":"A🚀日"}'),
                SSEEvent(data='{"id":"c2","delta":"ok"}'),
                SSEEvent.done(),
            ]
            telemetry = proxy.get_telemetry(headers["X-ToolGate-Request-Id"])
            assert telemetry is not None
            assert telemetry.token_chunk_count == 2
            assert telemetry.sse_event_count == 3
            assert telemetry.done_received
            assert not telemetry.incomplete_frame


async def test_microsecond_ttft_tpot_timing_hooks_and_telemetry() -> None:
    hook_log: list[str] = []
    chunk_timestamps: list[int] = []

    def on_request_start(telemetry: StreamTelemetry) -> None:
        hook_log.append(f"start:{telemetry.request_id}")

    async def on_upstream_headers(telemetry: StreamTelemetry, status: int) -> None:
        await asyncio.sleep(0)
        hook_log.append(f"headers:{status}")

    def on_first_token(
        telemetry: StreamTelemetry, event: SSEEvent, timestamp_us: int
    ) -> None:
        hook_log.append(f"first:{telemetry.token_chunk_count}")

    async def on_chunk(
        telemetry: StreamTelemetry, event: SSEEvent, timestamp_us: int
    ) -> None:
        await asyncio.sleep(0)
        chunk_timestamps.append(timestamp_us)
        hook_log.append(f"chunk:{telemetry.token_chunk_count}")

    def on_complete(telemetry: StreamTelemetry) -> None:
        hook_log.append(f"complete:{telemetry.done_received}")

    hooks = TimingHooks(
        on_request_start=on_request_start,
        on_upstream_headers=on_upstream_headers,
        on_first_token=on_first_token,
        on_chunk=on_chunk,
        on_complete=on_complete,
    )

    upstream_cfg = MockUpstreamConfig(
        ttft_delay_ms=25.0,
        chunk_delay_ms=10.0,
        chunk_size=5,
    )
    payload = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": "Timing check"}],
    }

    async with MockUpstreamServer(upstream_cfg) as upstream:
        upstream.enqueue_response(MockResponseSpec(content="hello world again"))
        async with ToolGateProxy(
            ProxyConfig(upstream_url=upstream.base_url), hooks=hooks
        ) as proxy:
            async with httpx.AsyncClient() as client:
                status, headers, chunks = await _collect_stream_bytes(
                    client, proxy.chat_completions_url, payload
                )

            assert status == 200
            events = list(iter_sse_events(chunks))
            expected_tokens = len(events) - 1  # excludes [DONE]
            assert expected_tokens >= 4

            req_id = headers["X-ToolGate-Request-Id"]
            telemetry = proxy.get_telemetry(req_id)
            assert telemetry is not None
            assert telemetry.token_chunk_count == expected_tokens
            assert telemetry.timing.chunk_count == expected_tokens
            assert telemetry.ttft_ms is not None and telemetry.ttft_ms >= 20.0
            assert telemetry.tpot_ms is not None and telemetry.tpot_ms >= 6.0
            assert telemetry.total_ms is not None and telemetry.total_ms >= telemetry.ttft_ms
            assert telemetry.upstream_header_ms is not None
            assert telemetry.timing.request_start_us <= (telemetry.upstream_request_start_us or 0)
            assert (telemetry.upstream_request_start_us or 0) <= (
                telemetry.upstream_headers_us or 0
            )
            assert (telemetry.upstream_headers_us or 0) <= (
                telemetry.timing.first_token_us or 0
            )
            assert (telemetry.timing.first_token_us or 0) <= (
                telemetry.timing.last_token_us or 0
            )
            assert (telemetry.timing.last_token_us or 0) <= (telemetry.stream_end_us or 0)
            assert len(chunk_timestamps) == expected_tokens
            assert chunk_timestamps == sorted(chunk_timestamps)

            assert hook_log[0] == f"start:{req_id}"
            assert hook_log[1] == "headers:200"
            assert hook_log[2] == "first:1"
            assert hook_log[3] == "chunk:1"
            assert hook_log[-1] == "complete:True"
            serialized = telemetry.to_dict()
            assert serialized["request_id"] == req_id
            assert serialized["done_received"] is True


async def test_mock_upstream_determinism_and_factory() -> None:
    seen_models: list[str] = []

    async def dynamic_factory(chat_req, raw_req):
        seen_models.append(chat_req.model)
        return MockResponseSpec(content=f"dynamic:{chat_req.model}")

    req_a = {
        "model": "gpt-4o-mini",
        "stream": True,
        "seed": 1,
        "messages": [{"role": "user", "content": "same prompt"}],
    }
    req_b = {
        "model": "gpt-4o-mini",
        "stream": True,
        "seed": 2,
        "messages": [{"role": "user", "content": "same prompt"}],
    }

    async with MockUpstreamServer() as upstream:
        async with httpx.AsyncClient() as client:
            _, _, first = await _collect_stream_bytes(
                client, upstream.chat_completions_url, req_a
            )
            _, _, second = await _collect_stream_bytes(
                client, upstream.chat_completions_url, req_a
            )
            _, _, third = await _collect_stream_bytes(
                client, upstream.chat_completions_url, req_b
            )

        assert b"".join(first) == b"".join(second)
        assert b"".join(first) != b"".join(third)

    async with MockUpstreamServer(response_factory=dynamic_factory) as factory_upstream:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                factory_upstream.chat_completions_url,
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
            )
        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == "dynamic:gpt-4o"
        assert seen_models == ["gpt-4o"]


async def test_proxy_error_paths_and_midstream_drop_recovery() -> None:
    async with MockUpstreamServer() as upstream:
        async with ToolGateProxy(
            ProxyConfig(
                upstream_url=upstream.base_url,
                read_timeout_s=0.1,
                max_frame_bytes=512,
            )
        ) as proxy:
            async with httpx.AsyncClient() as client:
                # 1. Invalid JSON body -> 400 before hitting upstream
                bad_json = await client.post(
                    proxy.chat_completions_url,
                    content=b"{not-json",
                    headers={"Content-Type": "application/json"},
                )
                assert bad_json.status_code == 400
                assert bad_json.json()["error"]["code"] == "invalid_json"
                assert len(upstream.requests) == 0

                # 2. Invalid ChatCompletionRequest -> 400 before hitting upstream
                bad_req = await client.post(
                    proxy.chat_completions_url,
                    json={"model": "gpt-4o", "messages": []},
                )
                assert bad_req.status_code == 400
                assert bad_req.json()["error"]["code"] == "invalid_request"
                assert len(upstream.requests) == 0

                # 3. Upstream 429 JSON error passes through intact even if stream=True
                upstream.enqueue_response(
                    MockResponseSpec(
                        status=429,
                        headers={"Retry-After": "2"},
                        json_body={
                            "error": {
                                "message": "Rate limit exceeded",
                                "type": "rate_limit_error",
                                "code": "rate_limit",
                            }
                        },
                    )
                )
                rate_limited = await client.post(
                    proxy.chat_completions_url,
                    json={
                        "model": "gpt-4o-mini",
                        "stream": True,
                        "messages": [{"role": "user", "content": "rate limit"}],
                    },
                )
                assert rate_limited.status_code == 429
                assert rate_limited.headers["Retry-After"] == "2"
                assert rate_limited.json()["error"]["code"] == "rate_limit"

                # 4. Upstream read timeout -> 504 Gateway Timeout
                upstream.enqueue_response(
                    MockResponseSpec(content="slow", ttft_delay_ms=250.0)
                )
                timed_out = await client.post(
                    proxy.chat_completions_url,
                    json={
                        "model": "gpt-4o-mini",
                        "stream": False,
                        "messages": [{"role": "user", "content": "slow"}],
                    },
                )
                assert timed_out.status_code == 504
                assert timed_out.json()["error"]["code"] == "upstream_timeout"

                # 5. Truncated SSE frame without EOF blank line or [DONE]
                upstream.enqueue_response(
                    MockResponseSpec(
                        raw_sse_chunks=(b'data: {"partial": true}\n',),
                    )
                )
                trunc_status, trunc_headers, _ = await _collect_stream_bytes(
                    client,
                    proxy.chat_completions_url,
                    {
                        "model": "gpt-4o-mini",
                        "stream": True,
                        "messages": [{"role": "user", "content": "truncated"}],
                    },
                )
                assert trunc_status == 200
                trunc_tel = proxy.get_telemetry(trunc_headers["X-ToolGate-Request-Id"])
                assert trunc_tel is not None
                assert not trunc_tel.done_received
                assert trunc_tel.incomplete_frame

                # 6. Force-closed mid-stream TCP drop
                upstream.enqueue_response(
                    MockResponseSpec(
                        content="this will drop mid stream cleanly",
                        chunk_size=5,
                        drop_after_chunks=2,
                        force_close_on_drop=True,
                    )
                )
                with pytest.raises(httpx.RemoteProtocolError):
                    await _collect_stream_bytes(
                        client,
                        proxy.chat_completions_url,
                        {
                            "model": "gpt-4o-mini",
                            "stream": True,
                            "messages": [{"role": "user", "content": "drop"}],
                        },
                    )
                drop_tel = proxy.telemetry[-1]
                assert drop_tel.incomplete_frame
                assert drop_tel.token_chunk_count == 2
                assert "Upstream stream interrupted" in (drop_tel.error or "")

                # 7. Oversized SSE frame blocked by max_frame_bytes=512
                upstream.enqueue_response(
                    MockResponseSpec(raw_sse_chunks=(b"data: " + b"x" * 600 + b"\n\n",))
                )
                with pytest.raises(httpx.RemoteProtocolError):
                    await _collect_stream_bytes(
                        client,
                        proxy.chat_completions_url,
                        {
                            "model": "gpt-4o-mini",
                            "stream": True,
                            "messages": [{"role": "user", "content": "oversize"}],
                        },
                    )
                oversize_tel = proxy.telemetry[-1]
                assert oversize_tel.incomplete_frame
                assert "exceeded limit" in (oversize_tel.error or "")

                # 7b. Invalid UTF-8 mid-stream aborted cleanly
                upstream.enqueue_response(
                    MockResponseSpec(raw_sse_chunks=(b"data: \xff\n\n",))
                )
                with pytest.raises(httpx.RemoteProtocolError):
                    await _collect_stream_bytes(
                        client,
                        proxy.chat_completions_url,
                        {
                            "model": "gpt-4o-mini",
                            "stream": True,
                            "messages": [{"role": "user", "content": "bad-utf8"}],
                        },
                    )
                utf8_tel = proxy.telemetry[-1]
                assert utf8_tel.incomplete_frame
                assert "Invalid UTF-8" in (utf8_tel.error or "")

                # 8. Proxy remains completely healthy after all faults
                healthy_status, _, healthy_chunks = await _collect_stream_bytes(
                    client,
                    proxy.chat_completions_url,
                    {
                        "model": "gpt-4o-mini",
                        "stream": True,
                        "messages": [{"role": "user", "content": "recovered"}],
                    },
                )
                assert healthy_status == 200
                assert list(iter_sse_events(healthy_chunks))[-1].is_done


async def test_proxy_unreachable_upstream_and_unsupported_mode() -> None:
    dead_port = _find_unused_localhost_port()
    async with ToolGateProxy(
        ProxyConfig(upstream_url=f"http://127.0.0.1:{dead_port}", connect_timeout_s=1.0)
    ) as dead_proxy:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                dead_proxy.chat_completions_url,
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            models_resp = await client.get(f"{dead_proxy.base_url}/v1/models")

        assert resp.status_code == 502
        assert resp.json()["error"]["code"] == "upstream_unavailable"
        assert models_resp.status_code == 502
        assert dead_proxy.telemetry[-1].status_code == 502

    async with ToolGateProxy(
        ProxyConfig(
            upstream_url=f"http://127.0.0.1:{dead_port}",
            mode=ProxyMode.REPLAY,
        )
    ) as replay_proxy:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                replay_proxy.chat_completions_url,
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        assert resp.status_code == 501
        assert resp.json()["error"]["code"] == "unsupported_mode"


async def test_concurrent_streaming_requests_isolation() -> None:
    async with MockUpstreamServer(
        MockUpstreamConfig(chunk_delay_ms=2.0, chunk_size=6)
    ) as upstream:
        async with ToolGateProxy(ProxyConfig(upstream_url=upstream.base_url)) as proxy:
            async with httpx.AsyncClient() as client:
                async def run_one(idx: int) -> tuple[str, str, list[bytes]]:
                    payload = {
                        "model": "gpt-4o-mini",
                        "stream": True,
                        "seed": idx,
                        "messages": [{"role": "user", "content": f"worker-{idx}"}],
                    }
                    _, headers, chunks = await _collect_stream_bytes(
                        client, proxy.chat_completions_url, payload
                    )
                    return headers["X-ToolGate-Request-Id"], f"worker-{idx}", chunks

                results = await asyncio.gather(*(run_one(i) for i in range(5)))

            request_ids = {req_id for req_id, _, _ in results}
            assert len(request_ids) == 5
            for req_id, expected_marker, chunks in results:
                events = list(iter_sse_events(chunks))
                assert events[-1].is_done
                content = "".join(
                    ChatCompletionChunk.from_dict(ev.parse_json())
                    .choices[0]
                    .delta.content
                    or ""
                    for ev in events[:-1]
                )
                assert expected_marker in content
                tel = proxy.get_telemetry(req_id)
                assert tel is not None
                assert tel.done_received
                assert not tel.incomplete_frame


def test_config_and_spec_validation_guards() -> None:
    with pytest.raises(ValueError, match="upstream_url"):
        ProxyConfig(upstream_url="ftp://127.0.0.1:8080")
    with pytest.raises(ValueError, match="port"):
        ProxyConfig(upstream_url="http://127.0.0.1:8080", port=70000)
    with pytest.raises(ValueError, match="connect_timeout_s"):
        ProxyConfig(upstream_url="http://127.0.0.1:8080", connect_timeout_s=0)
    with pytest.raises(ValueError, match="chunk_size"):
        MockUpstreamConfig(chunk_size=0)
    with pytest.raises(ValueError, match="status"):
        MockResponseSpec(status=99)
    with pytest.raises(ValueError, match="drop_after_chunks"):
        MockResponseSpec(drop_after_chunks=-1)


async def test_telemetry_history_bounding_and_clear() -> None:
    async with MockUpstreamServer() as upstream:
        async with ToolGateProxy(
            ProxyConfig(upstream_url=upstream.base_url, max_telemetry_history=2)
        ) as proxy:
            async with httpx.AsyncClient() as client:
                ids: list[str] = []
                for idx in range(3):
                    resp = await client.post(
                        proxy.chat_completions_url,
                        json={
                            "model": "gpt-4o-mini",
                            "messages": [{"role": "user", "content": f"msg-{idx}"}],
                        },
                    )
                    assert resp.status_code == 200
                    ids.append(resp.headers["X-ToolGate-Request-Id"])

            assert len(proxy.telemetry) == 2
            assert proxy.get_telemetry(ids[0]) is None
            assert proxy.get_telemetry(ids[1]) is not None
            assert proxy.get_telemetry(ids[2]) is not None
            proxy.clear_telemetry()
            assert proxy.telemetry == []
