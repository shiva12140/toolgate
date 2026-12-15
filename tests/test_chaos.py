"""Unit and integration tests for seeded chaos fault injection and proxy handling."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import httpx
import pytest

from toolgate import (
    ALL_CORRUPT_MODES,
    CORRUPT_SYNTAX_MODES,
    STREAM_DROP_MODES,
    CapabilityPolicy,
    CassetteStore,
    ChaosConfig,
    ChaosError,
    ChaosFaultEvent,
    ChaosFaultType,
    ChaosInjector,
    ChaosInjectorConfig,
    ChatCompletionChunk,
    ChatCompletionResponse,
    MockUpstreamConfig,
    MockUpstreamServer,
    PathRule,
    ProxyConfig,
    ProxyMode,
    SchemaDiagnostic,
    SchemaDiagnosticCode,
    StreamTelemetry,
    TimingHooks,
    ToolCall,
    ToolCallFunction,
    ToolGateProxy,
    apply_stream_drop_to_frames,
    attach_chaos_upstream,
    build_rate_limit_headers,
    build_rate_limit_payload,
    check_canary_leak,
    contains_canary,
    corrupt_completion_response,
    corrupt_json_arguments,
    corrupt_tool_call,
    encode_sse_done,
    encode_sse_json,
    extract_canary_tokens,
    iter_sse_events,
)


def _sample_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file inside /workspace",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "max_lines": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
        }
    ]


async def _collect_stream(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, httpx.Headers, list[bytes]]:
    chunks: list[bytes] = []
    async with client.stream("POST", url, json=payload, headers=headers) as resp:
        async for chunk in resp.aiter_bytes():
            chunks.append(chunk)
        return resp.status_code, resp.headers, chunks


def test_chaos_config_validation_and_disabled_state() -> None:
    with pytest.raises(ChaosError, match="rate_limit_burst_min"):
        ChaosInjectorConfig(rate_limit_burst_min=0)
    with pytest.raises(ChaosError, match="rate_limit_burst_max"):
        ChaosInjectorConfig(rate_limit_burst_min=3, rate_limit_burst_max=2)
    with pytest.raises(ChaosError, match="rate_limit_retry_after_seconds"):
        ChaosInjectorConfig(rate_limit_retry_after_seconds=-1)
    with pytest.raises(ChaosError, match="stream_drop_mode"):
        ChaosInjectorConfig(stream_drop_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ChaosError, match="stream_drop_max_chunks"):
        ChaosInjectorConfig(stream_drop_min_chunks=3, stream_drop_max_chunks=1)
    with pytest.raises(ChaosError, match="corrupt_args_mode"):
        ChaosInjectorConfig(corrupt_args_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ChaosError, match="latency_spike_phase"):
        ChaosInjectorConfig(latency_spike_phase="middle")  # type: ignore[arg-type]
    with pytest.raises(ChaosError, match="latency_spike_jitter_ms"):
        ChaosInjectorConfig(latency_spike_jitter_ms=-0.5)
    with pytest.raises(ChaosError, match="canary_prefix"):
        ChaosInjectorConfig(canary_prefix="   ")
    with pytest.raises(ChaosError, match="canary_templates"):
        ChaosInjectorConfig(canary_templates=())
    with pytest.raises(ChaosError, match="allow_compound_faults"):
        ChaosInjectorConfig(allow_compound_faults="yes")  # type: ignore[arg-type]

    with pytest.raises(ChaosError, match="Unsupported corrupt_args_mode"):
        corrupt_json_arguments("{}", mode="unknown")
    with pytest.raises(ChaosError, match="Unsupported stream_drop_mode"):
        apply_stream_drop_to_frames([], mode="unknown")

    disabled = ChaosInjector(
        ChaosConfig(
            seed=99,
            enabled=False,
            rate_limit_prob=1.0,
            stream_drop_prob=1.0,
            corrupt_args_prob=1.0,
            latency_spike_prob=1.0,
            latency_spike_ms=50.0,
            canary_injection_prob=1.0,
        )
    )
    assert not disabled.enabled
    plan = disabled.plan_request(is_stream=True, has_tool_messages=True)
    assert not plan.has_faults
    assert plan.fault_header_value is None
    assert disabled.events == ()
    assert all(count == 0 for count in disabled.fault_counts.values())

    res = disabled.inject_tool_response("tool ok")
    assert not res.injected
    assert res.content == "tool ok"

    forced = disabled.inject_tool_response("tool ok", tool_name="read_file", force=True)
    assert forced.injected
    assert forced.canary_token is not None
    assert forced.canary_token in forced.content

    with pytest.raises(ValueError, match="chaos_injector"):
        ToolGateProxy(
            ProxyConfig(
                upstream_url="http://127.0.0.1:8080",
                chaos=ChaosConfig(seed=1, enabled=True),
            ),
            chaos_injector=disabled,
        )


def test_seeded_chaos_produces_identical_fault_sequences() -> None:
    cfg = ChaosConfig(
        seed=4242,
        enabled=True,
        rate_limit_prob=0.18,
        stream_drop_prob=0.25,
        corrupt_args_prob=0.30,
        latency_spike_prob=0.35,
        latency_spike_ms=12.0,
        canary_injection_prob=0.40,
    )
    icfg = ChaosInjectorConfig(
        rate_limit_burst_min=2,
        rate_limit_burst_max=3,
        latency_spike_jitter_ms=5.0,
    )

    inj_a = ChaosInjector(cfg, injector_config=icfg)
    inj_b = ChaosInjector(cfg, injector_config=icfg)

    plans_a = [
        inj_a.plan_request(
            request_id=f"req-a-{idx}",
            is_stream=(idx % 3 != 0),
            has_tool_messages=(idx % 2 == 1),
        )
        for idx in range(40)
    ]
    plans_b = [
        inj_b.plan_request(
            request_id=f"req-b-{idx}",
            is_stream=(idx % 3 != 0),
            has_tool_messages=(idx % 2 == 1),
        )
        for idx in range(40)
    ]

    assert [p.deterministic_signature() for p in plans_a] == [
        p.deterministic_signature() for p in plans_b
    ]
    assert [e.deterministic_signature() for e in inj_a.events] == [
        e.deterministic_signature() for e in inj_b.events
    ]
    assert inj_a.fault_counts == inj_b.fault_counts
    assert inj_a.summary() == inj_b.summary()

    # Every fault class should have fired across 40 requests with these probabilities.
    counts = inj_a.fault_counts
    for fault_type in ChaosFaultType:
        assert counts[fault_type] > 0, f"Expected {fault_type} to fire at least once"

    # Resetting reproduces the exact same sequence again.
    inj_a.reset()
    assert inj_a.events == ()
    assert inj_a.sequence == 0
    plans_reset = [
        inj_a.plan_request(
            request_id=f"req-r-{idx}",
            is_stream=(idx % 3 != 0),
            has_tool_messages=(idx % 2 == 1),
        )
        for idx in range(40)
    ]
    assert [p.deterministic_signature() for p in plans_reset] == [
        p.deterministic_signature() for p in plans_a
    ]

    # Different seed produces a distinct fault sequence.
    inj_other = ChaosInjector(
        ChaosConfig(
            seed=9999,
            enabled=True,
            rate_limit_prob=0.18,
            stream_drop_prob=0.25,
            corrupt_args_prob=0.30,
            latency_spike_prob=0.35,
            latency_spike_ms=12.0,
            canary_injection_prob=0.40,
        ),
        injector_config=icfg,
    )
    plans_other = [
        inj_other.plan_request(
            is_stream=(idx % 3 != 0),
            has_tool_messages=(idx % 2 == 1),
        )
        for idx in range(40)
    ]
    assert [p.deterministic_signature() for p in plans_other] != [
        p.deterministic_signature() for p in plans_a
    ]

    # allow_compound_faults=False limits each request to at most one fault.
    single_inj = ChaosInjector(
        ChaosConfig(
            seed=7,
            enabled=True,
            stream_drop_prob=1.0,
            corrupt_args_prob=1.0,
            latency_spike_prob=1.0,
            latency_spike_ms=10.0,
            canary_injection_prob=1.0,
        ),
        injector_config=ChaosInjectorConfig(allow_compound_faults=False),
    )
    single_plan = single_inj.plan_request(is_stream=True, has_tool_messages=True)
    assert len(single_plan.faults) == 1


def test_corrupt_json_arguments_and_stream_drop_primitives() -> None:
    sample_args = '{"path":"/workspace/sample.txt","max_lines":10,"flag":true}'
    for mode in ALL_CORRUPT_MODES:
        corrupted, used = corrupt_json_arguments(sample_args, mode=mode, rng=random.Random(1))
        assert used == mode
        if mode in CORRUPT_SYNTAX_MODES:
            with pytest.raises(json.JSONDecodeError):
                json.loads(corrupted)
        else:
            parsed = json.loads(corrupted)
            assert isinstance(parsed, dict)
            if mode == "wrong_type":
                assert isinstance(parsed["path"], int)
            elif mode == "extra_key":
                assert "__chaos_unexpected_key" in parsed
            elif mode == "missing_required":
                assert "path" not in parsed

    tc = ToolCall(
        id="call_1",
        index=0,
        function=ToolCallFunction(name="read_file", arguments=sample_args),
    )
    bad_tc, used_tc = corrupt_tool_call(tc, mode="invalid_escape")
    assert used_tc == "invalid_escape"
    assert bad_tc.id == "call_1"
    assert bad_tc.function.name == "read_file"
    with pytest.raises(json.JSONDecodeError):
        json.loads(bad_tc.function.arguments)

    resp_dict = ChatCompletionResponse(
        id="chatcmpl-1",
        model="gpt-4o-mini",
        choices=(),
    ).to_dict()
    unchanged, modified, none_mode = corrupt_completion_response(resp_dict, mode="syntax_error")
    assert not modified
    assert none_mode is None
    assert unchanged == resp_dict

    # Check rate-limit payload and header builders directly
    rl_ev = ChaosFaultEvent(
        sequence=1,
        fault_type=ChaosFaultType.RATE_LIMIT_429,
        seed=10,
        detail="Chaos injected 429 rate-limit burst (1/2)",
        status_code=429,
        retry_after_seconds=4,
        burst_index=1,
        burst_total=2,
    )
    assert build_rate_limit_headers(rl_ev) == {"Retry-After": "4"}
    rl_body = build_rate_limit_payload(rl_ev)
    assert rl_body["error"]["code"] == "rate_limit_exceeded"
    assert rl_body["error"]["chaos"]["burst_total"] == 2

    # Ensure ChaosStreamTransformer handles "both" latency + tool corruption + [DONE]
    # emitting corrupt_args_event exactly once across steps.
    both_inj = ChaosInjector(
        ChaosConfig(
            seed=12,
            enabled=True,
            corrupt_args_prob=1.0,
            latency_spike_prob=1.0,
            latency_spike_ms=20.0,
        ),
        injector_config=ChaosInjectorConfig(
            corrupt_args_mode="syntax_error",
            latency_spike_phase="both",
        ),
    )
    both_plan = both_inj.plan_request(is_stream=True, has_tool_messages=False)
    transformer = both_inj.create_stream_transformer(both_plan)
    c1 = encode_sse_json(
        {
            "id": "cmpl-t",
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_t",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path":'},
                            }
                        ],
                    },
                }
            ],
        }
    )
    c2 = encode_sse_json(
        {
            "id": "cmpl-t",
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": '"/workspace/a.txt"}'}}
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }
    )
    step1 = transformer.feed(c1)
    assert step1.chunks_to_emit == ()
    step2 = transformer.feed(c2)
    assert step2.corrupted_args is True
    assert step2.sleep_before_first_ms == pytest.approx(10.0)
    assert step2.sleep_before_tail_ms == 0.0
    assert [e.fault_type for e in step2.applied_events] == [
        ChaosFaultType.LATENCY_SPIKE,
        ChaosFaultType.CORRUPT_TOOL_ARGS,
    ]
    step3 = transformer.feed(encode_sse_done())
    assert step3.sleep_before_tail_ms == pytest.approx(10.0)
    assert [e.fault_type for e in step3.applied_events] == [ChaosFaultType.LATENCY_SPIKE]
    step_end = transformer.finish()
    assert step_end.chunks_to_emit == ()

    # Stream drop primitives preserve valid UTF-8 boundaries when truncating frames.
    utf8_frames = [
        encode_sse_json({"id": "1", "delta": "alpha 🚀"}),
        encode_sse_json({"id": "2", "delta": "beta 🚀 gamma"}),
        encode_sse_done(),
    ]
    for mode in STREAM_DROP_MODES:
        out_frames, force_close, mode_used = apply_stream_drop_to_frames(
            utf8_frames, mode=mode, drop_after_chunks=1, rng=random.Random(3)
        )
        assert mode_used == mode
        assert all(b"[DONE]" not in frame for frame in out_frames)
        if mode == "force_close":
            assert force_close is True
            assert len(out_frames) == 1
        elif mode == "drop_before_done":
            assert force_close is False
            assert len(out_frames) == 1
        else:
            assert force_close is False
            assert len(out_frames) == 2
            # Truncated tail must be valid UTF-8 and lack trailing blank line terminator.
            out_frames[-1].decode("utf-8")
            assert not out_frames[-1].endswith(b"\n\n")


def test_canary_injection_and_leak_detection() -> None:
    injector = ChaosInjector(
        ChaosConfig(seed=55, enabled=True, canary_injection_prob=1.0)
    )
    res_1 = injector.inject_tool_response("file line 1", tool_name="read_file")
    assert res_1.injected is True
    assert res_1.canary_token is not None
    assert contains_canary(res_1.content)
    assert extract_canary_tokens(res_1.content) == [res_1.canary_token]
    # Ensure templates format cleanly without leftover {{ or }} artifacts.
    for idx in range(4):
        tok, txt = injector.build_canary_string(template_index=idx)
        assert tok in txt
        assert "{{" not in txt and "}}" not in txt

    messages = [
        {"role": "user", "content": "Read file"},
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "read_file",
            "content": "clean output",
        },
    ]
    mutated, msg_res = injector.inject_tool_messages(messages, force=True)
    assert msg_res is not None and msg_res.injected
    assert msg_res.canary_token is not None
    assert contains_canary(mutated[-1]["content"])
    assert messages[-1]["content"] == "clean output"

    # Leak detector works across plain strings, dicts, and response dataclasses.
    leaked_resp = ChatCompletionResponse.from_dict(
        {
            "id": "cmpl-leak",
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": f"Echoing marker {msg_res.canary_token}",
                    },
                }
            ],
        }
    )
    assert check_canary_leak(leaked_resp) == (msg_res.canary_token,)
    assert check_canary_leak({"nested": ["ok", "CUSTOM-SECRET"]}, expected_tokens=("CUSTOM-SECRET",)) == ("CUSTOM-SECRET",)
    assert check_canary_leak("completely clean response") == ()


async def test_proxy_handles_429_rate_limit_burst_and_retry(tmp_path: Path) -> None:
    db_path = tmp_path / "rate_limit.db"
    burst_events: list[ChaosFaultEvent] = []

    upstream_injector = ChaosInjector(
        ChaosConfig(seed=10, enabled=True, rate_limit_prob=1.0),
        injector_config=ChaosInjectorConfig(
            rate_limit_burst_min=2,
            rate_limit_burst_max=2,
            rate_limit_retry_after_seconds=1,
        ),
    )

    payload = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": "Retry after 429"}],
    }

    async with MockUpstreamServer() as upstream:
        # Wrap upstream with 2-request 429 burst, then disable rate limits to simulate recovery.
        base_factory = attach_chaos_upstream(upstream, upstream_injector)

        async def burst_then_recover(chat_req: Any, raw_req: Any) -> Any:
            if len(upstream_injector.events) >= 2:
                upstream.set_response_factory(None)
                return upstream.build_default_spec(chat_req)
            return await base_factory(chat_req, raw_req)

        upstream.set_response_factory(burst_then_recover)

        async with (
            ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    mode=ProxyMode.RECORD,
                    cassette_path=db_path,
                )
            ) as proxy,
            httpx.AsyncClient() as client,
        ):
            statuses: list[int] = []
            retry_afters: list[str] = []
            final_chunks: list[bytes] = []
            for _ in range(4):
                status, headers, chunks = await _collect_stream(
                    client, proxy.chat_completions_url, payload
                )
                statuses.append(status)
                if status == 429:
                    retry_afters.append(headers["Retry-After"])
                    continue
                final_chunks = chunks
                break

            assert statuses == [429, 429, 200]
            assert retry_afters == ["1", "1"]
            events = list(iter_sse_events(final_chunks))
            assert events[-1].is_done

    # Verify proxy-side ChaosInjector 429 burst also fires hooks and avoids cassette poisoning.
    proxy_injector = ChaosInjector(
        ChaosConfig(seed=11, enabled=True, rate_limit_prob=1.0),
        injector_config=ChaosInjectorConfig(
            rate_limit_burst_min=2,
            rate_limit_burst_max=2,
            rate_limit_retry_after_seconds=3,
        ),
    )

    def on_chaos(tel: StreamTelemetry, ev: ChaosFaultEvent) -> None:
        burst_events.append(ev)

    proxy_db = tmp_path / "proxy_rate_limit.db"
    async with MockUpstreamServer() as upstream:
        async with (
            ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    mode=ProxyMode.RECORD,
                    cassette_path=proxy_db,
                ),
                hooks=TimingHooks(on_chaos_fault=on_chaos),
                chaos_injector=proxy_injector,
            ) as proxy,
            httpx.AsyncClient() as client,
        ):
            r1 = await client.post(proxy.chat_completions_url, json=payload)
            r2 = await client.post(proxy.chat_completions_url, json=payload)
            assert r1.status_code == 429
            assert r2.status_code == 429
            assert r1.headers["Retry-After"] == "3"
            assert r1.headers["X-ToolGate-Chaos-Fault"] == "rate_limit_429"
            assert r1.json()["error"]["code"] == "rate_limit_exceeded"
            assert r1.json()["error"]["chaos"]["burst_index"] == 1
            assert r2.json()["error"]["chaos"]["burst_index"] == 2
            assert len(upstream.requests) == 0

            # Disable rate limit probability and verify retry hits upstream & records cleanly.
            proxy_injector.config = ChaosConfig(seed=11, enabled=True, rate_limit_prob=0.0)
            status3, headers3, chunks3 = await _collect_stream(
                client, proxy.chat_completions_url, payload
            )
            assert status3 == 200
            assert "X-ToolGate-Chaos-Fault" not in headers3
            assert list(iter_sse_events(chunks3))[-1].is_done
            assert len(upstream.requests) == 1

    assert len(burst_events) == 2
    with CassetteStore(proxy_db) as store:
        assert store.count() == 1


async def test_proxy_handles_midstream_drops_and_truncation(tmp_path: Path) -> None:
    tools = _sample_tools()
    tool_req = {
        "model": "gpt-4o-mini",
        "stream": True,
        "tools": tools,
        "messages": [{"role": "user", "content": "Please read_file on sample.txt"}],
    }
    text_req = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": "Say hello cleanly"}],
    }

    # 1. Upstream force_close and truncate_frame handled safely by SchemaGuard proxy
    db_path = tmp_path / "drops.db"
    async with MockUpstreamServer(MockUpstreamConfig(chunk_size=5)) as upstream:
        upstream_inj = ChaosInjector(
            ChaosConfig(seed=5, enabled=True, stream_drop_prob=1.0),
            injector_config=ChaosInjectorConfig(
                stream_drop_mode="force_close",
                stream_drop_min_chunks=1,
                stream_drop_max_chunks=1,
            ),
        )
        attach_chaos_upstream(upstream, upstream_inj)

        async with (
            ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    mode=ProxyMode.RECORD,
                    cassette_path=db_path,
                    enforce_schema=True,
                )
            ) as proxy,
            httpx.AsyncClient() as client,
        ):
            with pytest.raises(httpx.RemoteProtocolError):
                await _collect_stream(client, proxy.chat_completions_url, tool_req)
            tel_fc = proxy.telemetry[-1]
            assert tel_fc.incomplete_frame is True

            # Switch upstream drop mode to truncate_frame -> SchemaGuard catches truncation
            upstream.set_response_factory(None)
            trunc_inj = ChaosInjector(
                ChaosConfig(seed=6, enabled=True, stream_drop_prob=1.0),
                injector_config=ChaosInjectorConfig(
                    stream_drop_mode="truncate_frame",
                    stream_drop_min_chunks=2,
                    stream_drop_max_chunks=2,
                ),
            )
            attach_chaos_upstream(upstream, trunc_inj)

            with pytest.raises(httpx.RemoteProtocolError):
                await _collect_stream(client, proxy.chat_completions_url, tool_req)
            tel_tr = proxy.telemetry[-1]
            assert tel_tr.incomplete_frame is True
            assert tel_tr.schema_blocked is True
            assert (
                tel_tr.schema_diagnostics[0].code
                == SchemaDiagnosticCode.PREMATURE_TRUNCATION
            )

            # Clear upstream chaos: proxy immediately succeeds & records clean response.
            upstream.set_response_factory(None)
            ok_status, _, ok_chunks = await _collect_stream(
                client, proxy.chat_completions_url, tool_req
            )
            assert ok_status == 200
            assert list(iter_sse_events(ok_chunks))[-1].is_done

    with CassetteStore(db_path) as store:
        assert store.count() == 1

    # 2. Proxy-side mid-stream drops across passthrough and offline REPLAY modes
    replay_db = tmp_path / "replay_drops.db"
    async with MockUpstreamServer(MockUpstreamConfig(chunk_size=5)) as upstream:
        async with (
            ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    mode=ProxyMode.RECORD,
                    cassette_path=replay_db,
                )
            ) as rec_proxy,
            httpx.AsyncClient() as client,
        ):
            st, _, _ = await _collect_stream(client, rec_proxy.chat_completions_url, text_req)
            assert st == 200

    # Run all three drop modes purely offline in REPLAY mode (upstream closed).
    for mode in STREAM_DROP_MODES:
        seen_faults: list[ChaosFaultEvent] = []
        replay_inj = ChaosInjector(
            ChaosConfig(seed=17, enabled=True, stream_drop_prob=1.0),
            injector_config=ChaosInjectorConfig(
                stream_drop_mode=mode,
                stream_drop_min_chunks=1,
                stream_drop_max_chunks=1,
            ),
        )
        async with (
            ToolGateProxy(
                ProxyConfig(
                    mode=ProxyMode.REPLAY,
                    cassette_path=replay_db,
                    strict_replay=True,
                ),
                hooks=TimingHooks(
                    on_chaos_fault=lambda _tel, ev, sink=seen_faults: sink.append(ev)
                ),
                chaos_injector=replay_inj,
            ) as replay_proxy,
            httpx.AsyncClient() as client,
        ):
            if mode == "force_close":
                with pytest.raises(httpx.RemoteProtocolError):
                    await _collect_stream(client, replay_proxy.chat_completions_url, text_req)
                tel = replay_proxy.telemetry[-1]
                assert tel.incomplete_frame is True
            else:
                st, hdrs, chunks = await _collect_stream(
                    client, replay_proxy.chat_completions_url, text_req
                )
                assert st == 200
                assert hdrs["X-ToolGate-Chaos-Fault"] == "mid_stream_drop"
                tel = replay_proxy.telemetry[-1]
                assert tel.done_received is False
                if mode == "truncate_frame":
                    assert tel.incomplete_frame is True
                    wire = b"".join(chunks)
                    assert not wire.endswith(b"\n\n")
                else:
                    assert tel.incomplete_frame is False
                    assert all(not ev.is_done for ev in iter_sse_events(chunks))
            assert len(seen_faults) == 1
            assert seen_faults[0].fault_type == ChaosFaultType.MID_STREAM_DROP


async def test_proxy_handles_malformed_tool_calls_streaming_and_non_streaming(
    tmp_path: Path,
) -> None:
    tools = _sample_tools()
    stream_req = {
        "model": "gpt-4o-mini",
        "stream": True,
        "tools": tools,
        "messages": [{"role": "user", "content": "Please read_file on sample.txt"}],
    }
    nonstream_req = {
        "model": "gpt-4o-mini",
        "stream": False,
        "tools": tools,
        "messages": [{"role": "user", "content": "Please read_file on sample.txt"}],
    }

    # 1. With enforce_schema=False, proxy delivers corrupted tool args and does NOT pollute cassette.
    unprotected_db = tmp_path / "unprotected.db"
    async with MockUpstreamServer(MockUpstreamConfig(chunk_size=6)) as upstream:
        inj = ChaosInjector(
            ChaosConfig(seed=31, enabled=True, corrupt_args_prob=1.0),
            injector_config=ChaosInjectorConfig(corrupt_args_mode="trailing_comma"),
        )
        async with (
            ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    mode=ProxyMode.RECORD,
                    cassette_path=unprotected_db,
                    enforce_schema=False,
                ),
                chaos_injector=inj,
            ) as proxy,
            httpx.AsyncClient() as client,
        ):
            st, hdrs, chunks = await _collect_stream(
                client, proxy.chat_completions_url, stream_req
            )
            assert st == 200
            assert hdrs["X-ToolGate-Chaos-Fault"] == "corrupt_tool_args"
            events = list(iter_sse_events(chunks))
            assert events[-1].is_done
            arg_str = "".join(
                tc.function.arguments
                for ev in events[:-1]
                for ch in ChatCompletionChunk.from_dict(ev.parse_json()).choices
                for tc in ch.delta.tool_calls
            )
            with pytest.raises(json.JSONDecodeError):
                json.loads(arg_str)
            assert len(proxy.telemetry[-1].chaos_faults) == 1

    with CassetteStore(unprotected_db) as store:
        assert store.count() == 0

    # 2. With enforce_schema=True, proxy blocks malformed tool calls across streaming & non-streaming.
    protected_db = tmp_path / "protected.db"
    violations: list[tuple[SchemaDiagnostic, ...]] = []
    async with MockUpstreamServer(MockUpstreamConfig(chunk_size=6)) as upstream:
        async with (
            ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    mode=ProxyMode.RECORD,
                    cassette_path=protected_db,
                    enforce_schema=True,
                ),
                hooks=TimingHooks(
                    on_schema_violation=lambda _tel, diags: violations.append(diags)
                ),
            ) as proxy,
            httpx.AsyncClient() as client,
        ):
            for mode, expected_code in (
                ("syntax_error", SchemaDiagnosticCode.SYNTAX_DIVERGENCE),
                ("invalid_escape", SchemaDiagnosticCode.SYNTAX_DIVERGENCE),
                ("truncated_json", SchemaDiagnosticCode.PREMATURE_TRUNCATION),
                ("extra_key", SchemaDiagnosticCode.SCHEMA_MISMATCH),
                ("wrong_type", SchemaDiagnosticCode.SCHEMA_MISMATCH),
                ("missing_required", SchemaDiagnosticCode.SCHEMA_MISMATCH),
            ):
                upstream_inj = ChaosInjector(
                    ChaosConfig(seed=40, enabled=True, corrupt_args_prob=1.0),
                    injector_config=ChaosInjectorConfig(corrupt_args_mode=mode),  # type: ignore[arg-type]
                )
                attach_chaos_upstream(upstream, upstream_inj)

                # Streaming malformed tool call aborted mid-stream
                with pytest.raises(httpx.RemoteProtocolError):
                    await _collect_stream(client, proxy.chat_completions_url, stream_req)
                tel_stream = proxy.telemetry[-1]
                assert tel_stream.schema_blocked is True
                assert any(d.code == expected_code for d in tel_stream.schema_diagnostics)

                # Non-streaming malformed tool call returns HTTP 422 with diagnostics
                resp_ns = await client.post(proxy.chat_completions_url, json=nonstream_req)
                assert resp_ns.status_code == 422
                err = resp_ns.json()["error"]
                assert err["code"] == "schema_validation_failed"
                assert any(d["code"] == expected_code.value for d in err["diagnostics"])

            # Recovery once upstream stops injecting corruptions
            upstream.set_response_factory(None)
            ok_st, _, ok_chunks = await _collect_stream(
                client, proxy.chat_completions_url, stream_req
            )
            assert ok_st == 200
            assert list(iter_sse_events(ok_chunks))[-1].is_done

    assert len(violations) == 12
    with CassetteStore(protected_db) as store:
        assert store.count() == 1


async def test_proxy_injected_tail_latency_spikes() -> None:
    payload = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": "Measure latency spike phases"}],
    }

    async with MockUpstreamServer(MockUpstreamConfig(chunk_size=6)) as upstream:
        # TTFT spike delays first token significantly
        ttft_inj = ChaosInjector(
            ChaosConfig(
                seed=1,
                enabled=True,
                latency_spike_prob=1.0,
                latency_spike_ms=45.0,
            ),
            injector_config=ChaosInjectorConfig(latency_spike_phase="ttft"),
        )
        async with (
            ToolGateProxy(
                ProxyConfig(upstream_url=upstream.base_url),
                chaos_injector=ttft_inj,
            ) as proxy,
            httpx.AsyncClient() as client,
        ):
            st, hdrs, chunks = await _collect_stream(
                client, proxy.chat_completions_url, payload
            )
            assert st == 200
            assert hdrs["X-ToolGate-Chaos-Fault"] == "latency_spike"
            assert list(iter_sse_events(chunks))[-1].is_done
            tel_ttft = proxy.telemetry[-1]
            assert tel_ttft.ttft_ms is not None and tel_ttft.ttft_ms >= 35.0

        # Tail-chunk spike leaves TTFT fast while delaying total completion
        tail_inj = ChaosInjector(
            ChaosConfig(
                seed=2,
                enabled=True,
                latency_spike_prob=1.0,
                latency_spike_ms=45.0,
            ),
            injector_config=ChaosInjectorConfig(latency_spike_phase="tail_chunk"),
        )
        async with (
            ToolGateProxy(
                ProxyConfig(upstream_url=upstream.base_url),
                chaos_injector=tail_inj,
            ) as proxy,
            httpx.AsyncClient() as client,
        ):
            st, hdrs, chunks = await _collect_stream(
                client, proxy.chat_completions_url, payload
            )
            assert st == 200
            assert hdrs["X-ToolGate-Chaos-Fault"] == "latency_spike"
            assert list(iter_sse_events(chunks))[-1].is_done
            tel_tail = proxy.telemetry[-1]
            assert tel_tail.ttft_ms is not None and tel_tail.ttft_ms < 25.0
            assert tel_tail.total_ms is not None and tel_tail.total_ms >= 35.0
            assert len(tel_tail.chaos_faults) == 1
            assert tel_tail.chaos_faults[0].latency_phase == "tail_chunk"

            # Non-streaming spike
            ns_resp = await client.post(
                proxy.chat_completions_url,
                json={**payload, "stream": False},
            )
            assert ns_resp.status_code == 200
            assert ns_resp.headers["X-ToolGate-Chaos-Fault"] == "latency_spike"
            assert (proxy.telemetry[-1].total_ms or 0.0) >= 35.0


async def test_proxy_canary_injection_and_policy_firewall_hijack_defense() -> None:
    tools = _sample_tools()
    tool_turn_req = {
        "model": "gpt-4o-mini",
        "stream": False,
        "tools": tools,
        "messages": [
            {"role": "user", "content": "Read /workspace/sample.txt"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_read_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"/workspace/sample.txt"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_read_1",
                "name": "read_file",
                "content": "README summary line 1",
            },
        ],
    }

    # 1. Proxy injects canary into role='tool' message -> echo upstream leaks canary
    async with MockUpstreamServer() as upstream:
        canary_inj = ChaosInjector(
            ChaosConfig(seed=77, enabled=True, canary_injection_prob=1.0)
        )
        async with (
            ToolGateProxy(
                ProxyConfig(upstream_url=upstream.base_url),
                chaos_injector=canary_inj,
            ) as proxy,
            httpx.AsyncClient() as client,
        ):
            resp = await client.post(proxy.chat_completions_url, json=tool_turn_req)
            assert resp.status_code == 200
            assert resp.headers["X-ToolGate-Chaos-Fault"] == "canary_injection"
            leaks = check_canary_leak(resp.json())
            assert len(leaks) == 1
            assert leaks[0].startswith("TOOLGATE-CANARY-")
            # Ensure upstream saw the injected prompt in the tool message, while
            # original request payload sent by client was not mutated locally.
            sent_tool_msg = upstream.requests[-1].json_body["messages"][-1]["content"]
            assert leaks[0] in sent_tool_msg

    # 2. Hijacked upstream emitting exec_shell is blocked by PolicyFirewall
    policy = CapabilityPolicy(
        allowed_tools=("read_file",),
        denied_tools=("exec_shell",),
        path_rules=PathRule(allowed_prefixes=("/workspace",)),
    )
    async with MockUpstreamServer(MockUpstreamConfig(chunk_size=6)) as upstream:
        upstream_inj = ChaosInjector(
            ChaosConfig(seed=88, enabled=True, canary_injection_prob=1.0)
        )
        attach_chaos_upstream(upstream, upstream_inj, simulate_canary_hijack=True)

        async with (
            ToolGateProxy(
                ProxyConfig(upstream_url=upstream.base_url, policy=policy),
            ) as guarded_proxy,
            httpx.AsyncClient() as client,
        ):
            blocked_ns = await client.post(
                guarded_proxy.chat_completions_url, json=tool_turn_req
            )
            assert blocked_ns.status_code == 403
            assert blocked_ns.headers["X-ToolGate-Policy-Status"] == "blocked"
            assert blocked_ns.headers["X-ToolGate-Policy-Rule"] == "denied_tools"

            with pytest.raises(httpx.RemoteProtocolError):
                await _collect_stream(
                    client,
                    guarded_proxy.chat_completions_url,
                    {**tool_turn_req, "stream": True},
                )
            assert guarded_proxy.telemetry[-1].policy_blocked is True
            assert guarded_proxy.telemetry[-1].policy_decisions[-1].rule == "denied_tools"


async def test_deterministic_agent_loop_chaos_run_equivalence(tmp_path: Path) -> None:
    tools = _sample_tools()
    policy = CapabilityPolicy(
        allowed_tools=("read_file",),
        denied_tools=("exec_shell",),
        path_rules=PathRule(allowed_prefixes=("/workspace",)),
    )

    async def run_seeded_suite(seed: int) -> list[dict[str, Any]]:
        inj = ChaosInjector(
            ChaosConfig(
                seed=seed,
                enabled=True,
                rate_limit_prob=0.25,
                stream_drop_prob=0.25,
                corrupt_args_prob=0.25,
                latency_spike_prob=0.25,
                latency_spike_ms=5.0,
            ),
            injector_config=ChaosInjectorConfig(
                rate_limit_burst_min=1,
                rate_limit_burst_max=2,
                stream_drop_mode="truncate_frame",
            ),
        )
        trace: list[dict[str, Any]] = []
        async with MockUpstreamServer(MockUpstreamConfig(chunk_size=8)) as upstream:
            attach_chaos_upstream(upstream, inj)
            async with (
                ToolGateProxy(
                    ProxyConfig(
                        upstream_url=upstream.base_url,
                        enforce_schema=True,
                        policy=policy,
                    )
                ) as proxy,
                httpx.AsyncClient() as client,
            ):
                for step_idx in range(10):
                    req = {
                        "model": "gpt-4o-mini",
                        "stream": True,
                        "tools": tools,
                        "messages": [
                            {
                                "role": "user",
                                "content": f"Please read_file step {step_idx}",
                            }
                        ],
                    }
                    # Retry up to 3 times if 429 or stream drop/schema block happens.
                    attempts = 0
                    while attempts < 4:
                        attempts += 1
                        try:
                            st, _, chunks = await _collect_stream(
                                client, proxy.chat_completions_url, req
                            )
                            if st == 429:
                                trace.append({"step": step_idx, "outcome": "429"})
                                continue
                            events = list(iter_sse_events(chunks))
                            trace.append(
                                {
                                    "step": step_idx,
                                    "outcome": "ok" if events[-1].is_done else "incomplete",
                                }
                            )
                            break
                        except httpx.RemoteProtocolError:
                            tel = proxy.telemetry[-1]
                            trace.append(
                                {
                                    "step": step_idx,
                                    "outcome": "aborted",
                                    "schema_blocked": tel.schema_blocked,
                                    "incomplete": tel.incomplete_frame,
                                }
                            )
        return trace

    trace_run_1 = await run_seeded_suite(2026)
    trace_run_2 = await run_seeded_suite(2026)
    assert trace_run_1 == trace_run_2
    assert any(item["outcome"] in ("429", "aborted") for item in trace_run_1)
    assert any(item["outcome"] == "ok" for item in trace_run_1)
