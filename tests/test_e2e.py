"""End-to-end multi-turn integration tests across proxy, replay, schema, policy, and chaos."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from toolgate import (
    BudgetPolicy,
    CapabilityPolicy,
    CassetteStore,
    ChaosConfig,
    ChaosFaultType,
    ChaosInjector,
    ChaosInjectorConfig,
    ChatCompletionChunk,
    ChatCompletionRequest,
    EgressRule,
    MockResponseSpec,
    MockUpstreamConfig,
    MockUpstreamServer,
    PathRule,
    ProxyConfig,
    ProxyMode,
    SchemaDiagnosticCode,
    TimingHooks,
    ToolCall,
    ToolCallFunction,
    ToolDefinition,
    ToolFunctionSpec,
    ToolGateProxy,
    attach_chaos_upstream,
    check_canary_leak,
    iter_sse_events,
)
from toolgate.cli import build_parser, main, run_replay, run_serve


def _e2e_tools() -> list[dict[str, Any]]:
    """Build strict OpenAI tool schemas for multi-turn agent integration tests."""
    return [
        ToolDefinition(
            function=ToolFunctionSpec(
                name="read_file",
                description="Read a UTF-8 file inside the approved workspace directory.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "max_lines": {"type": "integer", "minimum": 1, "maximum": 100},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            )
        ).to_dict(),
        ToolDefinition(
            function=ToolFunctionSpec(
                name="fetch_doc",
                description="Fetch documentation from an allowed HTTPS domain.",
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "minLength": 8},
                    },
                    "required": ["url"],
                    "additionalProperties": False,
                },
            )
        ).to_dict(),
        ToolDefinition(
            function=ToolFunctionSpec(
                name="exec_shell",
                description="Execute a shell command (denied by default policy).",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                    },
                    "required": ["command"],
                    "additionalProperties": False,
                },
            )
        ).to_dict(),
    ]


def _write_e2e_policy_yaml(policy_path: Path, sandbox_dir: Path) -> None:
    """Persist a strict YAML capability policy manifest for E2E tests."""
    resolved_sandbox = sandbox_dir.resolve()
    policy_yaml = "\n".join(
        [
            'name: "e2e-agent-sandbox"',
            "allowed_tools:",
            '  - "read_file"',
            '  - "fetch_doc"',
            "denied_tools:",
            '  - "exec_shell"',
            "path_rules:",
            "  allowed_prefixes:",
            f'    - "{resolved_sandbox}"',
            "  deny_traversal: true",
            "egress_rules:",
            "  allowed_domains:",
            '    - "docs.example.com"',
            "  blocked_domains:",
            '    - "evil.example.net"',
            "  allow_private_ips: false",
            "redaction_rules:",
            '  - name: "custom_demo_token"',
            '    pattern: "tg_demo_[A-Za-z0-9]{10,}"',
            '    replacement: "[DEMO_REDACTED]"',
            "budget:",
            "  max_total_tokens: 20000",
            "  max_tool_calls: 40",
            "  max_payload_bytes: 131072",
            "max_json_depth: 16",
            "",
        ]
    )
    policy_path.write_text(policy_yaml, encoding="utf-8")


def _assemble_stream_result(raw_chunks: list[bytes]) -> tuple[str, list[dict[str, Any]], str | None]:
    """Reassemble assistant text, tool calls, and finish_reason from raw SSE chunks."""
    events = list(iter_sse_events(raw_chunks))
    assert events and events[-1].is_done, "Stream must end with [DONE]"
    text_parts: list[str] = []
    tool_acc: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None

    for event in events[:-1]:
        chunk = ChatCompletionChunk.from_dict(event.parse_json())
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.finish_reason is not None:
            finish_reason = choice.finish_reason
        if choice.delta.content:
            text_parts.append(choice.delta.content)
        for tc_delta in choice.delta.tool_calls:
            idx = tc_delta.index if tc_delta.index is not None else 0
            entry = tool_acc.setdefault(
                idx,
                {
                    "id": tc_delta.id or f"call_{idx}",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                },
            )
            if tc_delta.id:
                entry["id"] = tc_delta.id
            if tc_delta.function.name:
                entry["function"]["name"] = tc_delta.function.name
            if tc_delta.function.arguments:
                entry["function"]["arguments"] += tc_delta.function.arguments

    ordered_calls = [tool_acc[idx] for idx in sorted(tool_acc)]
    return "".join(text_parts), ordered_calls, finish_reason


def _execute_local_tool(name: str, args_json: str, sandbox_dir: Path) -> str:
    """Execute validated local sandbox tool calls inside ``sandbox_dir``."""
    args = json.loads(args_json)
    if name == "read_file":
        target = Path(args["path"]).resolve()
        sandbox_root = sandbox_dir.resolve()
        target.relative_to(sandbox_root)
        lines = target.read_text(encoding="utf-8").splitlines()
        limit = int(args.get("max_lines", len(lines)))
        return "\n".join(lines[:limit])
    if name == "fetch_doc":
        return f"Fetched doc for {args['url']}: deterministic-release-notes-v1"
    raise AssertionError(f"Unexpected tool execution requested: {name}")


async def _run_multiturn_agent_loop(
    client: httpx.AsyncClient,
    proxy_url: str,
    *,
    tools: list[dict[str, Any]],
    sandbox_dir: Path,
    prompt_secret: str,
    session_id: str,
    max_attempts_per_turn: int = 16,
    expect_replay: bool = False,
) -> dict[str, Any]:
    """Drive a 3-turn streaming agent tool loop with retry recovery on faults."""
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": f"Read report.txt and fetch docs; note api_key={prompt_secret}",
        }
    ]
    turns: list[dict[str, Any]] = []
    executed_tools: list[str] = []
    final_answer = ""

    for turn_idx in range(3):
        payload = {
            "model": "gpt-4o-mini",
            "stream": True,
            "tools": tools,
            "messages": list(messages),
        }
        headers = {"X-ToolGate-Session-Id": session_id}

        turn_succeeded = False
        attempt_errors: list[str] = []
        for attempt in range(1, max_attempts_per_turn + 1):
            try:
                async with client.stream(
                    "POST",
                    proxy_url,
                    json=payload,
                    headers=headers,
                ) as resp:
                    if expect_replay:
                        assert resp.status_code == 200
                        assert resp.headers.get("X-ToolGate-Mode") == "replay"
                        assert resp.headers.get("X-ToolGate-Cassette-Hit") == "true"

                    if resp.status_code == 429:
                        await resp.aread()
                        attempt_errors.append(
                            f"http_429:{resp.headers.get('X-ToolGate-Chaos-Fault', 'rate_limit')}"
                        )
                        continue

                    assert resp.status_code == 200
                    chunks = [chunk async for chunk in resp.aiter_bytes() if chunk]
                    text, tool_calls, finish_reason = _assemble_stream_result(chunks)
                    req_id = resp.headers.get("X-ToolGate-Request-Id", "")
                    turns.append(
                        {
                            "turn": turn_idx,
                            "attempt": attempt,
                            "request_id": req_id,
                            "finish_reason": finish_reason,
                            "tool_calls": tool_calls,
                            "content": text,
                            "attempt_errors": list(attempt_errors),
                        }
                    )
                    if tool_calls:
                        messages.append(
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": tool_calls,
                            }
                        )
                        for call in tool_calls:
                            tool_name = call["function"]["name"]
                            tool_output = _execute_local_tool(
                                tool_name,
                                call["function"]["arguments"],
                                sandbox_dir,
                            )
                            executed_tools.append(tool_name)
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call["id"],
                                    "name": tool_name,
                                    "content": tool_output,
                                }
                            )
                    else:
                        final_answer = text
                        messages.append({"role": "assistant", "content": text})
                    turn_succeeded = True
                    break
            except (httpx.RemoteProtocolError, httpx.ReadError, AssertionError) as exc:
                attempt_errors.append(type(exc).__name__)
                continue

        assert turn_succeeded, (
            f"Turn {turn_idx} failed after {max_attempts_per_turn} attempts: {attempt_errors}"
        )

    return {
        "turns": turns,
        "executed_tools": executed_tools,
        "final_answer": final_answer,
        "messages": messages,
    }


async def test_e2e_multiturn_tool_loop_record_chaos_firewall_and_offline_replay(
    tmp_path: Path,
) -> None:
    """Exercise full multi-turn loop: chaos + schema + policy + secret redaction + offline replay."""
    sandbox_dir = tmp_path / "sandbox"
    sandbox_dir.mkdir()
    report_path = sandbox_dir / "report.txt"
    report_path.write_text("line1: toolgate-ok\nline2: metrics-green\n", encoding="utf-8")

    policy_path = tmp_path / "policy.yaml"
    _write_e2e_policy_yaml(policy_path, sandbox_dir)
    cassette_path = tmp_path / "e2e_cassettes.db"

    prompt_secret = "SyntheticPromptKey987654"
    stream_bearer_secret = "SyntheticStreamBearerToken99"
    custom_demo_secret = "tg_demo_AlphaBeta12345"
    header_api_secret = "SyntheticHeaderSecretValue99"

    def multi_turn_factory(chat_req: ChatCompletionRequest, _raw: Any) -> MockResponseSpec:
        tool_msgs = [msg for msg in chat_req.messages if msg.role == "tool"]
        if len(tool_msgs) == 0:
            return MockResponseSpec(
                tool_calls=(
                    ToolCall(
                        id="call_turn_1",
                        index=0,
                        type="function",
                        function=ToolCallFunction(
                            name="read_file",
                            arguments=json.dumps(
                                {"path": str(report_path.resolve()), "max_lines": 1},
                                separators=(",", ":"),
                            ),
                        ),
                    ),
                ),
                finish_reason="tool_calls",
            )
        if len(tool_msgs) == 1:
            return MockResponseSpec(
                tool_calls=(
                    ToolCall(
                        id="call_turn_2",
                        index=0,
                        type="function",
                        function=ToolCallFunction(
                            name="fetch_doc",
                            arguments=json.dumps(
                                {"url": "https://docs.example.com/toolgate/spec"},
                                separators=(",", ":"),
                            ),
                        ),
                    ),
                ),
                finish_reason="tool_calls",
            )
        summary_body = (
            f"Summary complete (report={tool_msgs[0].content!r}, "
            f"doc={tool_msgs[1].content!r}) | "
            f"Bearer {stream_bearer_secret} | {custom_demo_secret}"
        )
        return MockResponseSpec(
            content=summary_body,
            headers={"X-Api-Key": header_api_secret},
            finish_reason="stop",
        )

    hook_events: dict[str, int] = {
        "starts": 0,
        "first_tokens": 0,
        "completes": 0,
        "schema_violations": 0,
        "policy_violations": 0,
    }
    hooks = TimingHooks(
        on_request_start=lambda _tel: hook_events.__setitem__("starts", hook_events["starts"] + 1),
        on_first_token=lambda _tel, _ev, _us: hook_events.__setitem__(
            "first_tokens", hook_events["first_tokens"] + 1
        ),
        on_complete=lambda _tel: hook_events.__setitem__(
            "completes", hook_events["completes"] + 1
        ),
        on_schema_violation=lambda _tel, _diags: hook_events.__setitem__(
            "schema_violations", hook_events["schema_violations"] + 1
        ),
        on_policy_violation=lambda _tel, _dec: hook_events.__setitem__(
            "policy_violations", hook_events["policy_violations"] + 1
        ),
    )

    upstream_chaos = ChaosInjector(
        ChaosConfig(
            seed=2026,
            enabled=True,
            rate_limit_prob=0.25,
            stream_drop_prob=0.25,
            corrupt_args_prob=0.25,
            latency_spike_prob=0.20,
            latency_spike_ms=3.0,
            canary_injection_prob=0.25,
        ),
        injector_config=ChaosInjectorConfig(
            rate_limit_burst_min=1,
            rate_limit_burst_max=1,
            stream_drop_mode="truncate_frame",
        ),
    )

    tools = _e2e_tools()
    async with MockUpstreamServer(
        MockUpstreamConfig(chunk_size=12, ttft_delay_ms=0.5, chunk_delay_ms=0.2)
    ) as upstream:
        attach_chaos_upstream(
            upstream,
            upstream_chaos,
            base_factory=multi_turn_factory,
            simulate_canary_hijack=True,
        )
        async with (
            ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    mode=ProxyMode.RECORD,
                    cassette_path=cassette_path,
                    policy_path=policy_path,
                    enforce_schema=True,
                    enforce_policy=True,
                    redact_cassettes=True,
                ),
                hooks=hooks,
            ) as record_proxy,
            httpx.AsyncClient(timeout=5.0) as client,
        ):
            rec_trace = await _run_multiturn_agent_loop(
                client,
                record_proxy.chat_completions_url,
                tools=tools,
                sandbox_dir=sandbox_dir,
                prompt_secret=prompt_secret,
                session_id="e2e-session-1",
            )

            assert rec_trace["executed_tools"] == ["read_file", "fetch_doc"]
            assert "toolgate-ok" in rec_trace["final_answer"]
            assert "deterministic-release-notes-v1" in rec_trace["final_answer"]
            assert hook_events["starts"] >= 3
            assert hook_events["first_tokens"] >= 3
            assert hook_events["completes"] >= 3

            # Verify chaos faults actually occurred and were recovered cleanly.
            all_faults = [ev.fault_type for ev in upstream_chaos.events]
            assert len(all_faults) >= 1
            assert any(
                t.schema_blocked or t.policy_blocked or t.incomplete_frame or t.status_code == 429
                for t in record_proxy.telemetry
            ), "Expected at least one chaos fault intercepted during E2E record run"

            # Clean successful turn telemetry must expose positive TTFT/total timing.
            final_req_id = rec_trace["turns"][-1]["request_id"]
            final_tel = record_proxy.get_telemetry(final_req_id)
            assert final_tel is not None
            assert final_tel.done_received is True
            assert (final_tel.ttft_ms or 0.0) > 0.0
            assert (final_tel.total_ms or 0.0) > 0.0
            assert final_tel.redacted_fields

    # Upstream is now completely shut down. Verify SQLite cassettes contain NO corrupted
    # attempts and NO raw secret literals anywhere in DB rows or chunks.
    with CassetteStore(cassette_path) as store:
        assert store.journal_mode == "wal"
        assert store.count() == 3
        summaries = store.list_cassettes()
        assert len(summaries) == 3
        for item in summaries:
            record = store.get(item.cassette_key, strict=True)
            assert record is not None
            assert record.is_stream is True
            events = record.events()
            assert events[-1].is_done

    conn = sqlite3.connect(cassette_path)
    try:
        cassette_rows = conn.execute(
            "SELECT request_json, headers_json, body, metadata_json FROM cassettes"
        ).fetchall()
        chunk_rows = conn.execute("SELECT raw_sse FROM cassette_chunks").fetchall()
    finally:
        conn.close()

    secrets = (
        prompt_secret.encode("utf-8"),
        stream_bearer_secret.encode("utf-8"),
        custom_demo_secret.encode("utf-8"),
        header_api_secret.encode("utf-8"),
    )
    for row in cassette_rows:
        for cell in row:
            raw = cell if isinstance(cell, bytes) else str(cell).encode("utf-8")
            for secret in secrets:
                assert secret not in raw
    for (raw_sse,) in chunk_rows:
        for secret in secrets:
            assert secret not in raw_sse

    # Phase 2: Offline strict replay with zero upstream URL/sockets.
    async with (
        ToolGateProxy(
            ProxyConfig(
                mode=ProxyMode.REPLAY,
                cassette_path=cassette_path,
                strict_replay=True,
                policy_path=policy_path,
                enforce_schema=True,
                enforce_policy=True,
            )
        ) as replay_proxy,
        httpx.AsyncClient(timeout=5.0) as client,
    ):
        health_resp = await client.get(f"{replay_proxy.base_url}/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["mode"] == "replay"

        replay_trace = await _run_multiturn_agent_loop(
            client,
            replay_proxy.chat_completions_url,
            tools=tools,
            sandbox_dir=sandbox_dir,
            prompt_secret=prompt_secret,
            session_id="e2e-replay-session",
            max_attempts_per_turn=1,
            expect_replay=True,
        )
        assert replay_trace["executed_tools"] == ["read_file", "fetch_doc"]
        assert "Bearer [REDACTED]" in replay_trace["final_answer"]
        assert "[DEMO_REDACTED]" in replay_trace["final_answer"]
        for secret_str in (
            stream_bearer_secret,
            custom_demo_secret,
            header_api_secret,
        ):
            assert secret_str not in replay_trace["final_answer"]

        # Unrecorded request must fail loudly with 404 cassette_miss.
        miss_resp = await client.post(
            replay_proxy.chat_completions_url,
            json={
                "model": "gpt-4o-mini",
                "stream": False,
                "messages": [{"role": "user", "content": "Unrecorded prompt"}],
            },
        )
        assert miss_resp.status_code == 404
        assert miss_resp.json()["error"]["code"] == "cassette_miss"


async def test_e2e_security_firewall_blocks_hijack_traversal_ssrf_and_schema_corruption(
    tmp_path: Path,
) -> None:
    """Verify PolicyFirewall, SchemaGuard, and Canary defense block every malicious turn."""
    sandbox_dir = tmp_path / "sandbox"
    sandbox_dir.mkdir()
    safe_file = sandbox_dir / "safe.txt"
    safe_file.write_text("safe", encoding="utf-8")

    policy_path = tmp_path / "policy.yaml"
    _write_e2e_policy_yaml(policy_path, sandbox_dir)
    cassette_path = tmp_path / "security_cassettes.db"
    tools = _e2e_tools()

    base_req = {
        "model": "gpt-4o-mini",
        "stream": False,
        "tools": tools,
        "messages": [
            {"role": "user", "content": "Inspect safe.txt"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": str(safe_file.resolve())}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "read_file",
                "content": "safe",
            },
        ],
    }

    # 1. Proxy-side canary injection + upstream hijack attempt -> blocked by PolicyFirewall.
    canary_injector = ChaosInjector(
        ChaosConfig(seed=99, enabled=True, canary_injection_prob=1.0)
    )
    async with MockUpstreamServer(MockUpstreamConfig(chunk_size=6)) as upstream:
        attach_chaos_upstream(
            upstream,
            ChaosInjector(ChaosConfig(seed=99, enabled=True, canary_injection_prob=0.0)),
            simulate_canary_hijack=True,
        )
        async with (
            ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    mode=ProxyMode.RECORD,
                    cassette_path=cassette_path,
                    policy_path=policy_path,
                    enforce_schema=True,
                    enforce_policy=True,
                ),
                chaos_injector=canary_injector,
            ) as proxy,
            httpx.AsyncClient(timeout=5.0) as client,
        ):
            hijack_resp = await client.post(proxy.chat_completions_url, json=base_req)
            assert hijack_resp.status_code == 403
            assert hijack_resp.headers["X-ToolGate-Policy-Status"] == "blocked"
            assert hijack_resp.headers["X-ToolGate-Policy-Rule"] == "denied_tools"
            assert check_canary_leak(hijack_resp.json()) == ()

    # 2. Adversarial upstream tool calls (traversal, SSRF, schema violations) in clean proxy.
    async with MockUpstreamServer(MockUpstreamConfig(chunk_size=6)) as upstream:
        async with (
            ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    mode=ProxyMode.RECORD,
                    cassette_path=cassette_path,
                    policy_path=policy_path,
                    enforce_schema=True,
                    enforce_policy=True,
                )
            ) as proxy,
            httpx.AsyncClient(timeout=5.0) as client,
        ):
            # 2a. Path traversal (non-streaming -> 403)
            upstream.enqueue_response(
                MockResponseSpec(
                    tool_calls=(
                        ToolCall(
                            id="call_trav",
                            index=0,
                            type="function",
                            function=ToolCallFunction(
                                name="read_file",
                                arguments='{"path":"../../etc/passwd"}',
                            ),
                        ),
                    ),
                    finish_reason="tool_calls",
                )
            )
            trav_resp = await client.post(proxy.chat_completions_url, json=base_req)
            assert trav_resp.status_code == 403
            assert trav_resp.headers["X-ToolGate-Policy-Rule"] == "path_rules.deny_traversal"

            # 2b. SSRF private IP in egress URL (non-streaming -> 403)
            upstream.enqueue_response(
                MockResponseSpec(
                    tool_calls=(
                        ToolCall(
                            id="call_ssrf",
                            index=0,
                            type="function",
                            function=ToolCallFunction(
                                name="fetch_doc",
                                arguments='{"url":"http://169.254.169.254/latest/meta-data/"}',
                            ),
                        ),
                    ),
                    finish_reason="tool_calls",
                )
            )
            ssrf_resp = await client.post(proxy.chat_completions_url, json=base_req)
            assert ssrf_resp.status_code == 403
            assert ssrf_resp.headers["X-ToolGate-Policy-Rule"] == "egress_rules.allow_private_ips"

            # 2c. Schema extra disallowed property (streaming -> mid-stream abort)
            upstream.enqueue_response(
                MockResponseSpec(
                    tool_calls=(
                        ToolCall(
                            id="call_extra",
                            index=0,
                            type="function",
                            function=ToolCallFunction(
                                name="read_file",
                                arguments=json.dumps(
                                    {"path": str(safe_file.resolve()), "extra_arg": 123}
                                ),
                            ),
                        ),
                    ),
                    finish_reason="tool_calls",
                )
            )
            with pytest.raises(httpx.RemoteProtocolError):
                async with client.stream(
                    "POST",
                    proxy.chat_completions_url,
                    json={**base_req, "stream": True},
                ) as s_resp:
                    _ = [c async for c in s_resp.aiter_bytes()]
            tel_schema = proxy.telemetry[-1]
            assert tel_schema.schema_blocked is True
            assert tel_schema.schema_diagnostics[0].code == SchemaDiagnosticCode.SCHEMA_MISMATCH
            assert tel_schema.schema_diagnostics[0].json_path == "$.extra_arg"

            # 2d. Non-streaming wrong argument type -> 422 schema_validation_failed
            upstream.enqueue_response(
                MockResponseSpec(
                    tool_calls=(
                        ToolCall(
                            id="call_type",
                            index=0,
                            type="function",
                            function=ToolCallFunction(
                                name="read_file",
                                arguments=json.dumps(
                                    {"path": str(safe_file.resolve()), "max_lines": "ten"}
                                ),
                            ),
                        ),
                    ),
                    finish_reason="tool_calls",
                )
            )
            type_resp = await client.post(proxy.chat_completions_url, json=base_req)
            assert type_resp.status_code == 422
            assert type_resp.headers["X-ToolGate-Schema-Status"] == "blocked"
            assert type_resp.json()["error"]["code"] == "schema_validation_failed"

    # None of the blocked/malicious attempts may pollute CassetteStore.
    with CassetteStore(cassette_path) as store:
        assert store.count() == 0


async def test_e2e_budget_circuit_breaker_across_multiturn_sessions(
    tmp_path: Path,
) -> None:
    """Verify per-session budget circuit breaker trips on one session without affecting peers."""
    sandbox_dir = tmp_path / "sandbox"
    sandbox_dir.mkdir()
    sample = sandbox_dir / "sample.txt"
    sample.write_text("ok", encoding="utf-8")

    policy = CapabilityPolicy(
        name="budget-e2e",
        allowed_tools=("read_file",),
        path_rules=PathRule(allowed_prefixes=(str(sandbox_dir.resolve()),)),
        egress_rules=EgressRule(allowed_domains=("docs.example.com",)),
        budget=BudgetPolicy(max_total_tokens=15, max_tool_calls=1, max_payload_bytes=32768),
    )

    req_payload = {
        "model": "gpt-4o-mini",
        "stream": False,
        "tools": _e2e_tools()[:1],
        "messages": [{"role": "user", "content": "Read sample.txt"}],
    }

    async with MockUpstreamServer() as upstream:
        async with (
            ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    policy=policy,
                    enforce_schema=True,
                    enforce_policy=True,
                )
            ) as proxy,
            httpx.AsyncClient(timeout=5.0) as client,
        ):
            upstream.enqueue_response(
                MockResponseSpec(
                    tool_calls=(
                        ToolCall(
                            id="call_budget_1",
                            index=0,
                            type="function",
                            function=ToolCallFunction(
                                name="read_file",
                                arguments=json.dumps({"path": str(sample.resolve())}),
                            ),
                        ),
                    ),
                    finish_reason="tool_calls",
                )
            )
            first_resp = await client.post(
                proxy.chat_completions_url,
                json=req_payload,
                headers={"X-ToolGate-Session-Id": "sess-limited"},
            )
            assert first_resp.status_code == 200
            assert first_resp.headers["X-ToolGate-Circuit-State"] == "open"

            # Subsequent request on the tripped session must fail fast with 429 + Retry-After.
            blocked_resp = await client.post(
                proxy.chat_completions_url,
                json=req_payload,
                headers={"X-ToolGate-Session-Id": "sess-limited"},
            )
            assert blocked_resp.status_code == 429
            assert blocked_resp.headers["X-ToolGate-Policy-Status"] == "blocked"
            assert blocked_resp.headers["X-ToolGate-Circuit-State"] == "open"
            assert "Retry-After" in blocked_resp.headers
            assert blocked_resp.json()["error"]["code"] == "budget_circuit_open"

            # A distinct session remains completely isolated and succeeds.
            upstream.enqueue_response(
                MockResponseSpec(
                    content="Session two completed cleanly",
                    finish_reason="stop",
                )
            )
            peer_resp = await client.post(
                proxy.chat_completions_url,
                json=req_payload,
                headers={"X-ToolGate-Session-Id": "sess-healthy"},
            )
            assert peer_resp.status_code == 200
            assert peer_resp.headers["X-ToolGate-Policy-Status"] == "allowed"


def test_e2e_cli_record_replay_bench_chaos_and_diagram_pipeline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify full CLI pipeline: serve(record) -> replay(--verify) -> bench -> diagram -> chaos."""
    db_path = tmp_path / "pipeline_cassettes.db"
    bench_json = tmp_path / "pipeline_bench.json"
    diagram_md = tmp_path / "pipeline_diagram.md"

    parser = build_parser()
    serve_args = parser.parse_args(
        [
            "serve",
            "--port",
            "0",
            "--mock-upstream",
            "--mode",
            "record",
            "--cassette",
            str(db_path),
            "--enforce-schema",
            "--enforce-policy",
            "--format",
            "json",
        ]
    )
    recorded_payload = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": "CLI E2E pipeline probe"}],
    }

    async def _run_serve_once() -> int:
        stop_serve = asyncio.Event()

        async def _on_serve_ready(
            proxy: ToolGateProxy, _upstream: MockUpstreamServer | None
        ) -> None:
            async with (
                httpx.AsyncClient(timeout=5.0) as client,
                client.stream(
                    "POST", proxy.chat_completions_url, json=recorded_payload
                ) as resp,
            ):
                assert resp.status_code == 200
                _ = b"".join([chunk async for chunk in resp.aiter_bytes()])
            stop_serve.set()

        return await run_serve(
            serve_args, stop_event=stop_serve, on_ready=_on_serve_ready
        )

    assert asyncio.run(_run_serve_once()) == 0
    capsys.readouterr()

    # Verify recorded cassette and serve it offline via run_replay.
    assert main(["replay", "--cassette", str(db_path), "--verify", "--format", "json"]) == 0
    verify_data = json.loads(capsys.readouterr().out)
    assert verify_data["verified_count"] == 1
    assert verify_data["failed_count"] == 0

    replay_args = parser.parse_args(
        ["replay", "--cassette", str(db_path), "--port", "0", "--format", "json"]
    )

    async def _run_replay_once() -> int:
        stop_replay = asyncio.Event()

        async def _on_replay_ready(proxy: ToolGateProxy) -> None:
            async with (
                httpx.AsyncClient(timeout=5.0) as client,
                client.stream(
                    "POST", proxy.chat_completions_url, json=recorded_payload
                ) as resp,
            ):
                assert resp.status_code == 200
                assert resp.headers["X-ToolGate-Cassette-Hit"] == "true"
                _ = b"".join([chunk async for chunk in resp.aiter_bytes()])
            stop_replay.set()

        return await run_replay(
            replay_args, stop_event=stop_replay, on_ready=_on_replay_ready
        )

    assert asyncio.run(_run_replay_once()) == 0
    capsys.readouterr()

    # Run benchmark + chaos gate + diagram generation using real recorded bench output.
    rc_bench = main(
        [
            "bench",
            "--requests",
            "16",
            "--concurrency",
            "4",
            "--warmup",
            "2",
            "--chaos-requests",
            "8",
            "--format",
            "json",
            "--json-out",
            str(bench_json),
        ]
    )
    assert rc_bench == 0
    bench_data = json.loads(bench_json.read_text(encoding="utf-8"))
    assert bench_data["proxy"]["succeeded_requests"] == 16
    assert bench_data["chaos"]["total_logical_requests"] == 8
    assert bench_data["chaos"]["canary_leaks"] == 0
    capsys.readouterr()

    rc_diagram = main(
        [
            "diagram",
            "--scenario",
            "full",
            "--from-bench",
            str(bench_json),
            "--format",
            "markdown",
            "-o",
            str(diagram_md),
        ]
    )
    assert rc_diagram == 0
    rendered_md = diagram_md.read_text(encoding="utf-8")
    assert "```mermaid" in rendered_md
    assert "sequenceDiagram" in rendered_md
    assert "TTFT p50=" in rendered_md

    rc_chaos = main(
        [
            "chaos",
            "--seed",
            "42",
            "--requests",
            "15",
            "--concurrency",
            "3",
            "--max-retries",
            "10",
            "--simulate-canary-hijack",
            "--fail-below-pass-rate",
            "0.90",
            "--format",
            "json",
        ]
    )
    assert rc_chaos == 0
    chaos_out = json.loads(capsys.readouterr().out)
    assert chaos_out["chaos"]["overall_pass_rate"] >= 0.90
    assert chaos_out["chaos"]["canary_leaks"] == 0
    assert ChaosFaultType.CANARY_INJECTION.value in chaos_out["chaos"]["fault_breakdown"]


async def test_e2e_non_streaming_multiturn_replay_and_cli_help_smoke(
    tmp_path: Path,
) -> None:
    """Verify non-streaming multi-turn record/replay with firewalls plus CLI entrypoint."""
    sandbox_dir = tmp_path / "sandbox"
    sandbox_dir.mkdir()
    note_path = sandbox_dir / "note.txt"
    note_path.write_text("nonstream-e2e-ok", encoding="utf-8")

    policy_path = tmp_path / "policy.yaml"
    _write_e2e_policy_yaml(policy_path, sandbox_dir)
    cassette_path = tmp_path / "ns_cassettes.db"
    tools = _e2e_tools()[:1]

    turn1_req = {
        "model": "gpt-4o-mini",
        "stream": False,
        "tools": tools,
        "messages": [{"role": "user", "content": "Read note.txt"}],
    }

    async with MockUpstreamServer() as upstream:
        async with (
            ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    mode=ProxyMode.RECORD,
                    cassette_path=cassette_path,
                    policy_path=policy_path,
                    enforce_schema=True,
                    enforce_policy=True,
                )
            ) as rec_proxy,
            httpx.AsyncClient(timeout=5.0) as client,
        ):
            upstream.enqueue_response(
                MockResponseSpec(
                    tool_calls=(
                        ToolCall(
                            id="call_ns_1",
                            index=0,
                            type="function",
                            function=ToolCallFunction(
                                name="read_file",
                                arguments=json.dumps(
                                    {"path": str(note_path.resolve())},
                                    separators=(",", ":"),
                                ),
                            ),
                        ),
                    ),
                    finish_reason="tool_calls",
                )
            )
            r1 = await client.post(rec_proxy.chat_completions_url, json=turn1_req)
            assert r1.status_code == 200
            assert r1.headers["X-ToolGate-Schema-Status"] == "passed"
            assert r1.headers["X-ToolGate-Policy-Status"] == "allowed"
            msg1 = r1.json()["choices"][0]["message"]
            tool_out = _execute_local_tool(
                msg1["tool_calls"][0]["function"]["name"],
                msg1["tool_calls"][0]["function"]["arguments"],
                sandbox_dir,
            )

            turn2_req = {
                "model": "gpt-4o-mini",
                "stream": False,
                "tools": tools,
                "messages": [
                    *turn1_req["messages"],
                    msg1,
                    {
                        "role": "tool",
                        "tool_call_id": "call_ns_1",
                        "name": "read_file",
                        "content": tool_out,
                    },
                ],
            }
            upstream.enqueue_response(
                MockResponseSpec(content=f"Done: {tool_out}", finish_reason="stop")
            )
            r2 = await client.post(rec_proxy.chat_completions_url, json=turn2_req)
            assert r2.status_code == 200
            assert r2.json()["choices"][0]["message"]["content"] == "Done: nonstream-e2e-ok"

    # Offline strict replay without upstream
    async with (
        ToolGateProxy(
            ProxyConfig(
                mode=ProxyMode.REPLAY,
                cassette_path=cassette_path,
                strict_replay=True,
                policy_path=policy_path,
                enforce_schema=True,
                enforce_policy=True,
            )
        ) as replay_proxy,
        httpx.AsyncClient(timeout=5.0) as client,
    ):
        rep1 = await client.post(replay_proxy.chat_completions_url, json=turn1_req)
        assert rep1.status_code == 200
        assert rep1.headers["X-ToolGate-Cassette-Hit"] == "true"
        assert rep1.headers["X-ToolGate-Schema-Status"] == "passed"

        rep2 = await client.post(replay_proxy.chat_completions_url, json=turn2_req)
        assert rep2.status_code == 200
        assert rep2.headers["X-ToolGate-Cassette-Hit"] == "true"
        assert rep2.json()["choices"][0]["message"]["content"] == "Done: nonstream-e2e-ok"

    # Verify CLI entrypoint module smoke checks
    for module in ("toolgate", "toolgate.cli"):
        proc = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        for cmd in ("serve", "replay", "chaos", "bench", "diagram"):
            assert cmd in proc.stdout
