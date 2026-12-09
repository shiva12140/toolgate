"""Unit tests for ToolGate domain dataclasses and serialization helpers."""

from __future__ import annotations

import pytest

from toolgate.models import (
    BudgetPolicy,
    CapabilityPolicy,
    CassetteChunk,
    ChaosConfig,
    ChaosFaultType,
    ChatCompletionRequest,
    ChatCompletionResponse,
    PolicyAction,
    PolicyDecision,
    ProxyMode,
    SchemaDiagnostic,
    SchemaDiagnosticCode,
    SchemaValidationResult,
    SSEEvent,
    TimingMetrics,
)


def test_chat_completion_request_round_trip_preserves_tools_and_extras() -> None:
    payload = {
        "model": "gpt-4o-mini",
        "stream": True,
        "temperature": 0.0,
        "seed": 123,
        "max_tokens": 256,
        "tool_choice": "auto",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Read README.md"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a workspace file.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                    "strict": True,
                },
            }
        ],
        "user": "session-42",
    }
    req = ChatCompletionRequest.from_dict(payload)
    assert req.model == "gpt-4o-mini"
    assert req.stream is True
    assert req.tools[0].function.name == "read_file"
    assert req.extra == {"user": "session-42"}
    assert req.to_dict() == payload


def test_chat_completion_response_round_trip() -> None:
    payload = {
        "id": "chatcmpl-abc",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path":"README.md"}',
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "total_tokens": 20,
        },
    }
    resp = ChatCompletionResponse.from_dict(payload)
    assert resp.choices[0].message is not None
    assert resp.choices[0].message.tool_calls[0].function.name == "read_file"
    assert resp.usage is not None
    assert resp.usage.total_tokens == 20
    assert resp.to_dict() == payload


def test_request_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="model"):
        ChatCompletionRequest.from_dict({"model": "", "messages": [{"role": "user"}]})

    with pytest.raises(ValueError, match="messages"):
        ChatCompletionRequest.from_dict({"model": "gpt-4o", "messages": []})

    with pytest.raises(ValueError, match="bool"):
        ChatCompletionRequest.from_dict(
            {"model": "gpt-4o", "messages": [{"role": "user"}], "stream": "yes"}
        )

    with pytest.raises(ValueError, match="integer"):
        ChatCompletionRequest.from_dict(
            {"model": "gpt-4o", "messages": [{"role": "user"}], "seed": True}
        )


def test_capability_policy_round_trip_and_validation() -> None:
    raw = {
        "name": "sandbox-v1",
        "allowed_tools": ["read_file", "search_docs"],
        "denied_tools": ["exec_shell"],
        "path_rules": {"allowed_prefixes": ["/workspace"], "deny_traversal": True},
        "egress_rules": {
            "allowed_domains": ["api.example.com"],
            "blocked_domains": ["169.254.169.254"],
            "allow_private_ips": False,
        },
        "redaction_rules": [
            {
                "name": "openai_key",
                "pattern": r"sk-[A-Za-z0-9]{20,}",
                "replacement": "[REDACTED_KEY]",
            }
        ],
        "budget": {
            "max_prompt_tokens": 4000,
            "max_completion_tokens": 1000,
            "max_total_tokens": 5000,
            "max_tool_calls": 10,
            "max_payload_bytes": 65536,
        },
        "max_json_depth": 16,
    }
    policy = CapabilityPolicy.from_dict(raw)
    assert policy.to_dict() == raw

    with pytest.raises(ValueError, match="max_json_depth"):
        CapabilityPolicy.from_dict({"max_json_depth": 0})

    with pytest.raises(ValueError, match=">= 0"):
        BudgetPolicy(max_total_tokens=-1)


def test_timing_metrics_calculations() -> None:
    metrics = TimingMetrics(request_start_us=1_000_000)
    assert metrics.ttft_ms is None
    assert metrics.tpot_ms is None
    assert metrics.total_ms is None

    metrics.record_chunk(1_025_000)  # +25 ms
    assert metrics.ttft_ms == pytest.approx(25.0)
    assert metrics.tpot_ms is None
    assert metrics.total_ms == pytest.approx(25.0)

    metrics.record_chunk(1_035_000)
    metrics.record_chunk(1_045_000)
    assert metrics.tpot_ms == pytest.approx(10.0)
    assert metrics.total_ms == pytest.approx(45.0)


def test_misc_domain_models_and_validation() -> None:
    assert ProxyMode.REPLAY == "replay"
    assert ChaosFaultType.RATE_LIMIT_429 == "rate_limit_429"

    diag = SchemaDiagnostic(
        code=SchemaDiagnosticCode.PREMATURE_TRUNCATION,
        message="Unexpected EOF inside JSON string",
        tool_name="read_file",
        offset=14,
    )
    result = SchemaValidationResult(
        valid=False,
        tool_name="read_file",
        tool_call_id="call_1",
        diagnostics=(diag,),
    )
    assert not result.valid

    decision = PolicyDecision(
        allowed=False,
        action=PolicyAction.DENY,
        reason="Path traversal blocked",
        rule="path_rules.deny_traversal",
    )
    assert not decision.allowed

    chunk = CassetteChunk(index=0, offset_ms=12.5, raw_sse=b"data: {}\n\n")
    assert chunk.index == 0

    with pytest.raises(ValueError, match="SSEEvent.retry"):
        SSEEvent(data="x", retry=-1)
    with pytest.raises(ValueError, match="SSEEvent.retry"):
        SSEEvent(data="x", retry=True)  # type: ignore[arg-type]

    chaos = ChaosConfig(seed=7, enabled=True, rate_limit_prob=0.25, latency_spike_ms=150.0)
    assert chaos.seed == 7
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        ChaosConfig(rate_limit_prob=1.5)
    with pytest.raises(ValueError, match="latency_spike_ms"):
        ChaosConfig(latency_spike_ms=-5.0)
