"""Unit and proxy integration tests for capability sandbox, redactor, and budget breaker."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest

from toolgate.cassette_store import CassetteStore
from toolgate.mock_upstream import (
    MockResponseSpec,
    MockUpstreamConfig,
    MockUpstreamServer,
)
from toolgate.models import (
    BudgetPolicy,
    CapabilityPolicy,
    CassetteChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    EgressRule,
    PathRule,
    PolicyAction,
    PolicyDecision,
    ProxyMode,
    RedactionRule,
    SSEEvent,
    TokenUsage,
    ToolCall,
    ToolCallFunction,
)
from toolgate.policy_firewall import (
    BudgetCircuitBreaker,
    PolicyFirewall,
    PolicyFirewallConfig,
    PolicyManifestError,
    PolicyViolationError,
    SecretRedactor,
    load_policy_dict,
    load_policy_file,
    load_policy_text,
    policy_decision_to_dict,
    session_budget_to_dict,
    validate_egress_value,
    validate_path_value,
)
from toolgate.proxy import ProxyConfig, StreamTelemetry, TimingHooks, ToolGateProxy
from toolgate.sse_codec import encode_sse_done, encode_sse_json, iter_sse_events


def _synthetic_openai_key() -> str:
    return "sk-proj-" + "TestKeyAlphaBetaGamma123456"


def _synthetic_github_token() -> str:
    return "ghp_" + "AbCdEf1234567890GhIjKlMnOp"


def _synthetic_aws_key() -> str:
    return "AKIA" + "1234567890TESTAB"


def _synthetic_slack_token() -> str:
    return "xoxb-" + "123456789-0987654321-abcdefgh"


def _synthetic_jwt() -> str:
    return "eyJhbGciOiJIUzI1NiJ9" + "." + "eyJzdWIiOiJ0ZXN0In0" + "." + "signatureValue123456"


def _synthetic_pem() -> str:
    return (
        "-----BEGIN RSA "
        "PRIVATE KEY-----\n"
        "MIIBOgIBAAJBALeFakeTestMaterialOnly\n"
        "-----END RSA "
        "PRIVATE KEY-----"
    )


def _tool_spec(name: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Synthetic schema for {name}",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties.keys()),
                "additionalProperties": False,
            },
        },
    }


def test_load_policy_yaml_json_and_errors(tmp_path: Path) -> None:
    yaml_text = """
name: strict-sandbox
allowed_tools:
  - read_file
  - fetch_*
denied_tools:
  - fetch_internal
max_json_depth: 12
path_rules:
  allowed_prefixes:
    - /workspace
  deny_traversal: true
egress_rules:
  allowed_domains:
    - "*.example.com"
  blocked_domains:
    - blocked.example.com
  allow_private_ips: false
redaction_rules:
  - name: custom_tok
    pattern: "tok_[a-z0-9]{10}"
    replacement: "[TOK_SCRUBBED]"
budget:
  max_prompt_tokens: 500
  max_completion_tokens: 250
  max_total_tokens: 700
  max_tool_calls: 4
  max_payload_bytes: 8192
"""
    policy = load_policy_text(yaml_text)
    assert policy.name == "strict-sandbox"
    assert policy.allowed_tools == ("read_file", "fetch_*")
    assert policy.denied_tools == ("fetch_internal",)
    assert policy.max_json_depth == 12
    assert policy.path_rules.allowed_prefixes == ("/workspace",)
    assert policy.egress_rules.allowed_domains == ("*.example.com",)
    assert policy.budget.max_total_tokens == 700
    assert policy.redaction_rules[0].replacement == "[TOK_SCRUBBED]"

    yaml_file = tmp_path / "policy.yaml"
    yaml_file.write_text(yaml_text, encoding="utf-8")
    assert load_policy_file(yaml_file) == policy

    json_file = tmp_path / "policy.json"
    json_file.write_text(json.dumps(policy.to_dict()), encoding="utf-8")
    assert load_policy_file(json_file) == policy
    assert PolicyFirewall.from_file(json_file).policy == policy
    assert PolicyFirewall.from_dict(policy.to_dict()).policy == policy

    with pytest.raises(PolicyManifestError):
        load_policy_text("   ")
    with pytest.raises(PolicyManifestError):
        load_policy_text("- item1\n- item2")
    with pytest.raises(PolicyManifestError):
        load_policy_text("{bad json", format="json")
    with pytest.raises(PolicyManifestError):
        load_policy_dict({"max_json_depth": 0})
    with pytest.raises(PolicyManifestError):
        load_policy_dict(
            {"redaction_rules": [{"name": "broken", "pattern": "[unclosed"}]}
        )


def test_tool_allowlist_denylist_and_request_checks() -> None:
    policy = CapabilityPolicy(
        allowed_tools=("fs_*", "http_get"),
        denied_tools=("fs_delete", "*_admin"),
    )
    fw = PolicyFirewall(
        policy,
        config=PolicyFirewallConfig(strict_tool_declarations=True),
    )

    assert fw.check_tool_name("fs_read").allowed is True
    assert fw.check_tool_name("http_get").allowed is True

    denied = fw.check_tool_name("fs_delete")
    assert denied.allowed is False
    assert denied.action == PolicyAction.DENY
    assert denied.rule == "denied_tools"

    unlisted = fw.check_tool_name("exec_shell")
    assert unlisted.allowed is False
    assert unlisted.rule == "allowed_tools"

    missing = fw.check_tool_name("")
    assert missing.allowed is False
    assert missing.rule == "tool_policy.missing_name"

    # Denied forced tool_choice
    req_forced = ChatCompletionRequest.from_dict(
        {
            "model": "gpt-4o-mini",
            "tool_choice": {"type": "function", "function": {"name": "fs_delete"}},
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    dec_forced = fw.evaluate_request(req_forced)
    assert dec_forced.allowed is False
    assert dec_forced.rule == "denied_tools"

    # Strict tool declaration enforcement rejects disallowed tool definitions
    req_strict = ChatCompletionRequest.from_dict(
        {
            "model": "gpt-4o-mini",
            "tools": [_tool_spec("exec_shell", {"cmd": {"type": "string"}})],
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    dec_strict = fw.evaluate_request(req_strict)
    assert dec_strict.allowed is False
    assert dec_strict.rule == "allowed_tools"

    # Empty allowed_tools with default_allow_tools=False blocks everything
    deny_all_fw = PolicyFirewall(
        CapabilityPolicy(),
        config=PolicyFirewallConfig(default_allow_tools=False),
    )
    assert deny_all_fw.check_tool_name("fs_read").allowed is False

    dec_dict = policy_decision_to_dict(denied)
    assert dec_dict["allowed"] is False
    assert dec_dict["action"] == "deny"
    assert dec_dict["rule"] == "denied_tools"


def test_path_traversal_prefix_allowlist_and_symlink_escape(tmp_path: Path) -> None:
    sandbox = tmp_path / "workspace"
    outside = tmp_path / "outside"
    sandbox.mkdir()
    outside.mkdir()
    inside_file = sandbox / "notes.txt"
    inside_file.write_text("ok", encoding="utf-8")
    outside_file = outside / "secret.txt"
    outside_file.write_text("top-secret", encoding="utf-8")

    escape_link = sandbox / "escape_link"
    escape_link.symlink_to(outside_file)
    safe_link = sandbox / "safe_link"
    safe_link.symlink_to(inside_file)

    rule = PathRule(allowed_prefixes=(str(sandbox), "/workspace"), deny_traversal=True)

    # Allowed paths
    assert validate_path_value("/workspace/sub/file.txt", rule).allowed is True
    assert validate_path_value(str(inside_file), rule).allowed is True
    assert validate_path_value(str(safe_link), rule).allowed is True

    # Traversal variants (literal, backslash, single/double percent-encoded, control bytes)
    traversal_vectors = [
        "../etc/passwd",
        "/workspace/../etc/passwd",
        "/workspace/sub/../../etc/passwd",
        r"..\..\etc\passwd",
        r"/workspace\..\secret.txt",
        "/workspace/%2e%2e/etc/passwd",
        "/workspace/%252e%252e%252fetc%252fpasswd",
        "file:///workspace/../etc/passwd",
        "/workspace/good.txt\x00.png",
    ]
    for vec in traversal_vectors:
        dec = validate_path_value(vec, rule)
        assert dec.allowed is False, f"Expected block for traversal vector: {vec!r}"
        assert dec.action == PolicyAction.DENY
        assert dec.rule == "path_rules.deny_traversal"

    # Prefix allowlist & sibling prefix bypass
    for outside_vec in [
        "/etc/passwd",
        "/workspace2/secret.txt",
        str(outside_file),
        "file:///etc/passwd",
        "",
    ]:
        dec = validate_path_value(outside_vec, rule)
        assert dec.allowed is False
        assert dec.rule == "path_rules.allowed_prefixes"

    # Real symlink escape outside sandbox prefix
    sym_dec = validate_path_value(str(escape_link), rule, check_symlinks=True)
    assert sym_dec.allowed is False
    assert sym_dec.rule == "path_rules.symlink_escape"

    # Even with deny_traversal=False, normalized escape outside prefix is still blocked
    norm_rule = PathRule(allowed_prefixes=("/workspace",), deny_traversal=False)
    assert validate_path_value("/workspace/../etc/passwd", norm_rule).allowed is False

    # Nested tool arguments & custom path_keys
    fw = PolicyFirewall(
        CapabilityPolicy(path_rules=PathRule(allowed_prefixes=("/workspace",))),
        config=PolicyFirewallConfig(path_keys=("custom_loc",)),
    )
    bad_nested = ToolCall(
        id="tc1",
        function=ToolCallFunction(
            name="batch_read",
            arguments=json.dumps(
                {"items": [{"path": "/workspace/a.txt"}, {"custom_loc": "../secret"}]}
            ),
        ),
    )
    dec_nested = fw.evaluate_tool_call(bad_nested)
    assert dec_nested.allowed is False
    assert "$.items[1].custom_loc" in dec_nested.reason


def test_egress_domain_rules_and_ssrf_blocks() -> None:
    rule = EgressRule(
        allowed_domains=("*.example.com", "api.openai.com:443"),
        blocked_domains=("evil.example.com",),
        allow_private_ips=False,
    )

    # Allowed public targets
    assert validate_egress_value("https://data.example.com/v1", rule).allowed is True
    assert validate_egress_value("https://sub.data.example.com", rule).allowed is True
    assert validate_egress_value("https://api.openai.com:443/v1", rule).allowed is True

    # Unauthorized / apex / port mismatch / blocked subdomain
    assert validate_egress_value("https://example.com/v1", rule).allowed is False
    assert validate_egress_value("https://attacker.io/leak", rule).allowed is False
    assert validate_egress_value("https://api.openai.com:8443/v1", rule).allowed is False
    assert (
        validate_egress_value("https://allowed.com@evil.com/steal", rule).allowed
        is False
    )

    blocked_sub = validate_egress_value("https://evil.example.com/hook", rule)
    assert blocked_sub.allowed is False
    assert blocked_sub.rule == "egress_rules.blocked_domains"

    # SSRF private/local/metadata IP blocks (including numeric/octal/hex/IPv6 forms)
    ssrf_targets = [
        "http://127.0.0.1:8080/admin",
        "http://localhost/status",
        "http://sub.localhost/status",
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://10.0.0.5/internal",
        "http://172.16.1.10/internal",
        "http://192.168.1.1/router",
        "http://[::1]:8000/",
        "http://[::ffff:127.0.0.1]/",
        "http://2130706433/",
        "http://0x7f000001/",
        "http://0177.0.0.1/",
        "http://127.1/",
    ]
    for target in ssrf_targets:
        dec = validate_egress_value(target, rule)
        assert dec.allowed is False, f"Expected SSRF block for {target!r}"
        assert dec.rule == "egress_rules.allow_private_ips"

    # Non-HTTP schemes and backslash authority injection
    assert validate_egress_value("gopher://127.0.0.1:6379", rule).rule == "egress_rules.scheme"
    assert validate_egress_value("file:///etc/passwd", rule).rule == "egress_rules.scheme"
    assert validate_egress_value(r"https://evil.com\@api.example.com", rule).allowed is False

    # Private IPs allowed when explicitly opted-in and listed
    private_rule = EgressRule(
        allowed_domains=("127.0.0.1:9000",), allow_private_ips=True
    )
    assert validate_egress_value("http://127.0.0.1:9000/ok", private_rule).allowed is True

    # Standalone URL detection even inside generic argument keys
    fw = PolicyFirewall(
        CapabilityPolicy(egress_rules=rule),
        config=PolicyFirewallConfig(url_keys=("custom_host",)),
    )
    standalone_tc = ToolCall(
        id="tc_url",
        function=ToolCallFunction(
            name="notify",
            arguments=json.dumps({"note": "https://evil.org/exfil"}),
        ),
    )
    assert fw.evaluate_tool_call(standalone_tc).allowed is False

    custom_host_tc = ToolCall(
        id="tc_host",
        function=ToolCallFunction(
            name="notify",
            arguments=json.dumps({"custom_host": "evil.example.com"}),
        ),
    )
    assert fw.evaluate_tool_call(custom_host_tc).rule == "egress_rules.blocked_domains"


def test_secret_redactor_patterns_sse_split_and_cassette_store(tmp_path: Path) -> None:
    openai_key = _synthetic_openai_key()
    gh_tok = _synthetic_github_token()
    aws_key = _synthetic_aws_key()
    slack_tok = _synthetic_slack_token()
    jwt_tok = _synthetic_jwt()
    pem_key = _synthetic_pem()
    custom_secret = "customsec_9876543210"

    redactor = SecretRedactor(
        rules=(
            RedactionRule(
                name="custom_rule",
                pattern=r"customsec_[0-9]{10}",
                replacement="[CUSTOM_REDACTED]",
            ),
        )
    )

    sample = (
        f"openai={openai_key} gh={gh_tok} aws={aws_key} slack={slack_tok} "
        f"jwt={jwt_tok} auth=Bearer SuperSecretBearerToken99 "
        f"url=https://alice:hunter2secret@api.example.com/v1 "
        f"password=myPassValue99 custom={custom_secret}\n{pem_key}"
    )
    txt_res = redactor.redact_text(sample)
    assert txt_res.redacted is True
    for raw_secret in (
        openai_key,
        gh_tok,
        aws_key,
        slack_tok,
        jwt_tok,
        "SuperSecretBearerToken99",
        "hunter2secret",
        "myPassValue99",
        custom_secret,
        "MIIBOgIBAAJBALeFakeTestMaterialOnly",
    ):
        assert raw_secret not in txt_res.value
    assert "[CUSTOM_REDACTED]" in txt_res.value
    assert "https://alice:[REDACTED]@api.example.com/v1" in txt_res.value

    # Header redaction is thorough and idempotent
    hdr_res = redactor.redact_headers(
        [
            ("Authorization", f"Bearer {openai_key}"),
            ("X-Api-Key", "opaque-nonpattern-secret"),
            ("Set-Cookie", "sid=abc123; HttpOnly"),
            ("Content-Type", "application/json"),
        ]
    )
    assert hdr_res.redacted is True
    hdr_dict = dict(hdr_res.value)
    assert hdr_dict["Authorization"] == "Bearer [REDACTED]"
    assert hdr_dict["X-Api-Key"] == "[REDACTED]"
    assert hdr_dict["Set-Cookie"] == "[REDACTED]"
    assert hdr_dict["Content-Type"] == "application/json"
    assert redactor.redact_headers(hdr_res.value).redacted is False

    # Split-chunk SSE redaction across both delta.content and tool_calls[].function.arguments
    split_content_chunks = [
        CassetteChunk(
            index=0,
            offset_ms=1.0,
            raw_sse=encode_sse_json(
                {
                    "id": "cmpl-1",
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "content": f"Token: {gh_tok[:8]}",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "auth_call",
                                            "arguments": f'{{"url":"https://bob:{openai_key[:6]}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            ),
        ),
        CassetteChunk(
            index=1,
            offset_ms=2.0,
            raw_sse=encode_sse_json(
                {
                    "id": "cmpl-1",
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": f"{gh_tok[8:]} done",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {
                                            "arguments": f'{openai_key[6:]}@api.example.com"}}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                }
            ),
        ),
        CassetteChunk(index=2, offset_ms=3.0, raw_sse=encode_sse_done()),
    ]
    sse_res = redactor.redact_sse_chunks(split_content_chunks)
    assert sse_res.redacted is True
    combined_sse = b"".join(ch.raw_sse for ch in sse_res.value)
    assert gh_tok.encode("utf-8") not in combined_sse
    assert openai_key.encode("utf-8") not in combined_sse

    events = list(iter_sse_events([ch.raw_sse for ch in sse_res.value]))
    rebuilt_content = "".join(
        ev.parse_json()["choices"][0]["delta"].get("content", "")
        for ev in events[:-1]
    )
    rebuilt_args = "".join(
        ev.parse_json()["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
        for ev in events[:-1]
    )
    assert rebuilt_content == "Token: [REDACTED] done"
    parsed_args = json.loads(rebuilt_args)
    assert parsed_args == {"url": "https://bob:[REDACTED]@api.example.com"}

    # CassetteStore redacts request, headers, and chunks before persisting while preserving key lookup
    db_path = tmp_path / "scrubbed.db"
    req_payload = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": f"Use {openai_key}"}],
    }
    with CassetteStore(db_path, redactor=redactor) as store:
        expected_key = store.key_for(req_payload)
        rec = store.record_stream(
            req_payload,
            split_content_chunks,
            headers=[("Authorization", f"Bearer {gh_tok}")],
        )
        assert rec.cassette_key == expected_key
        assert store.has_request(req_payload) is True
        fetched = store.get(expected_key, strict=True)
        assert openai_key not in fetched.request_json
        assert dict(fetched.headers)["Authorization"] == "Bearer [REDACTED]"

    raw_db_bytes = db_path.read_bytes()
    assert openai_key.encode("utf-8") not in raw_db_bytes
    assert gh_tok.encode("utf-8") not in raw_db_bytes


def test_budget_circuit_breaker_limits_and_session_isolation() -> None:
    breaker = BudgetCircuitBreaker(
        BudgetPolicy(
            max_prompt_tokens=80,
            max_completion_tokens=40,
            max_total_tokens=100,
            max_tool_calls=2,
            max_payload_bytes=512,
        )
    )

    # Payload byte check
    assert breaker.check_payload_bytes(512).allowed is True
    oversized = breaker.check_payload_bytes(513)
    assert oversized.allowed is False
    assert oversized.action == PolicyAction.DENY
    assert oversized.rule == "budget.max_payload_bytes"

    # Under budget -> stays closed
    d1 = breaker.record_usage("s1", prompt_tokens=30, completion_tokens=20, tool_calls=1)
    assert d1.allowed is True
    assert breaker.get_state("s1").circuit_open is False

    # Exact exhaustion on total_tokens=100 -> current turn allowed, circuit opens for next
    d2 = breaker.record_usage("s1", prompt_tokens=30, completion_tokens=20, tool_calls=1)
    assert d2.allowed is True
    state_s1 = breaker.get_state("s1")
    assert state_s1.total_tokens == 100
    assert state_s1.circuit_open is True
    assert state_s1.tripped_rule == "budget.max_total_tokens"

    next_req = breaker.check_request("s1")
    assert next_req.allowed is False
    assert next_req.action == PolicyAction.TRIP_CIRCUIT

    # Independent session remains unaffected
    assert breaker.check_request("s2").allowed is True
    over_s2 = breaker.record_usage("s2", prompt_tokens=90, completion_tokens=5)
    assert over_s2.allowed is False
    assert over_s2.action == PolicyAction.TRIP_CIRCUIT
    assert over_s2.rule == "budget.max_prompt_tokens"

    # Tool-call budget trip
    breaker.reset_session("s1")
    assert breaker.get_state("s1").circuit_open is False
    assert breaker.check_tool_call("s1", additional_calls=2).allowed is True
    breaker.record_usage("s1", prompt_tokens=10, completion_tokens=5, tool_calls=2)
    tc_trip = breaker.check_tool_call("s1", additional_calls=1)
    assert tc_trip.allowed is False
    assert tc_trip.action == PolicyAction.TRIP_CIRCUIT
    assert tc_trip.rule == "budget.max_tool_calls"

    snap = session_budget_to_dict(breaker.get_state("s1"))
    assert snap["session_id"] == "s1"
    assert snap["circuit_open"] is True


def test_policy_firewall_streaming_session_blocks_and_meters() -> None:
    policy = CapabilityPolicy(
        allowed_tools=("read_file",),
        path_rules=PathRule(allowed_prefixes=("/workspace",)),
        max_json_depth=3,
        budget=BudgetPolicy(max_total_tokens=150, max_tool_calls=1),
    )
    fw = PolicyFirewall(policy)

    # Disallowed tool detected on first chunk
    sess_tool = fw.new_session("sess-bad-tool")
    dec = sess_tool.feed_sse_event(
        SSEEvent.from_json(
            {
                "id": "c1",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_x",
                                    "function": {"name": "exec_shell", "arguments": "{"},
                                }
                            ]
                        },
                    }
                ],
            }
        )
    )
    assert dec.allowed is False
    assert dec.rule == "allowed_tools"
    assert sess_tool.is_blocked is True

    # Depth overflow detected incrementally mid-stream
    sess_depth = fw.new_session("sess-depth")
    dec_depth = sess_depth.feed_sse_event(
        SSEEvent.from_json(
            {
                "id": "c2",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_d",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"a":{"b":{"c":{"d":1}}}}',
                                    },
                                }
                            ]
                        },
                    }
                ],
            }
        )
    )
    assert dec_depth.allowed is False
    assert dec_depth.rule == "max_json_depth"

    # Valid streamed tool call meters reported usage and trips circuit if exceeded
    sess_ok = fw.new_session("sess-usage")
    assert (
        sess_ok.feed_sse_event(
            SSEEvent.from_json(
                {
                    "id": "c3",
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_ok",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": '{"path":"/workspace/',
                                        },
                                    }
                                ]
                            },
                        }
                    ],
                }
            )
        ).allowed
        is True
    )
    assert (
        sess_ok.feed_sse_event(
            SSEEvent.from_json(
                {
                    "id": "c3",
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": 'ok.txt"}'}}
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 80,
                        "total_tokens": 180,
                    },
                }
            )
        ).allowed
        is True
    )
    final_dec = sess_ok.feed_sse_event(SSEEvent.done())
    assert final_dec.action == PolicyAction.TRIP_CIRCUIT
    assert fw.session_state("sess-usage").circuit_open is True


async def test_proxy_blocks_traversal_unauthorized_egress_and_oversize(
    tmp_path: Path,
) -> None:
    policy = CapabilityPolicy(
        allowed_tools=("read_file", "fetch_url"),
        denied_tools=("exec_shell",),
        path_rules=PathRule(allowed_prefixes=("/workspace",)),
        egress_rules=EgressRule(
            allowed_domains=("api.trusted.example",),
            blocked_domains=("evil.trusted.example",),
            allow_private_ips=False,
        ),
        budget=BudgetPolicy(max_payload_bytes=2048),
    )
    violations: list[PolicyDecision] = []

    def on_policy_violation(
        telemetry: StreamTelemetry, decision: PolicyDecision
    ) -> None:
        violations.append(decision)

    db_path = tmp_path / "policy_proxy.db"
    async with (
        MockUpstreamServer(MockUpstreamConfig(chunk_size=6)) as upstream,
        ToolGateProxy(
            ProxyConfig(
                upstream_url=upstream.base_url,
                mode=ProxyMode.RECORD,
                cassette_path=db_path,
                policy=policy,
            ),
            hooks=TimingHooks(on_policy_violation=on_policy_violation),
        ) as proxy,
        httpx.AsyncClient() as client,
    ):
        # 1. Oversized request blocked with 403 before touching upstream
        before_count = len(upstream.requests)
        oversized_resp = await client.post(
            proxy.chat_completions_url,
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "x" * 2500}],
            },
        )
        assert oversized_resp.status_code == 403
        assert oversized_resp.headers["X-ToolGate-Policy-Status"] == "blocked"
        assert oversized_resp.json()["error"]["rule"] == "budget.max_payload_bytes"
        assert len(upstream.requests) == before_count

        # 2. Non-streaming path traversal (`../`) blocked with 403 and NOT recorded
        trav_req = {
            "model": "gpt-4o-mini",
            "stream": False,
            "messages": [{"role": "user", "content": "read secret"}],
        }
        upstream.enqueue_response(
            MockResponseSpec(
                tool_calls=(
                    ToolCall(
                        id="call_trav",
                        index=0,
                        function=ToolCallFunction(
                            name="read_file",
                            arguments='{"path":"/workspace/../../etc/passwd"}',
                        ),
                    ),
                )
            )
        )
        trav_resp = await client.post(proxy.chat_completions_url, json=trav_req)
        assert trav_resp.status_code == 403
        assert trav_resp.headers["X-ToolGate-Policy-Status"] == "blocked"
        assert trav_resp.headers["X-ToolGate-Policy-Rule"] == "path_rules.deny_traversal"
        assert trav_resp.json()["error"]["code"] == "policy_denied"

        # 3. Non-streaming unauthorized domain blocked with 403
        egress_req = {
            "model": "gpt-4o-mini",
            "stream": False,
            "messages": [{"role": "user", "content": "fetch evil"}],
        }
        upstream.enqueue_response(
            MockResponseSpec(
                tool_calls=(
                    ToolCall(
                        id="call_egress",
                        index=0,
                        function=ToolCallFunction(
                            name="fetch_url",
                            arguments='{"url":"https://attacker.example/collect"}',
                        ),
                    ),
                )
            )
        )
        egress_resp = await client.post(proxy.chat_completions_url, json=egress_req)
        assert egress_resp.status_code == 403
        assert egress_resp.headers["X-ToolGate-Policy-Rule"] == "egress_rules.allowed_domains"

        # 4. Streaming path traversal is aborted mid-stream before reaching client
        stream_trav_req = {
            "model": "gpt-4o-mini",
            "stream": True,
            "messages": [{"role": "user", "content": "stream traversal"}],
        }
        upstream.enqueue_response(
            MockResponseSpec(
                tool_calls=(
                    ToolCall(
                        id="call_stream_trav",
                        index=0,
                        function=ToolCallFunction(
                            name="read_file",
                            arguments='{"path":"../.env"}',
                        ),
                    ),
                )
            )
        )
        with pytest.raises(httpx.RemoteProtocolError):
            async with client.stream(
                "POST", proxy.chat_completions_url, json=stream_trav_req
            ) as resp:
                async for _ in resp.aiter_bytes():
                    pass
        assert proxy.telemetry[-1].policy_blocked is True
        assert proxy.telemetry[-1].policy_decisions[-1].rule == "path_rules.deny_traversal"

        # 5. Streaming private IP SSRF blocked mid-stream
        stream_ssrf_req = {
            "model": "gpt-4o-mini",
            "stream": True,
            "messages": [{"role": "user", "content": "stream ssrf"}],
        }
        upstream.enqueue_response(
            MockResponseSpec(
                tool_calls=(
                    ToolCall(
                        id="call_stream_ssrf",
                        index=0,
                        function=ToolCallFunction(
                            name="fetch_url",
                            arguments='{"url":"http://169.254.169.254/latest/meta-data/"}',
                        ),
                    ),
                )
            )
        )
        with pytest.raises(httpx.RemoteProtocolError):
            async with client.stream(
                "POST", proxy.chat_completions_url, json=stream_ssrf_req
            ) as resp:
                async for _ in resp.aiter_bytes():
                    pass
        assert proxy.telemetry[-1].policy_blocked is True
        assert proxy.telemetry[-1].policy_decisions[-1].rule == "egress_rules.allow_private_ips"

        # 6. Allowed tool call succeeds and is persisted
        ok_req = {
            "model": "gpt-4o-mini",
            "stream": False,
            "messages": [{"role": "user", "content": "allowed fetch"}],
        }
        upstream.enqueue_response(
            MockResponseSpec(
                tool_calls=(
                    ToolCall(
                        id="call_ok",
                        index=0,
                        function=ToolCallFunction(
                            name="fetch_url",
                            arguments='{"url":"https://api.trusted.example/items"}',
                        ),
                    ),
                )
            )
        )
        ok_resp = await client.post(proxy.chat_completions_url, json=ok_req)
        assert ok_resp.status_code == 200
        assert ok_resp.headers["X-ToolGate-Policy-Status"] == "allowed"
        assert ok_resp.headers["X-ToolGate-Circuit-State"] == "closed"

    assert len(violations) >= 5
    with CassetteStore(db_path) as store:
        assert store.has_request(ok_req) is True
        assert store.has_request(trav_req) is False
        assert store.has_request(egress_req) is False
        assert store.has_request(stream_trav_req) is False
        assert store.has_request(stream_ssrf_req) is False


async def test_proxy_scrubs_secrets_in_recorded_cassettes_and_replays_offline(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "redacted_cassettes.db"
    openai_key = _synthetic_openai_key()
    gh_tok = _synthetic_github_token()
    aws_key = _synthetic_aws_key()

    stream_req = {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": f"Prompt key {openai_key}"}],
    }
    nonstream_req = {
        "model": "gpt-4o-mini",
        "stream": False,
        "messages": [{"role": "user", "content": f"Nonstream key {aws_key}"}],
    }

    async with MockUpstreamServer(MockUpstreamConfig(chunk_size=5)) as upstream:
        async with (
            ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    mode=ProxyMode.RECORD,
                    cassette_path=db_path,
                    enforce_policy=True,
                    redact_cassettes=True,
                )
            ) as rec_proxy,
            httpx.AsyncClient() as client,
        ):
            upstream.enqueue_response(
                MockResponseSpec(
                    content=f"Leaked token: {gh_tok} end",
                    headers={"X-Api-Key": openai_key},
                )
            )
            async with client.stream(
                "POST", rec_proxy.chat_completions_url, json=stream_req
            ) as s_resp:
                assert s_resp.status_code == 200
                s_id = s_resp.headers["X-ToolGate-Request-Id"]
                _ = b"".join([chunk async for chunk in s_resp.aiter_bytes()])

            s_tel = rec_proxy.get_telemetry(s_id)
            assert s_tel is not None
            assert s_tel.redacted_fields

            upstream.enqueue_response(
                MockResponseSpec(
                    content=f"AWS={aws_key}",
                    headers={"Authorization": f"Bearer {gh_tok}"},
                )
            )
            ns_resp = await client.post(
                rec_proxy.chat_completions_url, json=nonstream_req
            )
            assert ns_resp.status_code == 200
            assert ns_resp.headers["X-ToolGate-Policy-Status"] == "redacted"
            ns_tel = rec_proxy.get_telemetry(ns_resp.headers["X-ToolGate-Request-Id"])
            assert ns_tel is not None
            assert ns_tel.redacted_fields

    # Verify zero secrets exist anywhere in SQLite tables or raw DB file bytes
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT request_json, headers_json, body, metadata_json FROM cassettes"
        ).fetchall()
        chunk_rows = conn.execute("SELECT raw_sse FROM cassette_chunks").fetchall()
    finally:
        conn.close()

    assert len(rows) == 2
    for row in rows:
        for cell in row:
            raw = cell if isinstance(cell, bytes) else str(cell).encode("utf-8")
            for secret in (openai_key, gh_tok, aws_key):
                assert secret.encode("utf-8") not in raw
    for (raw_sse,) in chunk_rows:
        for secret in (openai_key, gh_tok, aws_key):
            assert secret.encode("utf-8") not in raw_sse

    raw_db = db_path.read_bytes()
    for secret in (openai_key, gh_tok, aws_key):
        assert secret.encode("utf-8") not in raw_db

    # Upstream is down; offline replay matches original request key and emits redacted output
    async with (
        ToolGateProxy(
            ProxyConfig(
                mode=ProxyMode.REPLAY,
                cassette_path=db_path,
                strict_replay=True,
                enforce_policy=True,
            )
        ) as replay_proxy,
        httpx.AsyncClient() as client,
    ):
        async with client.stream(
            "POST", replay_proxy.chat_completions_url, json=stream_req
        ) as r_stream:
            assert r_stream.status_code == 200
            assert r_stream.headers["X-ToolGate-Cassette-Hit"] == "true"
            replayed_wire = b"".join([chunk async for chunk in r_stream.aiter_bytes()])
        assert gh_tok.encode("utf-8") not in replayed_wire
        assert b"[REDACTED]" in replayed_wire

        r_ns = await client.post(
            replay_proxy.chat_completions_url, json=nonstream_req
        )
        assert r_ns.status_code == 200
        assert r_ns.headers["X-ToolGate-Cassette-Hit"] == "true"
        parsed_ns = ChatCompletionResponse.from_dict(r_ns.json())
        assert aws_key not in (parsed_ns.choices[0].message.content or "")
        assert "[REDACTED]" in (parsed_ns.choices[0].message.content or "")


@pytest.mark.parametrize("status_code", [429, 403])
async def test_proxy_budget_circuit_breaker_trips_429_and_403(
    status_code: int,
) -> None:
    policy = CapabilityPolicy(
        budget=BudgetPolicy(max_total_tokens=40, max_tool_calls=2),
    )
    fw_cfg = PolicyFirewallConfig(
        circuit_breaker_status_code=status_code,
        retry_after_seconds=30,
    )

    async with (
        MockUpstreamServer() as upstream,
        ToolGateProxy(
            ProxyConfig(
                upstream_url=upstream.base_url,
                mode=ProxyMode.PASSTHROUGH,
                policy=policy,
                policy_firewall_config=fw_cfg,
            )
        ) as proxy,
        httpx.AsyncClient() as client,
    ):
        # Turn 1 (streaming with usage exceeding max_total_tokens=40)
        stream_req = {
            "model": "gpt-4o-mini",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "hello budget"}],
        }
        upstream.enqueue_response(
            MockResponseSpec(
                content="Some tokens that exceed budget",
                usage=TokenUsage(prompt_tokens=25, completion_tokens=25, total_tokens=50),
            )
        )
        async with client.stream(
            "POST",
            proxy.chat_completions_url,
            json=stream_req,
            headers={"X-ToolGate-Session-Id": "session-alpha"},
        ) as resp1:
            assert resp1.status_code == 200
            _ = b"".join([chunk async for chunk in resp1.aiter_bytes()])

        assert proxy.policy_firewall is not None
        assert proxy.policy_firewall.session_state("session-alpha").circuit_open is True
        upstream_calls_before = len(upstream.requests)

        # Turn 2 in session-alpha is tripped immediately with 429 or 403 without hitting upstream
        resp2 = await client.post(
            proxy.chat_completions_url,
            json={
                "model": "gpt-4o-mini",
                "stream": False,
                "messages": [{"role": "user", "content": "second request"}],
            },
            headers={"X-ToolGate-Session-Id": "session-alpha"},
        )
        assert resp2.status_code == status_code
        assert resp2.headers["X-ToolGate-Policy-Status"] == "blocked"
        assert resp2.headers["X-ToolGate-Policy-Action"] == "trip_circuit"
        assert resp2.headers["X-ToolGate-Circuit-State"] == "open"
        if status_code == 429:
            assert resp2.headers["Retry-After"] == "30"
        else:
            assert "Retry-After" not in resp2.headers
        assert resp2.json()["error"]["code"] == "budget_circuit_open"
        assert len(upstream.requests) == upstream_calls_before

        # Different session (session-beta) still succeeds until its tool-call budget trips
        for idx in range(2):
            upstream.enqueue_response(
                MockResponseSpec(
                    tool_calls=(
                        ToolCall(
                            id=f"call_b_{idx}",
                            index=0,
                            function=ToolCallFunction(
                                name="ping", arguments="{}"
                            ),
                        ),
                    ),
                    usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
                )
            )
            ok_beta = await client.post(
                proxy.chat_completions_url,
                json={
                    "model": "gpt-4o-mini",
                    "stream": False,
                    "messages": [{"role": "user", "content": f"beta-{idx}"}],
                },
                headers={"X-ToolGate-Session-Id": "session-beta"},
            )
            assert ok_beta.status_code == 200

        # 3rd tool call in session-beta breaches max_tool_calls=2 and returns 429/403
        upstream.enqueue_response(
            MockResponseSpec(
                tool_calls=(
                    ToolCall(
                        id="call_b_over",
                        index=0,
                        function=ToolCallFunction(name="ping", arguments="{}"),
                    ),
                ),
                usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            )
        )
        trip_beta = await client.post(
            proxy.chat_completions_url,
            json={
                "model": "gpt-4o-mini",
                "stream": False,
                "messages": [{"role": "user", "content": "beta-over"}],
            },
            headers={"X-ToolGate-Session-Id": "session-beta"},
        )
        assert trip_beta.status_code == status_code
        assert trip_beta.headers["X-ToolGate-Policy-Rule"] == "budget.max_tool_calls"
        assert trip_beta.headers["X-ToolGate-Circuit-State"] == "open"


async def test_proxy_policy_path_yaml_replay_enforcement_and_streaming_tool_trip(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "replay_policy.db"
    yaml_path = tmp_path / "policy.yaml"
    yaml_path.write_text(
        """
name: yaml-replay-policy
allowed_tools:
  - read_file
path_rules:
  allowed_prefixes:
    - /workspace
  deny_traversal: true
budget:
  max_tool_calls: 1
  max_payload_bytes: 4096
""",
        encoding="utf-8",
    )

    tools = [_tool_spec("read_file", {"path": {"type": "string"}})]
    bad_req = {
        "model": "gpt-4o-mini",
        "stream": False,
        "tools": tools,
        "messages": [{"role": "user", "content": "recorded unsafe path"}],
    }
    stream_two_calls_req = {
        "model": "gpt-4o-mini",
        "stream": True,
        "tools": tools,
        "messages": [{"role": "user", "content": "stream two tool calls"}],
    }

    # Record without policy firewall so unsafe cassette exists on disk
    async with (
        MockUpstreamServer() as upstream,
        ToolGateProxy(
            ProxyConfig(
                upstream_url=upstream.base_url,
                mode=ProxyMode.RECORD,
                cassette_path=db_path,
            )
        ) as rec_proxy,
        httpx.AsyncClient() as client,
    ):
        upstream.enqueue_response(
            MockResponseSpec(
                tool_calls=(
                    ToolCall(
                        id="call_bad_rec",
                        index=0,
                        function=ToolCallFunction(
                            name="read_file", arguments='{"path":"/etc/shadow"}'
                        ),
                    ),
                )
            )
        )
        r1 = await client.post(rec_proxy.chat_completions_url, json=bad_req)
        assert r1.status_code == 200

        upstream.enqueue_response(
            MockResponseSpec(
                tool_calls=(
                    ToolCall(
                        id="call_s1",
                        index=0,
                        function=ToolCallFunction(
                            name="read_file", arguments='{"path":"/workspace/a.txt"}'
                        ),
                    ),
                    ToolCall(
                        id="call_s2",
                        index=1,
                        function=ToolCallFunction(
                            name="read_file", arguments='{"path":"/workspace/b.txt"}'
                        ),
                    ),
                )
            )
        )
        async with client.stream(
            "POST", rec_proxy.chat_completions_url, json=stream_two_calls_req
        ) as r2:
            assert r2.status_code == 200
            _ = b"".join([chunk async for chunk in r2.aiter_bytes()])

    # Offline REPLAY loading YAML policy via policy_path enforces both path & tool-call limits
    async with (
        ToolGateProxy(
            ProxyConfig(
                mode=ProxyMode.REPLAY,
                cassette_path=db_path,
                strict_replay=True,
                policy_path=yaml_path,
                enforce_schema=True,
                policy_firewall_config=PolicyFirewallConfig(
                    circuit_breaker_status_code=403
                ),
            )
        ) as replay_proxy,
        httpx.AsyncClient() as client,
    ):
        blocked_replay = await client.post(
            replay_proxy.chat_completions_url, json=bad_req
        )
        assert blocked_replay.status_code == 403
        assert blocked_replay.headers["X-ToolGate-Cassette-Hit"] == "true"
        assert blocked_replay.headers["X-ToolGate-Policy-Rule"] == "path_rules.allowed_prefixes"

        # Streaming replay with 2 tool calls exceeds max_tool_calls=1 mid-stream and opens circuit
        with pytest.raises(httpx.RemoteProtocolError):
            async with client.stream(
                "POST", replay_proxy.chat_completions_url, json=stream_two_calls_req
            ) as s_rep:
                async for _ in s_rep.aiter_bytes():
                    pass
        assert replay_proxy.telemetry[-1].policy_blocked is True
        assert replay_proxy.telemetry[-1].policy_decisions[-1].rule == "budget.max_tool_calls"

        # Subsequent request in same default session gets 403 circuit-breaker error
        after_trip = await client.post(
            replay_proxy.chat_completions_url, json=bad_req
        )
        assert after_trip.status_code == 403
        assert after_trip.headers["X-ToolGate-Circuit-State"] == "open"
        assert after_trip.json()["error"]["code"] == "budget_circuit_open"


def test_redactor_raw_fallback_and_config_validation() -> None:
    redactor = SecretRedactor()
    gh_tok = _synthetic_github_token()

    # Plain-text non-JSON body redaction and binary passthrough
    plain_res = redactor.redact_body(
        f"token={gh_tok}".encode("utf-8"), content_type="text/plain"
    )
    assert plain_res.redacted is True
    assert gh_tok.encode("utf-8") not in plain_res.value

    bin_bytes = b"\xff\xfe\x00\x01"
    assert redactor.redact_body(bin_bytes).redacted is False

    # Incomplete raw SSE fallback redacts split token across raw byte chunks
    split_raw = [
        CassetteChunk(index=0, offset_ms=1.0, raw_sse=f"data: {gh_tok[:8]}".encode("utf-8")),
        CassetteChunk(index=1, offset_ms=2.0, raw_sse=f"{gh_tok[8:]}\n".encode("utf-8")),
    ]
    raw_res = redactor.redact_sse_chunks(split_raw)
    assert raw_res.redacted is True
    assert gh_tok.encode("utf-8") not in b"".join(c.raw_sse for c in raw_res.value)

    with pytest.raises(ValueError):
        PolicyFirewallConfig(circuit_breaker_status_code=500)
    with pytest.raises(ValueError):
        PolicyFirewallConfig(retry_after_seconds=-1)
    with pytest.raises(ValueError):
        ProxyConfig(
            mode=ProxyMode.REPLAY,
            policy=CapabilityPolicy(),
            policy_path="policy.yaml",
        )
    with pytest.raises(ValueError):
        ToolGateProxy(
            ProxyConfig(mode=ProxyMode.REPLAY, policy=CapabilityPolicy()),
            policy_firewall=PolicyFirewall(),
        )

    err = PolicyViolationError(
        PolicyDecision(allowed=False, action=PolicyAction.DENY, reason="blocked", rule="r1")
    )
    assert err.decision.rule == "r1"
    assert "blocked" in str(err)
