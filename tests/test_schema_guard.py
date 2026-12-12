"""Unit and integration tests for ToolGate incremental JSON parser & schema firewall."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from toolgate import (
    CapabilityPolicy,
    CassetteStore,
    ChatCompletionRequest,
    IncrementalJSONParser,
    MockResponseSpec,
    MockUpstreamConfig,
    MockUpstreamServer,
    ProxyConfig,
    ProxyMode,
    SchemaDiagnostic,
    SchemaDiagnosticCode,
    SchemaGuard,
    SchemaGuardConfig,
    SchemaGuardError,
    SchemaValidationError,
    SSEEvent,
    StreamTelemetry,
    TimingHooks,
    ToolCall,
    ToolCallFunction,
    ToolDefinition,
    ToolFunctionSpec,
    ToolGateProxy,
    diagnostic_to_dict,
    format_json_path,
    iter_sse_events,
    validation_result_to_dict,
)


def _sample_tools() -> list[dict[str, object]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "max_lines": {"type": "integer", "minimum": 1},
                        "dry_run": {"type": "boolean"},
                        "ratio": {"type": "number"},
                        "options": {
                            "type": "object",
                            "properties": {
                                "encoding": {"type": "string", "enum": ["utf-8", "ascii"]},
                            },
                            "additionalProperties": False,
                        },
                        "edits": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "line": {"type": "integer", "minimum": 1},
                                    "text": {"type": "string"},
                                },
                                "required": ["line", "text"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def _make_guard(config: SchemaGuardConfig | None = None) -> SchemaGuard:
    return SchemaGuard.from_tools(_sample_tools(), config=config)


def _feed_slices(tracker, payload: str, step: int = 3) -> tuple[SchemaDiagnostic, ...]:
    emitted: list[SchemaDiagnostic] = []
    for idx in range(0, len(payload), step):
        diags = tracker.feed(payload[idx : idx + step])
        if diags:
            emitted.extend(diags)
            break
    return tuple(emitted)


def test_format_json_path_and_serialization_helpers() -> None:
    assert format_json_path([]) == "$"
    assert format_json_path(["path"]) == "$.path"
    assert format_json_path(["edits", 0, "line"]) == "$.edits[0].line"
    assert format_json_path(["a.b", "first-name", 2]) == '$["a.b"]["first-name"][2]'

    guard = _make_guard()
    res = guard.validate_arguments("read_file", '{"path": "README.md", "extra": 1}')
    assert not res.valid
    res_dict = validation_result_to_dict(res)
    assert res_dict["valid"] is False
    assert res_dict["diagnostics"][0]["json_path"] == "$.extra"
    assert diagnostic_to_dict(res.diagnostics[0]) == res_dict["diagnostics"][0]


def test_valid_streamed_deltas_pass_across_arbitrary_splits() -> None:
    guard = _make_guard()
    payload = (
        '{"path": "/workspace/\\u00e9\\uD83D\\uDE80.txt", '
        '"max_lines": 25, "dry_run": false, "ratio": -1.25e+2, '
        '"options": {"encoding": "utf-8"}, '
        '"edits": [{"line": 3, "text": "line\\nwith \\"quotes\\" and \\\\slash"}]}'
    )

    # Test 1-character delta boundaries across escapes, surrogate pairs, numbers, and keys.
    tracker = guard.track_tool_call("read_file", tool_call_id="call_valid_1")
    for ch in payload:
        assert tracker.feed(ch) == ()

    result = tracker.finish()
    assert result.valid is True
    assert result.tool_name == "read_file"
    assert result.tool_call_id == "call_valid_1"
    assert result.diagnostics == ()
    assert result.parsed_arguments == json.loads(payload)
    assert not tracker.is_blocked


@pytest.mark.parametrize(
    ("deltas", "expected_path", "expected_substr"),
    [
        (("", "   "), "$", "before any JSON value"),
        (('{"pa', 'th"'), "$.path", "after object key"),
        (('{"path":', "  "), "$.path", "expecting value"),
        (('{"path": "/etc/', "passwd"), "$.path", "inside JSON string"),
        (('{"path": "/etc/\\',), "$.path", "inside JSON string"),
        (('{"path": "\\u00', "e"), "$.path", "inside JSON string"),
        (('{"path": "/a", "max_lines": -',), "$.max_lines", "inside JSON number"),
        (('{"path": "/a", "ratio": 12.',), "$.ratio", "inside JSON number"),
        (('{"path": "/a", "ratio": 1e+',), "$.ratio", "inside JSON number"),
        (('{"path": "/a", "dry_run": fal',), "$.dry_run", "inside JSON literal"),
        (('{"path": "/a", "edits": [{"line": 1, "text": "ok',), "$.edits[0].text", "inside JSON string"),
        (('{"path": "/a", "edits": [{"line": 1}, ',), "$.edits[1]", "after ','"),
        (('{"path": "/a"',), "$", "unclosed JSON object"),
        (('{"path": "/a", ',), "$", "after ','"),
    ],
)
def test_truncated_streamed_deltas_blocked_with_paths(
    deltas: tuple[str, ...],
    expected_path: str,
    expected_substr: str,
) -> None:
    guard = _make_guard()
    tracker = guard.track_tool_call("read_file", tool_call_id="call_trunc")
    for delta in deltas:
        assert tracker.feed(delta) == ()

    result = tracker.finish()
    assert result.valid is False
    assert result.parsed_arguments is None
    assert tracker.is_blocked
    assert len(result.diagnostics) == 1
    diag = result.diagnostics[0]
    assert diag.code == SchemaDiagnosticCode.PREMATURE_TRUNCATION
    assert diag.json_path == expected_path
    assert expected_substr in diag.message


def test_extra_key_streamed_deltas_blocked_with_exact_paths() -> None:
    guard = _make_guard()

    # Single extra key at root
    t1 = guard.track_tool_call("read_file", tool_call_id="call_extra_1")
    diags1 = _feed_slices(t1, '{"path": "/workspace/a.txt", "extra": 123}', step=4)
    assert len(diags1) == 1
    assert diags1[0].code == SchemaDiagnosticCode.SCHEMA_MISMATCH
    assert diags1[0].json_path == "$.extra"
    res1 = t1.finish()
    assert not res1.valid
    assert [d.json_path for d in res1.diagnostics] == ["$.extra"]

    # Multiple extra keys and nested extra key
    t2 = guard.track_tool_call("read_file", tool_call_id="call_extra_2")
    diags2 = _feed_slices(
        t2,
        '{"path": "/workspace/a.txt", "options": {"encoding": "utf-8", "rogue": true}, "extra_b": 1}',
        step=5,
    )
    assert [d.json_path for d in diags2] == ["$.extra_b", "$.options.rogue"]
    assert all(d.code == SchemaDiagnosticCode.SCHEMA_MISMATCH for d in diags2)
    assert not t2.finish().valid

    # Optional reject_additional_properties=True enforces strictness even if omitted in schema
    permissive_schema = {
        "ping": {
            "type": "object",
            "properties": {"host": {"type": "string"}},
            "required": ["host"],
        }
    }
    strict_guard = SchemaGuard(
        permissive_schema, config=SchemaGuardConfig(reject_additional_properties=True)
    )
    t3 = strict_guard.track_tool_call("ping")
    diags3 = _feed_slices(t3, '{"host": "127.0.0.1", "port": 80}', step=3)
    assert len(diags3) == 1
    assert diags3[0].code == SchemaDiagnosticCode.SCHEMA_MISMATCH
    assert diags3[0].json_path == "$.port"

    # patternProperties respected when present
    pat_guard = SchemaGuard(
        {
            "tag": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "patternProperties": {"^x_": {"type": "string"}},
                "additionalProperties": False,
            }
        }
    )
    assert pat_guard.validate_arguments("tag", '{"name": "ok", "x_env": "prod"}').valid
    bad_pat = pat_guard.validate_arguments("tag", '{"name": "ok", "y_env": "prod"}')
    assert not bad_pat.valid
    assert bad_pat.diagnostics[0].json_path == "$.y_env"


@pytest.mark.parametrize(
    ("payload", "expected_path"),
    [
        ('{"path": "/a", "max_lines": "ten"}', "$.max_lines"),
        ('{"path": "/a", "max_lines": true}', "$.max_lines"),
        ('{"path": 42}', "$.path"),
        ('{"path": "/a", "dry_run": "yes"}', "$.dry_run"),
        ('{"path": "/a", "options": {"encoding": "latin-1"}}', "$.options.encoding"),
        ('{"path": "/a", "edits": [{"line": "1", "text": "hi"}]}', "$.edits[0].line"),
        ('{"path": "/a", "edits": [{"line": 1}]}', "$.edits[0].text"),
        ('{"max_lines": 5}', "$.path"),
        ('["not", "an", "object"]', "$"),
        ('"plain string"', "$"),
    ],
)
def test_wrong_type_and_schema_constraint_streamed_deltas_blocked(
    payload: str, expected_path: str
) -> None:
    guard = _make_guard()
    tracker = guard.track_tool_call("read_file", tool_call_id="call_wrong_type")
    diags = _feed_slices(tracker, payload, step=4)
    assert diags
    assert diags[0].code == SchemaDiagnosticCode.SCHEMA_MISMATCH
    assert diags[0].json_path == expected_path

    res = tracker.finish()
    assert res.valid is False
    assert res.parsed_arguments is None
    assert res.diagnostics[0].json_path == expected_path


@pytest.mark.parametrize(
    ("deltas", "expected_path", "expected_offset"),
    [
        (('{"path": "/tmp/\\', 'q"}'), "$.path", 16),
        (('{"path": "\\u12', 'Z4"}'), "$.path", 14),
        (('{"path": "line1\nline2"}',), "$.path", 15),
        (('{"bad\\x": 1}',), "$", 6),
        (('{"path": "/a", "max_lines": 01}',), "$.max_lines", 29),
        (('{"path": "/a", "max_lines": -01}',), "$.max_lines", 30),
        (('{"path": "/a", "ratio": 1.e5}',), "$.ratio", 26),
        (('{"path": "/a", "ratio": NaN}',), "$.ratio", 24),
        (('{"path": "/a",}',), "$", 14),
        (('{"path": "/a", "edits": [1,]}',), "$.edits[1]", 27),
        (('{"path" "/a"}',), "$.path", 8),
        (('{1: "a"}',), "$", 1),
        (('{"path": "/a", "edits": [1}',), "$.edits", 26),
    ],
)
def test_malformed_escape_and_syntax_divergence_fail_fast_mid_stream(
    deltas: tuple[str, ...],
    expected_path: str,
    expected_offset: int,
) -> None:
    guard = _make_guard()
    tracker = guard.track_tool_call("read_file", tool_call_id="call_syntax")

    all_diags: list[SchemaDiagnostic] = []
    for idx, delta in enumerate(deltas):
        diags = tracker.feed(delta)
        if diags:
            all_diags.extend(diags)
            # Fail-fast: stopped immediately on the offending delta
            assert idx == len(deltas) - 1 or len(deltas) == 1
            break

    assert len(all_diags) == 1
    diag = all_diags[0]
    assert diag.code == SchemaDiagnosticCode.SYNTAX_DIVERGENCE
    assert diag.json_path == expected_path
    assert diag.offset == expected_offset

    res = tracker.finish()
    assert res.valid is False
    assert res.diagnostics == (diag,)


def test_trailing_garbage_after_root_close_invalidates_completed_json() -> None:
    guard = _make_guard()
    tracker = guard.track_tool_call("read_file")
    assert tracker.feed('{"path": "/workspace/a.txt"}') == ()
    assert tracker.is_complete

    # Trailing whitespace is harmless; trailing token triggers SYNTAX_DIVERGENCE.
    assert tracker.feed("  ") == ()
    diags = tracker.feed(" trailing")
    assert len(diags) == 1
    assert diags[0].code == SchemaDiagnosticCode.SYNTAX_DIVERGENCE
    assert diags[0].json_path == "$"

    res = tracker.finish()
    assert res.valid is False
    assert res.diagnostics[0].code == SchemaDiagnosticCode.SYNTAX_DIVERGENCE


def test_depth_overflow_detected_mid_stream_and_in_mapping_validation() -> None:
    deep_schema = {
        "deep_op": {
            "type": "object",
            "properties": {"a": {"type": "object"}, "matrix": {"type": "array"}},
        }
    }
    guard = SchemaGuard(deep_schema, config=SchemaGuardConfig(max_json_depth=3))

    # Depth 3 passes cleanly: { (1) -> "a": { (2) -> "b": { (3) -> "c": 1 }}}
    assert guard.validate_arguments("deep_op", '{"a":{"b":{"c":1}}}').valid

    # Depth 4 triggers DEPTH_OVERFLOW immediately on the 4th container token
    tracker_obj = guard.track_tool_call("deep_op", tool_call_id="call_depth_obj")
    assert tracker_obj.feed('{"a":{"b":{"c":') == ()
    overflow_diags = tracker_obj.feed('{"d":1}}}}')
    assert len(overflow_diags) == 1
    assert overflow_diags[0].code == SchemaDiagnosticCode.DEPTH_OVERFLOW
    assert overflow_diags[0].json_path == "$.a.b.c"
    assert overflow_diags[0].offset == 15
    assert not tracker_obj.finish().valid

    # Nested array depth overflow: { (1) -> "matrix": [ (2) -> [ (3) -> [ (4)
    tracker_arr = guard.track_tool_call("deep_op", tool_call_id="call_depth_arr")
    arr_diags = _feed_slices(tracker_arr, '{"matrix":[[[1]]]}', step=2)
    assert len(arr_diags) == 1
    assert arr_diags[0].code == SchemaDiagnosticCode.DEPTH_OVERFLOW
    assert arr_diags[0].json_path == "$.matrix[0][0]"

    # Non-streaming dict validation also checks depth iteratively without RecursionError
    nested: dict[str, object] = {"leaf": 1}
    for _ in range(1500):
        nested = {"a": nested}
    dict_res = guard.validate_arguments("deep_op", nested)
    assert not dict_res.valid
    assert dict_res.diagnostics[0].code == SchemaDiagnosticCode.DEPTH_OVERFLOW
    assert dict_res.diagnostics[0].json_path == "$.a.a.a"


def test_incremental_parser_standalone_and_max_bytes() -> None:
    parser = IncrementalJSONParser(max_depth=4, max_bytes=20)
    assert parser.feed('{"a": [1, 2, ') is None
    assert parser.current_json_path == "$.a[2]"
    assert parser.current_depth == 2
    assert parser.feed("3]}") is None
    assert parser.is_complete
    assert parser.finish() is None
    assert parser.parsed_value == {"a": [1, 2, 3]}
    assert parser.max_depth_seen == 2

    parser.reset()
    assert parser.offset == 0
    assert parser.feed('{"k": "1234567890') is None
    byte_diag = parser.feed('abcdef"}')
    assert byte_diag is not None
    assert byte_diag.code == SchemaDiagnosticCode.SYNTAX_DIVERGENCE
    assert "max_bytes=20" in byte_diag.message
    assert byte_diag.json_path == "$.k"

    # Root scalar numbers & booleans
    scalar_parser = IncrementalJSONParser()
    assert scalar_parser.feed("4") is None
    assert scalar_parser.feed("2") is None
    assert scalar_parser.finish() is None
    assert scalar_parser.parsed_value == 42

    # Disallow feed after finish
    with pytest.raises(RuntimeError, match="finish"):
        scalar_parser.feed("0")


def test_unknown_tools_policy_integration_and_parallel_sse_session() -> None:
    guard = _make_guard()

    # Unknown tool blocked by default
    unk_res = guard.validate_arguments("drop_database", '{"confirm": true}')
    assert not unk_res.valid
    assert unk_res.diagnostics[0].code == SchemaDiagnosticCode.UNKNOWN_TOOL

    # Unknown tool allowed when configured, still checks JSON syntax
    permissive = _make_guard(SchemaGuardConfig(allow_unknown_tools=True))
    assert permissive.validate_arguments("custom_fn", '{"x": 1}').valid
    assert (
        permissive.validate_arguments("custom_fn", '{"x": "\\q"}').diagnostics[0].code
        == SchemaDiagnosticCode.SYNTAX_DIVERGENCE
    )

    # from_policy & from_request constructors
    policy = CapabilityPolicy.from_dict(
        {
            "name": "strict-policy",
            "max_json_depth": 2,
            "budget": {"max_payload_bytes": 64},
        }
    )
    req = ChatCompletionRequest.from_dict(
        {
            "model": "gpt-4o-mini",
            "tools": _sample_tools(),
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    policy_guard = SchemaGuard.from_policy(req.tools, policy)
    assert policy_guard.config.max_json_depth == 2
    assert policy_guard.config.max_argument_bytes == 64
    assert policy_guard.validate_arguments(
        "read_file", '{"path": "/a", "options": {"encoding": "utf-8"}}'
    ).valid
    assert not policy_guard.validate_arguments(
        "read_file", '{"path": "/a", "edits": [{"line": 1, "text": "x"}]}'
    ).valid  # depth 3 > 2 -> DEPTH_OVERFLOW!

    req_guard = SchemaGuard.from_request(req)
    assert req_guard.registered_tools == ("read_file",)

    # Parallel interleaved tool calls in one SSE stream session:
    # index 0 is valid; index 1 has wrong type at $.max_lines
    session = guard.new_session()
    chunks = [
        {
            "id": "cmpl-1",
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_0",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"pa'},
                            },
                            {
                                "index": 1,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "/b", '},
                            },
                        ],
                    },
                }
            ],
        },
        {
            "id": "cmpl-1",
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": 'th": "/a"}'}},
                            {"index": 1, "function": {"arguments": '"max_lines": "bad"}'}},
                        ]
                    },
                }
            ],
        },
        {
            "id": "cmpl-1",
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    ]

    assert session.feed_sse_event(SSEEvent.from_json(chunks[0])) == ()
    diags_2 = session.feed_sse_event(SSEEvent.from_json(chunks[1]))
    assert len(diags_2) == 1
    assert diags_2[0].code == SchemaDiagnosticCode.SCHEMA_MISMATCH
    assert diags_2[0].json_path == "$.max_lines"
    assert diags_2[0].tool_call_id == "call_1"

    session.feed_sse_event(SSEEvent.from_json(chunks[2]))
    results = session.finish()
    assert len(results) == 2
    assert results[0].valid is True
    assert results[0].parsed_arguments == {"path": "/a"}
    assert results[1].valid is False
    assert results[1].diagnostics[0].json_path == "$.max_lines"
    assert session.is_blocked


def test_schema_definition_errors_and_validation_error_exception() -> None:
    with pytest.raises(SchemaGuardError, match="Invalid JSON Schema"):
        SchemaGuard({"bad_tool": {"type": "not-a-json-type"}})

    with pytest.raises(SchemaGuardError, match="non-empty string"):
        SchemaGuard({"": {"type": "object"}})

    guard = _make_guard()
    res = guard.validate_tool_call(
        ToolCall(
            id="call_x",
            function=ToolCallFunction(name="read_file", arguments='{"path": 99}'),
        )
    )
    err = SchemaValidationError(res)
    assert err.result is res
    assert "99" in str(err)


def test_defs_ref_escaped_keys_and_identity_edge_cases() -> None:
    recursive_tool = ToolDefinition(
        function=ToolFunctionSpec(
            name="tree_op",
            parameters={
                "$defs": {
                    "node": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer"},
                            "child": {"$ref": "#/$defs/node"},
                        },
                        "required": ["id"],
                        "additionalProperties": False,
                    }
                },
                "type": "object",
                "properties": {"root": {"$ref": "#/$defs/node"}},
                "required": ["root"],
                "additionalProperties": False,
            },
        )
    )
    guard = SchemaGuard.from_tools([recursive_tool])
    ok_res = guard.validate_arguments("tree_op", '{"root": {"id": 1, "child": {"id": 2}}}')
    assert ok_res.valid

    bad_res = guard.validate_arguments(
        "tree_op", '{"root": {"id": 1, "child": {"id": "bad", "extra": true}}}'
    )
    assert not bad_res.valid
    assert [d.json_path for d in bad_res.diagnostics] == [
        "$.root.child.extra",
        "$.root.child.id",
    ]

    # Escaped unicode keys resolve cleanly in JSONPath diagnostics
    parser = IncrementalJSONParser()
    assert parser.feed('{"\\u0070\\u0061th": "\\q"}') is not None
    assert parser.diagnostic is not None
    assert parser.diagnostic.json_path == "$.path"

    # Delayed tool_name & mid-stream tool_name divergence
    delayed = guard.track_tool_call()
    assert delayed.feed('{"root": {"id": 1}}') == ()
    assert delayed.set_identity(tool_name="tree_op", tool_call_id="call_del") == ()
    assert delayed.finish().valid

    mutated = guard.track_tool_call("tree_op", tool_call_id="call_mut")
    mut_diags = mutated.set_identity(tool_name="other_op")
    assert len(mut_diags) == 1
    assert mut_diags[0].code == SchemaDiagnosticCode.SYNTAX_DIVERGENCE
    assert not mutated.finish().valid

    # Missing tool_name on finish()
    anon = guard.track_tool_call()
    assert anon.feed('{"root": {"id": 1}}') == ()
    anon_res = anon.finish()
    assert not anon_res.valid
    assert anon_res.diagnostics[0].code == SchemaDiagnosticCode.UNKNOWN_TOOL

    # Non-streaming response validation
    resp_results = guard.validate_response(
        {
            "id": "chatcmpl-1",
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "tree_op",
                                    "arguments": '{"root": {"id": 7}}',
                                },
                            },
                            {
                                "id": "c2",
                                "type": "function",
                                "function": {
                                    "name": "tree_op",
                                    "arguments": '{"root": {}}',
                                },
                            },
                        ],
                    },
                }
            ],
        }
    )
    assert len(resp_results) == 2
    assert resp_results[0].valid is True
    assert resp_results[1].valid is False
    assert resp_results[1].diagnostics[0].json_path == "$.root.id"


async def test_proxy_streaming_and_non_streaming_schema_firewall_with_cassette(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "firewall.db"
    violations: list[tuple[str, tuple[SchemaDiagnostic, ...]]] = []

    def on_schema_violation(
        telemetry: StreamTelemetry, diags: tuple[SchemaDiagnostic, ...]
    ) -> None:
        violations.append((telemetry.request_id, diags))

    tools = _sample_tools()
    valid_stream_req = {
        "model": "gpt-4o-mini",
        "stream": True,
        "tools": tools,
        "messages": [{"role": "user", "content": "Please read_file README.md"}],
    }
    bad_stream_req = {
        "model": "gpt-4o-mini",
        "stream": True,
        "tools": tools,
        "messages": [{"role": "user", "content": "Trigger bad streamed tool call"}],
    }
    truncated_stream_req = {
        "model": "gpt-4o-mini",
        "stream": True,
        "tools": tools,
        "messages": [{"role": "user", "content": "Trigger truncated tool call"}],
    }
    malformed_escape_req = {
        "model": "gpt-4o-mini",
        "stream": True,
        "tools": tools,
        "messages": [{"role": "user", "content": "Trigger malformed escape"}],
    }
    eof_drop_req = {
        "model": "gpt-4o-mini",
        "stream": True,
        "tools": tools,
        "messages": [{"role": "user", "content": "Trigger EOF without DONE"}],
    }
    bad_nonstream_req = {
        "model": "gpt-4o-mini",
        "stream": False,
        "tools": tools,
        "messages": [{"role": "user", "content": "Trigger non-stream wrong type"}],
    }

    async with MockUpstreamServer(MockUpstreamConfig(chunk_size=6)) as upstream:
        async with (
            ToolGateProxy(
                ProxyConfig(
                    upstream_url=upstream.base_url,
                    mode=ProxyMode.RECORD,
                    cassette_path=db_path,
                    enforce_schema=True,
                ),
                hooks=TimingHooks(on_schema_violation=on_schema_violation),
            ) as proxy,
            httpx.AsyncClient() as client,
        ):
            # 1. Valid streaming tool call passes and is recorded
            chunks_ok: list[bytes] = []
            async with client.stream(
                "POST", proxy.chat_completions_url, json=valid_stream_req
            ) as resp_ok:
                assert resp_ok.status_code == 200
                req_id_ok = resp_ok.headers["X-ToolGate-Request-Id"]
                async for chunk in resp_ok.aiter_bytes():
                    chunks_ok.append(chunk)

            events_ok = list(iter_sse_events(chunks_ok))
            assert events_ok[-1].is_done
            tel_ok = proxy.get_telemetry(req_id_ok)
            assert tel_ok is not None
            assert not tel_ok.schema_blocked
            assert len(tel_ok.schema_results) == 1
            assert tel_ok.schema_results[0].valid is True

            # 2. Streamed extra key is blocked mid-stream before reaching client & NOT recorded
            upstream.enqueue_response(
                MockResponseSpec(
                    tool_calls=(
                        ToolCall(
                            id="call_bad_extra",
                            index=0,
                            function=ToolCallFunction(
                                name="read_file",
                                arguments='{"path": "/workspace/a.txt", "extra": 99}',
                            ),
                        ),
                    )
                )
            )
            with pytest.raises(httpx.RemoteProtocolError):
                async with client.stream(
                    "POST", proxy.chat_completions_url, json=bad_stream_req
                ) as resp_bad:
                    async for _ in resp_bad.aiter_bytes():
                        pass

            tel_bad = proxy.telemetry[-1]
            assert tel_bad.schema_blocked is True
            assert tel_bad.schema_diagnostics[0].code == SchemaDiagnosticCode.SCHEMA_MISMATCH
            assert tel_bad.schema_diagnostics[0].json_path == "$.extra"

            # 3. Truncated SSE tool call (finish_reason=length) is aborted before [DONE]
            upstream.enqueue_response(
                MockResponseSpec(
                    tool_calls=(
                        ToolCall(
                            id="call_trunc_sse",
                            index=0,
                            function=ToolCallFunction(
                                name="read_file",
                                arguments='{"path": "/workspace/cut',
                            ),
                        ),
                    ),
                    finish_reason="length",
                )
            )
            with pytest.raises(httpx.RemoteProtocolError):
                async with client.stream(
                    "POST", proxy.chat_completions_url, json=truncated_stream_req
                ) as resp_trunc:
                    async for _ in resp_trunc.aiter_bytes():
                        pass

            tel_trunc = proxy.telemetry[-1]
            assert tel_trunc.schema_blocked is True
            assert (
                tel_trunc.schema_diagnostics[0].code
                == SchemaDiagnosticCode.PREMATURE_TRUNCATION
            )
            assert tel_trunc.schema_diagnostics[0].json_path == "$.path"

            # 4. Malformed escape streamed across raw SSE frames is blocked mid-stream
            upstream.enqueue_response(
                MockResponseSpec(
                    raw_sse_chunks=(
                        (
                            b'data: {"id":"cmpl-esc","model":"gpt-4o-mini","choices":'
                            b'[{"index":0,"delta":{"role":"assistant","tool_calls":'
                            b'[{"index":0,"id":"call_esc","type":"function","function":'
                            b'{"name":"read_file","arguments":"{\\"path\\":\\"/tmp/\\\\"}}]}}]}\n\n'
                        ),
                        (
                            b'data: {"id":"cmpl-esc","model":"gpt-4o-mini","choices":'
                            b'[{"index":0,"delta":{"tool_calls":[{"index":0,"function":'
                            b'{"arguments":"q\\"}"}}]}}]}\n\n'
                        ),
                        b"data: [DONE]\n\n",
                    )
                )
            )
            with pytest.raises(httpx.RemoteProtocolError):
                async with client.stream(
                    "POST", proxy.chat_completions_url, json=malformed_escape_req
                ) as resp_esc:
                    async for _ in resp_esc.aiter_bytes():
                        pass

            tel_esc = proxy.telemetry[-1]
            assert tel_esc.schema_blocked is True
            assert (
                tel_esc.schema_diagnostics[0].code
                == SchemaDiagnosticCode.SYNTAX_DIVERGENCE
            )
            assert tel_esc.schema_diagnostics[0].json_path == "$.path"

            # 5. EOF without [DONE] or finish_reason catches truncation at stream end
            upstream.enqueue_response(
                MockResponseSpec(
                    raw_sse_chunks=(
                        (
                            b'data: {"id":"cmpl-eof","model":"gpt-4o-mini","choices":'
                            b'[{"index":0,"delta":{"role":"assistant","tool_calls":'
                            b'[{"index":0,"id":"call_eof","type":"function","function":'
                            b'{"name":"read_file","arguments":"{\\"path\\":\\"/cut"}}]}}]}\n\n'
                        ),
                    )
                )
            )
            with pytest.raises(httpx.RemoteProtocolError):
                async with client.stream(
                    "POST", proxy.chat_completions_url, json=eof_drop_req
                ) as resp_eof:
                    async for _ in resp_eof.aiter_bytes():
                        pass

            tel_eof = proxy.telemetry[-1]
            assert tel_eof.schema_blocked is True
            assert (
                tel_eof.schema_diagnostics[0].code
                == SchemaDiagnosticCode.PREMATURE_TRUNCATION
            )
            assert tel_eof.schema_diagnostics[0].json_path == "$.path"

            # 6. Non-streaming wrong-type tool call returns 422 with structured diagnostics
            upstream.enqueue_response(
                MockResponseSpec(
                    tool_calls=(
                        ToolCall(
                            id="call_nonstream_bad",
                            index=0,
                            function=ToolCallFunction(
                                name="read_file",
                                arguments='{"path": "/workspace/a.txt", "max_lines": "ten"}',
                            ),
                        ),
                    )
                )
            )
            nonstream_resp = await client.post(
                proxy.chat_completions_url, json=bad_nonstream_req
            )
            assert nonstream_resp.status_code == 422
            assert nonstream_resp.headers["X-ToolGate-Schema-Status"] == "blocked"
            err_payload = nonstream_resp.json()["error"]
            assert err_payload["code"] == "schema_validation_failed"
            assert err_payload["diagnostics"][0]["code"] == "schema_mismatch"
            assert err_payload["diagnostics"][0]["json_path"] == "$.max_lines"

        assert len(violations) == 5

    # Only the valid streamed request was persisted to the SQLite cassette!
    with CassetteStore(db_path) as store:
        assert store.count() == 1
        assert store.has_request(valid_stream_req)
        assert not store.has_request(bad_stream_req)
        assert not store.has_request(truncated_stream_req)
        assert not store.has_request(malformed_escape_req)
        assert not store.has_request(eof_drop_req)
        assert not store.has_request(bad_nonstream_req)

    # Offline replay with enforce_schema=True validates the replayed stream cleanly
    async with (
        ToolGateProxy(
            ProxyConfig(
                mode=ProxyMode.REPLAY,
                cassette_path=db_path,
                strict_replay=True,
                enforce_schema=True,
            )
        ) as replay_proxy,
        httpx.AsyncClient() as client,
    ):
        replayed_chunks: list[bytes] = []
        async with client.stream(
            "POST", replay_proxy.chat_completions_url, json=valid_stream_req
        ) as resp_rep:
            assert resp_rep.status_code == 200
            rep_id = resp_rep.headers["X-ToolGate-Request-Id"]
            async for chunk in resp_rep.aiter_bytes():
                replayed_chunks.append(chunk)
        assert b"".join(replayed_chunks) == b"".join(chunks_ok)
        rep_tel = replay_proxy.get_telemetry(rep_id)
        assert rep_tel is not None
        assert not rep_tel.schema_blocked
        assert rep_tel.schema_results[0].valid is True
