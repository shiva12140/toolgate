"""Incremental streaming JSON-argument parser and JSON Schema firewall."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, NoReturn

import jsonschema
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError as JsonSchemaDefinitionError
from jsonschema.validators import validator_for

from toolgate.models import (
    CapabilityPolicy,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    SchemaDiagnostic,
    SchemaDiagnosticCode,
    SchemaValidationResult,
    SSEEvent,
    ToolCall,
    ToolDefinition,
)

_JSON_WHITESPACE: frozenset[str] = frozenset((" ", "\t", "\n", "\r"))
_HEX_DIGITS: frozenset[str] = frozenset("0123456789abcdefABCDEF")
_DIGITS: frozenset[str] = frozenset("0123456789")
_NON_ZERO_DIGITS: frozenset[str] = frozenset("123456789")
_NUMBER_DELIMITERS: frozenset[str] = _JSON_WHITESPACE | frozenset((",", "}", "]"))
_SIMPLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_SIMPLE_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_UNSET = object()


class SchemaGuardError(ValueError):
    """Base error for schema firewall configuration and schema definition failures."""


class SchemaValidationError(SchemaGuardError):
    """Raised when strict validation fails and the caller requests an exception."""

    def __init__(self, result: SchemaValidationResult) -> None:
        self.result = result
        summary = (
            result.diagnostics[0].message
            if result.diagnostics
            else f"Schema validation failed for tool '{result.tool_name}'"
        )
        super().__init__(summary)


class _ParserPhase(StrEnum):
    EXPECT_ROOT = "expect_root"
    ACTIVE = "active"
    ROOT_COMPLETE = "root_complete"
    FAILED = "failed"


class _TokenMode(StrEnum):
    NONE = "none"
    STRING = "string"
    NUMBER = "number"
    LITERAL = "literal"


class _StringState(StrEnum):
    NORMAL = "normal"
    ESCAPE = "escape"
    UNICODE = "unicode"


class _NumberState(StrEnum):
    AFTER_MINUS = "after_minus"
    ZERO = "zero"
    INT_DIGITS = "int_digits"
    DOT = "dot"
    FRAC_DIGITS = "frac_digits"
    EXP_START = "exp_start"
    EXP_SIGN = "exp_sign"
    EXP_DIGITS = "exp_digits"


class _ObjectState(StrEnum):
    EXPECT_KEY_OR_END = "expect_key_or_end"
    EXPECT_KEY = "expect_key"
    EXPECT_COLON = "expect_colon"
    EXPECT_VALUE = "expect_value"
    EXPECT_COMMA_OR_END = "expect_comma_or_end"


class _ArrayState(StrEnum):
    EXPECT_VALUE_OR_END = "expect_value_or_end"
    EXPECT_VALUE = "expect_value"
    EXPECT_COMMA_OR_END = "expect_comma_or_end"


@dataclass(slots=True)
class _ObjectFrame:
    state: _ObjectState = _ObjectState.EXPECT_KEY_OR_END
    current_key: str | None = None


@dataclass(slots=True)
class _ArrayFrame:
    state: _ArrayState = _ArrayState.EXPECT_VALUE_OR_END
    index: int = 0


def format_json_path(parts: Sequence[str | int]) -> str:
    """Format a JSONPath string (e.g. ``$.items[0].path``) from path components."""
    out = ["$"]
    for part in parts:
        if isinstance(part, int) and not isinstance(part, bool):
            out.append(f"[{part}]")
        else:
            key = str(part)
            if _SIMPLE_KEY_RE.match(key):
                out.append(f".{key}")
            else:
                out.append(f"[{json.dumps(key)}]")
    return "".join(out)


def diagnostic_to_dict(diag: SchemaDiagnostic) -> dict[str, Any]:
    """Serialize a :class:`SchemaDiagnostic` into a JSON-compatible dictionary."""
    return {
        "code": diag.code.value,
        "message": diag.message,
        "tool_name": diag.tool_name,
        "tool_call_id": diag.tool_call_id,
        "json_path": diag.json_path,
        "offset": diag.offset,
        "expected": diag.expected,
        "actual": diag.actual,
    }


def validation_result_to_dict(result: SchemaValidationResult) -> dict[str, Any]:
    """Serialize a :class:`SchemaValidationResult` into a JSON-compatible dictionary."""
    return {
        "valid": result.valid,
        "tool_name": result.tool_name,
        "tool_call_id": result.tool_call_id,
        "diagnostics": [diagnostic_to_dict(diag) for diag in result.diagnostics],
        "parsed_arguments": result.parsed_arguments,
    }


def _reject_non_standard_constant(value: str) -> NoReturn:
    raise ValueError(f"Non-standard JSON constant {value!r} is not allowed")


def _truncate_repr(value: Any, max_len: int = 120) -> str:
    rendered = repr(value)
    if len(rendered) <= max_len:
        return rendered
    return rendered[: max_len - 3] + "..."


def _require_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be an integer >= 1, got {value!r}")
    return value


def _check_mapping_depth(
    value: Any, max_depth: int
) -> tuple[int, str] | None:
    """Return ``(depth, json_path)`` if a parsed Python structure exceeds ``max_depth``."""
    stack: list[tuple[Any, int, tuple[str | int, ...]]] = [(value, 0, ())]
    while stack:
        current, depth, path = stack.pop()
        if isinstance(current, Mapping):
            next_depth = depth + 1
            if next_depth > max_depth:
                return next_depth, format_json_path(path)
            for key, child in current.items():
                stack.append((child, next_depth, (*path, str(key))))
        elif isinstance(current, list):
            next_depth = depth + 1
            if next_depth > max_depth:
                return next_depth, format_json_path(path)
            for idx, child in enumerate(current):
                stack.append((child, next_depth, (*path, idx)))
    return None


def _disallow_additional_properties_recursive(node: Any) -> Any:
    """Return a deep copy of a JSON Schema defaulting ``additionalProperties: False``."""
    if isinstance(node, list):
        return [_disallow_additional_properties_recursive(item) for item in node]
    if not isinstance(node, Mapping):
        return copy.deepcopy(node)

    cloned: dict[str, Any] = {}
    for key, val in node.items():
        if key in ("properties", "patternProperties", "$defs", "definitions") and isinstance(
            val, Mapping
        ):
            cloned[key] = {
                str(sub_key): _disallow_additional_properties_recursive(sub_val)
                for sub_key, sub_val in val.items()
            }
        elif key in ("items", "additionalItems", "not", "contains") and isinstance(
            val, Mapping
        ):
            cloned[key] = _disallow_additional_properties_recursive(val)
        elif key in ("allOf", "anyOf", "oneOf", "prefixItems") and isinstance(
            val, list
        ):
            cloned[key] = [_disallow_additional_properties_recursive(item) for item in val]
        elif key == "additionalProperties" and isinstance(val, Mapping):
            cloned[key] = _disallow_additional_properties_recursive(val)
        else:
            cloned[key] = copy.deepcopy(val)

    is_object_node = cloned.get("type") == "object" or (
        isinstance(cloned.get("type"), list) and "object" in cloned["type"]
    )
    if (is_object_node or "properties" in cloned) and "additionalProperties" not in cloned:
        cloned["additionalProperties"] = False
    return cloned


def _find_unexpected_keys(
    instance: Mapping[str, Any], schema: Mapping[str, Any]
) -> list[str]:
    properties = schema.get("properties")
    known_keys = set(properties.keys()) if isinstance(properties, Mapping) else set()
    pattern_props = schema.get("patternProperties")
    patterns: list[re.Pattern[str]] = []
    if isinstance(pattern_props, Mapping):
        for pat in pattern_props:
            if isinstance(pat, str):
                try:
                    patterns.append(re.compile(pat))
                except re.error:
                    continue

    unexpected: list[str] = []
    for raw_key in instance:
        key = str(raw_key)
        if key in known_keys:
            continue
        if any(rx.search(key) for rx in patterns):
            continue
        unexpected.append(key)
    return unexpected


def _extract_missing_required_key(error: jsonschema.ValidationError) -> str | None:
    validator_val = error.validator_value
    if isinstance(validator_val, (str, bytes)) or not isinstance(validator_val, Sequence):
        return None
    for prop in validator_val:
        if isinstance(prop, str) and error.message == f"{prop!r} is a required property":
            return prop
    return None


def _describe_expected(error: jsonschema.ValidationError) -> str:
    validator = error.validator
    expected_val = error.validator_value
    if validator == "type":
        return f"type {expected_val!r}"
    if validator == "enum":
        return f"one of {expected_val!r}"
    if validator == "const":
        return f"const {expected_val!r}"
    if validator == "minimum":
        return f">= {expected_val}"
    if validator == "exclusiveMinimum":
        return f"> {expected_val}"
    if validator == "maximum":
        return f"<= {expected_val}"
    if validator == "exclusiveMaximum":
        return f"< {expected_val}"
    if validator == "minLength":
        return f"string length >= {expected_val}"
    if validator == "maxLength":
        return f"string length <= {expected_val}"
    if validator == "pattern":
        return f"string matching /{expected_val}/"
    if validator == "minItems":
        return f"array length >= {expected_val}"
    if validator == "maxItems":
        return f"array length <= {expected_val}"
    if validator == "format":
        return f"format {expected_val!r}"
    return f"{validator}: {_truncate_repr(expected_val)}"


def _validation_error_to_diagnostics(
    error: jsonschema.ValidationError,
    *,
    tool_name: str,
    tool_call_id: str | None,
) -> list[SchemaDiagnostic]:
    base_parts: list[str | int] = [
        item if isinstance(item, int) and not isinstance(item, bool) else str(item)
        for item in error.absolute_path
    ]
    if (
        error.validator == "additionalProperties"
        and error.validator_value is False
        and isinstance(error.instance, Mapping)
        and isinstance(error.schema, Mapping)
    ):
        extra_keys = _find_unexpected_keys(error.instance, error.schema)
        if extra_keys:
            return [
                SchemaDiagnostic(
                    code=SchemaDiagnosticCode.SCHEMA_MISMATCH,
                    message=f"Additional property {key!r} is not allowed",
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    json_path=format_json_path([*base_parts, key]),
                    expected="only schema-defined properties",
                    actual=f"unexpected property {key!r}",
                )
                for key in extra_keys
            ]

    if error.validator == "required":
        missing_key = _extract_missing_required_key(error)
        if missing_key is not None:
            return [
                SchemaDiagnostic(
                    code=SchemaDiagnosticCode.SCHEMA_MISMATCH,
                    message=error.message,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    json_path=format_json_path([*base_parts, missing_key]),
                    expected="required property",
                    actual="missing",
                )
            ]

    return [
        SchemaDiagnostic(
            code=SchemaDiagnosticCode.SCHEMA_MISMATCH,
            message=error.message,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            json_path=format_json_path(base_parts),
            expected=_describe_expected(error),
            actual=_truncate_repr(error.instance),
        )
    ]


class IncrementalJSONParser:
    """Streaming RFC 8259 JSON state tracker with path-aware error diagnostics.

    Detects syntax divergence (malformed escapes, trailing commas, leading zeros,
    unescaped control characters, trailing garbage), nesting depth overflow, byte
    limits, and premature truncation across arbitrary delta boundaries.
    """

    def __init__(
        self,
        *,
        max_depth: int = 32,
        max_bytes: int | None = None,
        require_object_root: bool = False,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        self.max_depth = _require_positive_int(max_depth, "max_depth")
        self.max_bytes = (
            _require_positive_int(max_bytes, "max_bytes")
            if max_bytes is not None
            else None
        )
        if not isinstance(require_object_root, bool):
            raise TypeError("require_object_root must be a bool")
        self.require_object_root = require_object_root
        self.tool_name = tool_name
        self.tool_call_id = tool_call_id

        self._buffer: list[str] = []
        self._offset: int = 0
        self._byte_count: int = 0
        self._max_depth_seen: int = 0
        self._phase: _ParserPhase = _ParserPhase.EXPECT_ROOT
        self._token_mode: _TokenMode = _TokenMode.NONE
        self._stack: list[_ObjectFrame | _ArrayFrame] = []

        self._str_reading_key: bool = False
        self._str_state: _StringState = _StringState.NORMAL
        self._str_hex: list[str] = []
        self._key_chars: list[str] = []
        self._pending_high_surrogate: int | None = None

        self._num_state: _NumberState = _NumberState.INT_DIGITS
        self._lit_target: str = ""
        self._lit_pos: int = 0

        self._diagnostic: SchemaDiagnostic | None = None
        self._finished: bool = False
        self._parsed_value: Any = _UNSET
        self._starting_value: bool = False

    def reset(self) -> None:
        """Reset all parser state for reuse on a new JSON argument stream."""
        self._buffer.clear()
        self._offset = 0
        self._byte_count = 0
        self._max_depth_seen = 0
        self._phase = _ParserPhase.EXPECT_ROOT
        self._token_mode = _TokenMode.NONE
        self._stack.clear()
        self._str_reading_key = False
        self._str_state = _StringState.NORMAL
        self._str_hex.clear()
        self._key_chars.clear()
        self._pending_high_surrogate = None
        self._num_state = _NumberState.INT_DIGITS
        self._lit_target = ""
        self._lit_pos = 0
        self._diagnostic = None
        self._finished = False
        self._parsed_value = _UNSET
        self._starting_value = False

    @property
    def offset(self) -> int:
        """Number of characters consumed so far."""
        return self._offset

    @property
    def byte_count(self) -> int:
        """UTF-8 byte length consumed so far."""
        return self._byte_count

    @property
    def current_depth(self) -> int:
        """Current container nesting depth."""
        return len(self._stack)

    @property
    def max_depth_seen(self) -> int:
        """Maximum nesting depth observed so far."""
        return self._max_depth_seen

    @property
    def is_complete(self) -> bool:
        """True if a complete root JSON value has closed cleanly with no errors."""
        return self._phase == _ParserPhase.ROOT_COMPLETE and self._diagnostic is None

    @property
    def has_error(self) -> bool:
        """True if any syntax, depth, byte-limit, or truncation error occurred."""
        return self._diagnostic is not None

    @property
    def diagnostic(self) -> SchemaDiagnostic | None:
        """First fatal incremental diagnostic, if any."""
        return self._diagnostic

    @property
    def raw_arguments(self) -> str:
        """All fed character deltas concatenated."""
        return "".join(self._buffer)

    @property
    def parsed_value(self) -> Any:
        """Decoded Python value once complete; raises ``ValueError`` if incomplete or failed."""
        if self._diagnostic is not None:
            raise ValueError(self._diagnostic.message)
        if not self.is_complete:
            raise ValueError("JSON stream is not yet complete")
        if self._parsed_value is _UNSET:
            self._parsed_value = json.loads(
                self.raw_arguments, parse_constant=_reject_non_standard_constant
            )
        return self._parsed_value

    @property
    def current_json_path(self) -> str:
        """Current JSONPath at the active parser cursor."""
        parts: list[str | int] = []
        last_idx = len(self._stack) - 1
        for idx, frame in enumerate(self._stack):
            if isinstance(frame, _ObjectFrame):
                if frame.current_key is not None:
                    parts.append(frame.current_key)
            else:
                at_tail_idle = (
                    idx == last_idx
                    and self._token_mode == _TokenMode.NONE
                    and not self._starting_value
                    and frame.state
                    in (_ArrayState.EXPECT_VALUE_OR_END, _ArrayState.EXPECT_COMMA_OR_END)
                )
                if not at_tail_idle:
                    parts.append(frame.index)
        return format_json_path(parts)

    def feed(self, delta: str) -> SchemaDiagnostic | None:
        """Consume a string delta, returning a diagnostic immediately on error."""
        if not isinstance(delta, str):
            raise TypeError(f"Expected str delta, got {type(delta).__name__}")
        if self._finished:
            raise RuntimeError("Cannot feed delta after finish()")
        if self._diagnostic is not None:
            return self._diagnostic
        if not delta:
            return None

        self._buffer.append(delta)
        for ch in delta:
            ch_bytes = 1 if ord(ch) < 0x80 else len(ch.encode("utf-8"))
            if self.max_bytes is not None and self._byte_count + ch_bytes > self.max_bytes:
                return self._fail(
                    SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                    (
                        f"Tool arguments exceeded max_bytes={self.max_bytes} "
                        f"at offset {self._offset}"
                    ),
                    expected=f"<= {self.max_bytes} bytes",
                    actual=f"{self._byte_count + ch_bytes} bytes",
                )
            self._byte_count += ch_bytes
            self._step_char(ch)
            if self._diagnostic is not None:
                return self._diagnostic
            self._offset += 1
        return None

    def finish(self) -> SchemaDiagnostic | None:
        """Finalize stream parsing at EOF, detecting premature truncation if incomplete."""
        if self._diagnostic is not None:
            self._finished = True
            return self._diagnostic
        if self._finished:
            return None
        self._finished = True

        if self._token_mode == _TokenMode.NUMBER:
            if self._num_state in (
                _NumberState.ZERO,
                _NumberState.INT_DIGITS,
                _NumberState.FRAC_DIGITS,
                _NumberState.EXP_DIGITS,
            ):
                self._token_mode = _TokenMode.NONE
                self._complete_value()
            else:
                return self._fail(
                    SchemaDiagnosticCode.PREMATURE_TRUNCATION,
                    f"Premature EOF inside JSON number at {self.current_json_path}",
                    expected="number continuation digit",
                    actual="EOF",
                )

        if self._token_mode == _TokenMode.STRING:
            if self._str_state == _StringState.ESCAPE:
                expected = "escape character and closing '\"'"
            elif self._str_state == _StringState.UNICODE:
                expected = "4 hex digits for \\uXXXX escape and closing '\"'"
            else:
                expected = "closing '\"'"
            return self._fail(
                SchemaDiagnosticCode.PREMATURE_TRUNCATION,
                f"Premature EOF inside JSON string at {self.current_json_path}",
                expected=expected,
                actual="EOF",
            )

        if self._token_mode == _TokenMode.LITERAL:
            return self._fail(
                SchemaDiagnosticCode.PREMATURE_TRUNCATION,
                (
                    f"Premature EOF inside JSON literal '{self._lit_target}' "
                    f"at {self.current_json_path}"
                ),
                expected=repr(self._lit_target),
                actual=repr(self._lit_target[: self._lit_pos]),
            )

        if self._phase == _ParserPhase.EXPECT_ROOT:
            expected_root = "'{' (JSON object)" if self.require_object_root else "JSON value"
            return self._fail(
                SchemaDiagnosticCode.PREMATURE_TRUNCATION,
                "Premature EOF before any JSON value was received",
                expected=expected_root,
                actual="EOF",
            )

        if self._stack:
            return self._fail_unclosed_container()

        if self._phase != _ParserPhase.ROOT_COMPLETE:
            return self._fail(
                SchemaDiagnosticCode.PREMATURE_TRUNCATION,
                f"Premature EOF at {self.current_json_path}",
                expected="complete JSON value",
                actual="EOF",
            )

        try:
            self._parsed_value = json.loads(
                self.raw_arguments, parse_constant=_reject_non_standard_constant
            )
        except (ValueError, RecursionError) as exc:
            return self._fail(
                SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                f"Invalid JSON payload: {exc}",
                expected="valid JSON",
                actual="invalid JSON",
            )
        return None

    def _fail_unclosed_container(self) -> SchemaDiagnostic:
        top = self._stack[-1]
        if isinstance(top, _ObjectFrame):
            if top.state == _ObjectState.EXPECT_COLON:
                expected = "':'"
                msg = f"Premature EOF after object key at {self.current_json_path}"
            elif top.state == _ObjectState.EXPECT_VALUE:
                expected = "JSON value"
                msg = f"Premature EOF expecting value at {self.current_json_path}"
            elif top.state == _ObjectState.EXPECT_KEY:
                expected = 'object key \'"\''
                msg = f"Premature EOF after ',' inside JSON object at {self.current_json_path}"
            elif top.state == _ObjectState.EXPECT_KEY_OR_END:
                expected = 'object key \'"\' or \'}\''
                msg = f"Premature EOF inside unclosed JSON object at {self.current_json_path}"
            else:
                expected = "',' or '}'"
                msg = f"Premature EOF inside unclosed JSON object at {self.current_json_path}"
            return self._fail(
                SchemaDiagnosticCode.PREMATURE_TRUNCATION,
                msg,
                expected=expected,
                actual="EOF",
            )

        if top.state == _ArrayState.EXPECT_VALUE:
            expected = "JSON value"
            msg = f"Premature EOF after ',' inside JSON array at {self.current_json_path}"
        elif top.state == _ArrayState.EXPECT_VALUE_OR_END:
            expected = "JSON value or ']'"
            msg = f"Premature EOF inside unclosed JSON array at {self.current_json_path}"
        else:
            expected = "',' or ']'"
            msg = f"Premature EOF inside unclosed JSON array at {self.current_json_path}"
        return self._fail(
            SchemaDiagnosticCode.PREMATURE_TRUNCATION,
            msg,
            expected=expected,
            actual="EOF",
        )

    def _fail(
        self,
        code: SchemaDiagnosticCode,
        message: str,
        *,
        expected: str | None = None,
        actual: str | None = None,
    ) -> SchemaDiagnostic:
        diag = SchemaDiagnostic(
            code=code,
            message=message,
            tool_name=self.tool_name,
            tool_call_id=self.tool_call_id,
            json_path=self.current_json_path,
            offset=self._offset,
            expected=expected,
            actual=actual,
        )
        self._diagnostic = diag
        self._phase = _ParserPhase.FAILED
        return diag

    def _step_char(self, ch: str) -> None:
        if self._token_mode == _TokenMode.STRING:
            self._step_string(ch)
            return
        if self._token_mode == _TokenMode.LITERAL:
            self._step_literal(ch)
            return
        if self._token_mode == _TokenMode.NUMBER:
            consumed = self._step_number(ch)
            if consumed or self._diagnostic is not None:
                return
        self._step_structural(ch)

    def _flush_pending_surrogate(self) -> None:
        if self._pending_high_surrogate is not None:
            self._key_chars.append(chr(self._pending_high_surrogate))
            self._pending_high_surrogate = None

    def _append_key_char(self, ch: str) -> None:
        if self._str_reading_key:
            self._flush_pending_surrogate()
            self._key_chars.append(ch)

    def _step_string(self, ch: str) -> None:
        if self._str_state == _StringState.NORMAL:
            if ch == '"':
                if self._str_reading_key:
                    self._flush_pending_surrogate()
                    key = "".join(self._key_chars)
                    self._key_chars.clear()
                    frame = self._stack[-1]
                    assert isinstance(frame, _ObjectFrame)
                    frame.current_key = key
                    frame.state = _ObjectState.EXPECT_COLON
                else:
                    self._complete_value()
                self._token_mode = _TokenMode.NONE
                return
            if ch == "\\":
                self._str_state = _StringState.ESCAPE
                return
            if ord(ch) < 0x20:
                self._fail(
                    SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                    (
                        f"Unescaped control character 0x{ord(ch):02x} inside JSON string "
                        f"at {self.current_json_path} (offset {self._offset})"
                    ),
                    expected="escaped or printable character",
                    actual=f"control char 0x{ord(ch):02x}",
                )
                return
            self._append_key_char(ch)
            return

        if self._str_state == _StringState.ESCAPE:
            if ch == "u":
                self._str_state = _StringState.UNICODE
                self._str_hex.clear()
                return
            mapped = _SIMPLE_ESCAPES.get(ch)
            if mapped is not None:
                self._append_key_char(mapped)
                self._str_state = _StringState.NORMAL
                return
            self._fail(
                SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                (
                    f"Malformed JSON escape '\\{ch}' inside string at "
                    f"{self.current_json_path} (offset {self._offset})"
                ),
                expected='valid JSON escape (\", \\, /, b, f, n, r, t, u)',
                actual=f"\\{ch}",
            )
            return

        # _StringState.UNICODE
        if ch not in _HEX_DIGITS:
            self._fail(
                SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                (
                    f"Invalid hex digit {ch!r} in \\uXXXX escape at "
                    f"{self.current_json_path} (offset {self._offset})"
                ),
                expected="hexadecimal digit [0-9a-fA-F]",
                actual=repr(ch),
            )
            return

        self._str_hex.append(ch)
        if len(self._str_hex) < 4:
            return
        codepoint = int("".join(self._str_hex), 16)
        self._str_hex.clear()
        self._str_state = _StringState.NORMAL
        if not self._str_reading_key:
            return

        if 0xD800 <= codepoint <= 0xDBFF:
            self._flush_pending_surrogate()
            self._pending_high_surrogate = codepoint
        elif 0xDC00 <= codepoint <= 0xDFFF and self._pending_high_surrogate is not None:
            scalar = 0x10000 + (
                ((self._pending_high_surrogate - 0xD800) << 10)
                + (codepoint - 0xDC00)
            )
            self._pending_high_surrogate = None
            self._key_chars.append(chr(scalar))
        else:
            self._flush_pending_surrogate()
            self._key_chars.append(chr(codepoint))

    def _step_literal(self, ch: str) -> None:
        expected_ch = self._lit_target[self._lit_pos]
        if ch != expected_ch:
            self._fail(
                SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                (
                    f"Unexpected character {ch!r} parsing literal '{self._lit_target}' "
                    f"at {self.current_json_path} (offset {self._offset})"
                ),
                expected=repr(expected_ch),
                actual=repr(ch),
            )
            return
        self._lit_pos += 1
        if self._lit_pos == len(self._lit_target):
            self._token_mode = _TokenMode.NONE
            self._complete_value()

    def _step_number(self, ch: str) -> bool:
        """Consume one character of a JSON number. Returns False if delimiter ends number."""
        state = self._num_state
        if state == _NumberState.AFTER_MINUS:
            if ch == "0":
                self._num_state = _NumberState.ZERO
                return True
            if ch in _NON_ZERO_DIGITS:
                self._num_state = _NumberState.INT_DIGITS
                return True
            self._fail(
                SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                f"Expected digit after '-' at {self.current_json_path} (offset {self._offset})",
                expected="digit [0-9]",
                actual=repr(ch),
            )
            return True

        if state == _NumberState.ZERO:
            if ch == ".":
                self._num_state = _NumberState.DOT
                return True
            if ch in ("e", "E"):
                self._num_state = _NumberState.EXP_START
                return True
            if ch in _DIGITS:
                self._fail(
                    SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                    (
                        f"Leading zeros are disallowed in JSON numbers at "
                        f"{self.current_json_path} (offset {self._offset})"
                    ),
                    expected="'.', 'e', 'E', or delimiter",
                    actual=repr(ch),
                )
                return True
            return self._finish_number_on_delimiter(ch)

        if state == _NumberState.INT_DIGITS:
            if ch in _DIGITS:
                return True
            if ch == ".":
                self._num_state = _NumberState.DOT
                return True
            if ch in ("e", "E"):
                self._num_state = _NumberState.EXP_START
                return True
            return self._finish_number_on_delimiter(ch)

        if state == _NumberState.DOT:
            if ch in _DIGITS:
                self._num_state = _NumberState.FRAC_DIGITS
                return True
            self._fail(
                SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                (
                    f"Expected fractional digit after '.' at "
                    f"{self.current_json_path} (offset {self._offset})"
                ),
                expected="digit [0-9]",
                actual=repr(ch),
            )
            return True

        if state == _NumberState.FRAC_DIGITS:
            if ch in _DIGITS:
                return True
            if ch in ("e", "E"):
                self._num_state = _NumberState.EXP_START
                return True
            return self._finish_number_on_delimiter(ch)

        if state == _NumberState.EXP_START:
            if ch in ("+", "-"):
                self._num_state = _NumberState.EXP_SIGN
                return True
            if ch in _DIGITS:
                self._num_state = _NumberState.EXP_DIGITS
                return True
            self._fail(
                SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                (
                    f"Expected exponent sign or digit at "
                    f"{self.current_json_path} (offset {self._offset})"
                ),
                expected="'+','-', or digit [0-9]",
                actual=repr(ch),
            )
            return True

        if state == _NumberState.EXP_SIGN:
            if ch in _DIGITS:
                self._num_state = _NumberState.EXP_DIGITS
                return True
            self._fail(
                SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                (
                    f"Expected exponent digit after sign at "
                    f"{self.current_json_path} (offset {self._offset})"
                ),
                expected="digit [0-9]",
                actual=repr(ch),
            )
            return True

        # _NumberState.EXP_DIGITS
        if ch in _DIGITS:
            return True
        return self._finish_number_on_delimiter(ch)

    def _finish_number_on_delimiter(self, ch: str) -> bool:
        if ch in _NUMBER_DELIMITERS:
            self._token_mode = _TokenMode.NONE
            self._complete_value()
            return False
        self._fail(
            SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
            (
                f"Invalid character {ch!r} in JSON number at "
                f"{self.current_json_path} (offset {self._offset})"
            ),
            expected="number character or JSON delimiter",
            actual=repr(ch),
        )
        return True

    def _step_structural(self, ch: str) -> None:
        if ch in _JSON_WHITESPACE:
            return

        if self._phase == _ParserPhase.ROOT_COMPLETE:
            self._fail(
                SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                (
                    f"Unexpected trailing token {ch!r} after JSON value at "
                    f"offset {self._offset}"
                ),
                expected="end of JSON input",
                actual=repr(ch),
            )
            return

        if self._phase == _ParserPhase.EXPECT_ROOT:
            if self.require_object_root and ch != "{":
                self._fail(
                    SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                    (
                        f"Tool arguments must begin with '{{', got {ch!r} "
                        f"at offset {self._offset}"
                    ),
                    expected="'{'",
                    actual=repr(ch),
                )
                return
            self._phase = _ParserPhase.ACTIVE
            self._start_value(ch)
            return

        top = self._stack[-1]
        if isinstance(top, _ObjectFrame):
            self._step_object(top, ch)
        else:
            self._step_array(top, ch)

    def _step_object(self, frame: _ObjectFrame, ch: str) -> None:
        if frame.state == _ObjectState.EXPECT_KEY_OR_END:
            if ch == '"':
                self._start_string(reading_key=True)
            elif ch == "}":
                self._stack.pop()
                self._complete_value()
            else:
                self._fail(
                    SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                    (
                        f"Expected object key or '}}' at {self.current_json_path} "
                        f"(offset {self._offset}), got {ch!r}"
                    ),
                    expected='object key \'"\' or \'}\'',
                    actual=repr(ch),
                )
            return

        if frame.state == _ObjectState.EXPECT_KEY:
            if ch == '"':
                self._start_string(reading_key=True)
            elif ch == "}":
                self._fail(
                    SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                    (
                        f"Trailing comma before '}}' in JSON object at "
                        f"{self.current_json_path} (offset {self._offset})"
                    ),
                    expected='object key \'"\'',
                    actual="'}'",
                )
            else:
                self._fail(
                    SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                    (
                        f"Expected object key string after ',' at "
                        f"{self.current_json_path} (offset {self._offset}), got {ch!r}"
                    ),
                    expected='object key \'"\'',
                    actual=repr(ch),
                )
            return

        if frame.state == _ObjectState.EXPECT_COLON:
            if ch == ":":
                frame.state = _ObjectState.EXPECT_VALUE
            else:
                self._fail(
                    SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                    (
                        f"Expected ':' after object key at {self.current_json_path} "
                        f"(offset {self._offset}), got {ch!r}"
                    ),
                    expected="':'",
                    actual=repr(ch),
                )
            return

        if frame.state == _ObjectState.EXPECT_VALUE:
            self._start_value(ch)
            return

        # _ObjectState.EXPECT_COMMA_OR_END
        if ch == ",":
            frame.current_key = None
            frame.state = _ObjectState.EXPECT_KEY
        elif ch == "}":
            self._stack.pop()
            self._complete_value()
        else:
            self._fail(
                SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                (
                    f"Expected ',' or '}}' in JSON object at "
                    f"{self.current_json_path} (offset {self._offset}), got {ch!r}"
                ),
                expected="',' or '}'",
                actual=repr(ch),
            )

    def _step_array(self, frame: _ArrayFrame, ch: str) -> None:
        if frame.state == _ArrayState.EXPECT_VALUE_OR_END:
            if ch == "]":
                self._stack.pop()
                self._complete_value()
            else:
                self._start_value(ch)
            return

        if frame.state == _ArrayState.EXPECT_VALUE:
            if ch == "]":
                self._fail(
                    SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                    (
                        f"Trailing comma before ']' in JSON array at "
                        f"{self.current_json_path} (offset {self._offset})"
                    ),
                    expected="JSON value",
                    actual="']'",
                )
            else:
                self._start_value(ch)
            return

        # _ArrayState.EXPECT_COMMA_OR_END
        if ch == ",":
            frame.index += 1
            frame.state = _ArrayState.EXPECT_VALUE
        elif ch == "]":
            self._stack.pop()
            self._complete_value()
        else:
            self._fail(
                SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                (
                    f"Expected ',' or ']' in JSON array at "
                    f"{self.current_json_path} (offset {self._offset}), got {ch!r}"
                ),
                expected="',' or ']'",
                actual=repr(ch),
            )

    def _start_value(self, ch: str) -> None:
        self._starting_value = True
        try:
            if ch == "{":
                self._push_container(_ObjectFrame())
            elif ch == "[":
                self._push_container(_ArrayFrame())
            elif ch == '"':
                self._start_string(reading_key=False)
            elif ch == "t":
                self._start_literal("true")
            elif ch == "f":
                self._start_literal("false")
            elif ch == "n":
                self._start_literal("null")
            elif ch == "-":
                self._start_number(_NumberState.AFTER_MINUS)
            elif ch == "0":
                self._start_number(_NumberState.ZERO)
            elif ch in _NON_ZERO_DIGITS:
                self._start_number(_NumberState.INT_DIGITS)
            else:
                self._fail(
                    SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                    (
                        f"Unexpected character {ch!r} where JSON value expected at "
                        f"{self.current_json_path} (offset {self._offset})"
                    ),
                    expected="JSON value",
                    actual=repr(ch),
                )
        finally:
            self._starting_value = False

    def _push_container(self, frame: _ObjectFrame | _ArrayFrame) -> None:
        new_depth = len(self._stack) + 1
        if new_depth > self.max_depth:
            self._fail(
                SchemaDiagnosticCode.DEPTH_OVERFLOW,
                (
                    f"JSON nesting depth {new_depth} exceeds max_depth={self.max_depth} "
                    f"at {self.current_json_path} (offset {self._offset})"
                ),
                expected=f"depth <= {self.max_depth}",
                actual=f"depth {new_depth}",
            )
            return
        self._max_depth_seen = max(self._max_depth_seen, new_depth)
        self._stack.append(frame)

    def _start_string(self, *, reading_key: bool) -> None:
        self._token_mode = _TokenMode.STRING
        self._str_reading_key = reading_key
        self._str_state = _StringState.NORMAL
        self._str_hex.clear()
        if reading_key:
            self._key_chars.clear()
            self._pending_high_surrogate = None

    def _start_literal(self, target: str) -> None:
        self._token_mode = _TokenMode.LITERAL
        self._lit_target = target
        self._lit_pos = 1

    def _start_number(self, state: _NumberState) -> None:
        self._token_mode = _TokenMode.NUMBER
        self._num_state = state

    def _complete_value(self) -> None:
        if not self._stack:
            self._phase = _ParserPhase.ROOT_COMPLETE
            return
        parent = self._stack[-1]
        if isinstance(parent, _ObjectFrame):
            parent.current_key = None
            parent.state = _ObjectState.EXPECT_COMMA_OR_END
        else:
            parent.state = _ArrayState.EXPECT_COMMA_OR_END


@dataclass(frozen=True, slots=True)
class SchemaGuardConfig:
    """Configuration controlling incremental parsing and JSON Schema enforcement."""

    max_json_depth: int = 32
    max_argument_bytes: int | None = None
    allow_unknown_tools: bool = False
    reject_additional_properties: bool = False
    require_object_arguments: bool = True
    validate_on_complete: bool = True

    def __post_init__(self) -> None:
        _require_positive_int(self.max_json_depth, "SchemaGuardConfig.max_json_depth")
        if self.max_argument_bytes is not None:
            _require_positive_int(
                self.max_argument_bytes, "SchemaGuardConfig.max_argument_bytes"
            )
        for field_name in (
            "allow_unknown_tools",
            "reject_additional_properties",
            "require_object_arguments",
            "validate_on_complete",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise TypeError(f"SchemaGuardConfig.{field_name} must be a bool")


class ToolCallStreamValidator:
    """Incremental JSON + schema firewall tracker for one streaming tool call."""

    def __init__(
        self,
        guard: SchemaGuard,
        *,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        self._guard = guard
        self._tool_name = tool_name
        self._tool_call_id = tool_call_id
        self._parser = IncrementalJSONParser(
            max_depth=guard.config.max_json_depth,
            max_bytes=guard.config.max_argument_bytes,
            require_object_root=False,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
        )
        self._diagnostics: list[SchemaDiagnostic] = []
        self._result: SchemaValidationResult | None = None
        self._finalized: bool = False

        if tool_name is not None:
            self._check_tool_identity(tool_name)

    @property
    def tool_name(self) -> str | None:
        return self._tool_name

    @property
    def tool_call_id(self) -> str | None:
        return self._tool_call_id

    @property
    def raw_arguments(self) -> str:
        return self._parser.raw_arguments

    @property
    def current_json_path(self) -> str:
        return self._parser.current_json_path

    @property
    def is_complete(self) -> bool:
        return self._parser.is_complete

    @property
    def is_blocked(self) -> bool:
        return len(self._diagnostics) > 0 or (
            self._result is not None and not self._result.valid
        )

    @property
    def diagnostics(self) -> tuple[SchemaDiagnostic, ...]:
        return tuple(self._diagnostics)

    @property
    def result(self) -> SchemaValidationResult | None:
        return self._result

    def set_identity(
        self, *, tool_name: str | None = None, tool_call_id: str | None = None
    ) -> tuple[SchemaDiagnostic, ...]:
        """Update tool name or tool call ID as streaming metadata deltas arrive."""
        if tool_call_id:
            self._tool_call_id = tool_call_id
            self._parser.tool_call_id = tool_call_id

        if tool_name is None or tool_name == "":
            return ()

        if self._tool_name is not None and self._tool_name != tool_name:
            diag = SchemaDiagnostic(
                code=SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                message=(
                    f"Tool call changed function name mid-stream from "
                    f"'{self._tool_name}' to '{tool_name}'"
                ),
                tool_name=tool_name,
                tool_call_id=self._tool_call_id,
                json_path="$",
                expected=repr(self._tool_name),
                actual=repr(tool_name),
            )
            self._record_fatal_diagnostics((diag,))
            return (diag,)

        if self._tool_name is None:
            self._tool_name = tool_name
            self._parser.tool_name = tool_name
            diags = self._check_tool_identity(tool_name)
            if diags:
                return diags
            if (
                self._guard.config.validate_on_complete
                and self._parser.is_complete
                and self._result is None
            ):
                return self._validate_completed_json()
        return ()

    def feed(self, delta: str) -> tuple[SchemaDiagnostic, ...]:
        """Feed one streamed argument delta and return any newly triggered diagnostics."""
        if self._finalized:
            raise RuntimeError("Cannot feed delta after finish()")
        if self._parser.has_error or self._diagnostics:
            return tuple(self._diagnostics)

        had_complete = self._parser.is_complete
        parse_diag = self._parser.feed(delta)
        if parse_diag is not None:
            self._record_fatal_diagnostics((parse_diag,))
            return (parse_diag,)

        if (
            not had_complete
            and self._parser.is_complete
            and self._guard.config.validate_on_complete
            and self._tool_name is not None
        ):
            return self._validate_completed_json()
        return ()

    def finish(self) -> SchemaValidationResult:
        """Finalize stream validation (catching truncation) and return the decision."""
        if self._finalized and self._result is not None:
            return self._result
        self._finalized = True

        if self._parser.has_error or self._diagnostics:
            self._result = SchemaValidationResult(
                valid=False,
                tool_name=self._tool_name or "",
                tool_call_id=self._tool_call_id,
                diagnostics=tuple(self._diagnostics),
            )
            return self._result

        eof_diag = self._parser.finish()
        if eof_diag is not None:
            self._record_fatal_diagnostics((eof_diag,))
            self._result = SchemaValidationResult(
                valid=False,
                tool_name=self._tool_name or "",
                tool_call_id=self._tool_call_id,
                diagnostics=tuple(self._diagnostics),
            )
            return self._result

        if self._tool_name is None or not self._tool_name.strip():
            diag = SchemaDiagnostic(
                code=SchemaDiagnosticCode.UNKNOWN_TOOL,
                message="Tool call completed without a function name",
                tool_name=self._tool_name,
                tool_call_id=self._tool_call_id,
                json_path="$",
                expected="registered tool name",
                actual="missing",
            )
            self._record_fatal_diagnostics((diag,))
            self._result = SchemaValidationResult(
                valid=False,
                tool_name="",
                tool_call_id=self._tool_call_id,
                diagnostics=tuple(self._diagnostics),
            )
            return self._result

        if self._result is None:
            self._validate_completed_json()
        assert self._result is not None
        return self._result

    def _check_tool_identity(self, tool_name: str) -> tuple[SchemaDiagnostic, ...]:
        if not self._guard.has_tool(tool_name) and not self._guard.config.allow_unknown_tools:
            diag = SchemaDiagnostic(
                code=SchemaDiagnosticCode.UNKNOWN_TOOL,
                message=f"Tool '{tool_name}' is not declared in SchemaGuard",
                tool_name=tool_name,
                tool_call_id=self._tool_call_id,
                json_path="$",
                expected="registered tool name",
                actual=repr(tool_name),
            )
            self._record_fatal_diagnostics((diag,))
            return (diag,)
        return ()

    def _record_fatal_diagnostics(self, diags: Sequence[SchemaDiagnostic]) -> None:
        for diag in diags:
            if diag not in self._diagnostics:
                self._diagnostics.append(diag)
        self._result = SchemaValidationResult(
            valid=False,
            tool_name=self._tool_name or "",
            tool_call_id=self._tool_call_id,
            diagnostics=tuple(self._diagnostics),
        )

    def _validate_completed_json(self) -> tuple[SchemaDiagnostic, ...]:
        assert self._tool_name is not None
        parsed = self._parser.parsed_value
        result = self._guard.validate_parsed_arguments(
            self._tool_name,
            parsed,
            tool_call_id=self._tool_call_id,
            depth_already_checked=True,
        )
        self._result = result
        if not result.valid:
            self._diagnostics = list(result.diagnostics)
            return result.diagnostics
        return ()


class SchemaGuardSession:
    """Tracks and validates all concurrent tool calls across one SSE completion stream."""

    def __init__(self, guard: SchemaGuard) -> None:
        self._guard = guard
        self._trackers: dict[tuple[int, int], ToolCallStreamValidator] = {}
        self._finished_choices: set[int] = set()
        self._finalized: bool = False
        self._results: tuple[SchemaValidationResult, ...] = ()
        self._session_diagnostics: list[SchemaDiagnostic] = []

    @property
    def is_blocked(self) -> bool:
        return bool(self._session_diagnostics) or any(
            tracker.is_blocked for tracker in self._trackers.values()
        )

    @property
    def tool_call_count(self) -> int:
        return len(self._trackers)

    @property
    def diagnostics(self) -> tuple[SchemaDiagnostic, ...]:
        seen: list[SchemaDiagnostic] = list(self._session_diagnostics)
        for tracker in self._trackers.values():
            for diag in tracker.diagnostics:
                if diag not in seen:
                    seen.append(diag)
        return tuple(seen)

    @property
    def results(self) -> tuple[SchemaValidationResult, ...]:
        if self._finalized:
            return self._results
        return tuple(
            tracker.result
            for tracker in self._trackers.values()
            if tracker.result is not None
        )

    def feed_chunk(
        self, chunk: ChatCompletionChunk | Mapping[str, Any]
    ) -> tuple[SchemaDiagnostic, ...]:
        """Consume one parsed :class:`ChatCompletionChunk` and return new diagnostics."""
        if self._finalized:
            raise RuntimeError("Cannot feed chunk after finish()")

        parsed_chunk = (
            chunk
            if isinstance(chunk, ChatCompletionChunk)
            else ChatCompletionChunk.from_dict(chunk)
        )
        emitted: list[SchemaDiagnostic] = []

        for choice in parsed_chunk.choices:
            choice_idx = choice.index
            for tc in choice.delta.tool_calls:
                tc_idx = tc.index if tc.index is not None else 0
                key = (choice_idx, tc_idx)
                tracker = self._trackers.get(key)
                if tracker is None:
                    tracker = self._guard.track_tool_call(
                        tool_name=tc.function.name,
                        tool_call_id=tc.id or None,
                    )
                    self._trackers[key] = tracker
                    emitted.extend(tracker.diagnostics)
                else:
                    emitted.extend(
                        tracker.set_identity(
                            tool_name=tc.function.name,
                            tool_call_id=tc.id or None,
                        )
                    )

                if tc.function.arguments:
                    emitted.extend(tracker.feed(tc.function.arguments))

            if choice.finish_reason is not None and choice_idx not in self._finished_choices:
                self._finished_choices.add(choice_idx)
                for (c_idx, _), tracker in sorted(self._trackers.items()):
                    if c_idx == choice_idx:
                        res = tracker.finish()
                        if not res.valid:
                            emitted.extend(res.diagnostics)

        return _deduplicate_diagnostics(emitted)

    def feed_sse_event(self, event: SSEEvent) -> tuple[SchemaDiagnostic, ...]:
        """Consume one :class:`SSEEvent` frame (auto-finalizing on ``[DONE]``)."""
        if event.is_done:
            results = self.finish()
            diags: list[SchemaDiagnostic] = []
            for res in results:
                if not res.valid:
                    diags.extend(res.diagnostics)
            return _deduplicate_diagnostics(diags)

        try:
            payload = event.parse_json()
        except ValueError as exc:
            diag = SchemaDiagnostic(
                code=SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                message=f"Invalid JSON in SSE frame: {exc}",
                json_path="$",
                expected="valid JSON SSE chunk",
                actual=_truncate_repr(event.data),
            )
            self._session_diagnostics.append(diag)
            return (diag,)

        if not isinstance(payload, Mapping):
            return ()
        if "choices" not in payload or "id" not in payload or "model" not in payload:
            return ()
        try:
            chunk = ChatCompletionChunk.from_dict(payload)
        except ValueError as exc:
            diag = SchemaDiagnostic(
                code=SchemaDiagnosticCode.SYNTAX_DIVERGENCE,
                message=f"Malformed ChatCompletionChunk in SSE frame: {exc}",
                json_path="$",
            )
            self._session_diagnostics.append(diag)
            return (diag,)
        return self.feed_chunk(chunk)

    def finish(self) -> tuple[SchemaValidationResult, ...]:
        """Finalize all tracked tool calls and return validation results in index order."""
        if self._finalized:
            return self._results
        self._finalized = True
        results = [
            tracker.finish()
            for _, tracker in sorted(self._trackers.items())
        ]
        self._results = tuple(results)
        return self._results


def _deduplicate_diagnostics(
    diagnostics: Sequence[SchemaDiagnostic],
) -> tuple[SchemaDiagnostic, ...]:
    unique: list[SchemaDiagnostic] = []
    for diag in diagnostics:
        if diag not in unique:
            unique.append(diag)
    return tuple(unique)


class SchemaGuard:
    """Compiled JSON Schema firewall validating streamed and complete tool arguments."""

    def __init__(
        self,
        tool_schemas: Mapping[str, Mapping[str, Any]] | None = None,
        *,
        config: SchemaGuardConfig | None = None,
    ) -> None:
        self.config = config or SchemaGuardConfig()
        self._schemas: dict[str, dict[str, Any]] = {}
        self._validators: dict[str, Any] = {}
        if tool_schemas is not None:
            for name, schema in tool_schemas.items():
                self._register_tool(name, schema)

    @classmethod
    def from_tools(
        cls,
        tools: Sequence[ToolDefinition | Mapping[str, Any]],
        *,
        config: SchemaGuardConfig | None = None,
    ) -> SchemaGuard:
        """Build a :class:`SchemaGuard` from OpenAI tool declarations."""
        schemas: dict[str, Mapping[str, Any]] = {}
        for item in tools:
            tool = (
                item
                if isinstance(item, ToolDefinition)
                else ToolDefinition.from_dict(item)
            )
            schemas[tool.function.name] = tool.function.parameters
        return cls(schemas, config=config)

    @classmethod
    def from_request(
        cls,
        request: ChatCompletionRequest | Mapping[str, Any],
        *,
        config: SchemaGuardConfig | None = None,
    ) -> SchemaGuard:
        """Build a :class:`SchemaGuard` from a :class:`ChatCompletionRequest`."""
        req = (
            request
            if isinstance(request, ChatCompletionRequest)
            else ChatCompletionRequest.from_dict(request)
        )
        return cls.from_tools(req.tools, config=config)

    @classmethod
    def from_policy(
        cls,
        tools: Sequence[ToolDefinition | Mapping[str, Any]],
        policy: CapabilityPolicy,
        *,
        config: SchemaGuardConfig | None = None,
    ) -> SchemaGuard:
        """Build a :class:`SchemaGuard` inheriting depth and payload limits from a policy."""
        base = config or SchemaGuardConfig()
        merged_config = SchemaGuardConfig(
            max_json_depth=policy.max_json_depth,
            max_argument_bytes=(
                base.max_argument_bytes
                if base.max_argument_bytes is not None
                else policy.budget.max_payload_bytes
            ),
            allow_unknown_tools=base.allow_unknown_tools,
            reject_additional_properties=base.reject_additional_properties,
            require_object_arguments=base.require_object_arguments,
            validate_on_complete=base.validate_on_complete,
        )
        return cls.from_tools(tools, config=merged_config)

    @property
    def registered_tools(self) -> tuple[str, ...]:
        """Names of tools registered with this guard."""
        return tuple(self._schemas.keys())

    def has_tool(self, tool_name: str) -> bool:
        """Return True if ``tool_name`` has a registered schema."""
        return tool_name in self._validators

    def get_schema(self, tool_name: str) -> dict[str, Any] | None:
        """Return a copy of the effective JSON Schema registered for ``tool_name``."""
        schema = self._schemas.get(tool_name)
        return copy.deepcopy(schema) if schema is not None else None

    def track_tool_call(
        self, tool_name: str | None = None, *, tool_call_id: str | None = None
    ) -> ToolCallStreamValidator:
        """Create an incremental validator for one streaming tool call."""
        return ToolCallStreamValidator(
            self, tool_name=tool_name, tool_call_id=tool_call_id
        )

    def new_session(self) -> SchemaGuardSession:
        """Create a streaming validation session for an SSE chat completion."""
        return SchemaGuardSession(self)

    def validate_arguments(
        self,
        tool_name: str,
        arguments: str | Mapping[str, Any],
        *,
        tool_call_id: str | None = None,
    ) -> SchemaValidationResult:
        """Validate complete serialized JSON or mapping arguments for a tool call."""
        if isinstance(arguments, str):
            tracker = self.track_tool_call(tool_name, tool_call_id=tool_call_id)
            if not tracker.is_blocked:
                tracker.feed(arguments)
            return tracker.finish()

        if isinstance(arguments, Mapping):
            return self.validate_parsed_arguments(
                tool_name,
                dict(arguments),
                tool_call_id=tool_call_id,
                depth_already_checked=False,
            )

        raise TypeError(
            f"arguments must be str or Mapping, got {type(arguments).__name__}"
        )

    def validate_tool_call(
        self, tool_call: ToolCall | Mapping[str, Any]
    ) -> SchemaValidationResult:
        """Validate a complete :class:`ToolCall` object or dictionary."""
        tc = (
            tool_call
            if isinstance(tool_call, ToolCall)
            else ToolCall.from_dict(tool_call)
        )
        return self.validate_arguments(
            tc.function.name or "",
            tc.function.arguments,
            tool_call_id=tc.id or None,
        )

    def validate_response(
        self, response: ChatCompletionResponse | Mapping[str, Any]
    ) -> tuple[SchemaValidationResult, ...]:
        """Validate all tool calls in a non-streaming :class:`ChatCompletionResponse`."""
        resp = (
            response
            if isinstance(response, ChatCompletionResponse)
            else ChatCompletionResponse.from_dict(response)
        )
        results: list[SchemaValidationResult] = []
        for choice in resp.choices:
            if choice.message is None:
                continue
            for tc in choice.message.tool_calls:
                results.append(self.validate_tool_call(tc))
        return tuple(results)

    def validate_parsed_arguments(
        self,
        tool_name: str,
        parsed: Any,
        *,
        tool_call_id: str | None = None,
        depth_already_checked: bool = False,
    ) -> SchemaValidationResult:
        """Validate already-decoded JSON arguments against tool policy and JSON Schema."""
        if not tool_name or not tool_name.strip():
            return SchemaValidationResult(
                valid=False,
                tool_name="",
                tool_call_id=tool_call_id,
                diagnostics=(
                    SchemaDiagnostic(
                        code=SchemaDiagnosticCode.UNKNOWN_TOOL,
                        message="Tool call is missing a function name",
                        tool_name=tool_name,
                        tool_call_id=tool_call_id,
                        json_path="$",
                        expected="registered tool name",
                        actual="missing",
                    ),
                ),
            )

        if not self.has_tool(tool_name):
            if self.config.allow_unknown_tools:
                if self.config.require_object_arguments and not isinstance(parsed, dict):
                    return self._non_object_result(tool_name, parsed, tool_call_id)
                return SchemaValidationResult(
                    valid=True,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    parsed_arguments=parsed if isinstance(parsed, dict) else None,
                )
            return SchemaValidationResult(
                valid=False,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                diagnostics=(
                    SchemaDiagnostic(
                        code=SchemaDiagnosticCode.UNKNOWN_TOOL,
                        message=f"Tool '{tool_name}' is not declared in SchemaGuard",
                        tool_name=tool_name,
                        tool_call_id=tool_call_id,
                        json_path="$",
                        expected="registered tool name",
                        actual=repr(tool_name),
                    ),
                ),
            )

        if not depth_already_checked:
            overflow = _check_mapping_depth(parsed, self.config.max_json_depth)
            if overflow is not None:
                depth_seen, overflow_path = overflow
                return SchemaValidationResult(
                    valid=False,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    diagnostics=(
                        SchemaDiagnostic(
                            code=SchemaDiagnosticCode.DEPTH_OVERFLOW,
                            message=(
                                f"JSON nesting depth {depth_seen} exceeds "
                                f"max_json_depth={self.config.max_json_depth}"
                            ),
                            tool_name=tool_name,
                            tool_call_id=tool_call_id,
                            json_path=overflow_path,
                            expected=f"depth <= {self.config.max_json_depth}",
                            actual=f"depth {depth_seen}",
                        ),
                    ),
                )

        validator = self._validators[tool_name]
        errors = list(validator.iter_errors(parsed))
        diagnostics: list[SchemaDiagnostic] = []
        for err in errors:
            diagnostics.extend(
                _validation_error_to_diagnostics(
                    err, tool_name=tool_name, tool_call_id=tool_call_id
                )
            )

        if not diagnostics and self.config.require_object_arguments and not isinstance(
            parsed, dict
        ):
            return self._non_object_result(tool_name, parsed, tool_call_id)

        if diagnostics:
            diagnostics.sort(key=lambda d: (d.json_path, d.code.value, d.message))
            return SchemaValidationResult(
                valid=False,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                diagnostics=tuple(diagnostics),
            )

        return SchemaValidationResult(
            valid=True,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            parsed_arguments=parsed if isinstance(parsed, dict) else None,
        )

    def _non_object_result(
        self, tool_name: str, parsed: Any, tool_call_id: str | None
    ) -> SchemaValidationResult:
        return SchemaValidationResult(
            valid=False,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            diagnostics=(
                SchemaDiagnostic(
                    code=SchemaDiagnosticCode.SCHEMA_MISMATCH,
                    message=(
                        f"Tool arguments for '{tool_name}' must be a JSON object, "
                        f"got {type(parsed).__name__}"
                    ),
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    json_path="$",
                    expected="type 'object'",
                    actual=_truncate_repr(parsed),
                ),
            ),
        )

    def _register_tool(self, name: str, raw_schema: Mapping[str, Any]) -> None:
        if not isinstance(name, str) or not name.strip():
            raise SchemaGuardError("Tool name must be a non-empty string")
        if not isinstance(raw_schema, Mapping):
            raise SchemaGuardError(
                f"Schema for tool '{name}' must be a mapping, got {type(raw_schema).__name__}"
            )
        effective_schema = (
            _disallow_additional_properties_recursive(raw_schema)
            if self.config.reject_additional_properties
            else copy.deepcopy(dict(raw_schema))
        )
        validator_cls = validator_for(
            effective_schema, default=Draft202012Validator
        )
        try:
            validator_cls.check_schema(effective_schema)
        except JsonSchemaDefinitionError as exc:
            raise SchemaGuardError(
                f"Invalid JSON Schema for tool '{name}': {exc.message}"
            ) from exc
        self._schemas[name] = effective_schema
        self._validators[name] = validator_cls(effective_schema)
