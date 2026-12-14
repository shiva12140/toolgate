"""Capability sandbox, secret redactor, and per-session budget circuit breaker."""

from __future__ import annotations

import copy
import fnmatch
import ipaddress
import json
import posixpath
import re
import socket
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import unquote, urlsplit

import yaml

from toolgate.models import (
    BudgetPolicy,
    CapabilityPolicy,
    CassetteChunk,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    EgressRule,
    PathRule,
    PolicyAction,
    PolicyDecision,
    RedactionRule,
    SSEEvent,
    TokenUsage,
    ToolCall,
)
from toolgate.schema_guard import IncrementalJSONParser, format_json_path
from toolgate.sse_codec import (
    SSEDecodeError,
    SSEDecoder,
    SSEFrameTooLargeError,
    encode_sse_event,
)

if TYPE_CHECKING:
    from toolgate.cassette_store import CassetteRecord


DEFAULT_REDACTION_RULES: tuple[RedactionRule, ...] = (
    RedactionRule(
        name="openai_api_key",
        pattern=r"(?<![A-Za-z0-9_-])sk-(?:ant-|proj-|svcacct-)?[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])",
        replacement="[REDACTED]",
    ),
    RedactionRule(
        name="github_token",
        pattern=r"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})(?![A-Za-z0-9_])",
        replacement="[REDACTED]",
    ),
    RedactionRule(
        name="aws_access_key",
        pattern=r"(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])",
        replacement="[REDACTED]",
    ),
    RedactionRule(
        name="slack_token",
        pattern=r"(?<![A-Za-z0-9-])xox[baprs]-[A-Za-z0-9-]{10,}(?![A-Za-z0-9-])",
        replacement="[REDACTED]",
    ),
    RedactionRule(
        name="jwt_token",
        pattern=r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?![A-Za-z0-9_-])",
        replacement="[REDACTED]",
    ),
    RedactionRule(
        name="bearer_token",
        pattern=r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}",
        replacement="Bearer [REDACTED]",
    ),
    RedactionRule(
        name="private_key_pem",
        pattern=r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]*?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
        replacement="[REDACTED]",
    ),
    RedactionRule(
        name="url_userinfo",
        pattern=r"(?i)(https?://[^/\s:@]+:)[^/\s@]+(@)",
        replacement=r"\g<1>[REDACTED]\g<2>",
    ),
    RedactionRule(
        name="kv_secret",
        pattern=(
            r"(?i)((?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|"
            r"client[_-]?secret|password|passwd)\s*[:=]\s*[\"']?)([A-Za-z0-9._~+/=-]{8,})"
        ),
        replacement=r"\g<1>[REDACTED]",
    ),
)

_SENSITIVE_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "x-auth-token",
        "cookie",
        "set-cookie",
    }
)

_DEFAULT_PATH_EXACT_KEYS: frozenset[str] = frozenset(
    {
        "path",
        "paths",
        "file",
        "files",
        "filepath",
        "file_path",
        "filename",
        "file_name",
        "dir",
        "dirs",
        "dirpath",
        "dir_path",
        "directory",
        "directories",
        "folder",
        "folders",
        "cwd",
        "workdir",
        "workspace",
        "root",
        "root_dir",
        "base_dir",
        "target_path",
        "source_path",
        "src_path",
        "dest_path",
        "dst_path",
        "input_path",
        "output_path",
        "in_path",
        "out_path",
        "local_path",
        "fs_path",
    }
)

_DEFAULT_PATH_SUFFIXES: tuple[str, ...] = (
    "_path",
    "_paths",
    "_file",
    "_files",
    "_filepath",
    "_dir",
    "_dirs",
    "_directory",
    "_folder",
    "_filename",
)

_DEFAULT_URL_EXACT_KEYS: frozenset[str] = frozenset(
    {
        "url",
        "urls",
        "uri",
        "uris",
        "endpoint",
        "endpoints",
        "domain",
        "domains",
        "host",
        "hosts",
        "hostname",
        "hostnames",
        "webhook",
        "webhook_url",
        "callback_url",
        "base_url",
        "api_url",
        "target_url",
        "href",
        "link",
        "links",
    }
)

_DEFAULT_URL_SUFFIXES: tuple[str, ...] = (
    "_url",
    "_urls",
    "_uri",
    "_uris",
    "_endpoint",
    "_domain",
    "_host",
    "_hostname",
)

_STANDALONE_URL_RE = re.compile(
    r"(?i)^(?:https?|wss?|ftp|gopher|file)://[^\s]+$"
)
_IPV4_PART_RE = r"(?:0x[0-9a-fA-F]+|0[0-7]+|[0-9]+)"
_NUMERIC_IPV4_RE = re.compile(rf"^{_IPV4_PART_RE}(?:\.{_IPV4_PART_RE}){{0,3}}$")
_SIMPLE_ARG_JSON_RE = re.compile(r"^\s*[\[{]")


class PolicyFirewallError(ValueError):
    """Base error for capability manifest, policy firewall, and budget failures."""


class PolicyManifestError(PolicyFirewallError):
    """Raised when a capability policy manifest or regex rule is invalid."""


class PolicyViolationError(PolicyFirewallError):
    """Raised when strict evaluation fails with a blocking :class:`PolicyDecision`."""

    def __init__(self, decision: PolicyDecision) -> None:
        self.decision = decision
        super().__init__(decision.reason or f"Policy blocked ({decision.action.value})")


@dataclass(frozen=True, slots=True)
class PolicyFirewallConfig:
    """Behavioral configuration for :class:`PolicyFirewall`."""

    include_default_redactions: bool = True
    default_allow_tools: bool = True
    default_allow_egress: bool = True
    strict_tool_declarations: bool = False
    check_symlinks: bool = True
    circuit_breaker_status_code: int = 429
    retry_after_seconds: int = 60
    path_keys: tuple[str, ...] = ()
    url_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.circuit_breaker_status_code not in (403, 429):
            raise ValueError(
                "PolicyFirewallConfig.circuit_breaker_status_code must be 429 or 403, "
                f"got {self.circuit_breaker_status_code}"
            )
        if isinstance(self.retry_after_seconds, bool) or self.retry_after_seconds < 0:
            raise ValueError("PolicyFirewallConfig.retry_after_seconds must be >= 0")


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Outcome of scrubbing secrets from text, JSON, headers, or SSE chunks."""

    value: Any
    redacted: bool
    matched_rules: tuple[str, ...] = ()
    redacted_fields: tuple[str, ...] = ()
    replacement_count: int = 0


@dataclass(frozen=True, slots=True)
class SessionBudgetState:
    """Immutable snapshot of a single session's metered usage and circuit state."""

    session_id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tool_calls: int = 0
    request_count: int = 0
    circuit_open: bool = False
    tripped_reason: str | None = None
    tripped_rule: str | None = None


@dataclass(slots=True)
class _MutableSessionState:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tool_calls: int = 0
    request_count: int = 0
    circuit_open: bool = False
    tripped_reason: str | None = None
    tripped_rule: str | None = None

    def snapshot(self, session_id: str) -> SessionBudgetState:
        return SessionBudgetState(
            session_id=session_id,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
            tool_calls=self.tool_calls,
            request_count=self.request_count,
            circuit_open=self.circuit_open,
            tripped_reason=self.tripped_reason,
            tripped_rule=self.tripped_rule,
        )


@dataclass(frozen=True, slots=True)
class _CompiledRedactionRule:
    name: str
    regex: re.Pattern[str]
    replacement: str


def policy_decision_to_dict(decision: PolicyDecision) -> dict[str, Any]:
    """Serialize a :class:`PolicyDecision` into a JSON-compatible dictionary."""
    return {
        "allowed": decision.allowed,
        "action": decision.action.value,
        "reason": decision.reason,
        "rule": decision.rule,
        "redacted_fields": list(decision.redacted_fields),
    }


def session_budget_to_dict(state: SessionBudgetState) -> dict[str, Any]:
    """Serialize a :class:`SessionBudgetState` into a JSON-compatible dictionary."""
    return {
        "session_id": state.session_id,
        "prompt_tokens": state.prompt_tokens,
        "completion_tokens": state.completion_tokens,
        "total_tokens": state.total_tokens,
        "tool_calls": state.tool_calls,
        "request_count": state.request_count,
        "circuit_open": state.circuit_open,
        "tripped_reason": state.tripped_reason,
        "tripped_rule": state.tripped_rule,
    }


def _validate_redaction_rules(rules: Sequence[RedactionRule]) -> None:
    for rule in rules:
        try:
            re.compile(rule.pattern)
        except re.error as exc:
            raise PolicyManifestError(
                f"Invalid regex in redaction_rule '{rule.name}': {exc}"
            ) from exc


def load_policy_dict(data: Mapping[str, Any]) -> CapabilityPolicy:
    """Validate and construct a :class:`CapabilityPolicy` from a mapping."""
    try:
        policy = CapabilityPolicy.from_dict(data)
    except ValueError as exc:
        raise PolicyManifestError(str(exc)) from exc
    _validate_redaction_rules(policy.redaction_rules)
    return policy


def load_policy_text(
    content: str, *, format: Literal["auto", "yaml", "json"] = "auto"
) -> CapabilityPolicy:
    """Parse a YAML or JSON capability manifest string into :class:`CapabilityPolicy`."""
    if not isinstance(content, str) or not content.strip():
        raise PolicyManifestError("Policy manifest content must not be empty")

    if format == "json":
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise PolicyManifestError(f"Invalid JSON policy manifest: {exc}") from exc
    elif format in ("yaml", "auto"):
        try:
            parsed = yaml.safe_load(content)
        except yaml.YAMLError as exc:
            raise PolicyManifestError(f"Invalid YAML policy manifest: {exc}") from exc
    else:
        raise ValueError(f"Unsupported policy format: {format!r}")

    if parsed is None:
        raise PolicyManifestError("Policy manifest is empty")
    if not isinstance(parsed, Mapping):
        raise PolicyManifestError(
            f"Policy manifest root must be a mapping, got {type(parsed).__name__}"
        )
    return load_policy_dict(parsed)


def load_policy_file(path: str | Path) -> CapabilityPolicy:
    """Load and validate a YAML or JSON capability manifest file from disk."""
    manifest_path = Path(path)
    content = manifest_path.read_text(encoding="utf-8")
    suffix = manifest_path.suffix.lower()
    fmt: Literal["auto", "yaml", "json"] = "json" if suffix == ".json" else "yaml"
    return load_policy_text(content, format=fmt)


def _compile_rules(
    custom_rules: Sequence[RedactionRule], *, include_defaults: bool
) -> tuple[_CompiledRedactionRule, ...]:
    compiled: list[_CompiledRedactionRule] = []
    for rule in custom_rules:
        try:
            rx = re.compile(rule.pattern)
        except re.error as exc:
            raise PolicyManifestError(
                f"Invalid regex in redaction_rule '{rule.name}': {exc}"
            ) from exc
        compiled.append(
            _CompiledRedactionRule(name=rule.name, regex=rx, replacement=rule.replacement)
        )
    if include_defaults:
        for rule in DEFAULT_REDACTION_RULES:
            compiled.append(
                _CompiledRedactionRule(
                    name=rule.name,
                    regex=re.compile(rule.pattern),
                    replacement=rule.replacement,
                )
            )
    return tuple(compiled)


def _apply_rule_to_fragments(
    fragments: list[str],
    rule: _CompiledRedactionRule,
    *,
    json_string_escape: bool = False,
) -> tuple[list[str], int]:
    """Apply one compiled regex across concatenated fragments and redistribute spans."""
    full_text = "".join(fragments)
    if not full_text:
        return fragments, 0
    matches = list(rule.regex.finditer(full_text))
    if not matches:
        return fragments, 0

    spans: list[tuple[int, int]] = []
    cursor = 0
    for frag in fragments:
        end = cursor + len(frag)
        spans.append((cursor, end))
        cursor = end

    match_data: list[tuple[int, int, str]] = []
    for match in matches:
        repl = match.expand(rule.replacement)
        if json_string_escape:
            repl = json.dumps(repl, ensure_ascii=False)[1:-1]
        match_data.append((match.start(), match.end(), repl))

    updated: list[str] = []
    m_idx = 0
    num_matches = len(match_data)
    for frag, (f_start, f_end) in zip(fragments, spans, strict=True):
        if f_start == f_end:
            updated.append("")
            continue
        while m_idx < num_matches and match_data[m_idx][1] <= f_start:
            m_idx += 1

        out_parts: list[str] = []
        pos = f_start
        scan_idx = m_idx
        while scan_idx < num_matches:
            m_start, m_end, repl = match_data[scan_idx]
            if m_start >= f_end:
                break
            if m_start > pos:
                out_parts.append(full_text[pos:m_start])
            if f_start <= m_start < f_end:
                out_parts.append(repl)
            pos = max(pos, min(f_end, m_end))
            if m_end <= f_end:
                scan_idx += 1
            else:
                break
        if pos < f_end:
            out_parts.append(full_text[pos:f_end])
        updated.append("".join(out_parts))

    return updated, len(match_data)


class SecretRedactor:
    """Regex-based secret scrubber preserving JSON validity and streaming SSE framing."""

    def __init__(
        self,
        rules: Sequence[RedactionRule] = (),
        *,
        include_defaults: bool = True,
    ) -> None:
        self._custom_rules = tuple(rules)
        self._include_defaults = include_defaults
        self._compiled = _compile_rules(
            self._custom_rules, include_defaults=include_defaults
        )

    @classmethod
    def from_policy(
        cls, policy: CapabilityPolicy, *, include_defaults: bool = True
    ) -> SecretRedactor:
        """Build a :class:`SecretRedactor` from a :class:`CapabilityPolicy`."""
        return cls(policy.redaction_rules, include_defaults=include_defaults)

    @property
    def rules(self) -> tuple[RedactionRule, ...]:
        """Effective ordered rules (custom policy rules followed by defaults)."""
        if self._include_defaults:
            return self._custom_rules + DEFAULT_REDACTION_RULES
        return self._custom_rules

    def redact_text(self, text: str, *, field_path: str = "$") -> RedactionResult:
        """Scrub all matching secret patterns from a plain string."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if not text:
            return RedactionResult(value=text, redacted=False)

        current = text
        matched_rules: list[str] = []
        total_count = 0
        for rule in self._compiled:
            updated, count = rule.regex.subn(rule.replacement, current)
            if count > 0:
                current = updated
                total_count += count
                if rule.name not in matched_rules:
                    matched_rules.append(rule.name)

        if total_count == 0:
            return RedactionResult(value=text, redacted=False)
        return RedactionResult(
            value=current,
            redacted=True,
            matched_rules=tuple(matched_rules),
            redacted_fields=(field_path,),
            replacement_count=total_count,
        )

    def redact_json_value(
        self,
        value: Any,
        *,
        field_path: str = "$",
        _path_parts: tuple[str | int, ...] = (),
        _parse_nested_json: bool = True,
    ) -> RedactionResult:
        """Recursively scrub strings (and embedded JSON strings) in a JSON value."""
        matched_rules: list[str] = []
        redacted_fields: list[str] = []
        total_count = 0

        def _record(res: RedactionResult) -> None:
            nonlocal total_count
            if not res.redacted:
                return
            total_count += res.replacement_count
            for rname in res.matched_rules:
                if rname not in matched_rules:
                    matched_rules.append(rname)
            for fpath in res.redacted_fields:
                if fpath not in redacted_fields:
                    redacted_fields.append(fpath)

        def _walk(node: Any, parts: tuple[str | int, ...]) -> Any:
            if isinstance(node, str):
                cur_path = field_path if not parts else format_json_path(parts)
                if _parse_nested_json and _SIMPLE_ARG_JSON_RE.match(node):
                    try:
                        inner = json.loads(node)
                    except json.JSONDecodeError:
                        inner = None
                    if isinstance(inner, (dict, list)):
                        inner_res = self.redact_json_value(
                            inner,
                            field_path=cur_path,
                            _path_parts=parts,
                            _parse_nested_json=False,
                        )
                        if inner_res.redacted:
                            _record(inner_res)
                            return json.dumps(
                                inner_res.value,
                                separators=(",", ":"),
                                ensure_ascii=False,
                            )
                        return node
                res = self.redact_text(node, field_path=cur_path)
                _record(res)
                return res.value

            if isinstance(node, Mapping):
                out_dict: dict[str, Any] = {}
                for k, v in node.items():
                    key_str = str(k)
                    out_dict[key_str] = _walk(v, (*parts, key_str))
                return out_dict

            if isinstance(node, (list, tuple)):
                out_list = [_walk(item, (*parts, idx)) for idx, item in enumerate(node)]
                return tuple(out_list) if isinstance(node, tuple) else out_list

            return copy.deepcopy(node)

        scrubbed = _walk(value, _path_parts)
        return RedactionResult(
            value=scrubbed,
            redacted=total_count > 0,
            matched_rules=tuple(matched_rules),
            redacted_fields=tuple(redacted_fields),
            replacement_count=total_count,
        )

    def redact_request_payload(
        self, payload: ChatCompletionRequest | Mapping[str, Any]
    ) -> RedactionResult:
        """Return a scrubbed copy of a chat completion request dictionary."""
        raw = payload.to_dict() if isinstance(payload, ChatCompletionRequest) else dict(payload)
        return self.redact_json_value(raw)

    def redact_headers(
        self, headers: Mapping[str, str] | Sequence[tuple[str, str]]
    ) -> RedactionResult:
        """Scrub secrets from HTTP response headers before cassette persistence."""
        items = list(headers.items()) if isinstance(headers, Mapping) else list(headers)
        scrubbed_headers: list[tuple[str, str]] = []
        matched_rules: list[str] = []
        redacted_fields: list[str] = []
        total_count = 0

        for name, val in items:
            key = str(name)
            value = str(val)
            fpath = f"$.headers.{key}"
            res = self.redact_text(value, field_path=fpath)
            new_val = res.value
            changed = res.redacted
            count = res.replacement_count
            rules = list(res.matched_rules)

            if (
                key.lower() in _SENSITIVE_HEADER_NAMES
                and value.strip()
                and not changed
                and value.strip() not in ("[REDACTED]", "Bearer [REDACTED]")
            ):
                new_val = (
                    "Bearer [REDACTED]"
                    if value.lower().startswith("bearer ")
                    else "[REDACTED]"
                )
                changed = True
                count += 1
                rules.append(f"header:{key.lower()}")

            if changed:
                total_count += count
                for rname in rules:
                    if rname not in matched_rules:
                        matched_rules.append(rname)
                if fpath not in redacted_fields:
                    redacted_fields.append(fpath)
            scrubbed_headers.append((key, new_val))

        return RedactionResult(
            value=tuple(scrubbed_headers),
            redacted=total_count > 0,
            matched_rules=tuple(matched_rules),
            redacted_fields=tuple(redacted_fields),
            replacement_count=total_count,
        )

    def redact_body(self, body: bytes, *, content_type: str = "") -> RedactionResult:
        """Scrub secrets from a non-streaming response body before cassette storage."""
        if not body:
            return RedactionResult(value=body, redacted=False)
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            return RedactionResult(value=body, redacted=False)

        if "json" in content_type.lower() or _SIMPLE_ARG_JSON_RE.match(text):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
            if parsed is not None:
                res = self.redact_json_value(parsed)
                if not res.redacted:
                    return RedactionResult(value=body, redacted=False)
                encoded = json.dumps(
                    res.value, separators=(",", ":"), ensure_ascii=False
                ).encode("utf-8")
                return RedactionResult(
                    value=encoded,
                    redacted=True,
                    matched_rules=res.matched_rules,
                    redacted_fields=res.redacted_fields,
                    replacement_count=res.replacement_count,
                )

        res = self.redact_text(text, field_path="$.body")
        if not res.redacted:
            return RedactionResult(value=body, redacted=False)
        return RedactionResult(
            value=str(res.value).encode("utf-8"),
            redacted=True,
            matched_rules=res.matched_rules,
            redacted_fields=res.redacted_fields,
            replacement_count=res.replacement_count,
        )

    def redact_sse_chunks(self, chunks: Sequence[CassetteChunk]) -> RedactionResult:
        """Scrub secrets across recorded SSE chunks, including split-chunk tokens."""
        chunk_tuple = tuple(chunks)
        if not chunk_tuple:
            return RedactionResult(value=chunk_tuple, redacted=False)

        decoded = self._decode_sse_chunks(chunk_tuple)
        if decoded is None:
            return self._redact_raw_byte_chunks(chunk_tuple)

        return self._redact_decoded_sse_events(chunk_tuple, decoded)

    def _decode_sse_chunks(
        self, chunks: Sequence[CassetteChunk]
    ) -> list[tuple[float, SSEEvent]] | None:
        decoder = SSEDecoder()
        events_with_offsets: list[tuple[float, SSEEvent]] = []
        try:
            for chunk in chunks:
                for event in decoder.feed(chunk.raw_sse):
                    events_with_offsets.append((chunk.offset_ms, event))
            trailing = decoder.finish()
            last_offset = chunks[-1].offset_ms
            for event in trailing:
                events_with_offsets.append((last_offset, event))
        except (SSEDecodeError, SSEFrameTooLargeError):
            return None
        if decoder.has_incomplete_frame:
            return None
        return events_with_offsets

    def _redact_raw_byte_chunks(
        self, chunks: Sequence[CassetteChunk]
    ) -> RedactionResult:
        text_frags: list[str] = []
        try:
            for chunk in chunks:
                text_frags.append(chunk.raw_sse.decode("utf-8"))
        except UnicodeDecodeError:
            combined = b"".join(chunk.raw_sse for chunk in chunks)
            decoded_text = combined.decode("utf-8", errors="replace")
            res = self.redact_text(decoded_text, field_path="$.raw_sse")
            if not res.redacted:
                return RedactionResult(value=tuple(chunks), redacted=False)
            scrubbed_chunk = CassetteChunk(
                index=0,
                offset_ms=chunks[0].offset_ms,
                raw_sse=str(res.value).encode("utf-8"),
            )
            return RedactionResult(
                value=(scrubbed_chunk,),
                redacted=True,
                matched_rules=res.matched_rules,
                redacted_fields=res.redacted_fields,
                replacement_count=res.replacement_count,
            )

        updated_frags = list(text_frags)
        matched_rules: list[str] = []
        total_count = 0
        for rule in self._compiled:
            updated_frags, count = _apply_rule_to_fragments(updated_frags, rule)
            if count > 0:
                total_count += count
                if rule.name not in matched_rules:
                    matched_rules.append(rule.name)
        if total_count == 0:
            return RedactionResult(value=tuple(chunks), redacted=False)

        scrubbed_chunks = tuple(
            CassetteChunk(
                index=idx,
                offset_ms=chunk.offset_ms,
                raw_sse=frag.encode("utf-8"),
            )
            for idx, (chunk, frag) in enumerate(zip(chunks, updated_frags, strict=True))
        )
        return RedactionResult(
            value=scrubbed_chunks,
            redacted=True,
            matched_rules=tuple(matched_rules),
            redacted_fields=("$.raw_sse",),
            replacement_count=total_count,
        )

    def _redact_decoded_sse_events(
        self,
        original_chunks: tuple[CassetteChunk, ...],
        events_with_offsets: list[tuple[float, SSEEvent]],
    ) -> RedactionResult:
        parsed_entries: list[tuple[float, SSEEvent, Any, bool]] = []
        content_streams: dict[int, list[tuple[int, int, str]]] = {}
        tool_arg_streams: dict[tuple[int, int], list[tuple[int, int, int, str]]] = {}

        for ev_idx, (offset_ms, event) in enumerate(events_with_offsets):
            if event.is_done:
                parsed_entries.append((offset_ms, event, None, False))
                continue
            try:
                payload = event.parse_json()
            except ValueError:
                parsed_entries.append((offset_ms, event, None, False))
                continue

            parsed_entries.append((offset_ms, event, payload, True))
            if not isinstance(payload, dict):
                continue
            choices = payload.get("choices")
            if not isinstance(choices, list):
                continue
            for c_pos, choice in enumerate(choices):
                if not isinstance(choice, Mapping):
                    continue
                c_idx = choice.get("index", c_pos)
                if not isinstance(c_idx, int) or isinstance(c_idx, bool):
                    c_idx = c_pos
                delta = choice.get("delta")
                if not isinstance(delta, Mapping):
                    continue
                content = delta.get("content")
                if isinstance(content, str) and content:
                    content_streams.setdefault(c_idx, []).append((ev_idx, c_pos, content))
                tool_calls = delta.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc_pos, tc in enumerate(tool_calls):
                        if not isinstance(tc, Mapping):
                            continue
                        tc_idx = tc.get("index", tc_pos)
                        if not isinstance(tc_idx, int) or isinstance(tc_idx, bool):
                            tc_idx = tc_pos
                        func = tc.get("function")
                        if not isinstance(func, Mapping):
                            continue
                        args = func.get("arguments")
                        if isinstance(args, str) and args:
                            tool_arg_streams.setdefault((c_idx, tc_idx), []).append(
                                (ev_idx, c_pos, tc_pos, args)
                            )

        matched_rules: list[str] = []
        redacted_fields: list[str] = []
        total_count = 0
        any_changed = False

        def _note(rules: Iterable[str], fpath: str, count: int) -> None:
            nonlocal total_count, any_changed
            if count <= 0:
                return
            any_changed = True
            total_count += count
            for rname in rules:
                if rname not in matched_rules:
                    matched_rules.append(rname)
            if fpath not in redacted_fields:
                redacted_fields.append(fpath)

        # 1. Scrub reassembled streaming delta.content across events.
        for c_idx, entries in content_streams.items():
            frags = [item[2] for item in entries]
            rules_hit: list[str] = []
            hits = 0
            for rule in self._compiled:
                frags, count = _apply_rule_to_fragments(frags, rule)
                if count > 0:
                    hits += count
                    rules_hit.append(rule.name)
            if hits > 0:
                _note(rules_hit, f"$.choices[{c_idx}].delta.content", hits)
                for (ev_idx, c_pos, _), new_text in zip(entries, frags, strict=True):
                    payload = parsed_entries[ev_idx][2]
                    payload["choices"][c_pos]["delta"]["content"] = new_text

        # 2. Scrub reassembled streaming tool_calls[].function.arguments across events.
        for (c_idx, tc_idx), entries in tool_arg_streams.items():
            frags = [item[3] for item in entries]
            rules_hit = []
            hits = 0
            for rule in self._compiled:
                frags, count = _apply_rule_to_fragments(
                    frags, rule, json_string_escape=True
                )
                if count > 0:
                    hits += count
                    rules_hit.append(rule.name)
            if hits > 0:
                _note(
                    rules_hit,
                    f"$.choices[{c_idx}].delta.tool_calls[{tc_idx}].function.arguments",
                    hits,
                )
                for (ev_idx, c_pos, tc_pos, _), new_args in zip(entries, frags, strict=True):
                    payload = parsed_entries[ev_idx][2]
                    payload["choices"][c_pos]["delta"]["tool_calls"][tc_pos]["function"][
                        "arguments"
                    ] = new_args

        # 3. Scrub any remaining JSON fields or non-JSON SSE events individually.
        rebuilt_events: list[tuple[float, SSEEvent]] = []
        for ev_idx, (offset_ms, event, payload, is_json) in enumerate(parsed_entries):
            if event.is_done:
                rebuilt_events.append((offset_ms, event))
                continue

            if is_json:
                res = self.redact_json_value(payload, _parse_nested_json=False)
                if res.redacted:
                    _note(res.matched_rules, f"$.chunks[{ev_idx}]", res.replacement_count)
                    for fpath in res.redacted_fields:
                        if fpath not in redacted_fields:
                            redacted_fields.append(fpath)
                    rebuilt_events.append(
                        (
                            offset_ms,
                            SSEEvent.from_json(
                                res.value,
                                event=event.event,
                                id=event.id,
                                retry=event.retry,
                            ),
                        )
                    )
                else:
                    rebuilt_events.append(
                        (
                            offset_ms,
                            SSEEvent.from_json(
                                payload,
                                event=event.event,
                                id=event.id,
                                retry=event.retry,
                            ),
                        )
                    )
                continue

            res = self.redact_text(event.data, field_path=f"$.chunks[{ev_idx}].data")
            if res.redacted:
                _note(
                    res.matched_rules,
                    f"$.chunks[{ev_idx}].data",
                    res.replacement_count,
                )
                rebuilt_events.append(
                    (
                        offset_ms,
                        SSEEvent(
                            data=str(res.value),
                            event=event.event,
                            id=event.id,
                            retry=event.retry,
                        ),
                    )
                )
            else:
                rebuilt_events.append((offset_ms, event))

        if not any_changed:
            return RedactionResult(value=original_chunks, redacted=False)

        scrubbed_chunks = tuple(
            CassetteChunk(
                index=idx,
                offset_ms=offset_ms,
                raw_sse=encode_sse_event(ev),
            )
            for idx, (offset_ms, ev) in enumerate(rebuilt_events)
        )
        return RedactionResult(
            value=scrubbed_chunks,
            redacted=True,
            matched_rules=tuple(matched_rules),
            redacted_fields=tuple(redacted_fields),
            replacement_count=total_count,
        )

    def redact_cassette_record(
        self, record: CassetteRecord
    ) -> tuple[CassetteRecord, RedactionResult]:
        """Scrub request JSON, headers, metadata, and body/chunks of a CassetteRecord."""
        matched_rules: list[str] = []
        redacted_fields: list[str] = []
        total_count = 0

        def _merge(res: RedactionResult) -> None:
            nonlocal total_count
            if not res.redacted:
                return
            total_count += res.replacement_count
            for rname in res.matched_rules:
                if rname not in matched_rules:
                    matched_rules.append(rname)
            for fpath in res.redacted_fields:
                if fpath not in redacted_fields:
                    redacted_fields.append(fpath)

        new_request_json = record.request_json
        if record.request_json:
            try:
                req_obj = json.loads(record.request_json)
            except json.JSONDecodeError:
                req_res = self.redact_text(record.request_json, field_path="$.request")
                _merge(req_res)
                new_request_json = str(req_res.value)
            else:
                req_res = self.redact_json_value(req_obj)
                _merge(req_res)
                if req_res.redacted:
                    new_request_json = json.dumps(
                        req_res.value,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                        allow_nan=False,
                    )

        hdr_res = self.redact_headers(record.headers)
        _merge(hdr_res)

        meta_res = self.redact_json_value(record.metadata, field_path="$.metadata")
        _merge(meta_res)

        new_body = record.body
        new_chunks = record.chunks
        if record.is_stream:
            chunk_res = self.redact_sse_chunks(record.chunks)
            _merge(chunk_res)
            new_chunks = chunk_res.value
        else:
            body_res = self.redact_body(record.body, content_type=record.content_type)
            _merge(body_res)
            new_body = body_res.value

        scrubbed_record = replace(
            record,
            request_json=new_request_json,
            headers=hdr_res.value,
            body=new_body,
            chunks=new_chunks,
            metadata=meta_res.value,
        )
        return scrubbed_record, RedactionResult(
            value=scrubbed_record,
            redacted=total_count > 0,
            matched_rules=tuple(matched_rules),
            redacted_fields=tuple(redacted_fields),
            replacement_count=total_count,
        )


def _decode_path_obfuscations(raw_path: str) -> str:
    decoded = raw_path
    for _ in range(3):
        nxt = unquote(decoded)
        if nxt == decoded:
            break
        decoded = nxt
    return decoded.replace("\\", "/")


def _extract_file_uri_path(raw_value: str) -> str | None:
    if not raw_value.lower().startswith("file://"):
        return None
    parsed = urlsplit(raw_value)
    return unquote(parsed.path or "/")


def _normalize_posix_prefix(prefix: str) -> str:
    cleaned = prefix.strip().replace("\\", "/")
    if not cleaned:
        return ""
    norm = posixpath.normpath(cleaned)
    if cleaned.startswith("//") and not cleaned.startswith("///"):
        norm = "/" + norm.lstrip("/")
    return norm


def _path_matches_prefix(norm_path: str, norm_prefix: str) -> bool:
    if norm_prefix == "/":
        return norm_path.startswith("/")
    if norm_prefix == ".":
        return not norm_path.startswith("/") and norm_path != ".." and not norm_path.startswith("../")
    if norm_path == norm_prefix:
        return True
    base = norm_prefix.rstrip("/")
    return norm_path.startswith(base + "/")


def _check_symlink_escape(raw_path: str, allowed_prefixes: Sequence[str]) -> bool:
    """Return True if an existing path/symlink resolves outside all allowed prefixes."""
    if not allowed_prefixes:
        return False
    try:
        candidate = Path(raw_path).resolve(strict=False)
    except (OSError, RuntimeError):
        return False

    for prefix in allowed_prefixes:
        try:
            resolved_prefix = Path(prefix).resolve(strict=False)
        except (OSError, RuntimeError):
            continue
        if candidate == resolved_prefix or resolved_prefix in candidate.parents:
            return False
    return True


def validate_path_value(
    raw_path: str,
    rule: PathRule,
    *,
    json_path: str = "$",
    tool_name: str | None = None,
    check_symlinks: bool = True,
) -> PolicyDecision:
    """Validate a filesystem path string against :class:`PathRule`."""
    prefix_ctx = f"tool '{tool_name}' " if tool_name else ""
    if not isinstance(raw_path, str):
        return PolicyDecision(
            allowed=False,
            action=PolicyAction.DENY,
            reason=f"Invalid path type at {json_path} for {prefix_ctx}arguments",
            rule="path_rules.invalid_type",
        )

    if "\x00" in raw_path or "\n" in raw_path or "\r" in raw_path:
        return PolicyDecision(
            allowed=False,
            action=PolicyAction.DENY,
            reason=f"Path contains forbidden control/null bytes at {json_path}",
            rule="path_rules.deny_traversal",
        )

    file_uri_path = _extract_file_uri_path(raw_path.strip())
    candidate = file_uri_path if file_uri_path is not None else raw_path.strip()
    if not candidate:
        return PolicyDecision(
            allowed=False,
            action=PolicyAction.DENY,
            reason=f"Empty filesystem path at {json_path} for {prefix_ctx}is not allowed",
            rule="path_rules.allowed_prefixes" if rule.allowed_prefixes else "path_rules.empty",
        )

    unquoted = _decode_path_obfuscations(candidate)
    segments = [seg for seg in unquoted.split("/") if seg != ""]
    if rule.deny_traversal and ".." in segments:
        return PolicyDecision(
            allowed=False,
            action=PolicyAction.DENY,
            reason=(
                f"Path traversal ('..') blocked for {prefix_ctx}at {json_path}: "
                f"{raw_path!r}"
            ),
            rule="path_rules.deny_traversal",
        )

    norm_path = posixpath.normpath(unquoted)
    if unquoted.startswith("//") and not unquoted.startswith("///"):
        norm_path = "/" + norm_path.lstrip("/")

    if rule.allowed_prefixes:
        norm_prefixes = [
            np for p in rule.allowed_prefixes if (np := _normalize_posix_prefix(p))
        ]
        if not any(_path_matches_prefix(norm_path, np) for np in norm_prefixes):
            return PolicyDecision(
                allowed=False,
                action=PolicyAction.DENY,
                reason=(
                    f"Path {raw_path!r} at {json_path} is outside allowed prefixes "
                    f"{list(rule.allowed_prefixes)}"
                ),
                rule="path_rules.allowed_prefixes",
            )

        if check_symlinks and _check_symlink_escape(norm_path, norm_prefixes):
            return PolicyDecision(
                allowed=False,
                action=PolicyAction.DENY,
                reason=(
                    f"Resolved path for {raw_path!r} at {json_path} escapes allowed prefixes"
                ),
                rule="path_rules.symlink_escape",
            )

    return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)


def _domain_matches(host: str, port: int | None, pattern: str) -> bool:
    pat = pattern.strip().lower().rstrip(".")
    if not pat:
        return False

    pat_port: int | None = None
    if pat.startswith("[") and "]:" in pat:
        host_part, port_part = pat[1:].split("]:", 1)
        if port_part.isdigit():
            pat = host_part
            pat_port = int(port_part)
    elif pat.count(":") == 1:
        host_part, port_part = pat.split(":", 1)
        if port_part.isdigit():
            pat = host_part
            pat_port = int(port_part)

    if pat_port is not None and port != pat_port:
        return False

    if pat.startswith("*."):
        suffix = pat[1:]  # '.example.com'
        return len(host) > len(suffix) and host.endswith(suffix)
    return host == pat


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    cleaned = host.split("%", 1)[0]
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        pass
    if _NUMERIC_IPV4_RE.match(cleaned):
        try:
            packed = socket.inet_aton(cleaned)
            return ipaddress.IPv4Address(packed)
        except OSError:
            return None
    return None


def _is_private_or_local_host(host: str) -> bool:
    if host == "localhost" or host.endswith(".localhost"):
        return True
    if host in ("metadata.google.internal", "metadata.goog"):
        return True
    ip_obj = _parse_ip_literal(host)
    if ip_obj is None:
        return False
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _extract_egress_target(raw_target: str) -> tuple[str | None, str, int | None, str | None]:
    """Return ``(scheme, normalized_host, port, error_reason)`` for a URL or domain."""
    cleaned = raw_target.strip()
    if not cleaned:
        return None, "", None, "Empty egress target"
    if any(ch in cleaned for ch in ("\x00", "\n", "\r")):
        return None, "", None, "Egress target contains control bytes"

    if "://" in cleaned:
        parsed = urlsplit(cleaned)
        scheme = parsed.scheme.lower()
        if "\\" in parsed.netloc:
            return scheme, "", None, f"Invalid backslash in URL authority {raw_target!r}"
        if scheme not in ("http", "https"):
            return scheme, "", None, f"URL scheme '{scheme}' is not permitted for egress"
        host = parsed.hostname
        if not host:
            return scheme, "", None, f"Missing hostname in URL {raw_target!r}"
        try:
            port = parsed.port
        except ValueError as exc:
            return scheme, "", None, f"Invalid port in URL {raw_target!r}: {exc}"
        return scheme, host.lower().rstrip("."), port, None

    if "\\" in cleaned:
        return None, "", None, f"Invalid backslash in host {raw_target!r}"
    parsed = urlsplit(f"http://{cleaned}")
    host = parsed.hostname
    if not host:
        return None, "", None, f"Invalid domain or host {raw_target!r}"
    try:
        port = parsed.port
    except ValueError as exc:
        return None, "", None, f"Invalid port in host {raw_target!r}: {exc}"
    return None, host.lower().rstrip("."), port, None


def validate_egress_value(
    raw_target: str,
    rule: EgressRule,
    *,
    json_path: str = "$",
    tool_name: str | None = None,
    default_allow_egress: bool = True,
) -> PolicyDecision:
    """Validate an outbound URL or domain/host string against :class:`EgressRule`."""
    prefix_ctx = f"tool '{tool_name}' " if tool_name else ""
    if not isinstance(raw_target, str):
        return PolicyDecision(
            allowed=False,
            action=PolicyAction.DENY,
            reason=f"Invalid egress target type at {json_path}",
            rule="egress_rules.invalid_type",
        )

    scheme, host, port, err = _extract_egress_target(raw_target)
    if err is not None:
        rule_name = "egress_rules.scheme" if scheme and scheme not in ("http", "https") else "egress_rules.invalid_target"
        return PolicyDecision(
            allowed=False,
            action=PolicyAction.DENY,
            reason=f"{err} at {json_path} for {prefix_ctx}egress",
            rule=rule_name,
        )

    if any(_domain_matches(host, port, pat) for pat in rule.blocked_domains):
        return PolicyDecision(
            allowed=False,
            action=PolicyAction.DENY,
            reason=f"Egress host '{host}' at {json_path} is explicitly blocked",
            rule="egress_rules.blocked_domains",
        )

    if not rule.allow_private_ips and _is_private_or_local_host(host):
        return PolicyDecision(
            allowed=False,
            action=PolicyAction.DENY,
            reason=(
                f"Private/local egress host '{host}' at {json_path} is blocked "
                f"(allow_private_ips=False)"
            ),
            rule="egress_rules.allow_private_ips",
        )

    if rule.allowed_domains:
        if not any(_domain_matches(host, port, pat) for pat in rule.allowed_domains):
            return PolicyDecision(
                allowed=False,
                action=PolicyAction.DENY,
                reason=(
                    f"Egress domain '{host}' at {json_path} is not in allowed_domains "
                    f"{list(rule.allowed_domains)}"
                ),
                rule="egress_rules.allowed_domains",
            )
    elif not default_allow_egress:
        return PolicyDecision(
            allowed=False,
            action=PolicyAction.DENY,
            reason=f"Egress domain '{host}' denied because allowed_domains is empty",
            rule="egress_rules.allowed_domains",
        )

    return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)


class BudgetCircuitBreaker:
    """Thread-safe per-session token, tool-call, and payload budget circuit breaker."""

    def __init__(self, policy: BudgetPolicy) -> None:
        self._policy = policy
        self._lock = threading.RLock()
        self._sessions: dict[str, _MutableSessionState] = {}

    @property
    def policy(self) -> BudgetPolicy:
        """Underlying :class:`BudgetPolicy` enforced by this breaker."""
        return self._policy

    def _get_or_create(self, session_id: str) -> _MutableSessionState:
        state = self._sessions.get(session_id)
        if state is None:
            state = _MutableSessionState()
            self._sessions[session_id] = state
        return state

    def get_state(self, session_id: str = "default") -> SessionBudgetState:
        """Return an immutable snapshot of ``session_id`` usage and circuit state."""
        with self._lock:
            state = self._sessions.get(session_id)
            return state.snapshot(session_id) if state is not None else SessionBudgetState(session_id=session_id)

    def list_sessions(self) -> dict[str, SessionBudgetState]:
        """Return snapshots for all tracked sessions."""
        with self._lock:
            return {
                sid: state.snapshot(sid) for sid, state in self._sessions.items()
            }

    def reset_session(self, session_id: str | None = None) -> None:
        """Reset token/tool counters and close the circuit for one or all sessions."""
        with self._lock:
            if session_id is None:
                self._sessions.clear()
            else:
                self._sessions.pop(session_id, None)

    def check_payload_bytes(self, payload_bytes: int, *, context: str = "request") -> PolicyDecision:
        """Check whether ``payload_bytes`` satisfies ``max_payload_bytes``."""
        limit = self._policy.max_payload_bytes
        if limit is not None and payload_bytes > limit:
            return PolicyDecision(
                allowed=False,
                action=PolicyAction.DENY,
                reason=(
                    f"{context.capitalize()} payload size {payload_bytes} bytes "
                    f"exceeds max_payload_bytes={limit}"
                ),
                rule="budget.max_payload_bytes",
            )
        return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

    def check_request(
        self, session_id: str = "default", *, payload_bytes: int | None = None
    ) -> PolicyDecision:
        """Evaluate pre-dispatch request budget and open-circuit state."""
        if payload_bytes is not None:
            size_decision = self.check_payload_bytes(payload_bytes, context="request")
            if not size_decision.allowed:
                return size_decision

        with self._lock:
            state = self._get_or_create(session_id)
            if state.circuit_open:
                return PolicyDecision(
                    allowed=False,
                    action=PolicyAction.TRIP_CIRCUIT,
                    reason=(
                        state.tripped_reason
                        or f"Session '{session_id}' budget circuit breaker is open"
                    ),
                    rule=state.tripped_rule or "budget.circuit_open",
                )

            breach = self._find_exhausted_token_limit(state)
            if breach is not None:
                rule_name, reason = breach
                state.circuit_open = True
                state.tripped_rule = rule_name
                state.tripped_reason = reason
                return PolicyDecision(
                    allowed=False,
                    action=PolicyAction.TRIP_CIRCUIT,
                    reason=reason,
                    rule=rule_name,
                )

        return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

    def check_tool_call(
        self,
        session_id: str = "default",
        *,
        additional_calls: int = 1,
        payload_bytes: int | None = None,
    ) -> PolicyDecision:
        """Evaluate whether invoking ``additional_calls`` more tool calls stays within budget."""
        if payload_bytes is not None:
            size_decision = self.check_payload_bytes(
                payload_bytes, context="tool argument"
            )
            if not size_decision.allowed:
                return size_decision

        with self._lock:
            state = self._get_or_create(session_id)
            if state.circuit_open:
                return PolicyDecision(
                    allowed=False,
                    action=PolicyAction.TRIP_CIRCUIT,
                    reason=(
                        state.tripped_reason
                        or f"Session '{session_id}' budget circuit breaker is open"
                    ),
                    rule=state.tripped_rule or "budget.circuit_open",
                )
            limit = self._policy.max_tool_calls
            if limit is not None and state.tool_calls + additional_calls > limit:
                reason = (
                    f"Session '{session_id}' tool calls ({state.tool_calls + additional_calls}) "
                    f"exceed max_tool_calls={limit}"
                )
                state.circuit_open = True
                state.tripped_rule = "budget.max_tool_calls"
                state.tripped_reason = reason
                return PolicyDecision(
                    allowed=False,
                    action=PolicyAction.TRIP_CIRCUIT,
                    reason=reason,
                    rule="budget.max_tool_calls",
                )

        return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

    def record_usage(
        self,
        session_id: str = "default",
        *,
        usage: TokenUsage | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int | None = None,
        tool_calls: int = 0,
    ) -> PolicyDecision:
        """Record completed request usage and trip the circuit if any limit is breached."""
        if usage is not None:
            p_tokens = usage.prompt_tokens
            c_tokens = usage.completion_tokens
            t_tokens = usage.total_tokens
        else:
            p_tokens = max(0, prompt_tokens)
            c_tokens = max(0, completion_tokens)
            t_tokens = p_tokens + c_tokens if total_tokens is None else max(0, total_tokens)

        with self._lock:
            state = self._get_or_create(session_id)
            state.prompt_tokens += p_tokens
            state.completion_tokens += c_tokens
            state.total_tokens += t_tokens
            state.tool_calls += max(0, tool_calls)
            state.request_count += 1

            breach = self._find_over_budget_limit(state)
            if breach is not None:
                rule_name, reason = breach
                state.circuit_open = True
                state.tripped_rule = rule_name
                state.tripped_reason = reason
                return PolicyDecision(
                    allowed=False,
                    action=PolicyAction.TRIP_CIRCUIT,
                    reason=reason,
                    rule=rule_name,
                )

            exhausted = self._find_exhausted_token_limit(state)
            if exhausted is not None:
                rule_name, reason = exhausted
                state.circuit_open = True
                state.tripped_rule = rule_name
                state.tripped_reason = reason

        return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

    def _find_exhausted_token_limit(
        self, state: _MutableSessionState
    ) -> tuple[str, str] | None:
        if (
            self._policy.max_total_tokens is not None
            and state.total_tokens >= self._policy.max_total_tokens
        ):
            return (
                "budget.max_total_tokens",
                (
                    f"Session total_tokens ({state.total_tokens}) reached/exceeded "
                    f"max_total_tokens={self._policy.max_total_tokens}"
                ),
            )
        if (
            self._policy.max_prompt_tokens is not None
            and state.prompt_tokens >= self._policy.max_prompt_tokens
        ):
            return (
                "budget.max_prompt_tokens",
                (
                    f"Session prompt_tokens ({state.prompt_tokens}) reached/exceeded "
                    f"max_prompt_tokens={self._policy.max_prompt_tokens}"
                ),
            )
        if (
            self._policy.max_completion_tokens is not None
            and state.completion_tokens >= self._policy.max_completion_tokens
        ):
            return (
                "budget.max_completion_tokens",
                (
                    f"Session completion_tokens ({state.completion_tokens}) reached/exceeded "
                    f"max_completion_tokens={self._policy.max_completion_tokens}"
                ),
            )
        return None

    def _find_over_budget_limit(
        self, state: _MutableSessionState
    ) -> tuple[str, str] | None:
        if (
            self._policy.max_total_tokens is not None
            and state.total_tokens > self._policy.max_total_tokens
        ):
            return (
                "budget.max_total_tokens",
                (
                    f"Session total_tokens ({state.total_tokens}) exceeded "
                    f"max_total_tokens={self._policy.max_total_tokens}"
                ),
            )
        if (
            self._policy.max_prompt_tokens is not None
            and state.prompt_tokens > self._policy.max_prompt_tokens
        ):
            return (
                "budget.max_prompt_tokens",
                (
                    f"Session prompt_tokens ({state.prompt_tokens}) exceeded "
                    f"max_prompt_tokens={self._policy.max_prompt_tokens}"
                ),
            )
        if (
            self._policy.max_completion_tokens is not None
            and state.completion_tokens > self._policy.max_completion_tokens
        ):
            return (
                "budget.max_completion_tokens",
                (
                    f"Session completion_tokens ({state.completion_tokens}) exceeded "
                    f"max_completion_tokens={self._policy.max_completion_tokens}"
                ),
            )
        if (
            self._policy.max_tool_calls is not None
            and state.tool_calls > self._policy.max_tool_calls
        ):
            return (
                "budget.max_tool_calls",
                (
                    f"Session tool_calls ({state.tool_calls}) exceeded "
                    f"max_tool_calls={self._policy.max_tool_calls}"
                ),
            )
        return None


def _matches_tool_pattern(tool_name: str, pattern: str) -> bool:
    if any(ch in pattern for ch in ("*", "?", "[")):
        return fnmatch.fnmatchcase(tool_name, pattern)
    return tool_name == pattern


def _estimate_prompt_tokens(request: ChatCompletionRequest | None) -> int:
    if request is None:
        return 1
    chars = 0
    for msg in request.messages:
        if isinstance(msg.content, str):
            chars += len(msg.content)
        elif isinstance(msg.content, list):
            for item in msg.content:
                if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                    chars += len(item["text"])
        for tc in msg.tool_calls:
            chars += len(tc.function.name or "") + len(tc.function.arguments)
    return max(1, chars // 4 + 4)


def _check_value_depth(value: Any, max_depth: int) -> tuple[int, str] | None:
    stack: list[tuple[Any, int, tuple[str | int, ...]]] = [(value, 0, ())]
    while stack:
        current, depth, path = stack.pop()
        if isinstance(current, Mapping):
            next_depth = depth + 1
            if next_depth > max_depth:
                return next_depth, format_json_path(path)
            for k, v in current.items():
                stack.append((v, next_depth, (*path, str(k))))
        elif isinstance(current, list):
            next_depth = depth + 1
            if next_depth > max_depth:
                return next_depth, format_json_path(path)
            for idx, item in enumerate(current):
                stack.append((item, next_depth, (*path, idx)))
    return None


@dataclass(slots=True)
class _StreamToolCallTracker:
    tool_name: str | None
    tool_call_id: str | None
    parser: IncrementalJSONParser
    name_checked: bool = False
    args_checked: bool = False
    arg_chars: int = 0


class PolicyFirewallSession:
    """Incremental streaming policy evaluator for one SSE chat completion."""

    def __init__(
        self,
        firewall: PolicyFirewall,
        *,
        session_id: str = "default",
        request: ChatCompletionRequest | None = None,
    ) -> None:
        self._firewall = firewall
        self._session_id = session_id
        self._request = request
        self._trackers: dict[tuple[int, int], _StreamToolCallTracker] = {}
        self._finished_choices: set[int] = set()
        self._content_chars: int = 0
        self._arg_chars: int = 0
        self._usage: TokenUsage | None = None
        self._blocking_decision: PolicyDecision | None = None
        self._finalized: bool = False
        self._final_decision: PolicyDecision | None = None

    @property
    def is_blocked(self) -> bool:
        return self._blocking_decision is not None

    @property
    def blocking_decision(self) -> PolicyDecision | None:
        return self._blocking_decision

    @property
    def tool_call_count(self) -> int:
        return len(self._trackers)

    def feed_sse_event(self, event: SSEEvent) -> PolicyDecision:
        """Evaluate one decoded :class:`SSEEvent` frame against capability & budget rules."""
        if self._blocking_decision is not None:
            return self._blocking_decision
        if event.is_done:
            return self.finish()

        try:
            payload = event.parse_json()
        except ValueError:
            return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

        if not isinstance(payload, Mapping):
            return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)
        if "choices" not in payload or "id" not in payload or "model" not in payload:
            return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)
        try:
            chunk = ChatCompletionChunk.from_dict(payload)
        except ValueError:
            return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

        return self.feed_chunk(chunk)

    def feed_chunk(
        self, chunk: ChatCompletionChunk | Mapping[str, Any]
    ) -> PolicyDecision:
        """Evaluate one :class:`ChatCompletionChunk` incrementally."""
        if self._blocking_decision is not None:
            return self._blocking_decision
        if self._finalized:
            raise RuntimeError("Cannot feed chunk after finish()")

        parsed_chunk = (
            chunk
            if isinstance(chunk, ChatCompletionChunk)
            else ChatCompletionChunk.from_dict(chunk)
        )
        if parsed_chunk.usage is not None:
            self._usage = parsed_chunk.usage

        for choice in parsed_chunk.choices:
            if choice.delta.content:
                self._content_chars += len(choice.delta.content)

            for tc in choice.delta.tool_calls:
                tc_idx = tc.index if tc.index is not None else 0
                key = (choice.index, tc_idx)
                tracker = self._trackers.get(key)
                if tracker is None:
                    # Check tool-call budget as soon as a new tool call starts.
                    budget_dec = self._firewall.budget_breaker.check_tool_call(
                        self._session_id,
                        additional_calls=len(self._trackers) + 1,
                    )
                    if not budget_dec.allowed:
                        self._blocking_decision = budget_dec
                        return budget_dec

                    tracker = _StreamToolCallTracker(
                        tool_name=tc.function.name,
                        tool_call_id=tc.id or None,
                        parser=IncrementalJSONParser(
                            max_depth=self._firewall.policy.max_json_depth,
                            max_bytes=self._firewall.policy.budget.max_payload_bytes,
                            tool_name=tc.function.name,
                            tool_call_id=tc.id or None,
                        ),
                    )
                    self._trackers[key] = tracker
                else:
                    if tc.function.name is not None:
                        tracker.tool_name = tc.function.name
                        tracker.parser.tool_name = tc.function.name
                    if tc.id:
                        tracker.tool_call_id = tc.id
                        tracker.parser.tool_call_id = tc.id

                if tracker.tool_name is not None and not tracker.name_checked:
                    name_dec = self._firewall.check_tool_name(tracker.tool_name)
                    tracker.name_checked = True
                    if not name_dec.allowed:
                        self._blocking_decision = name_dec
                        return name_dec

                if tc.function.arguments:
                    delta = tc.function.arguments
                    self._arg_chars += len(delta)
                    tracker.arg_chars += len(delta)
                    diag = tracker.parser.feed(delta)
                    if diag is not None:
                        if diag.code.value == "depth_overflow":
                            dec = PolicyDecision(
                                allowed=False,
                                action=PolicyAction.DENY,
                                reason=diag.message,
                                rule="max_json_depth",
                            )
                            self._blocking_decision = dec
                            return dec
                        if "byte limit" in diag.message:
                            dec = PolicyDecision(
                                allowed=False,
                                action=PolicyAction.DENY,
                                reason=diag.message,
                                rule="budget.max_payload_bytes",
                            )
                            self._blocking_decision = dec
                            return dec

                    if tracker.parser.is_complete and not tracker.args_checked:
                        dec = self._validate_tracker_arguments(tracker)
                        if not dec.allowed:
                            self._blocking_decision = dec
                            return dec

            if (
                choice.finish_reason is not None
                and choice.index not in self._finished_choices
            ):
                self._finished_choices.add(choice.index)
                for (c_idx, _), tracker in sorted(self._trackers.items()):
                    if c_idx == choice.index:
                        dec = self._finalize_tracker(tracker)
                        if not dec.allowed:
                            self._blocking_decision = dec
                            return dec

        return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

    def finish(self) -> PolicyDecision:
        """Finalize tool-call checks and commit token usage to the session budget."""
        if self._blocking_decision is not None:
            self._finalized = True
            return self._blocking_decision
        if self._finalized:
            assert self._final_decision is not None
            return self._final_decision

        self._finalized = True
        for _, tracker in sorted(self._trackers.items()):
            dec = self._finalize_tracker(tracker)
            if not dec.allowed:
                self._blocking_decision = dec
                self._final_decision = dec
                return dec

        usage = self._usage
        if usage is None:
            est_prompt = _estimate_prompt_tokens(self._request)
            total_out_chars = self._content_chars + self._arg_chars
            est_completion = max(1, total_out_chars // 4) if total_out_chars > 0 else 0
            usage = TokenUsage(
                prompt_tokens=est_prompt,
                completion_tokens=est_completion,
                total_tokens=est_prompt + est_completion,
            )

        budget_dec = self._firewall.budget_breaker.record_usage(
            self._session_id,
            usage=usage,
            tool_calls=len(self._trackers),
        )
        self._final_decision = budget_dec
        return budget_dec

    def _validate_tracker_arguments(
        self, tracker: _StreamToolCallTracker
    ) -> PolicyDecision:
        tracker.args_checked = True
        if tracker.tool_name is None:
            return self._firewall.check_tool_name("")
        return self._firewall.evaluate_parsed_arguments(
            tracker.tool_name,
            tracker.parser.parsed_value,
            depth_already_checked=True,
        )

    def _finalize_tracker(self, tracker: _StreamToolCallTracker) -> PolicyDecision:
        if not tracker.name_checked:
            name_dec = self._firewall.check_tool_name(tracker.tool_name or "")
            tracker.name_checked = True
            if not name_dec.allowed:
                return name_dec
        if tracker.args_checked:
            return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

        raw = tracker.parser.raw_arguments
        if not raw.strip():
            tracker.args_checked = True
            return self._firewall.evaluate_parsed_arguments(
                tracker.tool_name or "", {}, depth_already_checked=True
            )

        if tracker.parser.is_complete:
            return self._validate_tracker_arguments(tracker)

        # If JSON was incomplete/malformed, still allow SchemaGuard or raw JSON check.
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)
        tracker.args_checked = True
        return self._firewall.evaluate_parsed_arguments(
            tracker.tool_name or "", parsed, depth_already_checked=False
        )


class PolicyFirewall:
    """Enforces capability sandboxing, secret redaction, and session budget circuit breaking."""

    def __init__(
        self,
        policy: CapabilityPolicy | None = None,
        *,
        config: PolicyFirewallConfig | None = None,
    ) -> None:
        self.policy = policy or CapabilityPolicy()
        self.config = config or PolicyFirewallConfig()
        self.redactor = SecretRedactor.from_policy(
            self.policy, include_defaults=self.config.include_default_redactions
        )
        self.budget_breaker = BudgetCircuitBreaker(self.policy.budget)
        self._extra_path_keys = frozenset(k.lower() for k in self.config.path_keys)
        self._extra_url_keys = frozenset(k.lower() for k in self.config.url_keys)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        config: PolicyFirewallConfig | None = None,
    ) -> PolicyFirewall:
        """Construct a :class:`PolicyFirewall` from a manifest dictionary."""
        return cls(load_policy_dict(data), config=config)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        config: PolicyFirewallConfig | None = None,
    ) -> PolicyFirewall:
        """Load a YAML or JSON capability manifest file into a :class:`PolicyFirewall`."""
        return cls(load_policy_file(path), config=config)

    def check_tool_name(self, tool_name: str) -> PolicyDecision:
        """Enforce ``denied_tools`` and ``allowed_tools`` for a tool function name."""
        if not isinstance(tool_name, str) or not tool_name.strip():
            return PolicyDecision(
                allowed=False,
                action=PolicyAction.DENY,
                reason="Tool call is missing a function name",
                rule="tool_policy.missing_name",
            )

        if any(_matches_tool_pattern(tool_name, pat) for pat in self.policy.denied_tools):
            return PolicyDecision(
                allowed=False,
                action=PolicyAction.DENY,
                reason=f"Tool '{tool_name}' is denied by capability policy",
                rule="denied_tools",
            )

        if self.policy.allowed_tools:
            if not any(
                _matches_tool_pattern(tool_name, pat)
                for pat in self.policy.allowed_tools
            ):
                return PolicyDecision(
                    allowed=False,
                    action=PolicyAction.DENY,
                    reason=(
                        f"Tool '{tool_name}' is not in allowed_tools "
                        f"{list(self.policy.allowed_tools)}"
                    ),
                    rule="allowed_tools",
                )
        elif not self.config.default_allow_tools:
            return PolicyDecision(
                allowed=False,
                action=PolicyAction.DENY,
                reason=f"Tool '{tool_name}' denied because allowed_tools is empty",
                rule="allowed_tools",
            )

        return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

    def evaluate_request(
        self,
        request: ChatCompletionRequest | Mapping[str, Any],
        *,
        raw_bytes_len: int | None = None,
        session_id: str = "default",
    ) -> PolicyDecision:
        """Evaluate pre-upstream request payload size, budget circuit, and tool_choice."""
        req = (
            request
            if isinstance(request, ChatCompletionRequest)
            else ChatCompletionRequest.from_dict(request)
        )
        payload_size = (
            raw_bytes_len
            if raw_bytes_len is not None
            else len(
                json.dumps(req.to_dict(), separators=(",", ":"), ensure_ascii=False).encode(
                    "utf-8"
                )
            )
        )
        budget_decision = self.budget_breaker.check_request(
            session_id, payload_bytes=payload_size
        )
        if not budget_decision.allowed:
            return budget_decision

        if isinstance(req.tool_choice, Mapping):
            func = req.tool_choice.get("function")
            forced_name = func.get("name") if isinstance(func, Mapping) else None
            if isinstance(forced_name, str):
                name_dec = self.check_tool_name(forced_name)
                if not name_dec.allowed:
                    return name_dec

        if self.config.strict_tool_declarations:
            for tool in req.tools:
                name_dec = self.check_tool_name(tool.function.name)
                if not name_dec.allowed:
                    return name_dec

        return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

    def evaluate_tool_call(
        self,
        tool_call: ToolCall | Mapping[str, Any],
        *,
        session_id: str | None = None,
        check_budget: bool = False,
    ) -> PolicyDecision:
        """Evaluate a complete :class:`ToolCall` against tool, path, egress, depth, and byte rules."""
        tc = (
            tool_call
            if isinstance(tool_call, ToolCall)
            else ToolCall.from_dict(tool_call)
        )
        name_dec = self.check_tool_name(tc.function.name or "")
        if not name_dec.allowed:
            return name_dec

        raw_args = tc.function.arguments
        arg_bytes = len(raw_args.encode("utf-8"))
        if check_budget and session_id is not None:
            budget_dec = self.budget_breaker.check_tool_call(
                session_id, additional_calls=1, payload_bytes=arg_bytes
            )
            if not budget_dec.allowed:
                return budget_dec
        else:
            size_dec = self.budget_breaker.check_payload_bytes(
                arg_bytes, context="tool argument"
            )
            if not size_dec.allowed:
                return size_dec

        if not raw_args.strip():
            return self.evaluate_parsed_arguments(
                tc.function.name or "", {}, depth_already_checked=True
            )

        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            return PolicyDecision(
                allowed=False,
                action=PolicyAction.DENY,
                reason=f"Tool '{tc.function.name}' has invalid JSON arguments: {exc}",
                rule="tool_arguments.invalid_json",
            )

        return self.evaluate_parsed_arguments(
            tc.function.name or "", parsed, depth_already_checked=False
        )

    def evaluate_parsed_arguments(
        self,
        tool_name: str,
        parsed: Any,
        *,
        depth_already_checked: bool = False,
    ) -> PolicyDecision:
        """Evaluate parsed tool-call arguments for depth overflow, path rules, and egress rules."""
        name_dec = self.check_tool_name(tool_name)
        if not name_dec.allowed:
            return name_dec

        if not depth_already_checked:
            overflow = _check_value_depth(parsed, self.policy.max_json_depth)
            if overflow is not None:
                depth_seen, overflow_path = overflow
                return PolicyDecision(
                    allowed=False,
                    action=PolicyAction.DENY,
                    reason=(
                        f"JSON nesting depth {depth_seen} at {overflow_path} exceeds "
                        f"max_json_depth={self.policy.max_json_depth}"
                    ),
                    rule="max_json_depth",
                )

        return self._scan_argument_tree(
            parsed, tool_name=tool_name, path_parts=()
        )

    def evaluate_response(
        self,
        response: ChatCompletionResponse | Mapping[str, Any],
        *,
        request: ChatCompletionRequest | Mapping[str, Any] | None = None,
        session_id: str = "default",
        commit_budget: bool = True,
    ) -> PolicyDecision:
        """Evaluate all tool calls in a non-streaming completion and meter session budget."""
        resp = (
            response
            if isinstance(response, ChatCompletionResponse)
            else ChatCompletionResponse.from_dict(response)
        )
        req_obj = (
            request
            if request is None or isinstance(request, ChatCompletionRequest)
            else ChatCompletionRequest.from_dict(request)
        )

        tool_calls: list[ToolCall] = []
        for choice in resp.choices:
            if choice.message is not None:
                tool_calls.extend(choice.message.tool_calls)

        for idx, tc in enumerate(tool_calls):
            if commit_budget:
                budget_dec = self.budget_breaker.check_tool_call(
                    session_id, additional_calls=idx + 1
                )
                if not budget_dec.allowed:
                    return budget_dec
            tc_dec = self.evaluate_tool_call(tc)
            if not tc_dec.allowed:
                return tc_dec

        if commit_budget:
            usage = resp.usage
            if usage is None:
                est_prompt = _estimate_prompt_tokens(req_obj)
                out_chars = sum(
                    len(c.message.content)
                    for c in resp.choices
                    if c.message is not None and isinstance(c.message.content, str)
                ) + sum(len(tc.function.arguments) for tc in tool_calls)
                est_completion = max(1, out_chars // 4) if out_chars > 0 else 0
                usage = TokenUsage(
                    prompt_tokens=est_prompt,
                    completion_tokens=est_completion,
                    total_tokens=est_prompt + est_completion,
                )
            self.budget_breaker.record_usage(
                session_id, usage=usage, tool_calls=len(tool_calls)
            )

        return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

    def new_session(
        self,
        session_id: str = "default",
        *,
        request: ChatCompletionRequest | Mapping[str, Any] | None = None,
    ) -> PolicyFirewallSession:
        """Create an incremental streaming policy evaluator for one SSE response."""
        req_obj = (
            request
            if request is None or isinstance(request, ChatCompletionRequest)
            else ChatCompletionRequest.from_dict(request)
        )
        return PolicyFirewallSession(self, session_id=session_id, request=req_obj)

    def session_state(self, session_id: str = "default") -> SessionBudgetState:
        """Return the current :class:`SessionBudgetState` for ``session_id``."""
        return self.budget_breaker.get_state(session_id)

    def reset_session(self, session_id: str | None = None) -> None:
        """Reset budget counters and circuit state for one or all sessions."""
        self.budget_breaker.reset_session(session_id)

    def redact_text(self, text: str, *, field_path: str = "$") -> RedactionResult:
        return self.redactor.redact_text(text, field_path=field_path)

    def redact_request_payload(
        self, payload: ChatCompletionRequest | Mapping[str, Any]
    ) -> RedactionResult:
        return self.redactor.redact_request_payload(payload)

    def redact_headers(
        self, headers: Mapping[str, str] | Sequence[tuple[str, str]]
    ) -> RedactionResult:
        return self.redactor.redact_headers(headers)

    def redact_body(self, body: bytes, *, content_type: str = "") -> RedactionResult:
        return self.redactor.redact_body(body, content_type=content_type)

    def redact_sse_chunks(self, chunks: Sequence[CassetteChunk]) -> RedactionResult:
        return self.redactor.redact_sse_chunks(chunks)

    def redact_cassette_record(
        self, record: CassetteRecord
    ) -> tuple[CassetteRecord, RedactionResult]:
        return self.redactor.redact_cassette_record(record)

    def _is_path_key(self, key: str | None) -> bool:
        if key is None:
            return False
        low = key.lower()
        return (
            low in _DEFAULT_PATH_EXACT_KEYS
            or low in self._extra_path_keys
            or low.endswith(_DEFAULT_PATH_SUFFIXES)
        )

    def _is_url_key(self, key: str | None) -> bool:
        if key is None:
            return False
        low = key.lower()
        return (
            low in _DEFAULT_URL_EXACT_KEYS
            or low in self._extra_url_keys
            or low.endswith(_DEFAULT_URL_SUFFIXES)
        )

    def _scan_argument_tree(
        self,
        node: Any,
        *,
        tool_name: str,
        path_parts: tuple[str | int, ...],
        active_key: str | None = None,
    ) -> PolicyDecision:
        if isinstance(node, str):
            json_path = format_json_path(path_parts)
            stripped = node.strip()
            is_standalone_url = bool(_STANDALONE_URL_RE.match(stripped))
            is_file_uri = stripped.lower().startswith("file://")

            if is_file_uri:
                path_dec = validate_path_value(
                    stripped,
                    self.policy.path_rules,
                    json_path=json_path,
                    tool_name=tool_name,
                    check_symlinks=self.config.check_symlinks,
                )
                if not path_dec.allowed:
                    return path_dec

            if self._is_url_key(active_key) or is_standalone_url:
                egress_dec = validate_egress_value(
                    stripped,
                    self.policy.egress_rules,
                    json_path=json_path,
                    tool_name=tool_name,
                    default_allow_egress=self.config.default_allow_egress,
                )
                if not egress_dec.allowed:
                    return egress_dec
                return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

            if self._is_path_key(active_key):
                path_dec = validate_path_value(
                    node,
                    self.policy.path_rules,
                    json_path=json_path,
                    tool_name=tool_name,
                    check_symlinks=self.config.check_symlinks,
                )
                if not path_dec.allowed:
                    return path_dec

            return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

        if isinstance(node, Mapping):
            for key, val in node.items():
                key_str = str(key)
                dec = self._scan_argument_tree(
                    val,
                    tool_name=tool_name,
                    path_parts=(*path_parts, key_str),
                    active_key=key_str,
                )
                if not dec.allowed:
                    return dec
            return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

        if isinstance(node, list):
            for idx, item in enumerate(node):
                dec = self._scan_argument_tree(
                    item,
                    tool_name=tool_name,
                    path_parts=(*path_parts, idx),
                    active_key=active_key,
                )
                if not dec.allowed:
                    return dec
            return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)

        return PolicyDecision(allowed=True, action=PolicyAction.ALLOW)
