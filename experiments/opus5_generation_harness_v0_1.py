#!/usr/bin/env python3
"""Exact Claude Code transport for the Opus-5 generation replacement.

This module is deliberately limited to transport.  It does not construct or
change a research prompt, interpret an auditor answer, score a result, or read
credentials.  The caller supplies the exact prompt and validates ``result_text``
against its existing research contract.

Live invocations use the local Claude Code login state, one fresh empty working
directory, no tools, no MCP servers, no settings/plugins/skills, no persistent
session, no fallback flag, and no harness timeout.  The JSON envelope must bind
the primary generation to ``claude-opus-5``.  Claude Code may also report its
allowlisted Haiku helper in ``modelUsage``; every observed ID is retained, while
another Opus generation (including ``claude-opus-4-8``) fails closed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


MODEL_ID = "claude-opus-5"
FORBIDDEN_PREDECESSOR_MODEL_ID = "claude-opus-4-8"
EFFORT = "max"
EMPTY_MCP_CONFIG_JSON = '{"mcpServers":{}}'
AUXILIARY_MODEL_USAGE_ID_PATTERNS: tuple[str, ...] = (
    r"claude-haiku-4-5(?:-[0-9]{8})?",
)

# These variables are operational paths/locale/TLS settings only.  In
# particular, no API-key, token, OAuth, or proxy variable is copied.
SAFE_ENVIRONMENT_KEYS: tuple[str, ...] = (
    "HOME",
    "PATH",
    "CLAUDE_CONFIG_DIR",
    "XDG_CONFIG_HOME",
    "TMPDIR",
    "TMP",
    "TEMP",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "USER",
    "LOGNAME",
    "SHELL",
)

FORBIDDEN_COMMAND_FLAGS = frozenset(
    {
        "--fallback-model",
        "--resume",
        "--continue",
        "--session-id",
    }
)
_NONEMPTY_TOOL_KEYS = frozenset(
    {
        "tool",
        "tools",
        "tool_call",
        "tool_calls",
        "tool_use",
        "tool_uses",
        "tool_result",
        "tool_results",
        "server_tool_use",
        "mcp_server",
        "mcp_servers",
        "mcp_tool_call",
        "permission_denial",
        "permission_denials",
        "deferred_tool_use",
    }
)
_FALLBACK_KEYS = frozenset(
    {
        "fallback",
        "fallback_model",
        "fallback_used",
        "fallbackmodel",
    }
)


class HarnessError(ValueError):
    """The exact runtime or returned envelope violated its fixed contract."""


class InvocationFailure(HarnessError):
    """A post-start failure retaining all process bytes visible to the harness."""

    def __init__(
        self,
        message: str,
        *,
        stdout: str | bytes = b"",
        stderr: str | bytes = b"",
        returncode: int | None = None,
    ) -> None:
        super().__init__(message)
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


ProcessRunner = Callable[
    [Sequence[str], str, Path, Mapping[str, str]], subprocess.CompletedProcess[Any]
]


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise HarnessError("Claude output is not strict UTF-8") from exc
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    raise HarnessError(f"Claude output has unsupported type: {type(value).__name__}")


def _strict_json_loads(text: str) -> Any:
    def pairs(values: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in values:
            if key in result:
                raise HarnessError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> Any:
        raise HarnessError(f"non-finite JSON number: {value}")

    try:
        return json.loads(
            text,
            object_pairs_hook=pairs,
            parse_constant=reject_constant,
        )
    except HarnessError:
        raise
    except json.JSONDecodeError as exc:
        raise HarnessError(f"invalid Claude JSON envelope: {exc}") from exc


def _normalized_key(value: Any) -> str:
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(value))
    return re.sub(r"[^a-z0-9]+", "_", snake.casefold()).strip("_")


def _zero_or_empty(value: Any) -> bool:
    if value is None or value is False:
        return True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value == 0
    if isinstance(value, str):
        return value == ""
    if isinstance(value, Mapping):
        return all(_zero_or_empty(child) for child in value.values())
    if isinstance(value, list):
        return all(_zero_or_empty(child) for child in value)
    return False


def _forbidden_metadata(value: Any, path: str = "$") -> list[str]:
    issues: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = _normalized_key(key)
            child_path = f"{path}.{key}"
            if normalized in _NONEMPTY_TOOL_KEYS and not _zero_or_empty(child):
                issues.append(f"nonempty tool/MCP metadata at {child_path}")
            if normalized in _FALLBACK_KEYS and not _zero_or_empty(child):
                issues.append(f"nonempty fallback metadata at {child_path}")
            issues.extend(_forbidden_metadata(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            issues.extend(_forbidden_metadata(child, f"{path}[{index}]"))
    return issues


def safe_environment(source: Mapping[str, str] | None = None) -> dict[str, str]:
    """Copy only the non-secret environment required for local-login Claude Code."""

    environment = os.environ if source is None else source
    return {key: environment[key] for key in SAFE_ENVIRONMENT_KEYS if key in environment}


def claude_command() -> list[str]:
    """Return the fixed, exact-model noninteractive command."""

    command = [
        "claude",
        "--tools",
        "",
        "--mcp-config",
        EMPTY_MCP_CONFIG_JSON,
        "--strict-mcp-config",
        "--no-session-persistence",
        "--no-chrome",
        "--disable-slash-commands",
        "--setting-sources",
        "",
        "--permission-mode",
        "dontAsk",
        "--model",
        MODEL_ID,
        "--effort",
        EFFORT,
        "--print",
        "--input-format",
        "text",
        "--output-format",
        "json",
    ]
    if any(flag in command for flag in FORBIDDEN_COMMAND_FLAGS):
        raise HarnessError("fixed Claude command exposes fallback/resume/session reuse")
    return command


def runtime_contract() -> dict[str, Any]:
    """Machine-readable static contract shared by every Opus-5 caller."""

    return {
        "schema_version": "minaudit.opus5_generation.runtime_contract.v0.1",
        "provider": "claude_code_local_login",
        "requested_model_id": MODEL_ID,
        "requested_effort": EFFORT,
        "command_argv": claude_command(),
        "output_format": "json_envelope",
        "required_model_usage_ids": [MODEL_ID],
        "forbidden_model_usage_ids": [FORBIDDEN_PREDECESSOR_MODEL_ID],
        "allowed_auxiliary_model_usage_id_patterns": list(
            AUXILIARY_MODEL_USAGE_ID_PATTERNS
        ),
        "safe_environment_keys": list(SAFE_ENVIRONMENT_KEYS),
        "credentials": {
            "mode": "existing_local_claude_code_login",
            "api_key_or_token_read_by_harness": False,
            "api_key_or_token_injected_by_harness": False,
        },
        "tools_enabled": False,
        "mcp_servers_enabled": False,
        "fallback_allowed": False,
        "session_persistence_enabled": False,
        "session_resume_allowed": False,
        "harness_timeout_seconds": None,
    }


def _validated_model_usage(
    envelope: Mapping[str, Any],
) -> tuple[list[str], dict[str, dict[str, Any]], list[str]]:
    usage = envelope.get("modelUsage")
    if not isinstance(usage, Mapping):
        raise HarnessError("Claude envelope modelUsage is not an object")
    observed = sorted(str(key) for key in usage)
    if FORBIDDEN_PREDECESSOR_MODEL_ID in observed:
        raise HarnessError(
            "Claude envelope reports forbidden/unknown model usage: "
            f"{[FORBIDDEN_PREDECESSOR_MODEL_ID]!r}"
        )
    if MODEL_ID not in observed:
        raise HarnessError("Claude envelope does not report claude-opus-5 usage")
    auxiliary_ids = [model for model in observed if model != MODEL_ID]
    forbidden = [
        model
        for model in auxiliary_ids
        if model == FORBIDDEN_PREDECESSOR_MODEL_ID
        or "opus" in model.casefold()
        or not any(
            re.fullmatch(pattern, model)
            for pattern in AUXILIARY_MODEL_USAGE_ID_PATTERNS
        )
    ]
    if forbidden:
        raise HarnessError(
            f"Claude envelope reports forbidden/unknown model usage: {forbidden!r}"
        )
    primary_usage = usage[MODEL_ID]
    if not isinstance(primary_usage, Mapping):
        raise HarnessError("Claude Opus-5 modelUsage entry is not an object")
    full_usage: dict[str, dict[str, Any]] = {}
    for model, model_usage in usage.items():
        if not isinstance(model_usage, Mapping):
            raise HarnessError(f"Claude modelUsage entry for {model} is not an object")
        for key, number in model_usage.items():
            if isinstance(number, bool):
                raise HarnessError(f"Claude modelUsage {model}/{key} is boolean")
            if isinstance(number, (int, float)) and (
                not math.isfinite(float(number)) or number < 0
            ):
                raise HarnessError(
                    f"Claude modelUsage {model}/{key} is negative/non-finite"
                )
        if model_usage.get("webSearchRequests", 0) != 0:
            raise HarnessError(
                f"Claude modelUsage {model} reports a web-search request"
            )
        full_usage[str(model)] = dict(model_usage)
    return observed, full_usage, auxiliary_ids


def parse_json_envelope(
    stdout: str | bytes,
    *,
    stderr: str | bytes = b"",
    returncode: int = 0,
) -> dict[str, Any]:
    """Validate one ``--output-format=json`` response and expose its result text."""

    stdout_text = _text(stdout)
    stderr_text = _text(stderr)
    if stderr_text:
        raise HarnessError("Claude invocation produced nonempty stderr")
    if isinstance(returncode, bool) or not isinstance(returncode, int):
        raise HarnessError("Claude return code is not an integer")
    if returncode != 0:
        raise HarnessError(f"Claude invocation exited nonzero: {returncode}")
    envelope = _strict_json_loads(stdout_text)
    if not isinstance(envelope, Mapping):
        raise HarnessError("Claude JSON envelope is not an object")
    if (
        envelope.get("type") != "result"
        or envelope.get("subtype") != "success"
        or envelope.get("is_error") is not False
    ):
        raise HarnessError("Claude envelope is not a non-error success result")
    if envelope.get("num_turns") not in (None, 1):
        raise HarnessError("Claude envelope reports more than one turn")
    result_text = envelope.get("result")
    if not isinstance(result_text, str) or not result_text:
        raise HarnessError("Claude envelope has no nonempty textual result")
    metadata_issues = _forbidden_metadata(envelope)
    if metadata_issues:
        raise HarnessError("; ".join(metadata_issues))
    observed, model_usage, auxiliary_ids = _validated_model_usage(envelope)
    return {
        "result_text": result_text,
        "envelope": dict(envelope),
        "stdout": stdout_text,
        "stderr": stderr_text,
        "returncode": returncode,
        "requested_model_id": MODEL_ID,
        "requested_effort": EFFORT,
        "observed_model_usage_ids": observed,
        "model_usage": model_usage,
        "primary_model_usage": model_usage[MODEL_ID],
        "auxiliary_model_usage_ids": auxiliary_ids,
        "auxiliary_model_usage_observed": bool(auxiliary_ids),
        "fallback_used": False,
        "tools_used": False,
        "mcp_used": False,
        "session_reused": False,
        "timeout_seconds": None,
        "external_model_called": True,
        "runtime_contract_sha256": canonical_sha256(runtime_contract()),
    }


def _default_process_runner(
    command: Sequence[str],
    prompt: str,
    cwd: Path,
    environment: Mapping[str, str],
) -> subprocess.CompletedProcess[Any]:
    # Intentionally no timeout: a live Opus-max process may remain silent for a
    # long time and must not be killed or duplicated merely for being quiet.
    return subprocess.run(
        list(command),
        input=prompt,
        text=True,
        cwd=cwd,
        capture_output=True,
        check=False,
        env=dict(environment),
    )


def invoke(
    prompt: str,
    metadata: Mapping[str, Any] | None = None,
    *,
    cwd: Path | str | None = None,
    process_runner: ProcessRunner | None = None,
) -> dict[str, Any]:
    """Invoke exact Opus 5 once, or use an injected process runner in offline tests."""

    if not isinstance(prompt, str) or not prompt:
        raise HarnessError("prompt must be a nonempty string")
    runner = _default_process_runner if process_runner is None else process_runner

    def run_in(workspace: Path) -> dict[str, Any]:
        if not workspace.is_dir() or workspace.is_symlink():
            raise HarnessError("Claude workspace must be a real directory")
        if any(workspace.iterdir()):
            raise HarnessError("Claude workspace must be fresh and empty")
        try:
            process = runner(claude_command(), prompt, workspace, safe_environment())
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            raise InvocationFailure(
                f"Claude process invocation failed: {type(exc).__name__}: {exc}",
                stdout=getattr(exc, "stdout", getattr(exc, "output", b"")),
                stderr=getattr(exc, "stderr", b""),
                returncode=getattr(exc, "returncode", None),
            ) from exc
        try:
            parsed = parse_json_envelope(
                process.stdout,
                stderr=process.stderr,
                returncode=process.returncode,
            )
        except HarnessError as exc:
            raise InvocationFailure(
                str(exc),
                stdout=process.stdout,
                stderr=process.stderr,
                returncode=process.returncode,
            ) from exc
        parsed["prompt_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        parsed["caller_metadata"] = dict(metadata or {})
        return parsed

    if cwd is not None:
        return run_in(Path(cwd))
    with tempfile.TemporaryDirectory(prefix="minaudit-opus5-generation-") as temporary:
        return run_in(Path(temporary))


def probe_cli_version(
    *, process_runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None
) -> str:
    """Read only the local CLI version; this command makes no provider request."""

    runner = subprocess.run if process_runner is None else process_runner
    with tempfile.TemporaryDirectory(prefix="minaudit-opus5-version-") as temporary:
        process = runner(
            ["claude", "--version"],
            text=True,
            cwd=temporary,
            capture_output=True,
            check=False,
            env=safe_environment(),
        )
    version = (_text(process.stdout) or _text(process.stderr)).strip()
    if process.returncode != 0 or not version:
        raise HarnessError("could not determine the local Claude Code version")
    return version


def resolve_cli_provenance() -> dict[str, Any]:
    """Resolve the selected CLI binary and record its version and bytes.

    This reads the executable and invokes only ``claude --version``; it neither
    inspects authentication material nor sends a provider request.
    """

    path_value = safe_environment().get("PATH", os.defpath)
    resolved: Path | None = None
    for directory in path_value.split(os.pathsep):
        candidate = Path(directory) / "claude"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            resolved = candidate.resolve()
            break
    if resolved is None:
        raise HarnessError("could not resolve the local Claude executable")
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "resolved_executable": str(resolved),
        "executable_sha256": digest.hexdigest(),
        "cli_version": probe_cli_version(),
        "provider_request_made": False,
        "credential_values_read": False,
    }


def preflight_receipt(
    invocation: Mapping[str, Any], *, prompt_sha256: str
) -> dict[str, Any]:
    """Build an immutable receipt from a caller's synthetic, already-run invocation."""

    expected = {
        "requested_model_id": MODEL_ID,
        "requested_effort": EFFORT,
        "fallback_used": False,
        "tools_used": False,
        "mcp_used": False,
        "session_reused": False,
        "timeout_seconds": None,
        "external_model_called": True,
        "runtime_contract_sha256": canonical_sha256(runtime_contract()),
    }
    mismatches = [
        key for key, value in expected.items() if invocation.get(key) != value
    ]
    if mismatches:
        raise HarnessError(f"synthetic preflight invocation mismatch: {mismatches!r}")
    observed = invocation.get("observed_model_usage_ids")
    auxiliary = invocation.get("auxiliary_model_usage_ids")
    if not isinstance(observed, list) or MODEL_ID not in observed:
        raise HarnessError("synthetic preflight did not observe exact Opus 5")
    if not isinstance(auxiliary, list) or sorted(observed) != sorted(
        [MODEL_ID, *auxiliary]
    ):
        raise HarnessError("synthetic preflight auxiliary model ids are inconsistent")
    if any(
        not any(re.fullmatch(pattern, model) for pattern in AUXILIARY_MODEL_USAGE_ID_PATTERNS)
        for model in auxiliary
    ):
        raise HarnessError("synthetic preflight auxiliary model id is not allowlisted")
    if not re.fullmatch(r"[0-9a-f]{64}", prompt_sha256):
        raise HarnessError("synthetic preflight prompt_sha256 is invalid")
    body = {
        "schema_version": "minaudit.opus5_generation.preflight_receipt.v0.1",
        "runtime_contract_sha256": expected["runtime_contract_sha256"],
        "requested_model_id": MODEL_ID,
        "requested_effort": EFFORT,
        "observed_model_usage_ids": list(observed),
        "auxiliary_model_usage_ids": list(auxiliary),
        "prompt_sha256": prompt_sha256,
        "model_usage": dict(invocation.get("model_usage") or {}),
        "pass": True,
    }
    return {**body, "receipt_fingerprint": canonical_sha256(body)}
