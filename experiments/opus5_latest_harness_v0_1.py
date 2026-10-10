#!/usr/bin/env python3
"""Model-aware Claude Code transport for fresh Opus-5 replacement runs.

This module owns transport only.  Callers retain the already-frozen research
prompt, sample, parser, scorer, and aggregation contracts.  The selected
Claude Code executable is supplied explicitly by ``--claude-bin`` at the
runner boundary.  Its exact version and bytes are bound at preflight time;
only the public basename, version, and SHA-256 enter public artifacts.

The harness uses the existing local Claude login.  It never reads or injects
an API key/token, enables no tools or MCP servers, loads no settings, starts a
fresh non-persistent session, specifies no fallback, and imposes no timeout.
Internal ``modelUsage`` routing is retained as provenance but is not a formal
research-candidate acceptance rule.  The non-study preflight separately
requires an observed Opus-5 entry and a native output allowance of at least
64k tokens.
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
EFFORT = "max"
MINIMUM_CLI_VERSION = (2, 1, 219)
MINIMUM_CLI_VERSION_TEXT = "2.1.219"
MINIMUM_OUTPUT_TOKENS = 64_000
EMPTY_MCP_CONFIG_JSON = '{"mcpServers":{}}'
PREFLIGHT_SCHEMA_VERSION = "minaudit.opus5_latest_harness.preflight_receipt.v0.1"
PREFLIGHT_ID = "opus5-latest-model-aware-native-cap-v0_1-2026-08-15"
PREFLIGHT_PROMPT = (
    "Synthetic transport preflight only. This contains no study input. "
    "Return exactly this ASCII token and nothing else: "
    "OPUS5_LATEST_NATIVE_TRANSPORT_PREFLIGHT_OK"
)
PREFLIGHT_EXPECTED_RESULT = "OPUS5_LATEST_NATIVE_TRANSPORT_PREFLIGHT_OK"

# Operational paths/locale/TLS only.  Credentials and output-cap overrides are
# deliberately absent: the selected current CLI must expose its native cap.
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
    {"--fallback-model", "--resume", "--continue", "--session-id"}
)
_VERSION_PATTERN = re.compile(r"^(\d+)\.(\d+)\.(\d+) \(Claude Code\)$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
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
        "deferred_tool_use",
    }
)
_FALLBACK_KEYS = frozenset(
    {"fallback", "fallback_model", "fallback_used", "fallbackmodel"}
)


class LatestHarnessError(ValueError):
    """The selected runtime or returned JSON envelope violated its contract."""


class InvocationFailure(LatestHarnessError):
    """A started process failed, retaining all bytes visible to the harness."""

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
VersionRunner = Callable[
    [Sequence[str], Path, Mapping[str, str]], subprocess.CompletedProcess[Any]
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise LatestHarnessError("Claude output is not strict UTF-8") from exc
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    raise LatestHarnessError(
        f"Claude output has unsupported type: {type(value).__name__}"
    )


def _strict_json_loads(text: str) -> Any:
    def pairs(values: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in values:
            if key in result:
                raise LatestHarnessError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> Any:
        raise LatestHarnessError(f"non-finite JSON number: {value}")

    try:
        return json.loads(
            text,
            object_pairs_hook=pairs,
            parse_constant=reject_constant,
        )
    except LatestHarnessError:
        raise
    except json.JSONDecodeError as exc:
        raise LatestHarnessError(f"invalid Claude JSON envelope: {exc}") from exc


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
    """Reject actual tool/MCP/fallback use without constraining model routing."""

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
            issues.extend(_forbidden_metadata(child, f"{path}[{index}]") )
    return issues


def safe_environment(source: Mapping[str, str] | None = None) -> dict[str, str]:
    """Copy only non-secret environment needed by local-login Claude Code."""

    environment = os.environ if source is None else source
    return {
        key: environment[key]
        for key in SAFE_ENVIRONMENT_KEYS
        if key in environment
    }


def _semantic_version(version_text: str) -> tuple[int, int, int]:
    match = _VERSION_PATTERN.fullmatch(version_text)
    if match is None:
        raise LatestHarnessError("Claude Code version output has an unknown format")
    value = tuple(int(part) for part in match.groups())
    if value < MINIMUM_CLI_VERSION:
        raise LatestHarnessError(
            "Claude Code is older than the Opus-5-aware minimum "
            f"{MINIMUM_CLI_VERSION_TEXT}: {version_text}"
        )
    return value  # type: ignore[return-value]


def _default_version_runner(
    command: Sequence[str], cwd: Path, environment: Mapping[str, str]
) -> subprocess.CompletedProcess[Any]:
    return subprocess.run(
        list(command),
        text=True,
        cwd=cwd,
        capture_output=True,
        check=False,
        env=dict(environment),
    )


def resolve_cli_identity(
    claude_bin: Path | str,
    *,
    version_runner: VersionRunner | None = None,
) -> dict[str, Any]:
    """Bind an explicit executable without exposing its local absolute path.

    The only process is ``--version``; it makes no provider request.  No auth
    file or credential environment variable is inspected.
    """

    supplied = Path(claude_bin).expanduser()
    try:
        resolved = supplied.resolve(strict=True)
    except OSError as exc:
        raise LatestHarnessError("Claude Code executable does not exist") from exc
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        raise LatestHarnessError("Claude Code executable is not an executable file")
    runner = _default_version_runner if version_runner is None else version_runner
    with tempfile.TemporaryDirectory(prefix="minaudit-opus5-latest-version-") as tmp:
        process = runner(
            [str(resolved), "--version"],
            Path(tmp),
            safe_environment(),
        )
    stdout = _text(process.stdout).strip()
    stderr = _text(process.stderr).strip()
    version_text = stdout or stderr
    if process.returncode != 0 or not version_text:
        raise LatestHarnessError("could not determine Claude Code version")
    semantic = _semantic_version(version_text)
    identity = {
        "executable_basename": resolved.name,
        "cli_version": version_text,
        "semantic_version": list(semantic),
        "executable_sha256": sha256_file(resolved),
        "minimum_supported_cli_version": MINIMUM_CLI_VERSION_TEXT,
        "provider_request_made_by_version_probe": False,
        "credential_values_read_by_version_probe": False,
    }
    return validate_cli_identity(identity)


def validate_cli_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    """Return the canonical public projection of one exact runtime identity."""

    expected_keys = {
        "executable_basename",
        "cli_version",
        "semantic_version",
        "executable_sha256",
        "minimum_supported_cli_version",
        "provider_request_made_by_version_probe",
        "credential_values_read_by_version_probe",
    }
    if set(identity) != expected_keys:
        raise LatestHarnessError("Claude Code identity fields differ")
    basename = identity.get("executable_basename")
    if (
        not isinstance(basename, str)
        or not basename
        or basename != Path(basename).name
        or "/" in basename
    ):
        raise LatestHarnessError("Claude Code public basename is invalid")
    version_text = identity.get("cli_version")
    if not isinstance(version_text, str):
        raise LatestHarnessError("Claude Code version is invalid")
    semantic = _semantic_version(version_text)
    if identity.get("semantic_version") != list(semantic):
        raise LatestHarnessError("Claude Code semantic version differs")
    if identity.get("minimum_supported_cli_version") != MINIMUM_CLI_VERSION_TEXT:
        raise LatestHarnessError("Claude Code minimum version declaration differs")
    digest = identity.get("executable_sha256")
    if not isinstance(digest, str) or _SHA256_PATTERN.fullmatch(digest) is None:
        raise LatestHarnessError("Claude Code executable SHA-256 is invalid")
    if identity.get("provider_request_made_by_version_probe") is not False:
        raise LatestHarnessError("version probe must not make a provider request")
    if identity.get("credential_values_read_by_version_probe") is not False:
        raise LatestHarnessError("version probe must not read credentials")
    return {
        "executable_basename": basename,
        "cli_version": version_text,
        "semantic_version": list(semantic),
        "executable_sha256": digest,
        "minimum_supported_cli_version": MINIMUM_CLI_VERSION_TEXT,
        "provider_request_made_by_version_probe": False,
        "credential_values_read_by_version_probe": False,
    }


def claude_command(claude_bin: Path | str) -> list[str]:
    """Return exact noninteractive Opus-5/max argv for the supplied binary."""

    command = [
        str(claude_bin),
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
        raise LatestHarnessError("command exposes fallback/resume/session reuse")
    return command


def runtime_contract(cli_identity: Mapping[str, Any]) -> dict[str, Any]:
    """Machine-readable transport contract with no machine-local path."""

    identity = validate_cli_identity(cli_identity)
    public_command = claude_command(identity["executable_basename"])
    return {
        "schema_version": "minaudit.opus5_latest_harness.runtime_contract.v0.1",
        "provider": "claude_code_cli_local_claude_ai_login",
        "requested_model_id": MODEL_ID,
        "requested_effort": EFFORT,
        "cli_identity": identity,
        "public_command_argv": public_command,
        "output_format": "json_envelope",
        "minimum_native_max_output_tokens": MINIMUM_OUTPUT_TOKENS,
        "model_usage_policy": "preflight_identity_gate_formal_provenance_only",
        "safe_environment_keys": list(SAFE_ENVIRONMENT_KEYS),
        "credentials": {
            "mode": "existing_local_claude_login",
            "api_key_or_token_read_by_harness": False,
            "api_key_or_token_injected_by_harness": False,
        },
        "tools_enabled": False,
        "mcp_servers_enabled": False,
        "settings_loaded": False,
        "slash_commands_enabled": False,
        "chrome_enabled": False,
        "fallback_allowed": False,
        "session_persistence_enabled": False,
        "session_resume_allowed": False,
        "harness_timeout_seconds": None,
        "output_cap_environment_override_set": False,
    }


def _model_usage(envelope: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    raw = envelope.get("modelUsage")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise LatestHarnessError("Claude envelope modelUsage is not an object")
    result: dict[str, dict[str, Any]] = {}
    for model, usage in raw.items():
        if not isinstance(usage, Mapping):
            raise LatestHarnessError(f"modelUsage entry for {model} is not an object")
        clean: dict[str, Any] = {}
        for key, value in usage.items():
            if isinstance(value, bool):
                clean[str(key)] = value
            elif isinstance(value, (int, float)):
                if not math.isfinite(float(value)) or value < 0:
                    raise LatestHarnessError(
                        f"modelUsage value {model}/{key} is negative/non-finite"
                    )
                clean[str(key)] = value
            elif value is None or isinstance(value, str):
                clean[str(key)] = value
            else:
                # Internal routing metadata can evolve.  Preserve JSON-safe
                # values without turning their schema into a research gate.
                clean[str(key)] = value
        result[str(model)] = clean
    return result


def parse_json_envelope(
    stdout: str | bytes,
    *,
    cli_identity: Mapping[str, Any],
    stderr: str | bytes = b"",
    returncode: int = 0,
) -> dict[str, Any]:
    """Validate process success while treating internal routing as provenance."""

    identity = validate_cli_identity(cli_identity)
    stdout_text = _text(stdout)
    stderr_text = _text(stderr)
    if stderr_text:
        raise LatestHarnessError("Claude invocation produced nonempty stderr")
    if isinstance(returncode, bool) or not isinstance(returncode, int):
        raise LatestHarnessError("Claude return code is not an integer")
    if returncode != 0:
        raise LatestHarnessError(f"Claude invocation exited nonzero: {returncode}")
    envelope = _strict_json_loads(stdout_text)
    if not isinstance(envelope, Mapping):
        raise LatestHarnessError("Claude JSON envelope is not an object")
    if (
        envelope.get("type") != "result"
        or envelope.get("subtype") != "success"
        or envelope.get("is_error") is not False
    ):
        raise LatestHarnessError("Claude envelope is not a non-error success result")
    result_text = envelope.get("result")
    if not isinstance(result_text, str) or not result_text:
        raise LatestHarnessError("Claude envelope has no nonempty textual result")
    metadata_issues = _forbidden_metadata(envelope)
    if metadata_issues:
        raise LatestHarnessError("; ".join(metadata_issues))
    usage = _model_usage(envelope)
    contract = runtime_contract(identity)
    return {
        "result_text": result_text,
        "envelope": dict(envelope),
        "stdout": stdout_text,
        "stderr": stderr_text,
        "returncode": returncode,
        "requested_model_id": MODEL_ID,
        "requested_effort": EFFORT,
        "cli_identity": identity,
        "observed_model_usage_ids": sorted(usage),
        "model_usage": usage,
        "model_usage_acceptance_role": "provenance_only",
        "fallback_used": False,
        "tools_used": False,
        "mcp_used": False,
        "settings_loaded": False,
        "session_reused": False,
        "timeout_seconds": None,
        "external_model_called": True,
        "runtime_contract_sha256": canonical_sha256(contract),
    }


def _default_process_runner(
    command: Sequence[str],
    prompt: str,
    cwd: Path,
    environment: Mapping[str, str],
) -> subprocess.CompletedProcess[Any]:
    # No timeout: a live max-effort process may remain silent for a long time.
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
    claude_bin: Path | str,
    cli_identity: Mapping[str, Any] | None = None,
    cwd: Path | str | None = None,
    process_runner: ProcessRunner | None = None,
) -> dict[str, Any]:
    """Invoke exact Opus 5/max once, or an injected runner in offline tests."""

    if not isinstance(prompt, str) or not prompt:
        raise LatestHarnessError("prompt must be a nonempty string")
    identity = (
        resolve_cli_identity(claude_bin)
        if cli_identity is None
        else validate_cli_identity(cli_identity)
    )
    try:
        resolved_bin = Path(claude_bin).expanduser().resolve(strict=True)
    except OSError as exc:
        raise LatestHarnessError("Claude Code executable does not exist") from exc
    if sha256_file(resolved_bin) != identity["executable_sha256"]:
        raise LatestHarnessError(
            "Claude Code executable bytes differ from the preflight-bound identity"
        )
    runner = _default_process_runner if process_runner is None else process_runner

    def run_in(workspace: Path) -> dict[str, Any]:
        if not workspace.is_dir() or workspace.is_symlink():
            raise LatestHarnessError("Claude workspace must be a real directory")
        if any(workspace.iterdir()):
            raise LatestHarnessError("Claude workspace must be fresh and empty")
        command = claude_command(resolved_bin)
        try:
            process = runner(command, prompt, workspace, safe_environment())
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
                cli_identity=identity,
                stderr=process.stderr,
                returncode=process.returncode,
            )
        except LatestHarnessError as exc:
            raise InvocationFailure(
                str(exc),
                stdout=process.stdout,
                stderr=process.stderr,
                returncode=process.returncode,
            ) from exc
        parsed["prompt_sha256"] = hashlib.sha256(
            prompt.encode("utf-8")
        ).hexdigest()
        parsed["caller_metadata"] = dict(metadata or {})
        return parsed

    if cwd is not None:
        return run_in(Path(cwd))
    with tempfile.TemporaryDirectory(
        prefix="minaudit-opus5-latest-generation-"
    ) as temporary:
        return run_in(Path(temporary))


def observed_primary_max_output_tokens(invocation: Mapping[str, Any]) -> int | None:
    """Return Opus-5's reported native output allowance, if present."""

    usage = invocation.get("model_usage")
    if not isinstance(usage, Mapping):
        return None
    primary = usage.get(MODEL_ID)
    if not isinstance(primary, Mapping):
        return None
    for key in ("maxOutputTokens", "max_output_tokens"):
        value = primary.get(key)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and float(value).is_integer()
        ):
            return int(value)
    return None


def validate_synthetic_invocation(
    invocation: Mapping[str, Any],
    *,
    cli_identity: Mapping[str, Any],
    expected_result: str,
) -> dict[str, Any]:
    """Apply the one non-study identity/cap gate shared by all fresh arms."""

    identity = validate_cli_identity(cli_identity)
    contract_hash = canonical_sha256(runtime_contract(identity))
    expected = {
        "requested_model_id": MODEL_ID,
        "requested_effort": EFFORT,
        "cli_identity": identity,
        "runtime_contract_sha256": contract_hash,
        "fallback_used": False,
        "tools_used": False,
        "mcp_used": False,
        "settings_loaded": False,
        "session_reused": False,
        "timeout_seconds": None,
        "external_model_called": True,
    }
    drift = [key for key, value in expected.items() if invocation.get(key) != value]
    if drift:
        raise LatestHarnessError(f"synthetic invocation contract differs: {drift}")
    if str(invocation.get("result_text", "")).strip() != expected_result:
        raise LatestHarnessError("synthetic invocation token differs")
    observed = invocation.get("observed_model_usage_ids")
    if not isinstance(observed, list) or MODEL_ID not in observed:
        raise LatestHarnessError("synthetic invocation did not observe exact Opus 5")
    maximum = observed_primary_max_output_tokens(invocation)
    if maximum is None or maximum < MINIMUM_OUTPUT_TOKENS:
        raise LatestHarnessError(
            "synthetic invocation native maxOutputTokens is below 64000"
        )
    return {
        "observed_model_usage_ids": list(observed),
        "model_usage": dict(invocation.get("model_usage") or {}),
        "observed_primary_max_output_tokens": maximum,
        "minimum_required_max_output_tokens": MINIMUM_OUTPUT_TOKENS,
        "runtime_contract_sha256": contract_hash,
        "cli_identity": identity,
        "pass": True,
    }


def build_preflight_receipt(
    invocation: Mapping[str, Any],
    *,
    cli_identity: Mapping[str, Any],
    raw_envelope_sha256: str,
    raw_envelope_private_relative_path: str = "raw_envelope.json",
) -> dict[str, Any]:
    """Build the sanitized receipt consumed by every fresh latest-runtime arm."""

    if _SHA256_PATTERN.fullmatch(raw_envelope_sha256) is None:
        raise LatestHarnessError("synthetic raw-envelope SHA-256 is invalid")
    relative = Path(raw_envelope_private_relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise LatestHarnessError("synthetic private raw-envelope path is invalid")
    gate = validate_synthetic_invocation(
        invocation,
        cli_identity=cli_identity,
        expected_result=PREFLIGHT_EXPECTED_RESULT,
    )
    prompt_sha256 = hashlib.sha256(PREFLIGHT_PROMPT.encode("utf-8")).hexdigest()
    result_sha256 = hashlib.sha256(
        PREFLIGHT_EXPECTED_RESULT.encode("utf-8")
    ).hexdigest()
    body = {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "preflight_id": PREFLIGHT_ID,
        "kind": "synthetic_non_study_latest_runtime_identity_and_cap_preflight",
        "pass": True,
        "requested_model_id": MODEL_ID,
        "requested_effort": EFFORT,
        "cli_identity": gate["cli_identity"],
        "runtime_contract_sha256": gate["runtime_contract_sha256"],
        "observed_model_usage_ids": gate["observed_model_usage_ids"],
        "model_usage": gate["model_usage"],
        "model_usage_acceptance_role": "synthetic_identity_gate_formal_provenance_only",
        "observed_primary_max_output_tokens": gate[
            "observed_primary_max_output_tokens"
        ],
        "minimum_required_max_output_tokens": MINIMUM_OUTPUT_TOKENS,
        "prompt_sha256": prompt_sha256,
        "expected_result_sha256": result_sha256,
        "observed_result_sha256": hashlib.sha256(
            str(invocation["result_text"]).strip().encode("utf-8")
        ).hexdigest(),
        "contains_study_input": False,
        "contains_private_scorer_context": False,
        "contains_credential_value": False,
        "raw_envelope_publicly_serialized": False,
        "raw_envelope_private_relative_path": relative.as_posix(),
        "raw_envelope_sha256": raw_envelope_sha256,
    }
    return {**body, "receipt_fingerprint": canonical_sha256(body)}


def verify_preflight_receipt(
    path: Path | str,
    *,
    cli_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify a public receipt and bind it to the current exact CLI bytes."""

    receipt_path = Path(path)
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise LatestHarnessError("synthetic preflight receipt is absent or unsafe")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LatestHarnessError("synthetic preflight receipt is invalid JSON") from exc
    if not isinstance(receipt, dict):
        raise LatestHarnessError("synthetic preflight receipt is not an object")
    body = {
        key: value
        for key, value in receipt.items()
        if key != "receipt_fingerprint"
    }
    if receipt.get("receipt_fingerprint") != canonical_sha256(body):
        raise LatestHarnessError("synthetic preflight receipt fingerprint differs")
    identity = validate_cli_identity(cli_identity)
    expected = {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "preflight_id": PREFLIGHT_ID,
        "kind": "synthetic_non_study_latest_runtime_identity_and_cap_preflight",
        "pass": True,
        "requested_model_id": MODEL_ID,
        "requested_effort": EFFORT,
        "cli_identity": identity,
        "runtime_contract_sha256": canonical_sha256(runtime_contract(identity)),
        "minimum_required_max_output_tokens": MINIMUM_OUTPUT_TOKENS,
        "prompt_sha256": hashlib.sha256(PREFLIGHT_PROMPT.encode("utf-8")).hexdigest(),
        "expected_result_sha256": hashlib.sha256(
            PREFLIGHT_EXPECTED_RESULT.encode("utf-8")
        ).hexdigest(),
        "observed_result_sha256": hashlib.sha256(
            PREFLIGHT_EXPECTED_RESULT.encode("utf-8")
        ).hexdigest(),
        "contains_study_input": False,
        "contains_private_scorer_context": False,
        "contains_credential_value": False,
        "raw_envelope_publicly_serialized": False,
    }
    drift = [key for key, value in expected.items() if receipt.get(key) != value]
    if drift:
        raise LatestHarnessError(f"synthetic preflight receipt differs: {drift}")
    observed = receipt.get("observed_model_usage_ids")
    if not isinstance(observed, list) or MODEL_ID not in observed:
        raise LatestHarnessError("synthetic preflight receipt did not observe Opus 5")
    maximum = receipt.get("observed_primary_max_output_tokens")
    if (
        isinstance(maximum, bool)
        or not isinstance(maximum, int)
        or maximum < MINIMUM_OUTPUT_TOKENS
    ):
        raise LatestHarnessError("synthetic preflight receipt native cap is too low")
    if set(receipt.get("model_usage") or {}) != set(observed):
        raise LatestHarnessError("synthetic preflight modelUsage provenance differs")
    raw_relative = receipt.get("raw_envelope_private_relative_path")
    if (
        not isinstance(raw_relative, str)
        or Path(raw_relative).is_absolute()
        or ".." in Path(raw_relative).parts
    ):
        raise LatestHarnessError("synthetic preflight private raw path is invalid")
    raw_sha256 = receipt.get("raw_envelope_sha256")
    if not isinstance(raw_sha256, str) or _SHA256_PATTERN.fullmatch(raw_sha256) is None:
        raise LatestHarnessError("synthetic preflight raw SHA-256 is invalid")
    return {
        "pass": True,
        "receipt": receipt,
        "receipt_sha256": sha256_file(receipt_path),
        "runtime_contract_sha256": expected["runtime_contract_sha256"],
        "cli_identity": identity,
        "external_model_calls_by_verification": 0,
    }
