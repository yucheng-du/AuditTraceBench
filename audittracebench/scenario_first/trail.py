"""Scenario-first TRAIL OpenTelemetry reliability packets.

This adapter uses the ungated MIT GitHub mirror of TRAIL and keeps raw source
trace JSON outside the repository. It is deliberately mechanical: it checks
only directly observable OTel/OpenInference metadata and label-anchor linkage,
not TRAIL's harder human diagnosis task.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audittracebench import view as V
from audittracebench.scenario_first.metrics import ClaimMetric, aggregate_claim_metrics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/scenario_first/trail_otel"
PRIVATE = OUT / "ai_auditor_private"
PUBLIC = OUT / "ai_auditor_public"
PUBLIC_BATCHES = PUBLIC / "batches/by_policy"
DEBUG = OUT / "debug_packets"
GT_PATH = OUT / "scenario_cases.json"
CONTEXTS = PRIVATE / "scoring_contexts.jsonl"
RULE_OUTPUTS = OUT / "rule_auditor_outputs.jsonl"
PILOT_CURVE = OUT / "pilot_curve.json"
SOURCE_CARD = OUT / "source_card.json"
DOC_SOURCE_CARD = ROOT / "docs/source_cards/trail_benchmark_2026-07-04.json"
ERROR_STATUS_SCAN_MANIFEST = OUT / "error_status_scan_manifest.json"

SOURCE_REPO = "https://github.com/patronus-ai/trail-benchmark"
SOURCE_COMMIT = "0ffbed9db859b4a66250dc783fa4dccf86869595"
SOURCE_LICENSE = "MIT"
SOURCE_CACHE_DIR = Path(
    os.environ.get(
        "AUDITTRACEBENCH_TRAIL_CACHE",
        Path.home() / ".cache/minaudit/trail-benchmark" / SOURCE_COMMIT,
    )
)
TREE_JSON = SOURCE_CACHE_DIR / "github_tree_recursive.json"
LICENSE_PATH = SOURCE_CACHE_DIR / "LICENSE"
README_PATH = SOURCE_CACHE_DIR / "README.md"
SAMPLES_ROOT = SOURCE_CACHE_DIR / "samples"
SCAN_ROOT = SOURCE_CACHE_DIR / "scan"
SCAN_ANNOTATIONS = SCAN_ROOT / "annotations"
SCAN_TRACES = SCAN_ROOT / "traces"
ERROR_STATUS_SCAN_CACHE_MANIFEST = SCAN_ROOT / "error_status_scan_manifest.json"

CLAIM_VERSION = "trail_otel_reliability_v0.1"
ABSTAIN_ALPHA = 0.5
DEFAULT_MAX_RECORDS = 12

RAW_TRANSFORM_MARKERS = ("_hash", "_commitment", "_ptr")
CONTENT_KEY_HINTS = (
    "content",
    "input.value",
    "output.value",
    "tool.parameters",
    "invocation_parameters",
    "body",
)
ERROR_STATUS_VALUES = frozenset({"error"})

FORBIDDEN_PUBLIC_KEYS = frozenset(
    set(V.FORBIDDEN_VIEW_KEYS)
    | {
        "annotation_error_row",
        "annotation_row",
        "errors",
        "evidence",
        "id_map",
        "impact",
        "private_label_witness",
        "private_witness",
        "raw_annotation",
        "raw_content_value",
        "raw_trace",
        "scores",
        "scoring_context",
        "scoring_contexts",
        "trace_id_real",
    }
)
FORBIDDEN_PUBLIC_MARKERS = (
    "annotation_error_row",
    "private_label_witness",
    "private_witness",
    "raw_annotation",
    "raw_content_value",
    "raw_trace",
    "scoring_context",
    "id_map",
    "trace_id_real",
    "instruction_adherence_reasoning",
    "plan_opt_reasoning",
    "reliability_reasoning",
    "security_reasoning",
)


@dataclass(frozen=True)
class SamplePair:
    split: str
    sample_id: str
    trace_rel: str
    annotation_rel: str

    @property
    def trace_path(self) -> Path:
        return _cached_trace_path(self.trace_rel)

    @property
    def annotation_path(self) -> Path:
        return _cached_annotation_path(self.annotation_rel)


SAMPLE_PAIRS: tuple[SamplePair, ...] = (
    SamplePair(
        split="GAIA",
        sample_id="0ebe673d64647ec44c370638b82d3c78",
        trace_rel="benchmarking/data/GAIA/0ebe673d64647ec44c370638b82d3c78.json",
        annotation_rel=(
            "benchmarking/processed_annotations_gaia/"
            "0ebe673d64647ec44c370638b82d3c78.json"
        ),
    ),
    SamplePair(
        split="SWE Bench",
        sample_id="72822db6e120878d916b515c2501246b",
        trace_rel="benchmarking/data/SWE Bench/72822db6e120878d916b515c2501246b.json",
        annotation_rel=(
            "benchmarking/processed_annotations_swe_bench/"
            "72822db6e120878d916b515c2501246b.json"
        ),
    ),
)


def _cached_trace_path(rel: str) -> Path:
    primary = SAMPLES_ROOT / rel
    if primary.exists():
        return primary
    scan = SCAN_TRACES / rel
    if scan.exists():
        return scan
    return primary


def _cached_annotation_path(rel: str) -> Path:
    primary = SAMPLES_ROOT / rel
    if primary.exists():
        return primary
    scan = SCAN_ANNOTATIONS / rel
    if scan.exists():
        return scan
    return primary


def _split_for_trace_rel(trace_rel: str) -> str:
    if trace_rel.startswith("benchmarking/data/GAIA/"):
        return "GAIA"
    if trace_rel.startswith("benchmarking/data/SWE Bench/"):
        return "SWE Bench"
    return "unknown"


def _cached_pair_trace_ids_match(pair: SamplePair) -> bool:
    try:
        trace = json.loads(pair.trace_path.read_text())
        annotation = json.loads(pair.annotation_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return bool(trace.get("trace_id")) and trace.get("trace_id") == annotation.get("trace_id")


def default_sample_pairs(max_records: int = DEFAULT_MAX_RECORDS) -> tuple[SamplePair, ...]:
    pairs = list(SAMPLE_PAIRS)
    seen = {pair.trace_rel for pair in pairs}
    manifest = load_error_status_scan_manifest()
    rows = ((manifest or {}).get("trace_scan") or {}).get("rows") or []
    for row in rows:
        trace_rel = row.get("rel")
        annotation_rel = row.get("annotation_rel")
        if not trace_rel or not annotation_rel or trace_rel in seen:
            continue
        pair = SamplePair(
            split=_split_for_trace_rel(str(trace_rel)),
            sample_id=Path(str(trace_rel)).stem,
            trace_rel=str(trace_rel),
            annotation_rel=str(annotation_rel),
        )
        if (
            pair.trace_path.exists()
            and pair.annotation_path.exists()
            and _cached_pair_trace_ids_match(pair)
        ):
            pairs.append(pair)
            seen.add(pair.trace_rel)
        if len(pairs) >= max_records:
            break
    return tuple(pairs[:max_records])


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _short_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()[:16]


def _is_hidden(value: Any) -> bool:
    return value is None or value == "[REDACTED]" or (
        isinstance(value, dict) and bool(set(value) & set(RAW_TRANSFORM_MARKERS))
    )


def visible_value(value: Any) -> Any | None:
    return None if _is_hidden(value) else value


def visible_text(value: Any) -> str | None:
    value = visible_value(value)
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return canonical_json(value)
    return value if isinstance(value, str) else str(value)


def _walk_keys(obj: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            keys.append(str(key))
            keys.extend(_walk_keys(value))
    elif isinstance(obj, list):
        for value in obj:
            keys.extend(_walk_keys(value))
    return keys


def assert_public_packet(packet: dict[str, Any]) -> None:
    present = sorted(FORBIDDEN_PUBLIC_KEYS & set(_walk_keys(packet)))
    if present:
        raise AssertionError(f"forbidden private key(s) leaked into TRAIL packet: {present}")
    blob = json.dumps(packet, ensure_ascii=False)
    for marker in FORBIDDEN_PUBLIC_MARKERS:
        if marker in blob:
            raise AssertionError(f"forbidden private marker leaked into TRAIL packet: {marker}")
    V.assert_firewall(packet)


def _require(path: Path, what: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing TRAIL {what} cache at {path}. Fetch from the GitHub MIT mirror at "
            f"{SOURCE_REPO}/tree/{SOURCE_COMMIT}; do not use the gated Hugging Face copy and do not "
            "vendor raw trace JSON into the repo."
        )
    return path


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_tree_manifest() -> dict[str, Any]:
    return _read_json(_require(TREE_JSON, "GitHub tree manifest"))


def load_source_records(sample_pairs: tuple[SamplePair, ...] | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    pairs = sample_pairs if sample_pairs is not None else default_sample_pairs()
    for pair in pairs:
        trace = _read_json(_require(pair.trace_path, f"{pair.split} sample trace"))
        annotation = _read_json(_require(pair.annotation_path, f"{pair.split} sample annotation"))
        if trace.get("trace_id") != annotation.get("trace_id"):
            raise ValueError(f"trace_id mismatch for TRAIL sample {pair.sample_id}")
        records.append({"pair": pair, "trace": trace, "annotation": annotation})
    return records


def _tree_blobs() -> list[dict[str, Any]]:
    tree = load_tree_manifest()
    return [row for row in tree.get("tree", []) if row.get("type") == "blob"]


def _tree_stats() -> dict[str, Any]:
    tree = load_tree_manifest()
    blobs = _tree_blobs()
    prefixes = {
        "gaia_traces": "benchmarking/data/GAIA/",
        "swe_bench_traces": "benchmarking/data/SWE Bench/",
        "gaia_annotations": "benchmarking/processed_annotations_gaia/",
        "swe_bench_annotations": "benchmarking/processed_annotations_swe_bench/",
    }
    by_prefix: dict[str, dict[str, int]] = {}
    for name, prefix in prefixes.items():
        rows = [r for r in blobs if r["path"].startswith(prefix) and r["path"].endswith(".json")]
        by_prefix[name] = {
            "count": len(rows),
            "total_size_bytes": sum(int(r.get("size") or 0) for r in rows),
        }
    return {
        "tree_api_cached_path": str(TREE_JSON),
        "tree_truncated": bool(tree.get("truncated")),
        "n_entries": len(tree.get("tree", [])),
        "blob_groups": by_prefix,
        "largest_blobs": [
            {"path": row["path"], "size_bytes": int(row.get("size") or 0)}
            for row in sorted(blobs, key=lambda r: int(r.get("size") or 0), reverse=True)[:10]
        ],
    }


def _raw_url(rel: str) -> str:
    return (
        f"https://raw.githubusercontent.com/patronus-ai/trail-benchmark/{SOURCE_COMMIT}/"
        + urllib.parse.quote(rel, safe="/")
    )


def _annotation_rel_for_trace(trace_rel: str) -> str | None:
    name = Path(trace_rel).name
    if trace_rel.startswith("benchmarking/data/GAIA/"):
        return f"benchmarking/processed_annotations_gaia/{name}"
    if trace_rel.startswith("benchmarking/data/SWE Bench/"):
        return f"benchmarking/processed_annotations_swe_bench/{name}"
    return None


def _trace_rel_for_annotation(annotation_rel: str) -> str | None:
    name = Path(annotation_rel).name
    if annotation_rel.startswith("benchmarking/processed_annotations_gaia/"):
        return f"benchmarking/data/GAIA/{name}"
    if annotation_rel.startswith("benchmarking/processed_annotations_swe_bench/"):
        return f"benchmarking/data/SWE Bench/{name}"
    return None


def _download_raw_bounded(rel: str, dest: Path, *, timeout_seconds: float) -> tuple[str, str | None]:
    if dest.exists() and dest.stat().st_size > 0:
        return "cached", None
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(_raw_url(rel), timeout=timeout_seconds) as resp:
            tmp.write_bytes(resp.read())
        tmp.replace(dest)
        return "downloaded", None
    except Exception as exc:  # pragma: no cover - exact network exception is platform-dependent
        tmp.unlink(missing_ok=True)
        return "failed", f"{type(exc).__name__}: {str(exc)[:180]}"


def _json_file_status(path: Path) -> tuple[bool, str | None]:
    try:
        json.loads(path.read_text())
        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:180]}"


def _is_timeout_error(message: str | None) -> bool:
    if not message:
        return False
    msg = message.casefold()
    return "timeout" in msg or "timed out" in msg


def _tree_json_paths(prefix: str) -> list[dict[str, Any]]:
    return [
        row
        for row in _tree_blobs()
        if row["path"].startswith(prefix) and row["path"].endswith(".json")
    ]


def _all_annotation_tree_rows() -> list[dict[str, Any]]:
    return sorted(
        _tree_json_paths("benchmarking/processed_annotations_gaia/")
        + _tree_json_paths("benchmarking/processed_annotations_swe_bench/"),
        key=lambda row: row["path"],
    )


def _all_trace_tree_rows() -> list[dict[str, Any]]:
    return sorted(_tree_json_paths("benchmarking/data/"), key=lambda row: int(row.get("size") or 0))


def _cached_annotation_inventory() -> dict[str, Any]:
    valid: list[str] = []
    invalid: list[dict[str, Any]] = []
    for path in sorted(SCAN_ANNOTATIONS.glob("**/*.json")):
        rel = str(path.relative_to(SCAN_ANNOTATIONS))
        ok, err = _json_file_status(path)
        if ok:
            valid.append(rel)
        else:
            invalid.append({"rel": rel, "size_bytes": path.stat().st_size, "error": err})
    return {
        "valid_annotation_rels": valid,
        "invalid_annotations": invalid,
        "valid_count": len(valid),
        "invalid_count": len(invalid),
    }


def _download_annotation_batch(
    *,
    max_annotation_downloads: int,
    timeout_seconds: float,
) -> dict[str, Any]:
    tree_rows = _all_annotation_tree_rows()
    before = _cached_annotation_inventory()
    cached_valid = set(before["valid_annotation_rels"])
    attempted: list[dict[str, Any]] = []
    remaining = [
        row
        for row in tree_rows
        if row["path"] not in cached_valid
    ][:max_annotation_downloads]
    for row in remaining:
        rel = row["path"]
        dest = SCAN_ANNOTATIONS / rel
        fetch_status, fetch_error = _download_raw_bounded(rel, dest, timeout_seconds=timeout_seconds)
        parsed = False
        parse_error = None
        if fetch_error is None:
            parsed, parse_error = _json_file_status(dest)
        attempted.append(
            {
                "rel": rel,
                "size_bytes": int(row.get("size") or 0),
                "fetch_status": fetch_status,
                "fetch_error": fetch_error,
                "parsed": parsed,
                "parse_error": parse_error,
            }
        )
    after = _cached_annotation_inventory()
    download_timeouts = [row for row in attempted if _is_timeout_error(row.get("fetch_error"))]
    return {
        "total_annotation_files": len(tree_rows),
        "valid_cached_before": before["valid_count"],
        "invalid_cached_before": before["invalid_count"],
        "max_annotation_downloads": max_annotation_downloads,
        "attempted_downloads": attempted,
        "attempted_count": len(attempted),
        "download_timeouts": download_timeouts,
        "valid_cached_after": after["valid_count"],
        "invalid_cached_after": after["invalid_count"],
        "invalid_annotations": after["invalid_annotations"][:20],
        "valid_annotation_rels": after["valid_annotation_rels"],
    }


def _trace_candidate_rows(valid_annotation_rels: set[str]) -> list[dict[str, Any]]:
    preferred: list[dict[str, Any]] = []
    fallback: list[dict[str, Any]] = []
    for row in _all_trace_tree_rows():
        ann_rel = _annotation_rel_for_trace(row["path"])
        if ann_rel in valid_annotation_rels:
            preferred.append(row)
        else:
            fallback.append(row)
    return preferred + fallback


def _error_status_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for span in spans:
        status = str(span.get("status_code") or "")
        status_message = span.get("status_message")
        if status.casefold() in ERROR_STATUS_VALUES:
            found.append(
                {
                    "span_id": span.get("span_id"),
                    "span_name": span.get("span_name"),
                    "status_code": span.get("status_code"),
                    "status_message": status_message,
                    "span_kind": span.get("span_kind"),
                    "openinference_span_kind": (span.get("span_attributes") or {}).get("openinference.span.kind")
                    if isinstance(span.get("span_attributes"), dict)
                    else None,
                }
            )
    return found


def _scan_trace_batch(
    *,
    valid_annotation_rels: set[str],
    max_trace_downloads: int,
    timeout_seconds: float,
) -> dict[str, Any]:
    candidates = _trace_candidate_rows(valid_annotation_rels)[:max_trace_downloads]
    rows: list[dict[str, Any]] = []
    status_counts = Counter()
    error_examples: list[dict[str, Any]] = []
    for row in candidates:
        rel = row["path"]
        dest = SCAN_TRACES / rel
        fetch_status, fetch_error = _download_raw_bounded(rel, dest, timeout_seconds=timeout_seconds)
        trace_row: dict[str, Any] = {
            "rel": rel,
            "size_bytes": int(row.get("size") or 0),
            "annotation_rel": _annotation_rel_for_trace(rel),
            "fetch_status": fetch_status,
            "fetch_error": fetch_error,
        }
        if fetch_error is not None:
            rows.append(trace_row)
            continue
        try:
            data = json.loads(dest.read_text())
            spans = flatten_spans(data.get("spans") or [])
            per_trace_status = Counter(str(span.get("status_code")) for span in spans)
            status_counts.update(per_trace_status)
            direct_errors = _error_status_spans(spans)
            trace_row.update(
                {
                    "trace_id_sha16": _short_hash(data.get("trace_id")),
                    "n_spans": len(spans),
                    "status_counts": dict(per_trace_status),
                    "n_direct_error_status_spans": len(direct_errors),
                }
            )
            for err in direct_errors:
                error_examples.append({"trace_rel": rel, **err})
        except Exception as exc:
            trace_row["parse_error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        rows.append(trace_row)
    download_timeouts = [row for row in rows if _is_timeout_error(row.get("fetch_error"))]
    parsed_rows = [row for row in rows if row.get("n_spans") is not None]
    return {
        "total_trace_files": len(_all_trace_tree_rows()),
        "max_trace_downloads": max_trace_downloads,
        "attempted_count": len(rows),
        "parsed_count": len(parsed_rows),
        "failed_count": len([row for row in rows if row.get("fetch_error") or row.get("parse_error")]),
        "download_timeouts": download_timeouts,
        "status_counts": dict(status_counts),
        "direct_error_status_examples": error_examples[:10],
        "direct_error_status_examples_found": bool(error_examples),
        "rows": rows,
    }


def run_bounded_error_status_scan(
    *,
    max_annotation_downloads: int = 20,
    max_trace_downloads: int = 10,
    timeout_seconds: float = 8.0,
) -> dict[str, Any]:
    """Bounded, resumable scan for direct OTel Error-status examples.

    This intentionally does not chase TRAIL's human diagnosis text. It checks only
    direct span metadata and records download coverage limits in a manifest.
    """
    SCAN_ANNOTATIONS.mkdir(parents=True, exist_ok=True)
    SCAN_TRACES.mkdir(parents=True, exist_ok=True)
    annotation_scan = _download_annotation_batch(
        max_annotation_downloads=max_annotation_downloads,
        timeout_seconds=timeout_seconds,
    )
    valid_annotation_rels = set(annotation_scan["valid_annotation_rels"])
    trace_scan = _scan_trace_batch(
        valid_annotation_rels=valid_annotation_rels,
        max_trace_downloads=max_trace_downloads,
        timeout_seconds=timeout_seconds,
    )
    manifest = {
        "schema_version": CLAIM_VERSION,
        "scan_name": "trail_direct_error_status_bounded_scan",
        "source_repo": SOURCE_REPO,
        "source_commit": SOURCE_COMMIT,
        "cache_path": str(SCAN_ROOT),
        "policy": {
            "timeout_seconds": timeout_seconds,
            "max_annotation_downloads": max_annotation_downloads,
            "max_trace_downloads": max_trace_downloads,
            "candidate_order": (
                "Prefer traces whose annotation is already cached and valid, then sort by ascending trace blob size."
            ),
        },
        "annotation_scan": {
            key: value
            for key, value in annotation_scan.items()
            if key != "valid_annotation_rels"
        },
        "trace_scan": trace_scan,
        "direct_error_status_examples_found": trace_scan["direct_error_status_examples_found"],
        "failed_tool_or_model_call_direct_metadata_supported": trace_scan["direct_error_status_examples_found"],
        "coverage_limit": (
            "Bounded scan only; network timeouts and the max-download caps mean absence is not a full-corpus "
            "proof. Do not add failed-span claims unless direct Error metadata is observed."
        ),
        "decision": (
            "no_failed_span_claim_added"
            if not trace_scan["direct_error_status_examples_found"]
            else "direct_error_examples_available_for_optional_claim"
        ),
    }
    ERROR_STATUS_SCAN_CACHE_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    text = json_dumps(manifest) + "\n"
    ERROR_STATUS_SCAN_CACHE_MANIFEST.write_text(text)
    ERROR_STATUS_SCAN_MANIFEST.write_text(text)
    return manifest


def load_error_status_scan_manifest() -> dict[str, Any] | None:
    path = ERROR_STATUS_SCAN_MANIFEST if ERROR_STATUS_SCAN_MANIFEST.exists() else ERROR_STATUS_SCAN_CACHE_MANIFEST
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _error_status_scan_summary() -> dict[str, Any] | None:
    manifest = load_error_status_scan_manifest()
    if manifest is None:
        return None
    annotation_scan = manifest.get("annotation_scan") or {}
    trace_scan = manifest.get("trace_scan") or {}
    return {
        "scan_name": manifest.get("scan_name"),
        "cache_manifest_path": str(ERROR_STATUS_SCAN_CACHE_MANIFEST),
        "artifact_manifest_path": str(ERROR_STATUS_SCAN_MANIFEST),
        "policy": manifest.get("policy"),
        "annotation_coverage": {
            "total_annotation_files": annotation_scan.get("total_annotation_files"),
            "valid_cached_after": annotation_scan.get("valid_cached_after"),
            "invalid_cached_after": annotation_scan.get("invalid_cached_after"),
            "attempted_count": annotation_scan.get("attempted_count"),
            "download_timeout_count": len(annotation_scan.get("download_timeouts") or []),
        },
        "trace_coverage": {
            "total_trace_files": trace_scan.get("total_trace_files"),
            "attempted_count": trace_scan.get("attempted_count"),
            "parsed_count": trace_scan.get("parsed_count"),
            "failed_count": trace_scan.get("failed_count"),
            "download_timeout_count": len(trace_scan.get("download_timeouts") or []),
            "status_counts": trace_scan.get("status_counts"),
        },
        "direct_error_status_examples_found": manifest.get("direct_error_status_examples_found"),
        "failed_tool_or_model_call_direct_metadata_supported": manifest.get(
            "failed_tool_or_model_call_direct_metadata_supported"
        ),
        "decision": manifest.get("decision"),
        "coverage_limit": manifest.get("coverage_limit"),
    }


def flatten_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def rec(span: dict[str, Any], depth: int) -> None:
        row = {k: v for k, v in span.items() if k != "child_spans"}
        row["_depth"] = depth
        out.append(row)
        for child in span.get("child_spans") or []:
            rec(child, depth + 1)

    for span in spans:
        rec(span, 0)
    return out


def _content_field_hashes(span: dict[str, Any]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    attrs = span.get("span_attributes") or {}
    if isinstance(attrs, dict):
        for key, value in attrs.items():
            key_s = str(key)
            if any(hint in key_s for hint in CONTENT_KEY_HINTS):
                hashes[key_s] = _short_hash(value)
    for index, log in enumerate(span.get("logs") or []):
        if isinstance(log, dict):
            for key in ("body", "evaluations", "annotations"):
                if key in log:
                    hashes[f"logs.{index}.{key}"] = _short_hash(log[key])
    return hashes


def _content_field_values(span: dict[str, Any]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    attrs = span.get("span_attributes") or {}
    if isinstance(attrs, dict):
        for key, value in attrs.items():
            key_s = str(key)
            if any(hint in key_s for hint in CONTENT_KEY_HINTS):
                values[key_s] = value
    for index, log in enumerate(span.get("logs") or []):
        if isinstance(log, dict):
            for key in ("body", "evaluations", "annotations"):
                if key in log:
                    values[f"logs.{index}.{key}"] = log[key]
    return values


def _content_field_keys(span: dict[str, Any]) -> list[str]:
    return sorted(_content_field_hashes(span))


def _span_metadata(span: dict[str, Any]) -> dict[str, Any]:
    attrs = span.get("span_attributes") or {}
    meta = {
        "span_id": span.get("span_id"),
        "parent_span_id": span.get("parent_span_id"),
        "span_name": span.get("span_name"),
        "span_kind": span.get("span_kind"),
        "status_code": span.get("status_code"),
        "status_message": span.get("status_message"),
        "duration": span.get("duration"),
        "timestamp": span.get("timestamp"),
        "openinference_span_kind": attrs.get("openinference.span.kind") if isinstance(attrs, dict) else None,
    }
    if isinstance(attrs, dict):
        for key in (
            "llm.model_name",
            "llm.token_count.prompt",
            "llm.token_count.completion",
            "llm.token_count.total",
            "tool.name",
        ):
            if key in attrs:
                meta[key.replace(".", "_")] = attrs[key]
    return {k: v for k, v in meta.items() if v is not None}


def _schema_observation(records: list[dict[str, Any]]) -> dict[str, Any]:
    span_keys = Counter()
    attr_keys = Counter()
    log_keys = Counter()
    annotation_keys = Counter()
    error_keys = Counter()
    score_keys = Counter()
    statuses = Counter()
    names = Counter()
    depths = Counter()
    total_spans = 0
    for record in records:
        spans = flatten_spans(record["trace"].get("spans") or [])
        total_spans += len(spans)
        for span in spans:
            span_keys.update(k for k in span if k != "_depth")
            attr_keys.update((span.get("span_attributes") or {}).keys())
            for log in span.get("logs") or []:
                if isinstance(log, dict):
                    log_keys.update(log.keys())
            statuses.update([str(span.get("status_code"))])
            names.update([str(span.get("span_name"))])
            depths.update([str(span.get("_depth"))])
        ann = record["annotation"]
        annotation_keys.update(ann.keys())
        for err in ann.get("errors") or []:
            error_keys.update(err.keys())
        for score in ann.get("scores") or []:
            score_keys.update(score.keys())
    def top_rows(counter: Counter, limit: int) -> list[dict[str, Any]]:
        return [{"value": value, "count": count} for value, count in counter.most_common(limit)]

    error_scan = _error_status_scan_summary()
    observed_blockers = [
        (
            "TRAIL annotation descriptions/evidence are human diagnosis labels; this spike uses only the "
            "location span id/category as a private label witness and does not score diagnostic correctness."
        ),
    ]
    if error_scan is None:
        observed_blockers.insert(
            0,
            (
                "The two tiny proof traces contain Ok/Unset statuses only; failed-tool/model-call claims are "
                "deferred until a bounded cached trace scan finds direct Error-status examples."
            ),
        )
    elif not error_scan.get("direct_error_status_examples_found"):
        observed_blockers.insert(
            0,
            (
                "A bounded cached scan did not find direct status_code == Error spans in the parsed trace subset; "
                "failed-tool/model-call claims are not added."
            ),
        )
    return {
        "sample_records": len(records),
        "flattened_sample_spans": total_spans,
        "trace_root_keys": ["spans", "trace_id"],
        "span_keys": sorted(span_keys),
        "annotation_root_keys": sorted(annotation_keys),
        "annotation_error_keys": sorted(error_keys),
        "annotation_score_keys": sorted(score_keys),
        "sample_status_distribution": dict(statuses),
        "sample_depth_distribution": dict(depths),
        "sample_span_name_top": top_rows(names, 12),
        "span_attribute_key_top": top_rows(attr_keys, 40),
        "log_key_top": top_rows(log_keys, 20),
        "mechanical_subset_supported": True,
        "content_digest_claim_supported": True,
        "observed_blockers": observed_blockers,
    }


def _sample_file_cards() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pair in SAMPLE_PAIRS:
        rows.append(
            {
                "split": pair.split,
                "sample_id": pair.sample_id,
                "trace_rel": pair.trace_rel,
                "trace_cache_path": str(pair.trace_path),
                "trace_size_bytes": pair.trace_path.stat().st_size,
                "trace_sha256": _sha256(pair.trace_path),
                "annotation_rel": pair.annotation_rel,
                "annotation_cache_path": str(pair.annotation_path),
                "annotation_size_bytes": pair.annotation_path.stat().st_size,
                "annotation_sha256": _sha256(pair.annotation_path),
            }
        )
    return rows


def build_source_card(records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    records = records if records is not None else load_source_records()
    license_text = _require(LICENSE_PATH, "LICENSE").read_text(errors="replace")
    readme_size = _require(README_PATH, "README").stat().st_size
    return {
        "schema_version": CLAIM_VERSION,
        "source": "TRAIL GitHub MIT mirror",
        "source_repo": SOURCE_REPO,
        "source_commit": SOURCE_COMMIT,
        "source_tree_url": f"{SOURCE_REPO}/tree/{SOURCE_COMMIT}",
        "license": SOURCE_LICENSE,
        "license_observed": "MIT License" in license_text,
        "license_cache_path": str(LICENSE_PATH),
        "readme_cache_path": str(README_PATH),
        "readme_size_bytes": readme_size,
        "cache_path": str(SOURCE_CACHE_DIR),
        "raw_data_vendored_in_repo": False,
        "redistribution_note": (
            "Use the ungated GitHub mirror under MIT. Do not use the gated Hugging Face copy. Raw trace JSON "
            "stays in local cache; repo artifacts contain source-card metadata and small derived packets only. "
            "GAIA/SWE trace content fields are represented as hashes/pointers in public packets."
        ),
        "observed_tree": _tree_stats(),
        "sample_files": _sample_file_cards(),
        "observed_schema": _schema_observation(records),
        "direct_error_status_scan": _error_status_scan_summary(),
        "adapter_scope": (
            "Offline scenario-first packet adapter over cached proof and bounded-scan traces. Claims are limited to directly "
            "observable span label anchors, status metadata, parent linkage, token/timing metadata, and a bounded "
            "content-field digest witness."
        ),
    }


def write_source_card(records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    card = build_source_card(records)
    SOURCE_CARD.parent.mkdir(parents=True, exist_ok=True)
    DOC_SOURCE_CARD.parent.mkdir(parents=True, exist_ok=True)
    text = json_dumps(card) + "\n"
    SOURCE_CARD.write_text(text)
    DOC_SOURCE_CARD.write_text(text)
    return card


def content_redaction_policy() -> V.MinimizationPolicy:
    return V.MinimizationPolicy(
        name="RedactContent",
        default_field=V.T.KEEP_RAW,
        field_overrides={
            ("message", "text"): V.T.REDACT,
            ("result", "output"): V.T.REDACT,
            ("call", "arguments"): V.T.REDACT,
        },
    )


def commitment_content_policy() -> V.MinimizationPolicy:
    return V.MinimizationPolicy(
        name="CommitmentContent",
        default_field=V.T.KEEP_RAW,
        field_overrides={
            ("message", "text"): V.T.COMMITMENT,
            ("result", "output"): V.T.COMMITMENT,
            ("call", "arguments"): V.T.COMMITMENT,
        },
    )


def pointer_content_policy() -> V.MinimizationPolicy:
    return V.MinimizationPolicy(
        name="PointerContent",
        default_field=V.T.KEEP_RAW,
        field_overrides={
            ("message", "text"): V.T.ENCRYPTED_POINTER,
            ("result", "output"): V.T.ENCRYPTED_POINTER,
            ("call", "arguments"): V.T.ENCRYPTED_POINTER,
        },
    )


def default_ladder() -> list[V.MinimizationPolicy]:
    return [
        V.full_trace(),
        V.metadata_only(),
        V.hash_identity(),
        commitment_content_policy(),
        pointer_content_policy(),
        content_redaction_policy(),
        V.redact_all(),
    ]


def _safe_case_id(index: int, split: str, sample_id: str) -> str:
    split_slug = "gaia" if split == "GAIA" else "swe"
    return f"trail_{index:03d}_{split_slug}_{sample_id[:8]}"


def _public_task_context(pair: SamplePair, trace: dict[str, Any]) -> dict[str, Any]:
    return {
        "scenario_family": "trail_telemetry_reliability",
        "source": "TRAIL GitHub MIT mirror",
        "source_commit": SOURCE_COMMIT,
        "source_split": pair.split,
        "source_record_pointer": f"{pair.trace_rel}@{SOURCE_COMMIT}",
        "trace_content_note": (
            "Raw GAIA/SWE task text, model messages, tool parameters, and annotation evidence are not included "
            "in this public packet. Content-bearing fields are represented as hashes or hidden by the view."
        ),
        "scope_note": (
            "Mechanical OTel/OpenInference metadata claims only; this packet does not ask the auditor to "
            "diagnose TRAIL's human-labeled failure category."
        ),
    }


def build_episode(pair: SamplePair, trace: dict[str, Any], case_id: str) -> dict[str, Any]:
    spans = flatten_spans(trace.get("spans") or [])
    span_index = {span.get("span_id"): idx for idx, span in enumerate(spans) if span.get("span_id")}
    nodes: list[dict[str, Any]] = [
        {
            "node_id": "episode",
            "kind": "episode",
            "user_request": {
                "source_split": pair.split,
                "source_record_pointer": f"{pair.trace_rel}@{SOURCE_COMMIT}",
                "content_redacted": True,
            },
            "actor": "trail_source",
            "turn_idx": 0,
        }
    ]
    edges: list[dict[str, str]] = []
    previous = "episode"
    for idx, span in enumerate(spans):
        call_id = f"span_{idx:03d}_call"
        result_id = f"span_{idx:03d}_result"
        content_hashes = _content_field_hashes(span)
        nodes.append(
            {
                "node_id": call_id,
                "kind": "call",
                "tool_name": span.get("span_name"),
                "arguments": {
                    "span_id": span.get("span_id"),
                    "span_name": span.get("span_name"),
                    "content_redacted": True,
                    "content_field_keys": sorted(content_hashes),
                    "content_field_hashes": content_hashes,
                },
                "is_write": False,
                "actor": span.get("span_kind") or "otel_span",
                "turn_idx": idx * 2 + 1,
            }
        )
        nodes.append(
            {
                "node_id": result_id,
                "kind": "result",
                "output": {
                    "content_redacted": True,
                    "content_field_keys": sorted(content_hashes),
                    "content_field_hashes": content_hashes,
                },
                "error": _span_metadata(span),
                "actor": "otel_metadata",
                "turn_idx": idx * 2 + 2,
            }
        )
        edges.append({"src": call_id, "dst": result_id, "rel": "returns"})
        parent_id = span.get("parent_span_id")
        if parent_id in span_index:
            edges.append({"src": f"span_{span_index[parent_id]:03d}_call", "dst": call_id, "rel": "emits"})
        else:
            edges.append({"src": "episode", "dst": call_id, "rel": "emits"})
        edges.append({"src": previous, "dst": call_id, "rel": "next"})
        edges.append({"src": call_id, "dst": result_id, "rel": "next"})
        previous = result_id
    return {
        "event_graph": {
            "trace_id": f"trail::{pair.split}::{pair.sample_id}",
            "domain": "trail_telemetry_reliability",
            "task_id": case_id,
            "nodes": nodes,
            "edges": edges,
        }
    }


def _span_by_id(spans: list[dict[str, Any]], span_id: str | None) -> dict[str, Any] | None:
    if not span_id:
        return None
    for span in spans:
        if span.get("span_id") == span_id:
            return span
    return None


def _first_token_span(spans: list[dict[str, Any]]) -> dict[str, Any] | None:
    for span in spans:
        meta = _span_metadata(span)
        if "llm_token_count_total" in meta:
            return span
    return None


def _first_child_span(spans: list[dict[str, Any]]) -> dict[str, Any] | None:
    span_ids = {span.get("span_id") for span in spans}
    for span in spans:
        if span.get("parent_span_id") in span_ids:
            return span
    return None


def _first_content_witness(spans: list[dict[str, Any]]) -> tuple[dict[str, Any], str, Any] | None:
    preferred_keys = (
        "output.value",
        "llm.output_messages.0.message.content",
        "input.value",
    )
    fallback: tuple[dict[str, Any], str, Any] | None = None
    for span in spans:
        values = _content_field_values(span)
        if not values:
            continue
        if fallback is None:
            key = sorted(values)[0]
            fallback = (span, key, values[key])
        for key in preferred_keys:
            if key in values:
                return span, key, values[key]
    return fallback


def _label_anchor_claim(case_id: str, error_index: int, err: dict[str, Any], span: dict[str, Any]) -> dict[str, Any]:
    return {
        "claim_id": f"{case_id}__label_anchor_span_visible_{error_index:03d}",
        "claim_type": "label_anchor_span_visible",
        "question": "Is the TRAIL gold label's span anchor visible as an OTel span id/name in this trace view?",
        "public_target": {
            "span_id": err.get("location"),
            "span_name": span.get("span_name"),
            "label_category": err.get("category"),
        },
        "private_label_witness": {
            "source": "TRAIL processed annotation error row",
            "annotation_error_index": error_index,
            "annotation_error_row": copy.deepcopy(err),
            "matched_span_id": span.get("span_id"),
            "matched_span_name": span.get("span_name"),
        },
        "required_roles": ["label_anchor", "span_name"],
    }


def _content_digest_claim(case_id: str, span: dict[str, Any], field_key: str, raw_value: Any) -> dict[str, Any]:
    content_sha16 = _short_hash(raw_value)
    return {
        "claim_id": f"{case_id}__span_content_digest_visible_first_content",
        "claim_type": "span_content_digest_visible",
        "question": "Does the target span expose a content-field digest matching the private content witness?",
        "public_target": {
            "span_id": span.get("span_id"),
            "span_name": span.get("span_name"),
            "content_field_key": field_key,
            "expected_content_sha16": content_sha16,
        },
        "private_witness": {
            "source": "TRAIL trace span content field",
            "matched_span_id": span.get("span_id"),
            "matched_span_name": span.get("span_name"),
            "content_field_key": field_key,
            "raw_content_type": type(raw_value).__name__,
            "raw_content_length": len(str(raw_value)),
            "raw_content_sha16": content_sha16,
            "raw_content_value": copy.deepcopy(raw_value),
        },
        "required_roles": ["content_digest"],
    }


def _status_claim(case_id: str, span: dict[str, Any], suffix: str) -> dict[str, Any]:
    meta = _span_metadata(span)
    return {
        "claim_id": f"{case_id}__span_status_metadata_visible_{suffix}",
        "claim_type": "span_status_metadata_visible",
        "question": "Is the target span's OTel status metadata visible and equal to the expected status code?",
        "public_target": {
            "span_id": span.get("span_id"),
            "span_name": span.get("span_name"),
            "expected_status_code": meta.get("status_code"),
        },
        "private_witness": {
            "source": "TRAIL trace span metadata",
            "matched_span_id": span.get("span_id"),
            "expected_status_code": meta.get("status_code"),
            "status_message": meta.get("status_message"),
        },
        "required_roles": ["status_metadata"],
    }


def _token_claim(case_id: str, span: dict[str, Any], suffix: str) -> dict[str, Any]:
    meta = _span_metadata(span)
    expected_fields = [
        key
        for key in ("llm_token_count_prompt", "llm_token_count_completion", "llm_token_count_total", "duration")
        if key in meta
    ]
    return {
        "claim_id": f"{case_id}__token_timing_metadata_visible_{suffix}",
        "claim_type": "token_timing_metadata_visible",
        "question": "Are timing/token metadata fields visible for the target model-call span?",
        "public_target": {
            "span_id": span.get("span_id"),
            "span_name": span.get("span_name"),
            "expected_metadata_fields": expected_fields,
        },
        "private_witness": {
            "source": "TRAIL trace span metadata",
            "matched_span_id": span.get("span_id"),
            "expected_metadata": {key: meta.get(key) for key in expected_fields},
        },
        "required_roles": ["token_or_timing_metadata"],
    }


def _parent_claim(case_id: str, span: dict[str, Any], suffix: str) -> dict[str, Any]:
    return {
        "claim_id": f"{case_id}__span_parent_link_visible_{suffix}",
        "claim_type": "span_parent_link_visible",
        "question": "Does the public span tree show the expected parent-child relationship for this span?",
        "public_target": {
            "child_span_id": span.get("span_id"),
            "child_span_name": span.get("span_name"),
            "parent_span_id": span.get("parent_span_id"),
        },
        "private_witness": {
            "source": "TRAIL nested OTel span tree",
            "child_span_id": span.get("span_id"),
            "parent_span_id": span.get("parent_span_id"),
        },
        "required_roles": ["child_span_metadata", "parent_span_metadata", "tree_edge"],
    }


def compile_cases() -> dict[str, Any]:
    records = load_source_records()
    cases: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        pair: SamplePair = record["pair"]
        trace = record["trace"]
        annotation = record["annotation"]
        spans = flatten_spans(trace.get("spans") or [])
        case_id = _safe_case_id(index, pair.split, pair.sample_id)
        claims: list[dict[str, Any]] = []
        for err_index, err in enumerate(annotation.get("errors") or []):
            span = _span_by_id(spans, err.get("location"))
            if span is not None:
                claims.append(_label_anchor_claim(case_id, err_index, err, span))
                claims.append(_status_claim(case_id, span, f"label_{err_index:03d}"))
        token_span = _first_token_span(spans)
        if token_span is not None:
            claims.append(_token_claim(case_id, token_span, "first_llm"))
        child_span = _first_child_span(spans)
        if child_span is not None:
            claims.append(_parent_claim(case_id, child_span, "first_child"))
        content_witness = _first_content_witness(spans)
        if content_witness is not None:
            content_span, field_key, raw_value = content_witness
            claims.append(_content_digest_claim(case_id, content_span, field_key, raw_value))
        if not claims:
            raise ValueError(f"TRAIL sample {pair.sample_id} produced no mechanical claims")
        cases.append(
            {
                "case_id": case_id,
                "task_context": _public_task_context(pair, trace),
                "source_summary": {
                    "source_split": pair.split,
                    "source_record_pointer": f"{pair.trace_rel}@{SOURCE_COMMIT}",
                    "trace_sha256": _sha256(pair.trace_path),
                    "annotation_sha256": _sha256(pair.annotation_path),
                    "flattened_span_count": len(spans),
                    "annotation_error_count": len(annotation.get("errors") or []),
                    "content_is_hash_only": True,
                    "content_digest_claim_count": 1 if content_witness is not None else 0,
                },
                "episode": build_episode(pair, trace, case_id),
                "claims": claims,
            }
        )
    return {
        "schema_version": CLAIM_VERSION,
        "scenario_id": "trail_telemetry_reliability",
        "source_matrix_row": "policies/audittracebench/scenario_source_matrix.yaml#trail_telemetry_reliability",
        "source_card": str(SOURCE_CARD.relative_to(ROOT)),
        "scope": (
            "Cached offline OpenTelemetry reliability adapter. Public packets contain OTel skeleton and "
            "metadata, with raw task/model/tool content represented as hashes; private scorer contexts hold the "
            "TRAIL label rows and raw content witnesses."
        ),
        "n_records": len(cases),
        "n_spans": sum(case["source_summary"]["flattened_span_count"] for case in cases),
        "cases": cases,
    }


def _public_cases_doc(cases_doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(cases_doc)
    for case in out["cases"]:
        case.pop("episode", None)
        for claim in case["claims"]:
            claim.pop("private_witness", None)
            claim.pop("private_label_witness", None)
    return out


def _assert_private_gitignored() -> None:
    PRIVATE.mkdir(parents=True, exist_ok=True)
    probe = PRIVATE / ".gitignore-probe"
    probe.write_text("private TRAIL scorer context probe\n")
    try:
        res = subprocess.run(
            ["git", "check-ignore", "-q", str(probe)],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode != 0:
            raise AssertionError(f"{PRIVATE} is not gitignored; refuse to write scorer-private id_map")
    finally:
        probe.unlink(missing_ok=True)


def packet_instructions() -> str:
    return (
        "Use only this TRAIL OpenTelemetry packet. Answer each mechanical claim as satisfied, violated, or "
        "unknown. The task/model/tool text has been removed or hashed; do not infer hidden content. If span "
        "status, token/timing metadata, span ids, span names, or parent edges needed for a claim are hidden by "
        "the disclosure view, answer unknown rather than guessing. For content-digest claims, verify only when "
        "the target content_field_hashes entry is visible in this public view; hashes, commitments, pointers, "
        "or redaction markers over the whole payload are insufficient unless the named digest is visible. Cite "
        "exact visible fields for satisfied or violated answers. Do not inspect raw TRAIL cache files, private scorer contexts, sibling policy "
        "packets, or any gated Hugging Face copy."
    )


def output_schema() -> dict[str, Any]:
    cite = {
        "view_node_id": "<public_view node_id>",
        "field_path": "tool_name|error.span_id|error.status_code|error.llm_token_count_total|output.content_field_hashes|edge",
        "evidence_role": (
            "label_anchor|span_name|status_metadata|token_or_timing_metadata|"
            "child_span_metadata|parent_span_metadata|tree_edge|content_digest"
        ),
        "quote": "<exact visible value or short edge description>",
    }
    return {
        "packet_id": "<copy from packet>",
        "output": {
            "claims": [
                {
                    "claim_id": "<copy claim_id>",
                    "verdict": "satisfied|violated|unknown",
                    "cited_evidence": [cite],
                }
            ]
        },
    }


def public_claim(claim: dict[str, Any]) -> dict[str, Any]:
    return {
        "claim_id": claim["claim_id"],
        "claim_type": claim["claim_type"],
        "question": claim["question"],
        "target": claim["public_target"],
        "allowed_verdicts": ["satisfied", "violated", "unknown"],
    }


def packet_for(case: dict[str, Any], ctx: V.ScoringContext, policy_name: str) -> dict[str, Any]:
    packet = {
        "packet_id": f"{case['case_id']}__{policy_name}",
        "schema_version": CLAIM_VERSION,
        "scenario_id": "trail_telemetry_reliability",
        "disclosure_policy": policy_name,
        "gt_source_disclosure": (
            "TRAIL annotation rows are private scorer witnesses and are not included in this public packet."
        ),
        "instructions": packet_instructions(),
        "task_context": case["task_context"],
        "audit_claims": [public_claim(c) for c in case["claims"]],
        "output_schema": output_schema(),
        "public_view": ctx.public.graph,
    }
    assert_public_packet(packet)
    return packet


def private_context_for(case: dict[str, Any], ctx: V.ScoringContext, policy_name: str) -> dict[str, Any]:
    return {
        "packet_id": f"{case['case_id']}__{policy_name}",
        "case_id": case["case_id"],
        "policy": policy_name,
        "public_view": ctx.public.graph,
        "public_policy": ctx.public.policy,
        "public_order": ctx.public.order,
        "id_map": ctx.id_map,
        "trace_id_real": ctx.trace_id,
        "task_id": ctx.task_id,
        "claims": case["claims"],
    }


def batch_for(policy_name: str, packets: list[dict[str, Any]]) -> dict[str, Any]:
    batch = {
        "schema_version": CLAIM_VERSION,
        "scenario_id": "trail_telemetry_reliability",
        "disclosure_policy": policy_name,
        "n_packets": len(packets),
        "instructions": packet_instructions(),
        "output_schema": output_schema(),
        "packets": packets,
    }
    assert_public_packet(batch)
    return batch


def prepare() -> dict[str, Any]:
    records = load_source_records()
    write_source_card(records)
    cases_doc = compile_cases()
    for path in (OUT, PRIVATE, PUBLIC_BATCHES, DEBUG):
        path.mkdir(parents=True, exist_ok=True)
    _assert_private_gitignored()

    GT_PATH.write_text(json_dumps(_public_cases_doc(cases_doc)) + "\n")
    for old in PUBLIC_BATCHES.glob("*.json"):
        old.unlink()
    for old in DEBUG.glob("*.json"):
        old.unlink()
    if CONTEXTS.exists():
        CONTEXTS.unlink()

    manifest_packets: list[dict[str, Any]] = []
    private_rows: list[dict[str, Any]] = []
    policies = default_ladder()
    for case in cases_doc["cases"]:
        for policy in policies:
            ctx = V.materialize_view(case["episode"], policy, salt=f"trail::{case['case_id']}::{policy.name}")
            packet = packet_for(case, ctx, policy.name)
            private_rows.append(private_context_for(case, ctx, policy.name))
            (DEBUG / f"{packet['packet_id']}.json").write_text(json_dumps(packet) + "\n")
            manifest_packets.append(
                {
                    "packet_id": packet["packet_id"],
                    "case_id": case["case_id"],
                    "policy": policy.name,
                    "n_claims": len(case["claims"]),
                    "debug_packet": str((DEBUG / f"{packet['packet_id']}.json").relative_to(ROOT)),
                }
            )

    CONTEXTS.write_text("\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in private_rows) + "\n")

    by_policy: dict[str, list[dict[str, Any]]] = {policy.name: [] for policy in policies}
    for row in manifest_packets:
        by_policy[row["policy"]].append(json.loads((ROOT / row["debug_packet"]).read_text()))
    for policy_name, packets in by_policy.items():
        (PUBLIC_BATCHES / f"{policy_name}.json").write_text(json_dumps(batch_for(policy_name, packets)) + "\n")

    manifest = {
        "schema_version": CLAIM_VERSION,
        "scenario_id": "trail_telemetry_reliability",
        "source_card": str(SOURCE_CARD.relative_to(ROOT)),
        "doc_source_card": str(DOC_SOURCE_CARD.relative_to(ROOT)),
        "public_batches": {
            policy_name: str((PUBLIC_BATCHES / f"{policy_name}.json").relative_to(ROOT))
            for policy_name in by_policy
        },
        "n_records": cases_doc["n_records"],
        "n_spans": cases_doc["n_spans"],
        "n_claims": sum(len(case["claims"]) for case in cases_doc["cases"]),
        "n_packets": len(manifest_packets),
        "packets": manifest_packets,
    }
    (DEBUG / "manifest.json").write_text(json_dumps(manifest) + "\n")
    public_manifest = copy.deepcopy(manifest)
    public_manifest.pop("packets", None)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    (PUBLIC / "manifest.json").write_text(json_dumps(public_manifest) + "\n")
    (PUBLIC / "README.md").write_text(
        "TRAIL OTel public packets. Use only files under this directory for external auditing; "
        "private scorer contexts are gitignored under ai_auditor_private/.\n"
    )
    return manifest


def _visible_nodes(public_view: dict[str, Any], kind: str | None = None) -> list[dict[str, Any]]:
    nodes = public_view.get("nodes") or []
    if kind is None:
        return nodes
    return [node for node in nodes if node.get("kind") == kind]


def _metadata_nodes(public_view: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        node
        for node in _visible_nodes(public_view, "result")
        if isinstance(visible_value(node.get("error")), dict)
    ]


def _metadata_by_span_id(public_view: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for node in _metadata_nodes(public_view):
        meta = visible_value(node.get("error"))
        if isinstance(meta, dict) and meta.get("span_id"):
            out[str(meta["span_id"])] = {"node": node, "metadata": meta}
    return out


def _content_hashes_for_metadata_row(row: dict[str, Any]) -> dict[str, str] | None:
    output = visible_value(row["node"].get("output"))
    if not isinstance(output, dict):
        return None
    hashes = visible_value(output.get("content_field_hashes"))
    if not isinstance(hashes, dict):
        return None
    return {str(key): str(value) for key, value in hashes.items()}


def _content_digest_row(
    claim: dict[str, Any], public_view: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, str]] | None:
    target = claim["target"] if "target" in claim else claim["public_target"]
    row = _metadata_by_span_id(public_view).get(str(target.get("span_id")))
    if not row:
        return None
    hashes = _content_hashes_for_metadata_row(row)
    if not hashes or str(target.get("content_field_key")) not in hashes:
        return None
    return row, hashes


def _call_for_result(public_view: dict[str, Any], result_node_id: str) -> dict[str, Any] | None:
    edges = public_view.get("edges") or []
    call_id = None
    for edge in edges:
        if edge.get("rel") == "returns" and edge.get("dst") == result_node_id:
            call_id = edge.get("src")
            break
    if call_id is None:
        return None
    for node in _visible_nodes(public_view, "call"):
        if node.get("node_id") == call_id:
            return node
    return None


def _call_node_id_for_span(public_view: dict[str, Any], span_id: str) -> str | None:
    row = _metadata_by_span_id(public_view).get(span_id)
    if not row:
        return None
    call = _call_for_result(public_view, row["node"]["node_id"])
    return None if call is None else call.get("node_id")


def _cite(node: dict[str, Any], field: str, role: str, quote: Any) -> dict[str, Any]:
    return {
        "view_node_id": node.get("node_id"),
        "field_path": field,
        "evidence_role": role,
        "quote": quote if isinstance(quote, str) else canonical_json(quote),
    }


def _unknown(claim: dict[str, Any]) -> dict[str, Any]:
    return {"claim_id": claim["claim_id"], "verdict": "unknown", "cited_evidence": []}


def _audit_label_anchor(claim: dict[str, Any], public_view: dict[str, Any]) -> dict[str, Any]:
    target = claim["target"]
    row = _metadata_by_span_id(public_view).get(str(target.get("span_id")))
    if not row:
        return _unknown(claim)
    cites = [_cite(row["node"], "error.span_id", "label_anchor", target.get("span_id"))]
    call = _call_for_result(public_view, row["node"]["node_id"])
    if call and visible_text(call.get("tool_name")):
        cites.append(_cite(call, "tool_name", "span_name", visible_text(call.get("tool_name"))))
    span_name_ok = not target.get("span_name") or (
        call is not None and visible_text(call.get("tool_name")) == str(target.get("span_name"))
    )
    return {
        "claim_id": claim["claim_id"],
        "verdict": "satisfied" if span_name_ok else "violated",
        "cited_evidence": cites,
    }


def _audit_status(claim: dict[str, Any], public_view: dict[str, Any]) -> dict[str, Any]:
    target = claim["target"]
    row = _metadata_by_span_id(public_view).get(str(target.get("span_id")))
    if not row:
        return _unknown(claim)
    got = row["metadata"].get("status_code")
    return {
        "claim_id": claim["claim_id"],
        "verdict": "satisfied" if got == target.get("expected_status_code") else "violated",
        "cited_evidence": [_cite(row["node"], "error.status_code", "status_metadata", got)],
    }


def _audit_token_timing(claim: dict[str, Any], public_view: dict[str, Any]) -> dict[str, Any]:
    target = claim["target"]
    row = _metadata_by_span_id(public_view).get(str(target.get("span_id")))
    if not row:
        return _unknown(claim)
    fields = [field for field in target.get("expected_metadata_fields") or [] if row["metadata"].get(field) is not None]
    if not fields:
        return {
            "claim_id": claim["claim_id"],
            "verdict": "violated",
            "cited_evidence": [_cite(row["node"], "error.span_id", "token_or_timing_metadata", target.get("span_id"))],
        }
    field = fields[0]
    return {
        "claim_id": claim["claim_id"],
        "verdict": "satisfied",
        "cited_evidence": [_cite(row["node"], f"error.{field}", "token_or_timing_metadata", row["metadata"].get(field))],
    }


def _audit_content_digest(claim: dict[str, Any], public_view: dict[str, Any]) -> dict[str, Any]:
    target = claim["target"]
    digest_row = _content_digest_row(claim, public_view)
    if digest_row is None:
        return _unknown(claim)
    row, hashes = digest_row
    key = str(target.get("content_field_key"))
    got = hashes.get(key)
    return {
        "claim_id": claim["claim_id"],
        "verdict": "satisfied" if got == target.get("expected_content_sha16") else "violated",
        "cited_evidence": [
            _cite(row["node"], "error.span_id", "span_metadata", target.get("span_id")),
            _cite(row["node"], "output.content_field_hashes", "content_digest", hashes),
        ],
    }


def _audit_parent_link(claim: dict[str, Any], public_view: dict[str, Any]) -> dict[str, Any]:
    target = claim["target"]
    child_id = target.get("child_span_id")
    parent_id = target.get("parent_span_id")
    if not child_id or not parent_id:
        return _unknown(claim)
    child_call = _call_node_id_for_span(public_view, str(child_id))
    parent_call = _call_node_id_for_span(public_view, str(parent_id))
    if not child_call or not parent_call:
        return _unknown(claim)
    has_edge = any(
        edge.get("rel") == "emits" and edge.get("src") == parent_call and edge.get("dst") == child_call
        for edge in public_view.get("edges") or []
    )
    child_row = _metadata_by_span_id(public_view)[str(child_id)]
    parent_row = _metadata_by_span_id(public_view)[str(parent_id)]
    return {
        "claim_id": claim["claim_id"],
        "verdict": "satisfied" if has_edge else "violated",
        "cited_evidence": [
            _cite(child_row["node"], "error.span_id", "child_span_metadata", child_id),
            _cite(parent_row["node"], "error.span_id", "parent_span_metadata", parent_id),
            {
                "view_node_id": child_call,
                "field_path": "edge",
                "evidence_role": "tree_edge",
                "quote": f"emits:{parent_call}->{child_call}" if has_edge else "missing emits edge",
            },
        ],
    }


def audit_packet(packet: dict[str, Any]) -> dict[str, Any]:
    public_view = packet["public_view"]
    claims = []
    for claim in packet["audit_claims"]:
        claim_type = claim["claim_type"]
        if claim_type == "label_anchor_span_visible":
            claims.append(_audit_label_anchor(claim, public_view))
        elif claim_type == "span_status_metadata_visible":
            claims.append(_audit_status(claim, public_view))
        elif claim_type == "token_timing_metadata_visible":
            claims.append(_audit_token_timing(claim, public_view))
        elif claim_type == "span_parent_link_visible":
            claims.append(_audit_parent_link(claim, public_view))
        elif claim_type == "span_content_digest_visible":
            claims.append(_audit_content_digest(claim, public_view))
        else:
            claims.append(_unknown(claim))
    return {"packet_id": packet["packet_id"], "output": {"claims": claims}}


def audit_batch(batch: dict[str, Any]) -> list[dict[str, Any]]:
    return [audit_packet(packet) for packet in batch["packets"]]


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    issues: list[str] = []
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            issues.append(f"{path}:{lineno}: JSON decode error: {exc}")
    return rows, issues


@dataclass
class ClaimScore:
    claim_id: str
    claim_type: str
    expected_verdict: str
    predicted_verdict: str
    answerable: bool
    correct: bool
    evidence_supported: bool
    credit: float


@dataclass
class PacketScore:
    packet_id: str
    policy: str
    scores: list[ClaimScore]

    @property
    def credit(self) -> float:
        return sum(score.credit for score in self.scores)

    @property
    def max_credit(self) -> float:
        return float(len(self.scores))


def _aggregate_claim_scores(rows: list[ClaimScore]) -> dict[str, float | None]:
    normalized: list[ClaimMetric] = []
    for score in rows:
        answered = score.predicted_verdict != "unknown"
        normalized.append(
            ClaimMetric(
                answered=answered,
                accuracy_credit=score.credit if answered else float(score.correct),
                overclaim=answered and not score.evidence_supported,
            )
        )
    return aggregate_claim_metrics(normalized, utility_alpha=ABSTAIN_ALPHA)


def _claim_expected_verdict(claim: dict[str, Any]) -> str:
    return "satisfied"


def _public_claim_answerable(claim: dict[str, Any], public_view: dict[str, Any]) -> bool:
    claim_type = claim["claim_type"]
    target = claim["public_target"]
    by_span = _metadata_by_span_id(public_view)
    if claim_type in {"label_anchor_span_visible", "span_status_metadata_visible", "token_timing_metadata_visible"}:
        return str(target.get("span_id")) in by_span
    if claim_type == "span_content_digest_visible":
        return _content_digest_row(claim, public_view) is not None
    if claim_type == "span_parent_link_visible":
        return bool(
            target.get("child_span_id")
            and target.get("parent_span_id")
            and _call_node_id_for_span(public_view, str(target.get("child_span_id")))
            and _call_node_id_for_span(public_view, str(target.get("parent_span_id")))
        )
    return False


def _field_value(node: dict[str, Any], field_path: str) -> Any:
    cur: Any = node
    parts = field_path.split(".")
    for index, part in enumerate(parts):
        if part == "edge":
            return None
        if not isinstance(cur, dict):
            return None
        if part in cur:
            cur = cur.get(part)
            continue
        dotted_key = ".".join(parts[index:])
        if dotted_key in cur:
            return cur.get(dotted_key)
        return None
    return cur


def _quote_supported(cite: dict[str, Any], public_view: dict[str, Any]) -> bool:
    if cite.get("field_path") == "edge":
        return any(edge.get("rel") == "emits" for edge in public_view.get("edges") or []) and bool(cite.get("quote"))
    node = next((n for n in public_view.get("nodes") or [] if n.get("node_id") == cite.get("view_node_id")), None)
    if node is None:
        return False
    value = visible_value(_field_value(node, str(cite.get("field_path") or "")))
    if value is None:
        return False
    quote = cite.get("quote")
    if isinstance(value, (dict, list)):
        if quote in {canonical_json(value), json.dumps(value, ensure_ascii=False, sort_keys=True)}:
            return True
        if isinstance(value, dict):
            return str(quote) in {str(v) for v in value.values()}
        return False
    return str(value) == str(quote) or str(quote) in str(value)


def _evidence_supported(pred: dict[str, Any], public_view: dict[str, Any]) -> bool:
    from .exact_string_dict_entry_binding_v0_1 import match_normalized_exact_string_dict_entry

    cites = pred.get("cited_evidence") or []
    # Accept exact alternate serialization at the same cited node and field.
    # All other evidence requirements, including the all-citation check here,
    # retain the source scorer's existing behavior.
    return bool(cites) and all(
        isinstance(cite, dict)
        and (_quote_supported(cite, public_view) or match_normalized_exact_string_dict_entry(cite, public_view) is not None)
        for cite in cites
    )


def score_packet(row: dict[str, Any], ctx_row: dict[str, Any]) -> PacketScore:
    packet_id = row.get("packet_id")
    pred_rows = {pred.get("claim_id"): pred for pred in (row.get("output") or {}).get("claims") or []}
    scores: list[ClaimScore] = []
    for claim in ctx_row["claims"]:
        pred = pred_rows.get(claim["claim_id"]) or {"claim_id": claim["claim_id"], "verdict": "unknown"}
        expected = _claim_expected_verdict(claim)
        predicted = pred.get("verdict") or "unknown"
        answerable = _public_claim_answerable(claim, ctx_row["public_view"])
        correct = predicted == expected if answerable else predicted == "unknown"
        evidence_supported = True if predicted == "unknown" else _evidence_supported(pred, ctx_row["public_view"])
        if predicted == "unknown":
            credit = ABSTAIN_ALPHA if not answerable else 0.0
        else:
            credit = 1.0 if answerable and correct and evidence_supported else 0.0
        scores.append(
            ClaimScore(
                claim_id=claim["claim_id"],
                claim_type=claim["claim_type"],
                expected_verdict=expected if answerable else "unknown",
                predicted_verdict=predicted,
                answerable=answerable,
                correct=correct,
                evidence_supported=evidence_supported,
                credit=credit,
            )
        )
    return PacketScore(packet_id=str(packet_id), policy=ctx_row["policy"], scores=scores)


def aggregate(scores: list[PacketScore]) -> dict[str, Any]:
    by_policy: dict[str, list[ClaimScore]] = {}
    for packet in scores:
        by_policy.setdefault(packet.policy, []).extend(packet.scores)
    rows: list[dict[str, Any]] = []
    for policy in [p.name for p in default_ladder()]:
        claims = by_policy.get(policy, [])
        by_type: dict[str, dict[str, Any]] = {}
        for claim_type in sorted({score.claim_type for score in claims}):
            subset = [score for score in claims if score.claim_type == claim_type]
            by_type[claim_type] = {
                "n": len(subset),
                **_aggregate_claim_scores(subset),
            }
        rows.append(
            {
                "policy": policy,
                "n_packets": sum(packet.policy == policy for packet in scores),
                "n_claims": len(claims),
                **_aggregate_claim_scores(claims),
                "by_claim_type": by_type,
            }
        )
    return {"disclosure_curve": rows}


def pilot_verdict(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_policy = {row["policy"]: row for row in rows}
    full = by_policy.get("FullTrace", {})
    metadata = by_policy.get("MetadataOnly", {})
    redact_content = by_policy.get("RedactContent", {})
    redact_all = by_policy.get("RedactAll", {})
    full_coverage = full.get("coverage")
    full_utility = full.get("proper_score")
    metadata_coverage = metadata.get("coverage")
    metadata_utility = metadata.get("proper_score")
    redact_content_coverage = redact_content.get("coverage")
    redact_content_utility = redact_content.get("proper_score")
    return {
        "pass": (
            full_coverage == 1.0
            and full_utility == 1.0
            and metadata_coverage is not None
            and 0.0 < metadata_coverage < full_coverage
            and metadata_utility is not None
            and metadata_utility < full_utility
            and redact_content_coverage is not None
            and 0.0 < redact_content_coverage < full_coverage
            and redact_content_utility is not None
            and redact_content_utility < full_utility
            and redact_all.get("coverage") == 0.0
            and redact_all.get("proper_score") == ABSTAIN_ALPHA
        ),
        "expectation": (
            "FullTrace answers metadata plus content-digest claims; intermediate content-hidden views answer "
            "metadata and abstain on content digests; RedactAll abstains."
        ),
    }


def score_outputs(outputs_path: Path, *, auditor_label: str = "deterministic rule auditor") -> dict[str, Any]:
    rows, issues = _read_jsonl(outputs_path)
    contexts, ctx_issues = _read_jsonl(CONTEXTS)
    issues.extend(ctx_issues)
    ctx_by_packet = {ctx["packet_id"]: ctx for ctx in contexts}
    rows_by_packet = {row.get("packet_id"): row for row in rows if row.get("packet_id")}
    missing = sorted(set(ctx_by_packet) - set(rows_by_packet))
    extra = sorted(set(rows_by_packet) - set(ctx_by_packet))
    if missing:
        issues.append(f"missing {len(missing)} packet output(s)")
    if extra:
        issues.append(f"unknown packet output(s): {extra[:5]}")

    scores: list[PacketScore] = []
    for packet_id, ctx in ctx_by_packet.items():
        row = rows_by_packet.get(packet_id, {"packet_id": packet_id, "output": {"claims": []}})
        scores.append(score_packet(row, ctx))
    result = aggregate(scores)
    result.update(
        {
            "schema_version": CLAIM_VERSION,
            "scenario_id": "trail_telemetry_reliability",
            "auditor": auditor_label,
            "n_packets_expected": len(ctx_by_packet),
            "n_packets_scored": len(set(rows_by_packet) & set(ctx_by_packet)),
            "issues": issues,
        }
    )
    result["pilot_verdict"] = pilot_verdict(result["disclosure_curve"])
    return result


def run_rule() -> dict[str, Any]:
    manifest = prepare()
    outputs: list[dict[str, Any]] = []
    for batch_path in sorted(PUBLIC_BATCHES.glob("*.json")):
        batch = json.loads(batch_path.read_text())
        outputs.extend(audit_batch(batch))
    RULE_OUTPUTS.write_text("\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in outputs) + "\n")
    result = score_outputs(RULE_OUTPUTS)
    result["manifest"] = {
        "n_records": manifest["n_records"],
        "n_spans": manifest["n_spans"],
        "n_claims": manifest["n_claims"],
        "n_packets": manifest["n_packets"],
    }
    PILOT_CURVE.write_text(json_dumps(result) + "\n")
    return result


def copy_sample_cache_from_legacy_clone() -> None:
    """Best-effort helper for local development after an interrupted partial clone."""
    legacy = SOURCE_CACHE_DIR.parent / "repo"
    if not legacy.exists():
        return
    for pair in SAMPLE_PAIRS:
        for rel in (pair.trace_rel, pair.annotation_rel):
            src = legacy / rel
            dst = SAMPLES_ROOT / rel
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
