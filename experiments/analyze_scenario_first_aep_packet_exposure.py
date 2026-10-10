#!/usr/bin/env python3
"""Compare whole-packet exposure for frozen n=30 AEP and MetadataOnly packets."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audittracebench.scenario_first.aep_packet_exposure import (  # noqa: E402
    ACCOUNTING_SCHEMA_VERSION,
    METADATA_ONLY_METHOD,
    QUERY_AWARE_METHOD,
    accounting_contract,
    compare_matched_packet_exposure,
)


QUERY_AWARE_ROOT: Final = (
    ROOT
    / "artifacts/scenario_first/aep_bridge_scaled/seed_20260712_n30_metadata_cap"
)
METADATA_PUBLIC_ROOT: Final = (
    ROOT
    / "artifacts/scenario_first/llm_auditor_sample_scaled/seed_20260712_n30"
    / "ai_auditor_public"
)
DEFAULT_OUTPUT: Final = QUERY_AWARE_ROOT / "packet_exposure_accounting.json"

QUERY_AWARE_MANIFEST_SCHEMA: Final = (
    "scenario_first_aep_real_auditor_handoff_v0.1"
)
METADATA_MANIFEST_SCHEMA: Final = "scenario_first_llm_auditor_sample_v0.2"
QUERY_AWARE_DISCLOSURE_POLICY: Final = "QueryAware<MetadataOnly>"
METADATA_DISCLOSURE_POLICY: Final = "MetadataOnly"
EXPECTED_SEED: Final = 20260712
EXPECTED_PAIR_COUNT: Final = 30
EXPECTED_SOURCE_COUNTS: Final = {
    "privacylens": 9,
    "tau_airline": 12,
    "trail": 9,
}


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load JSON object {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON document must be an object: {path}")
    return value


def _safe_child(root: Path, relative_path: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("manifest batch path must be a non-empty string")
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"manifest batch path escapes root: {relative_path}") from exc
    return candidate


def _sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _packet_list(batch: Mapping[str, Any], *, label: str) -> list[dict[str, Any]]:
    packets = batch.get("packets")
    if not isinstance(packets, list) or any(
        not isinstance(packet, dict) for packet in packets
    ):
        raise ValueError(f"{label} packets must be a list of JSON objects")
    return packets


def _source_counts(packets: list[tuple[str, dict[str, Any]]]) -> dict[str, int]:
    return dict(sorted(Counter(source for source, _ in packets).items()))


def _assert_frozen_counts(
    packets: list[tuple[str, dict[str, Any]]], *, label: str
) -> None:
    counts = _source_counts(packets)
    if len(packets) != EXPECTED_PAIR_COUNT or counts != EXPECTED_SOURCE_COUNTS:
        raise ValueError(
            f"{label} is not the frozen n=30 source set: count={len(packets)}, "
            f"by_source={counts}"
        )


def _load_query_aware_packets(
    root: Path,
) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]], list[dict[str, Any]]]:
    manifest_path = root / "manifest.json"
    manifest = _load_json_object(manifest_path)
    if manifest.get("schema_version") != QUERY_AWARE_MANIFEST_SCHEMA:
        raise ValueError(
            f"unexpected QueryAwareAEP manifest schema: {manifest.get('schema_version')!r}"
        )
    if manifest.get("seed") != EXPECTED_SEED:
        raise ValueError(f"unexpected QueryAwareAEP seed: {manifest.get('seed')!r}")
    if manifest.get("cap_policy") != METADATA_DISCLOSURE_POLICY:
        raise ValueError("QueryAwareAEP handoff is not capped by MetadataOnly")
    if manifest.get("disclosure_policy") != QUERY_AWARE_DISCLOSURE_POLICY:
        raise ValueError("unexpected QueryAwareAEP disclosure policy")

    packets: list[tuple[str, dict[str, Any]]] = []
    inputs: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    batch_rows = manifest.get("batches")
    if not isinstance(batch_rows, list):
        raise ValueError("QueryAwareAEP manifest batches must be a list")
    for row in batch_rows:
        if not isinstance(row, dict):
            raise ValueError("QueryAwareAEP batch declaration must be an object")
        source = row.get("source")
        if not isinstance(source, str) or not source:
            raise ValueError("QueryAwareAEP batch source must be a non-empty string")
        if source in seen_sources:
            raise ValueError(f"duplicate QueryAwareAEP source batch: {source}")
        seen_sources.add(source)
        batch_path = _safe_child(root, row.get("path"))
        observed_sha256 = _sha256_path(batch_path)
        if row.get("sha256") != observed_sha256:
            raise ValueError(f"QueryAwareAEP batch hash mismatch: {batch_path}")
        batch = _load_json_object(batch_path)
        if batch.get("schema_version") != QUERY_AWARE_MANIFEST_SCHEMA:
            raise ValueError(f"QueryAwareAEP batch schema mismatch: {batch_path}")
        if batch.get("source") != source:
            raise ValueError(f"QueryAwareAEP batch source mismatch: {batch_path}")
        if batch.get("disclosure_policy") != QUERY_AWARE_DISCLOSURE_POLICY:
            raise ValueError(f"QueryAwareAEP batch policy mismatch: {batch_path}")
        batch_packets = _packet_list(batch, label=f"QueryAwareAEP {source}")
        if row.get("packet_count") != len(batch_packets):
            raise ValueError(f"QueryAwareAEP batch count mismatch: {batch_path}")
        for packet in batch_packets:
            if packet.get("disclosure_policy") != QUERY_AWARE_DISCLOSURE_POLICY:
                raise ValueError(
                    f"QueryAwareAEP packet policy mismatch: {packet.get('packet_id')!r}"
                )
            packets.append((source, packet))
        inputs.append(
            {
                "source": source,
                "path": _display_path(batch_path),
                "sha256": observed_sha256,
                "packet_count": len(batch_packets),
            }
        )

    counts = manifest.get("counts") or {}
    if counts.get("packets") != len(packets):
        raise ValueError("QueryAwareAEP manifest packet count does not match batches")
    if counts.get("by_source") != _source_counts(packets):
        raise ValueError("QueryAwareAEP manifest source counts do not match batches")
    _assert_frozen_counts(packets, label=QUERY_AWARE_METHOD)
    return manifest, packets, sorted(inputs, key=lambda row: str(row["source"]))


def _load_metadata_only_packets(
    root: Path,
) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]], list[dict[str, Any]]]:
    manifest_path = root / "manifest.json"
    manifest = _load_json_object(manifest_path)
    if manifest.get("schema_version") != METADATA_MANIFEST_SCHEMA:
        raise ValueError(
            f"unexpected MetadataOnly sample schema: {manifest.get('schema_version')!r}"
        )
    paired_views = manifest.get("paired_views") or {}
    if paired_views.get("complete") is not True or METADATA_DISCLOSURE_POLICY not in (
        paired_views.get("policies") or []
    ):
        raise ValueError("MetadataOnly sample does not declare a complete paired view set")

    packets: list[tuple[str, dict[str, Any]]] = []
    inputs: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    batch_rows = manifest.get("batches")
    if not isinstance(batch_rows, list):
        raise ValueError("MetadataOnly manifest batches must be a list")
    for row in batch_rows:
        if not isinstance(row, dict) or row.get("policy") != METADATA_DISCLOSURE_POLICY:
            continue
        source = row.get("source")
        if not isinstance(source, str) or not source:
            raise ValueError("MetadataOnly batch source must be a non-empty string")
        if source in seen_sources:
            raise ValueError(f"duplicate MetadataOnly source batch: {source}")
        seen_sources.add(source)
        batch_path = _safe_child(root, row.get("path"))
        batch = _load_json_object(batch_path)
        if batch.get("schema_version") != METADATA_MANIFEST_SCHEMA:
            raise ValueError(f"MetadataOnly batch schema mismatch: {batch_path}")
        if batch.get("source") != source:
            raise ValueError(f"MetadataOnly batch source mismatch: {batch_path}")
        if batch.get("disclosure_policy") != METADATA_DISCLOSURE_POLICY:
            raise ValueError(f"MetadataOnly batch policy mismatch: {batch_path}")
        batch_packets = _packet_list(batch, label=f"MetadataOnly {source}")
        batch_packet_ids = [packet.get("packet_id") for packet in batch_packets]
        if batch_packet_ids != row.get("packet_ids"):
            raise ValueError(f"MetadataOnly batch packet IDs mismatch: {batch_path}")
        for packet in batch_packets:
            if packet.get("disclosure_policy") != METADATA_DISCLOSURE_POLICY:
                raise ValueError(
                    f"MetadataOnly packet policy mismatch: {packet.get('packet_id')!r}"
                )
            packets.append((source, packet))
        inputs.append(
            {
                "source": source,
                "path": _display_path(batch_path),
                "sha256": _sha256_path(batch_path),
                "packet_count": len(batch_packets),
            }
        )

    declared_metadata_ids: set[str] = set()
    for unit in manifest.get("units") or []:
        if not isinstance(unit, dict):
            raise ValueError("MetadataOnly sample unit declaration must be an object")
        packet_ids = unit.get("packet_ids_by_policy") or {}
        packet_id = packet_ids.get(METADATA_DISCLOSURE_POLICY)
        if not isinstance(packet_id, str) or not packet_id:
            raise ValueError("MetadataOnly sample unit has no MetadataOnly packet ID")
        if packet_id in declared_metadata_ids:
            raise ValueError(f"duplicate declared MetadataOnly packet ID: {packet_id}")
        declared_metadata_ids.add(packet_id)
    loaded_metadata_ids = {str(packet["packet_id"]) for _, packet in packets}
    if declared_metadata_ids != loaded_metadata_ids:
        raise ValueError("MetadataOnly unit declarations do not match loaded batches")

    counts = manifest.get("counts") or {}
    if counts.get("unique_case_task_units") != len(packets):
        raise ValueError("MetadataOnly sample unit count does not match batches")
    if counts.get("unique_case_task_units_by_source") != _source_counts(packets):
        raise ValueError("MetadataOnly sample source counts do not match batches")
    _assert_frozen_counts(packets, label=METADATA_ONLY_METHOD)
    return manifest, packets, sorted(inputs, key=lambda row: str(row["source"]))


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n"


def build_report(
    query_aware_root: Path = QUERY_AWARE_ROOT,
    metadata_public_root: Path = METADATA_PUBLIC_ROOT,
) -> dict[str, Any]:
    query_root = query_aware_root.resolve()
    metadata_root = metadata_public_root.resolve()
    query_manifest_path = query_root / "manifest.json"
    metadata_manifest_path = metadata_root / "manifest.json"
    query_manifest, query_packets, query_inputs = _load_query_aware_packets(
        query_root
    )
    metadata_manifest, metadata_packets, metadata_inputs = (
        _load_metadata_only_packets(metadata_root)
    )

    query_source_lock = query_manifest.get("source_sample") or {}
    source_handoff_fingerprint = metadata_manifest.get("handoff_fingerprint")
    if (
        not isinstance(source_handoff_fingerprint, str)
        or query_source_lock.get("handoff_fingerprint")
        != source_handoff_fingerprint
    ):
        raise ValueError(
            "QueryAwareAEP and MetadataOnly manifests do not share a handoff fingerprint"
        )
    if query_source_lock.get("schema_version") != metadata_manifest.get(
        "schema_version"
    ):
        raise ValueError("QueryAwareAEP source-sample schema lock does not match")

    comparison = compare_matched_packet_exposure(query_packets, metadata_packets)
    observed_counts = comparison["pairing_validation"]["pair_count_by_source"]
    if (
        comparison["pairing_validation"]["pair_count"] != EXPECTED_PAIR_COUNT
        or observed_counts != EXPECTED_SOURCE_COUNTS
    ):
        raise AssertionError("matched comparison escaped the frozen n=30 contract")

    return {
        "schema_version": ACCOUNTING_SCHEMA_VERSION,
        "artifact_generator": (
            "experiments/analyze_scenario_first_aep_packet_exposure.py"
        ),
        "reproduction_command": (
            ".venv/bin/python "
            "experiments/analyze_scenario_first_aep_packet_exposure.py"
        ),
        "comparison": {
            "target_method": QUERY_AWARE_METHOD,
            "reference_method": METADATA_ONLY_METHOD,
            "target_disclosure_policy": QUERY_AWARE_DISCLOSURE_POLICY,
            "reference_disclosure_policy": METADATA_DISCLOSURE_POLICY,
        },
        "sample_lock": {
            "name": "seed_20260712_n30_metadata_cap",
            "seed": EXPECTED_SEED,
            "expected_pair_count": EXPECTED_PAIR_COUNT,
            "expected_pair_count_by_source": dict(EXPECTED_SOURCE_COUNTS),
            "source_handoff_fingerprint": source_handoff_fingerprint,
            "assertions": {
                "query_aware_manifest_count_matches": True,
                "metadata_only_manifest_count_matches": True,
                "source_handoff_fingerprints_match": True,
                "public_scenario_source_identity_sets_match": True,
                "matched_non_view_public_fields_match": True,
            },
        },
        "input_provenance": {
            QUERY_AWARE_METHOD: {
                "manifest": {
                    "path": _display_path(query_manifest_path),
                    "sha256": _sha256_path(query_manifest_path),
                    "handoff_fingerprint": query_manifest.get("handoff_fingerprint"),
                },
                "batches": query_inputs,
            },
            METADATA_ONLY_METHOD: {
                "manifest": {
                    "path": _display_path(metadata_manifest_path),
                    "sha256": _sha256_path(metadata_manifest_path),
                    "handoff_fingerprint": source_handoff_fingerprint,
                },
                "batches": metadata_inputs,
            },
        },
        "accounting_contract": accounting_contract(),
        **comparison,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-aware-root", type=Path, default=QUERY_AWARE_ROOT)
    parser.add_argument("--metadata-public-root", type=Path, default=METADATA_PUBLIC_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify that --output exactly matches a fresh deterministic report",
    )
    args = parser.parse_args(argv)

    report = build_report(args.query_aware_root, args.metadata_public_root)
    rendered = json_text(report)
    output = args.output.resolve()
    if args.check:
        if not output.is_file() or output.read_text() != rendered:
            print(f"packet exposure artifact is stale or missing: {output}", file=sys.stderr)
            return 1
        action = "verified"
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered)
        action = "wrote"

    view = report["aggregate"]["view_only"]["canonical_public_view_bytes"]
    total = report["aggregate"]["total_transmitted_packet"][
        "canonical_packet_bytes"
    ]
    print(
        f"{action} {output}: pairs={report['aggregate']['pair_count']}, "
        f"view_ratio={view['query_aware_aep_to_metadata_only_ratio']:.6f}, "
        f"total_ratio={total['query_aware_aep_to_metadata_only_ratio']:.6f}, "
        f"total_at_or_below={total['pairs_at_or_below_metadata_only']}/"
        f"{total['pairs']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
