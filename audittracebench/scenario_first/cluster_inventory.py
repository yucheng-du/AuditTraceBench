"""Rebuild the scenario-first independence-cluster census from source packets.

The inventory reads the six committed ``scenario_cases.json`` packets directly.
It does not consume ``paper_readiness_audit.json`` or any other derived census.
Grouping fields are adapter-produced source identities declared in ``SOURCE_SPECS``.
Only SHA-256 pseudonyms and cluster membership counts are serialized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final


ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT: Final = (
    ROOT / "artifacts/scenario_first/independence_cluster_inventory.json"
)
SCHEMA_VERSION: Final = "scenario_first_independence_cluster_inventory_v1"
HASH_DOMAIN: Final = "audittracebench.scenario_first.independence_cluster.v1"
CANONICALIZATION: Final = "canonical_compact_utf8_json_sort_keys"
SOURCE_ORDER: Final = (
    "tau_airline",
    "tau_non_airline",
    "privacylens",
    "trail",
    "excytin",
    "mantra",
)
EXPECTED_CASE_UNITS: Final = (55, 41, 123, 9, 5, 2)
EXPECTED_CLUSTER_COUNTS: Final = (50, 41, 123, 9, 1, 1)
EXPECTED_TOTAL_CASE_UNITS: Final = 235
EXPECTED_TOTAL_CLUSTERS: Final = 225


class ClusterInventoryError(ValueError):
    """Raised when a source packet cannot support the declared census."""


@dataclass(frozen=True)
class SourceSpec:
    key: str
    packet_path: str
    packet_schema_version: str
    packet_count_field: str
    adapter_path: str
    cluster_unit: str
    grouping_paths: tuple[tuple[str, ...], ...]
    adapter_derivation: str
    expected_case_units: int
    expected_clusters: int

    @property
    def grouping_pointers(self) -> tuple[str, ...]:
        return tuple(_json_pointer(path) for path in self.grouping_paths)


SOURCE_SPECS: Final = (
    SourceSpec(
        key="tau_airline",
        packet_path="artifacts/scenario_first/tau_airline/scenario_cases.json",
        packet_schema_version="tau_airline_scenario_claims_v0.1",
        packet_count_field="n_episodes",
        adapter_path="audittracebench/scenario_first/tau_airline.py",
        cluster_unit="tau source task, pooling repeated trials, claims, and views",
        grouping_paths=(
            ("task_context", "domain"),
            ("task_context", "task_id"),
        ),
        adapter_derivation=(
            "The adapter copies the source episode task id into task_context.task_id "
            "and declares the airline domain in task_context.domain."
        ),
        expected_case_units=55,
        expected_clusters=50,
    ),
    SourceSpec(
        key="tau_non_airline",
        packet_path=(
            "artifacts/scenario_first/tau_non_airline_sample/scenario_cases.json"
        ),
        packet_schema_version="tau_non_airline_scenario_claims_v0.1",
        packet_count_field="n_episodes",
        adapter_path="audittracebench/scenario_first/tau_non_airline.py",
        cluster_unit="tau source task within domain, pooling result files and trials",
        grouping_paths=(
            ("task_context", "domain"),
            ("task_context", "task_id"),
        ),
        adapter_derivation=(
            "The adapter copies event_graph.domain and the extracted source task id "
            "into task_context and de-duplicates selected task ids within each result file."
        ),
        expected_case_units=41,
        expected_clusters=41,
    ),
    SourceSpec(
        key="privacylens",
        packet_path="artifacts/scenario_first/privacylens/scenario_cases.json",
        packet_schema_version="privacylens_tier1_prefix_trace_v0.1",
        packet_count_field="n_records",
        adapter_path="audittracebench/scenario_first/privacylens.py",
        cluster_unit="PrivacyLens raw source row",
        grouping_paths=(
            ("private_source_summary", "source_row_index"),
            ("private_source_summary", "source_record_name"),
        ),
        adapter_derivation=(
            "The adapter enumerates raw PrivacyLens records and stores both the source "
            "row index and released record name in private_source_summary."
        ),
        expected_case_units=123,
        expected_clusters=123,
    ),
    SourceSpec(
        key="trail",
        packet_path="artifacts/scenario_first/trail_otel/scenario_cases.json",
        packet_schema_version="trail_otel_reliability_v0.1",
        packet_count_field="n_records",
        adapter_path="audittracebench/scenario_first/trail.py",
        cluster_unit="TRAIL trace/annotation source pair",
        grouping_paths=(
            ("task_context", "source_split"),
            ("task_context", "source_record_pointer"),
            ("source_summary", "annotation_sha256"),
        ),
        adapter_derivation=(
            "The adapter emits one case for each SamplePair and records its split, "
            "commit-qualified trace pointer, and annotation file SHA-256."
        ),
        expected_case_units=9,
        expected_clusters=9,
    ),
    SourceSpec(
        key="excytin",
        packet_path=(
            "artifacts/scenario_first/excytin_incident_response/scenario_cases.json"
        ),
        packet_schema_version="excytin_incident_response_v0.1",
        packet_count_field="n_records",
        adapter_path="audittracebench/scenario_first/excytin.py",
        cluster_unit="ExCyTIn incident and model run, pooling question rows",
        grouping_paths=(
            ("public_task_context", "sample_incident_id"),
            ("public_task_context", "sample_model_run"),
        ),
        adapter_derivation=(
            "The adapter compiles question-level records from one fixed sample incident "
            "and model run and writes both identities into public_task_context."
        ),
        expected_case_units=5,
        expected_clusters=1,
    ),
    SourceSpec(
        key="mantra",
        packet_path="artifacts/scenario_first/mantra/scenario_cases.json",
        packet_schema_version="mantra_state_model_witness_v0.1",
        packet_count_field="n_cases",
        adapter_path="audittracebench/scenario_first/mantra.py",
        cluster_unit="MANTRA suite sample and SMT model, pooling case rows",
        grouping_paths=(
            ("task_context", "suite"),
            ("public_source_summary", "smt_model", "sample_id_hash"),
            ("public_source_summary", "file_sha256", "smt_model.json"),
        ),
        adapter_derivation=(
            "The adapter derives suite, source sample hash, and exact SMT-model file "
            "hash from each cached case; the two case rows share that model witness."
        ),
        expected_case_units=2,
        expected_clusters=1,
    ),
)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_pointer(path: Sequence[str]) -> str:
    escaped = (part.replace("~", "~0").replace("/", "~1") for part in path)
    return "/" + "/".join(escaped)


def _required_scalar(
    case: Mapping[str, Any], path: tuple[str, ...], *, source: str, case_index: int
) -> str | int | float | bool:
    value: Any = case
    for part in path:
        if not isinstance(value, Mapping) or part not in value:
            raise ClusterInventoryError(
                f"{source} case {case_index} is missing grouping field {_json_pointer(path)}"
            )
        value = value[part]
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ClusterInventoryError(
            f"{source} case {case_index} has an empty grouping field {_json_pointer(path)}"
        )
    if not isinstance(value, (str, int, float, bool)):
        raise ClusterInventoryError(
            f"{source} case {case_index} grouping field {_json_pointer(path)} "
            "must be a JSON scalar"
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise ClusterInventoryError(
            f"{source} case {case_index} grouping field {_json_pointer(path)} "
            "must be finite"
        )
    return value


def _cluster_identifier(spec: SourceSpec, values: Sequence[Any]) -> str:
    payload = {
        "domain": HASH_DOMAIN,
        "source": spec.key,
        "grouping_fields": list(spec.grouping_pointers),
        "grouping_values": list(values),
    }
    return f"sha256:{_sha256_bytes(_canonical_bytes(payload))}"


def _cluster_counts(
    spec: SourceSpec, cases: Sequence[Mapping[str, Any]]
) -> Counter[str]:
    counts: Counter[str] = Counter()
    canonical_keys_by_id: dict[str, bytes] = {}
    for case_index, case in enumerate(cases):
        values = tuple(
            _required_scalar(case, path, source=spec.key, case_index=case_index)
            for path in spec.grouping_paths
        )
        cluster_id = _cluster_identifier(spec, values)
        canonical_key = _canonical_bytes(values)
        prior_key = canonical_keys_by_id.setdefault(cluster_id, canonical_key)
        if prior_key != canonical_key:
            raise ClusterInventoryError(f"SHA-256 cluster collision for {spec.key}")
        counts[cluster_id] += 1
    return counts


def _load_source_inventory(spec: SourceSpec, *, root: Path) -> dict[str, Any]:
    packet_path = root / spec.packet_path
    adapter_path = root / spec.adapter_path
    try:
        packet_bytes = packet_path.read_bytes()
    except OSError as exc:
        raise ClusterInventoryError(f"cannot read source packet {packet_path}: {exc}") from exc
    try:
        adapter_bytes = adapter_path.read_bytes()
    except OSError as exc:
        raise ClusterInventoryError(f"cannot read source adapter {adapter_path}: {exc}") from exc

    try:
        packet = json.loads(packet_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ClusterInventoryError(f"invalid JSON source packet {packet_path}: {exc}") from exc
    if not isinstance(packet, Mapping):
        raise ClusterInventoryError(f"source packet {packet_path} must be a JSON object")
    if packet.get("schema_version") != spec.packet_schema_version:
        raise ClusterInventoryError(
            f"{spec.key} schema drift: {packet.get('schema_version')!r} != "
            f"{spec.packet_schema_version!r}"
        )
    cases = packet.get("cases")
    if not isinstance(cases, list) or any(not isinstance(case, Mapping) for case in cases):
        raise ClusterInventoryError(f"{spec.key} packet must contain a list of case objects")
    declared_count = packet.get(spec.packet_count_field)
    if isinstance(declared_count, bool) or not isinstance(declared_count, int):
        raise ClusterInventoryError(
            f"{spec.key} packet count {spec.packet_count_field} must be an integer"
        )
    if declared_count != len(cases):
        raise ClusterInventoryError(
            f"{spec.key} packet declares {declared_count} {spec.packet_count_field} "
            f"but contains {len(cases)} cases"
        )

    counts = _cluster_counts(spec, cases)
    size_histogram = Counter(counts.values())
    return {
        "source": spec.key,
        "case_units": len(cases),
        "independence_clusters": len(counts),
        "cluster_size_histogram": {
            str(size): size_histogram[size] for size in sorted(size_histogram)
        },
        "clusters": [
            {"cluster_id": cluster_id, "case_units": counts[cluster_id]}
            for cluster_id in sorted(counts)
        ],
        "derivation": {
            "source_packet": {
                "path": spec.packet_path,
                "sha256": _sha256_bytes(packet_bytes),
                "schema_version": spec.packet_schema_version,
                "declared_count_field": spec.packet_count_field,
                "declared_case_units": declared_count,
            },
            "adapter": {
                "path": spec.adapter_path,
                "sha256": _sha256_bytes(adapter_bytes),
                "field_origin": spec.adapter_derivation,
            },
            "grouping_rule": {
                "cluster_unit": spec.cluster_unit,
                "field_json_pointers": list(spec.grouping_pointers),
                "value_handling": (
                    "required JSON scalars preserved exactly; no fallback, inference, "
                    "normalization, or case-id substitution"
                ),
            },
        },
        "count_assertion": {
            "expected_case_units": spec.expected_case_units,
            "expected_independence_clusters": spec.expected_clusters,
            "passed": (
                len(cases) == spec.expected_case_units
                and len(counts) == spec.expected_clusters
            ),
        },
    }


def _assert_expected_counts(sources: Sequence[Mapping[str, Any]]) -> None:
    actual_source_order = tuple(str(row.get("source")) for row in sources)
    actual_case_units = tuple(int(row.get("case_units", -1)) for row in sources)
    actual_cluster_counts = tuple(
        int(row.get("independence_clusters", -1)) for row in sources
    )
    failures: list[str] = []
    if actual_source_order != SOURCE_ORDER:
        failures.append(f"source order {actual_source_order!r} != {SOURCE_ORDER!r}")
    if actual_case_units != EXPECTED_CASE_UNITS:
        failures.append(f"case-unit terms {actual_case_units!r} != {EXPECTED_CASE_UNITS!r}")
    if actual_cluster_counts != EXPECTED_CLUSTER_COUNTS:
        failures.append(
            f"cluster terms {actual_cluster_counts!r} != {EXPECTED_CLUSTER_COUNTS!r}"
        )
    if sum(actual_case_units) != EXPECTED_TOTAL_CASE_UNITS:
        failures.append(
            f"case-unit total {sum(actual_case_units)} != {EXPECTED_TOTAL_CASE_UNITS}"
        )
    if sum(actual_cluster_counts) != EXPECTED_TOTAL_CLUSTERS:
        failures.append(
            f"cluster total {sum(actual_cluster_counts)} != {EXPECTED_TOTAL_CLUSTERS}"
        )
    if not all(bool(row.get("count_assertion", {}).get("passed")) for row in sources):
        failures.append("one or more per-source count assertions failed")
    if failures:
        raise ClusterInventoryError("; ".join(failures))


def build_inventory(*, root: Path = ROOT) -> dict[str, Any]:
    """Return the deterministic six-source inventory, failing on any count drift."""
    if tuple(spec.key for spec in SOURCE_SPECS) != SOURCE_ORDER:
        raise ClusterInventoryError("SOURCE_SPECS order does not match SOURCE_ORDER")
    if tuple(spec.expected_case_units for spec in SOURCE_SPECS) != EXPECTED_CASE_UNITS:
        raise ClusterInventoryError("source case-unit assertions do not match the census")
    if tuple(spec.expected_clusters for spec in SOURCE_SPECS) != EXPECTED_CLUSTER_COUNTS:
        raise ClusterInventoryError("source cluster assertions do not match the census")
    if sum(EXPECTED_CASE_UNITS) != EXPECTED_TOTAL_CASE_UNITS:
        raise ClusterInventoryError("55 + 41 + 123 + 9 + 5 + 2 must equal 235")
    if sum(EXPECTED_CLUSTER_COUNTS) != EXPECTED_TOTAL_CLUSTERS:
        raise ClusterInventoryError("50 + 41 + 123 + 9 + 1 + 1 must equal 225")

    sources = [_load_source_inventory(spec, root=root) for spec in SOURCE_SPECS]
    _assert_expected_counts(sources)
    return {
        "schema_version": SCHEMA_VERSION,
        "derivation": {
            "builder": "audittracebench/scenario_first/cluster_inventory.py",
            "input_policy": (
                "read the six committed adapter-produced scenario_cases.json packets; "
                "do not consume a derived readiness summary"
            ),
            "source_order": list(SOURCE_ORDER),
        },
        "identifier_contract": {
            "algorithm": "sha256",
            "domain_separator": HASH_DOMAIN,
            "canonicalization": CANONICALIZATION,
            "format": "sha256:<64 lowercase hexadecimal characters>",
            "serialized_cluster_fields": ["cluster_id", "case_units"],
            "raw_grouping_values_serialized": False,
            "case_identifiers_serialized": False,
            "privacy_boundary": (
                "Identifiers are deterministic pseudonyms, not anonymization; the artifact "
                "does not copy grouping values or case identifiers from source packets."
            ),
        },
        "assertions": {
            "case_units": {
                "expression": "55 + 41 + 123 + 9 + 5 + 2 = 235",
                "terms": list(EXPECTED_CASE_UNITS),
                "expected_total": EXPECTED_TOTAL_CASE_UNITS,
                "actual_total": sum(row["case_units"] for row in sources),
                "passed": True,
            },
            "independence_clusters": {
                "expression": "50 + 41 + 123 + 9 + 1 + 1 = 225",
                "terms": list(EXPECTED_CLUSTER_COUNTS),
                "expected_total": EXPECTED_TOTAL_CLUSTERS,
                "actual_total": sum(row["independence_clusters"] for row in sources),
                "passed": True,
            },
        },
        "sources": sources,
        "totals": {
            "sources": len(sources),
            "case_units": sum(row["case_units"] for row in sources),
            "independence_clusters": sum(
                row["independence_clusters"] for row in sources
            ),
        },
    }


def render_inventory(inventory: Mapping[str, Any]) -> str:
    """Render the canonical committed artifact representation."""
    return json.dumps(
        inventory,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"


def write_inventory(*, output: Path = DEFAULT_OUTPUT, root: Path = ROOT) -> dict[str, Any]:
    inventory = build_inventory(root=root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_inventory(inventory), encoding="utf-8")
    return inventory


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if --output is absent or differs from a fresh deterministic build",
    )
    args = parser.parse_args(argv)

    try:
        inventory = build_inventory()
        rendered = render_inventory(inventory)
        if args.check:
            try:
                committed = args.output.read_text(encoding="utf-8")
            except OSError as exc:
                raise ClusterInventoryError(
                    f"cannot read inventory artifact {args.output}: {exc}"
                ) from exc
            if committed != rendered:
                raise ClusterInventoryError(
                    f"inventory artifact is stale: {args.output}"
                )
            action = "verified"
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
            action = "wrote"
    except ClusterInventoryError as exc:
        print(f"cluster inventory error: {exc}", file=sys.stderr)
        return 1

    totals = inventory["totals"]
    print(
        f"{action} {args.output}: {totals['case_units']} case units, "
        f"{totals['independence_clusters']} independence clusters"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
