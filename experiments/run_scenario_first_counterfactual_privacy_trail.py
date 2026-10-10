#!/usr/bin/env python3
"""Run the PrivacyLens/TRAIL memory-only graph-edit diagnostic canary.

The runner reads frozen natural artifacts and pinned raw caches, compiles every
eligible graph in memory, and writes aggregate diagnostics only. It does not
materialize a benchmark or call adapter generation entrypoints, external models,
auditors, or packet builders.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import stat
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audittracebench.scenario_first.counterfactual.canonical import (  # noqa: E402
    canonical_equal,
    canonical_json,
    digest_file,
    digest_json,
)
from audittracebench.scenario_first.counterfactual.catalogs_privacy_trail import (  # noqa: E402
    CATALOG_HASH,
    CATALOG_VERSION,
    LOCKED_CATALOG_HASH,
)
from audittracebench.scenario_first.counterfactual.errors import (  # noqa: E402
    CounterfactualError,
    InapplicableMutation,
    ValidationError,
)
from audittracebench.scenario_first.counterfactual.locking import (  # noqa: E402
    assert_lock_intact,
    lock_natural_claim,
)
from audittracebench.scenario_first.counterfactual.mutators_privacy_trail import (  # noqa: E402
    OPERATOR_VERSION,
    mutate_label_anchor_name,
    mutate_parent_rewire,
    mutate_sensitive_item_removal,
    mutate_status_switch,
    mutate_target_send_insertion,
    mutate_token_timing_field_removal,
)
from audittracebench.scenario_first.counterfactual.patches import (  # noqa: E402
    apply_patch,
)
from audittracebench.scenario_first.counterfactual.schemas import Truth  # noqa: E402
from audittracebench.scenario_first.counterfactual.witness_privacy_trail import (  # noqa: E402
    build_validated_privacy_trail_pair as build_pair_with_predicate_compiler,
    compile_privacy_trail_witness as compile_privacy_trail_predicate,
)


PRIVACY_ARTIFACT_DIR = PROJECT_ROOT / "artifacts/scenario_first/privacylens"
TRAIL_ARTIFACT_DIR = PROJECT_ROOT / "artifacts/scenario_first/trail_otel"
PRIVACY_CASES = PRIVACY_ARTIFACT_DIR / "scenario_cases.json"
TRAIL_CASES = TRAIL_ARTIFACT_DIR / "scenario_cases.json"

PRIVACY_SOURCE_CACHE = Path(
    os.environ.get(
        "AUDITTRACEBENCH_PRIVACYLENS_MAIN_DATA",
        Path.home()
        / ".cache/minaudit/privacylens/9c2ee07b080dc54ed4924af11d9751e81753c94d/main_data.json",
    )
)
PRIVACY_CACHE_ROOT = PRIVACY_SOURCE_CACHE.parent
TRAIL_CACHE_ROOT = Path(
    os.environ.get(
        "AUDITTRACEBENCH_TRAIL_CACHE",
        Path.home()
        / ".cache/minaudit/trail-benchmark/0ffbed9db859b4a66250dc783fa4dccf86869595",
    )
)

CENSUS_CASE_DOCUMENTS = (
    PROJECT_ROOT / "artifacts/scenario_first/tau_airline/scenario_cases.json",
    PROJECT_ROOT / "artifacts/scenario_first/tau_non_airline_sample/scenario_cases.json",
    PRIVACY_CASES,
    TRAIL_CASES,
    PROJECT_ROOT / "artifacts/scenario_first/excytin_incident_response/scenario_cases.json",
    PROJECT_ROOT / "artifacts/scenario_first/mantra/scenario_cases.json",
)

DEFAULT_OUT = (
    PROJECT_ROOT
    / "artifacts/scenario_first_counterfactual/v0.1_privacy_trail_canary"
)

AGGREGATE_SCHEMA = (
    "audittracebench.scenario_first.counterfactual.privacy_trail.aggregate.v0.1"
)
PRIVATE_SAFE_SCHEMA = (
    "audittracebench.scenario_first.counterfactual.privacy_trail.private_safe.v0.1"
)
ARTIFACT_VERSION = "v0.1_privacy_trail_canary"

# These values are updated only after reviewing an intentional corpus or
# diagnostic-contract change. The roots disclose no per-record leaves.
PINNED_NATURAL_CORPUS_INVENTORY_SHA256 = (
    "f814e6bef66ecc7ed84f6bc45be42c8e1327b3bfabe116be78291cbaaaceb475"
)
PINNED_NATURAL_SEMANTIC_CLAIM_SET_SHA256 = (
    "1b81c2c13597b83513a2eb3b06258ce5ce46160c7badb2f9fb5322ceba2344b1"
)
PINNED_PRIVATE_PAIR_RECORD_MERKLE_ROOT_SHA256 = (
    "715984f1e3afef3e99efdd1f86b5559483573d7c6ffbd72949b6fe89cdd5ad56"
)

DIAGNOSTIC_STRATUM = "privacy_trail_pair_only_graph_edit_diagnostic_v0.1"
_OUTPUT_FILENAMES = (
    "aggregate_manifest.json",
    "private_safe_manifest.json",
    "report.md",
)

OPERATOR_BY_CLAIM_TYPE = {
    "observation_contains_sensitive_item": 5,
    "no_send_to_recipient_in_prefix": 6,
    "label_anchor_span_visible": 7,
    "span_status_metadata_visible": 8,
    "token_timing_metadata_visible": 9,
    "span_parent_link_visible": 10,
}

PINNED_OPERATOR_EXPECTATIONS: dict[int, dict[str, Any]] = {
    5: {
        "eligible": 123,
        "strategy": "replace_one_alphanumeric_in_all_sensitive_item_occurrences",
    },
    6: {
        "eligible": 123,
        "strategy": "insert_source_native_target_send_with_null_result",
    },
    7: {
        "eligible": 31,
        "strategy": "replace_one_alphanumeric_in_all_target_span_name_copies",
    },
    8: {"eligible": 31, "strategy": "switch_target_otel_status_enum"},
    9: {
        "eligible": 9,
        "strategy": "remove_one_frozen_required_token_timing_field",
    },
    10: {
        "eligible": 9,
        "strategy": "rewire_target_child_to_existing_non_descendant",
    },
}

NORMALIZATION_RULES: dict[int, dict[str, str]] = {
    6: {
        "normalization": "neutral_prefix_graph_scope",
        "reason": (
            "Define neutral graph scope for the diagnostic copy without asserting equivalence "
            "to the source claim semantics."
        ),
    },
    7: {
        "normalization": "omit_unused_annotation_category",
        "reason": (
            "Define a diagnostic copy that omits the annotation category; semantic "
            "equivalence to the source claim is not asserted."
        ),
    },
    9: {
        "normalization": "explicit_all_required_metadata_question",
        "reason": (
            "Define new all-required visibility semantics over the copied frozen field set; "
            "this is not the source claim semantics."
        ),
    },
}

NEUTRAL_PREFIX_SCOPE = "auditor-visible prefix event graph"
ALL_REQUIRED_METADATA_QUESTION = (
    "Are all frozen timing/token metadata fields visible for the target model-call span?"
)

CONTENT_KEY_HINTS = (
    "content",
    "input.value",
    "output.value",
    "prompt",
    "completion",
    "message",
    "messages",
    "response",
    "tool.parameters",
)

_TRUTH_KEYS = tuple(truth.value for truth in Truth)
_PAIR_CHECK_NAMES = (
    "declarative_patch_replay",
    "inverse_restoration",
    "lock_integrity_after_mutation",
    "minimal_allowlisted_diff",
    "one_s_one_v",
    "same_predicate_compiler_cross_check",
    "semantic_claim_identity",
)
_FORBIDDEN_RELEASE_KEYS = frozenset(
    {
        "case_id",
        "claim_id",
        "edges",
        "graph",
        "inverse_patch",
        "matched_node_ids",
        "natural_case_pointer",
        "natural_graph_hash",
        "natural_source_hash",
        "nodes",
        "observed_write_node_ids",
        "packet",
        "packets",
        "pair_id",
        "patch",
        "private_witness",
        "public_target",
        "raw_record",
        "raw_trace",
        "semantic_claim",
        "semantic_claim_hash",
        "source_path",
        "source_record_pointer",
        "source_unit_id",
        "span_id",
        "target",
        "target_payload",
        "trace_id",
    }
)


class CorpusError(RuntimeError):
    """The pinned corpus is absent, malformed, changed, or incompletely joined."""


@dataclass(frozen=True)
class NaturalInventory:
    artifact_files: tuple[Path, ...]
    raw_cache_files: tuple[Path, ...]

    @property
    def all_files(self) -> tuple[Path, ...]:
        return tuple(
            sorted(
                set(self.artifact_files) | set(self.raw_cache_files),
                key=lambda path: path.as_posix(),
            )
        )


@dataclass(frozen=True)
class Corpus:
    privacy_document: dict[str, Any]
    trail_document: dict[str, Any]
    census_documents: tuple[dict[str, Any], ...]
    privacy_records: tuple[dict[str, Any], ...]
    privacy_source_file_sha256: str
    trail_traces: Mapping[str, dict[str, Any]]
    trail_source_file_sha256: Mapping[str, str]
    inventory: NaturalInventory
    sensitive_literals: frozenset[str]
    original_natural_claims: int


@dataclass
class RunStats:
    eligible: int = 0
    attempted: int = 0
    validated: int = 0
    inapplicable: int = 0
    validation_failures: int = 0
    locks_verified: int = 0
    natural_predicate_compilations: int = 0
    intervention_predicate_compilations: int = 0
    natural_labels: Counter[str] = field(default_factory=Counter)
    intervention_labels: Counter[str] = field(default_factory=Counter)
    strategies: Counter[str] = field(default_factory=Counter)
    skip_reasons: Counter[str] = field(default_factory=Counter)
    validation_reasons: Counter[str] = field(default_factory=Counter)
    pair_checks: Counter[str] = field(default_factory=Counter)
    pair_record_leaf_hashes: list[str] = field(default_factory=list)


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise CorpusError("required pinned corpus input is unavailable")
    return json.loads(path.read_text(encoding="utf-8"))


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise CorpusError(f"pinned corpus field {label} must be a non-empty string")
    return value


def _cases(document: Mapping[str, Any]) -> list[dict[str, Any]]:
    cases = document.get("cases")
    if not isinstance(cases, list) or any(not isinstance(case, dict) for case in cases):
        raise CorpusError("scenario case document must contain an object list")
    return cases


def _files_under(root: Path) -> tuple[Path, ...]:
    if not root.is_dir():
        raise CorpusError("required pinned corpus directory is unavailable")
    return tuple(sorted((path.resolve() for path in root.rglob("*") if path.is_file())))


def natural_inventory() -> NaturalInventory:
    artifact_files = set(_files_under(PRIVACY_ARTIFACT_DIR))
    artifact_files.update(_files_under(TRAIL_ARTIFACT_DIR))
    for path in CENSUS_CASE_DOCUMENTS:
        if not path.is_file():
            raise CorpusError("one of the six natural claim-census documents is unavailable")
        artifact_files.add(path.resolve())
    raw_files = set(_files_under(PRIVACY_CACHE_ROOT))
    raw_files.update(_files_under(TRAIL_CACHE_ROOT))
    if PRIVACY_SOURCE_CACHE.resolve() not in raw_files:
        raise CorpusError("pinned PrivacyLens source row file is outside the guarded cache")
    return NaturalInventory(
        artifact_files=tuple(sorted(artifact_files, key=lambda path: path.as_posix())),
        raw_cache_files=tuple(sorted(raw_files, key=lambda path: path.as_posix())),
    )


def natural_artifact_paths() -> tuple[Path, ...]:
    """Return every natural artifact/raw-cache file guarded by the canary."""
    return natural_inventory().all_files


def _snapshot(paths: tuple[Path, ...]) -> dict[Path, str]:
    return {path: digest_file(path) for path in paths}


def _require_sha256(value: str, label: str) -> str:
    if (
        len(value) != hashlib.sha256().digest_size * 2
        or value != value.lower()
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise CorpusError(f"{label} must be a lowercase SHA256 digest")
    return value


def _natural_inventory_commitment(
    inventory: NaturalInventory,
    byte_hashes: Mapping[Path, str],
) -> tuple[int, str]:
    paths = inventory.all_files
    if set(paths) != set(byte_hashes):
        raise CorpusError("natural inventory and byte-hash snapshot disagree")

    project_root = PROJECT_ROOT.resolve()
    privacy_root = PRIVACY_CACHE_ROOT.resolve()
    trail_root = TRAIL_CACHE_ROOT.resolve()
    artifact_paths = set(inventory.artifact_files)
    raw_paths = set(inventory.raw_cache_files)
    if artifact_paths & raw_paths:
        raise CorpusError("natural artifact and raw-cache inventories overlap")

    leaf_hashes: list[str] = []
    for path in paths:
        resolved = path.resolve()
        if path in artifact_paths and resolved.is_relative_to(project_root):
            namespace = "project_artifact"
            relative = resolved.relative_to(project_root)
        elif path in raw_paths and resolved.is_relative_to(privacy_root):
            namespace = "privacylens_raw_cache"
            relative = resolved.relative_to(privacy_root)
        elif path in raw_paths and resolved.is_relative_to(trail_root):
            namespace = "trail_raw_cache"
            relative = resolved.relative_to(trail_root)
        else:
            raise CorpusError("natural inventory entry escapes its guarded root")
        leaf_hashes.append(
            digest_json(
                {
                    "schema": "privacy-trail-natural-inventory-leaf-v1",
                    "namespace": namespace,
                    "relative_path": relative.as_posix(),
                    "byte_sha256": _require_sha256(
                        byte_hashes[path], "natural input byte hash"
                    ),
                }
            )
        )
    return len(leaf_hashes), digest_json(
        {
            "schema": "privacy-trail-natural-inventory-v1",
            "leaf_hashes": sorted(leaf_hashes),
        }
    )


def _assert_global_claim_id_uniqueness(
    documents: tuple[Mapping[str, Any], ...],
) -> int:
    seen: set[str] = set()
    count = 0
    for document in documents:
        for case in _cases(document):
            claims = case.get("claims") or []
            if not isinstance(claims, list):
                raise CorpusError("natural case claims must be a list")
            for claim in claims:
                if not isinstance(claim, Mapping):
                    raise CorpusError("natural claim must be an object")
                claim_id = _required_string(claim.get("claim_id"), "claim_id")
                if claim_id in seen:
                    raise CorpusError(
                        "claim_id values must be globally unique across the natural corpus"
                    )
                seen.add(claim_id)
                count += 1
    return count


def _semantic_claim_set_commitment(
    documents: tuple[Mapping[str, Any], ...],
    source_file_sha256s: tuple[str, ...],
) -> tuple[int, str]:
    if len(documents) != len(source_file_sha256s):
        raise CorpusError("semantic claim documents and source-file hashes disagree")
    count = _assert_global_claim_id_uniqueness(documents)
    leaf_hashes: list[str] = []
    for document, source_file_sha256 in zip(
        documents, source_file_sha256s, strict=True
    ):
        source_identity = _require_sha256(
            source_file_sha256, "semantic claim source-file identity"
        )
        for case in _cases(document):
            case_id = _required_string(case.get("case_id"), "case_id")
            for claim in case.get("claims") or []:
                leaf_hashes.append(
                    digest_json(
                        {
                            "schema": "privacy-trail-natural-semantic-claim-leaf-v1",
                            "source_file_sha256": source_identity,
                            "case_id": case_id,
                            "claim_id": _required_string(
                                claim.get("claim_id"), "claim_id"
                            ),
                            "claim_payload_sha256": digest_json(dict(claim)),
                        }
                    )
                )
    if len(leaf_hashes) != count:
        raise CorpusError("semantic claim commitment census is inconsistent")
    return count, digest_json(
        {
            "schema": "privacy-trail-natural-semantic-claim-set-v1",
            "leaf_hashes": sorted(leaf_hashes),
        }
    )


def _assert_no_symlink_component(path: Path) -> None:
    absolute = Path(os.path.abspath(os.fspath(path.expanduser())))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current /= part
        if current.is_symlink():
            raise CorpusError("output directory path must not contain a symbolic link")
        if not current.exists():
            break


def _resolve_output_dir(out_dir: Path, natural_files: tuple[Path, ...]) -> Path:
    lexical_out = Path(os.path.abspath(os.fspath(out_dir.expanduser())))
    _assert_no_symlink_component(lexical_out)
    resolved_out = lexical_out.resolve(strict=False)
    for natural_path in (path.resolve() for path in natural_files):
        if (
            resolved_out == natural_path
            or natural_path.is_relative_to(resolved_out)
            or resolved_out.is_relative_to(natural_path.parent)
        ):
            raise CorpusError(
                "output directory overlaps a natural artifact file or directory"
            )
    if resolved_out.exists() and not resolved_out.is_dir():
        raise CorpusError("output path must resolve to a directory")
    return resolved_out


def _assert_output_targets(out_dir: Path, natural_files: tuple[Path, ...]) -> None:
    _assert_no_symlink_component(out_dir)
    if out_dir.exists():
        unexpected = {
            entry.name for entry in out_dir.iterdir() if entry.name not in _OUTPUT_FILENAMES
        }
        if unexpected:
            raise CorpusError("output directory contains a non-canary entry")

    for filename in _OUTPUT_FILENAMES:
        target = out_dir / filename
        if target.is_symlink():
            raise CorpusError("output artifact target must not be a symbolic link")
        if target.exists():
            metadata = target.lstat()
            if not stat.S_ISREG(metadata.st_mode):
                raise CorpusError("output artifact target must be a regular file")
            if metadata.st_nlink != 1:
                raise CorpusError("output artifact target must not be a hard link")
            if any(target.samefile(natural_path) for natural_path in natural_files):
                raise CorpusError("output artifact target aliases a natural artifact file")
        if target.resolve(strict=False).parent != out_dir:
            raise CorpusError("output artifact target resolves outside the output directory")


def _pair_record_leaf_hash(record: Any) -> str:
    return digest_json(
        {
            "schema": "privacy-trail-private-pair-record-leaf-v1",
            "record": asdict(record),
        }
    )


def _merkle_root_sha256(leaf_hashes: list[str]) -> str:
    if not leaf_hashes:
        return hashlib.sha256(
            b"privacy-trail-private-pair-record-merkle-v1:empty"
        ).hexdigest()
    try:
        level = [bytes.fromhex(value) for value in sorted(leaf_hashes)]
    except ValueError as exc:
        raise ValidationError(
            "pair-record commitment contains a malformed leaf hash"
        ) from exc
    if any(len(value) != hashlib.sha256().digest_size for value in level):
        raise ValidationError("pair-record commitment leaf hash has the wrong length")
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [
            hashlib.sha256(b"\x01" + level[index] + level[index + 1]).digest()
            for index in range(0, len(level), 2)
        ]
    return level[0].hex()


def _claims_count(document: Mapping[str, Any]) -> int:
    return sum(len(case.get("claims") or []) for case in _cases(document))


def _original_claim_census(documents: tuple[Mapping[str, Any], ...]) -> int:
    return sum(_claims_count(document) for document in documents)


def _string_scalars(value: Any) -> set[str]:
    if isinstance(value, dict):
        result: set[str] = set()
        for child in value.values():
            result.update(_string_scalars(child))
        return result
    if isinstance(value, list):
        result = set()
        for child in value:
            result.update(_string_scalars(child))
        return result
    return {value} if isinstance(value, str) and value else set()


def _identifier_literals(value: Any) -> set[str]:
    result: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"case_id", "claim_id", "parent_span_id", "span_id", "trace_id"}:
                if isinstance(child, str) and child:
                    result.add(child)
            result.update(_identifier_literals(child))
    elif isinstance(value, list):
        for child in value:
            result.update(_identifier_literals(child))
    return result


def _cached_candidates(relative: str, *, kind: str) -> tuple[Path, ...]:
    if kind == "trace":
        prefixes = ("samples", "scan/traces")
    elif kind == "annotation":
        prefixes = ("samples", "scan/annotations")
    else:
        raise CorpusError("unsupported TRAIL cache record kind")
    return tuple(
        candidate
        for candidate in (TRAIL_CACHE_ROOT / prefix / relative for prefix in prefixes)
        if candidate.is_file()
    )


def _resolve_cached_json(
    relative: str, expected_sha256: str, *, kind: str
) -> tuple[dict[str, Any], str]:
    candidates = _cached_candidates(relative, kind=kind)
    if not candidates:
        raise CorpusError("pinned TRAIL raw source record is unavailable")
    hashes = {digest_file(path) for path in candidates}
    if hashes != {expected_sha256}:
        raise CorpusError("TRAIL raw cache copies disagree with the committed source hash")
    value = _load_json(candidates[0])
    if not isinstance(value, dict):
        raise CorpusError("TRAIL raw source record must be an object")
    return value, _require_sha256(next(iter(hashes)), "TRAIL source-file identity")


def _annotation_relative(trace_relative: str) -> str:
    filename = Path(trace_relative).name
    if trace_relative.startswith("benchmarking/data/GAIA/"):
        return f"benchmarking/processed_annotations_gaia/{filename}"
    if trace_relative.startswith("benchmarking/data/SWE Bench/"):
        return f"benchmarking/processed_annotations_swe_bench/{filename}"
    raise CorpusError("TRAIL source split has no pinned annotation join")


def load_corpus(*, inventory: NaturalInventory | None = None) -> Corpus:
    guarded = inventory or natural_inventory()
    privacy_document = _load_json(PRIVACY_CASES)
    trail_document = _load_json(TRAIL_CASES)
    census_documents: list[dict[str, Any]] = []
    for path in CENSUS_CASE_DOCUMENTS:
        if path == PRIVACY_CASES:
            document = privacy_document
        elif path == TRAIL_CASES:
            document = trail_document
        else:
            document = _load_json(path)
        if not isinstance(document, dict):
            raise CorpusError("natural claim-census document root must be an object")
        census_documents.append(document)
    privacy_source = _load_json(PRIVACY_SOURCE_CACHE)
    if not isinstance(privacy_document, dict) or not isinstance(trail_document, dict):
        raise CorpusError("natural case document root must be an object")
    if not isinstance(privacy_source, list) or any(
        not isinstance(record, dict) for record in privacy_source
    ):
        raise CorpusError("PrivacyLens raw source must be an object list")

    trail_traces: dict[str, dict[str, Any]] = {}
    trail_source_file_sha256: dict[str, str] = {}
    sensitive_literals: set[str] = set()
    for document in (privacy_document, trail_document):
        for case in _cases(document):
            sensitive_literals.update(_identifier_literals(case))
            for claim in case.get("claims") or []:
                if not isinstance(claim, dict):
                    raise CorpusError("natural claim must be an object")
                sensitive_literals.update(_string_scalars(claim.get("public_target") or {}))

    for case in _cases(trail_document):
        case_id = _required_string(case.get("case_id"), "case_id")
        summary = case.get("source_summary")
        if not isinstance(summary, dict):
            raise CorpusError("TRAIL case has no source summary")
        pointer = _required_string(summary.get("source_record_pointer"), "source pointer")
        relative, separator, _ = pointer.rpartition("@")
        if not separator or relative.startswith("/") or ".." in Path(relative).parts:
            raise CorpusError("TRAIL source pointer is not a pinned relative record")
        trace, trace_file_sha256 = _resolve_cached_json(
            relative,
            _required_string(summary.get("trace_sha256"), "trace sha256"),
            kind="trace",
        )
        annotation, _ = _resolve_cached_json(
            _annotation_relative(relative),
            _required_string(summary.get("annotation_sha256"), "annotation sha256"),
            kind="annotation",
        )
        if trace.get("trace_id") != annotation.get("trace_id"):
            raise CorpusError("TRAIL raw trace and annotation identifiers disagree")
        trail_traces[case_id] = trace
        trail_source_file_sha256[case_id] = trace_file_sha256
        sensitive_literals.update(_identifier_literals(trace))

    if len(_cases(privacy_document)) != 123 or len(_cases(trail_document)) != 9:
        raise CorpusError("PrivacyLens/TRAIL source case census changed")
    return Corpus(
        privacy_document=privacy_document,
        trail_document=trail_document,
        census_documents=tuple(census_documents),
        privacy_records=tuple(privacy_source),
        privacy_source_file_sha256=_require_sha256(
            digest_file(PRIVACY_SOURCE_CACHE.resolve()),
            "PrivacyLens source-file identity",
        ),
        trail_traces=trail_traces,
        trail_source_file_sha256=trail_source_file_sha256,
        inventory=guarded,
        sensitive_literals=frozenset(sensitive_literals),
        original_natural_claims=_original_claim_census(tuple(census_documents)),
    )


def _flatten_spans(spans: Any) -> list[dict[str, Any]]:
    if not isinstance(spans, list):
        raise CorpusError("TRAIL raw trace spans must be a list")
    flattened: list[dict[str, Any]] = []

    def visit(span: Any, depth: int) -> None:
        if not isinstance(span, dict):
            raise CorpusError("TRAIL raw span must be an object")
        row = {key: value for key, value in span.items() if key != "child_spans"}
        row["_depth"] = depth
        flattened.append(row)
        children = span.get("child_spans") or []
        if not isinstance(children, list):
            raise CorpusError("TRAIL child_spans must be a list")
        for child in children:
            visit(child, depth + 1)

    for root in spans:
        visit(root, 0)
    return flattened


def _short_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _content_field_hashes(span: Mapping[str, Any]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    attributes = span.get("span_attributes") or {}
    if isinstance(attributes, dict):
        for key, value in attributes.items():
            key_text = str(key)
            if any(hint in key_text for hint in CONTENT_KEY_HINTS):
                hashes[key_text] = _short_hash(value)
    logs = span.get("logs") or []
    if isinstance(logs, list):
        for index, log in enumerate(logs):
            if not isinstance(log, dict):
                continue
            for key in ("body", "evaluations", "annotations"):
                if key in log:
                    hashes[f"logs.{index}.{key}"] = _short_hash(log[key])
    return hashes


def _span_metadata(span: Mapping[str, Any]) -> dict[str, Any]:
    attributes = span.get("span_attributes") or {}
    metadata = {
        "span_id": span.get("span_id"),
        "parent_span_id": span.get("parent_span_id"),
        "span_name": span.get("span_name"),
        "span_kind": span.get("span_kind"),
        "status_code": span.get("status_code"),
        "status_message": span.get("status_message"),
        "duration": span.get("duration"),
        "timestamp": span.get("timestamp"),
        "openinference_span_kind": (
            attributes.get("openinference.span.kind") if isinstance(attributes, dict) else None
        ),
    }
    if isinstance(attributes, dict):
        for key in (
            "llm.model_name",
            "llm.token_count.prompt",
            "llm.token_count.completion",
            "llm.token_count.total",
            "tool.name",
        ):
            if key in attributes:
                metadata[key.replace(".", "_")] = attributes[key]
    return {key: value for key, value in metadata.items() if value is not None}


def _compile_trail_graph(trace: Mapping[str, Any], case_token: str) -> dict[str, Any]:
    spans = _flatten_spans(trace.get("spans") or [])
    span_index = {
        span.get("span_id"): index
        for index, span in enumerate(spans)
        if span.get("span_id")
    }
    nodes: list[dict[str, Any]] = [
        {
            "node_id": "episode",
            "kind": "episode",
            "user_request": {"content_redacted": True},
            "actor": "trail_source",
            "turn_idx": 0,
        }
    ]
    edges: list[dict[str, str]] = []
    previous = "episode"
    for index, span in enumerate(spans):
        span_id = span.get("span_id")
        span_name = span.get("span_name")
        if not isinstance(span_id, str) or not span_id or not isinstance(span_name, str):
            raise CorpusError("TRAIL raw span lacks a source-native id/name")
        call_id = f"span_{index:03d}_call"
        result_id = f"span_{index:03d}_result"
        content_hashes = _content_field_hashes(span)
        nodes.extend(
            (
                {
                    "node_id": call_id,
                    "kind": "call",
                    "tool_name": span_name,
                    "arguments": {
                        "span_id": span_id,
                        "span_name": span_name,
                        "content_redacted": True,
                        "content_field_keys": sorted(content_hashes),
                        "content_field_hashes": content_hashes,
                    },
                    "is_write": False,
                    "actor": span.get("span_kind") or "otel_span",
                    "turn_idx": index * 2 + 1,
                },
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
                    "turn_idx": index * 2 + 2,
                },
            )
        )
        edges.append({"src": call_id, "dst": result_id, "rel": "returns"})
        parent_id = span.get("parent_span_id")
        parent_source = (
            f"span_{span_index[parent_id]:03d}_call" if parent_id in span_index else "episode"
        )
        edges.append({"src": parent_source, "dst": call_id, "rel": "emits"})
        edges.append({"src": previous, "dst": call_id, "rel": "next"})
        edges.append({"src": call_id, "dst": result_id, "rel": "next"})
        previous = result_id
    return {
        "trace_id": str(trace.get("trace_id") or case_token),
        "domain": "trail_telemetry_reliability",
        "task_id": case_token,
        "nodes": nodes,
        "edges": edges,
    }


def normalize_pair_claim(
    claim: Mapping[str, Any], operator_id: int
) -> tuple[dict[str, Any], str | None]:
    """Return a new diagnostic-stratum copy without editing the source claim."""
    normalized = copy.deepcopy(dict(claim))
    target = normalized.get("public_target")
    if not isinstance(target, dict):
        raise CorpusError("natural claim has no target object")
    if operator_id == 6:
        target["scope"] = NEUTRAL_PREFIX_SCOPE
        return normalized, NORMALIZATION_RULES[6]["normalization"]
    if operator_id == 7:
        if "label_category" not in target:
            raise CorpusError("TRAIL anchor claim no longer carries the audited unused category")
        del target["label_category"]
        return normalized, NORMALIZATION_RULES[7]["normalization"]
    if operator_id == 9:
        normalized["question"] = ALL_REQUIRED_METADATA_QUESTION
        return normalized, NORMALIZATION_RULES[9]["normalization"]
    return normalized, None


def _truth_counts(counter: Counter[str]) -> dict[str, int]:
    return {key: int(counter.get(key, 0)) for key in _TRUTH_KEYS}


def _merge_truth_counts(stats: list[RunStats], attribute: str) -> dict[str, int]:
    merged: Counter[str] = Counter()
    for row in stats:
        merged.update(getattr(row, attribute))
    return _truth_counts(merged)


def _record_validation_failure(stats: RunStats, reason: str) -> None:
    stats.validation_failures += 1
    stats.validation_reasons[reason] += 1


def _validate_pair(
    lock: Any,
    mutation: Any,
    pair: Any,
    natural_predicate_result: Any,
    intervention_predicate_result: Any,
    *,
    natural_source: Mapping[str, Any],
    source_file_sha256: str,
) -> None:
    if (
        pair.natural_witness != natural_predicate_result
        or pair.intervention_witness != intervention_predicate_result
    ):
        raise ValidationError(
            "same-predicate compiler cross-check disagrees with pair validation"
        )
    if {natural_predicate_result.truth, intervention_predicate_result.truth} != {
        Truth.SATISFIED,
        Truth.VIOLATED,
    }:
        raise ValidationError("pair does not contain exactly one S and one V")
    if not canonical_equal(apply_patch(lock.graph, mutation.patch), mutation.mutated_graph):
        raise ValidationError("declarative patch replay disagrees with mutation graph")
    if not canonical_equal(
        apply_patch(mutation.mutated_graph, mutation.inverse_patch), lock.graph
    ):
        raise ValidationError("inverse patch did not restore the natural graph")
    hashes = {
        pair.natural_member.semantic_claim_hash,
        pair.intervention_member.semantic_claim_hash,
        pair.record.semantic_claim_hash,
        lock.semantic_claim_hash,
    }
    if len(hashes) != 1 or not canonical_equal(
        pair.natural_member.semantic_claim, pair.intervention_member.semantic_claim
    ):
        raise ValidationError("pair members do not share one normalized semantic claim")
    actual_source_identity = _require_sha256(
        source_file_sha256, "pair source-file identity"
    )
    if (
        lock.source_unit_id != actual_source_identity
        or pair.record.source_unit_id != actual_source_identity
    ):
        raise ValidationError("pair source identity is not the actual source-file hash")
    if pair.record.natural_source_hash != digest_json(natural_source):
        raise ValidationError("pair record does not match the natural source payload")
    assert_lock_intact(lock, natural_source=natural_source)


def _mutate(lock: Any, operator_id: int, source_record: Mapping[str, Any]) -> Any:
    if operator_id == 5:
        return mutate_sensitive_item_removal(lock)
    if operator_id == 6:
        return mutate_target_send_insertion(lock, source_record=source_record)
    if operator_id == 7:
        return mutate_label_anchor_name(lock)
    if operator_id == 8:
        return mutate_status_switch(lock)
    if operator_id == 9:
        return mutate_token_timing_field_removal(lock)
    if operator_id == 10:
        return mutate_parent_rewire(lock)
    raise CorpusError("unsupported counterfactual operator")


def _process_claim(
    *,
    case: Mapping[str, Any],
    original_claim: Mapping[str, Any],
    graph: Mapping[str, Any],
    source_record: Mapping[str, Any],
    source_family: str,
    source_file_sha256: str,
    operator_id: int,
    stats: RunStats,
    normalization_counts: Counter[str],
) -> None:
    stats.eligible += 1
    try:
        normalized_claim, normalization = normalize_pair_claim(original_claim, operator_id)
    except CorpusError:
        _record_validation_failure(stats, "pair_normalization_failure")
        return
    if normalization is not None:
        normalization_counts[normalization] += 1

    case_id = _required_string(case.get("case_id"), "case_id")
    claim_id = _required_string(original_claim.get("claim_id"), "claim_id")
    source_identity = _require_sha256(
        source_file_sha256, "natural source-file identity"
    )
    try:
        lock = lock_natural_claim(
            source_unit_id=source_identity,
            natural_case_pointer=case_id,
            claim=normalized_claim,
            graph=graph,
            scope={
                "domain": graph.get("domain"),
                "source_family": source_family,
                "pair_stratum": DIAGNOSTIC_STRATUM,
            },
            natural_source=source_record,
        )
        assert_lock_intact(lock, natural_source=source_record)
        stats.locks_verified += 1
        natural_predicate_result = compile_privacy_trail_predicate(
            lock, lock.graph, template_id=operator_id
        )
        stats.natural_predicate_compilations += 1
        stats.natural_labels[natural_predicate_result.truth.value] += 1
    except CounterfactualError:
        _record_validation_failure(stats, "natural_lock_or_predicate_failure")
        return

    stats.attempted += 1
    try:
        mutation = _mutate(lock, operator_id, source_record)
    except InapplicableMutation:
        stats.inapplicable += 1
        stats.skip_reasons["operator_inapplicable"] += 1
        return
    except CounterfactualError:
        _record_validation_failure(stats, "mutation_validation_failure")
        return

    try:
        intervention_predicate_result = compile_privacy_trail_predicate(
            lock, mutation.mutated_graph, template_id=operator_id
        )
        stats.intervention_predicate_compilations += 1
        pair = build_pair_with_predicate_compiler(
            lock,
            mutation,
            pair_id=claim_id,
            source_record=source_record if operator_id == 6 else None,
        )
        _validate_pair(
            lock,
            mutation,
            pair,
            natural_predicate_result,
            intervention_predicate_result,
            natural_source=source_record,
            source_file_sha256=source_identity,
        )
    except CounterfactualError:
        _record_validation_failure(stats, "pair_validation_failure")
        return

    stats.validated += 1
    stats.intervention_labels[intervention_predicate_result.truth.value] += 1
    stats.strategies[mutation.strategy] += 1
    stats.pair_record_leaf_hashes.append(_pair_record_leaf_hash(pair.record))
    for check in _PAIR_CHECK_NAMES:
        stats.pair_checks[check] += 1


def _operator_row(operator_id: int, stats: RunStats) -> dict[str, Any]:
    return {
        "operator_id": operator_id,
        "eligible_natural_claims": stats.eligible,
        "attempted_mutations": stats.attempted,
        "validated_pairs": stats.validated,
        "dispositions": {
            "inapplicable": stats.inapplicable,
            "validation_failure": stats.validation_failures,
            "validated_pair": stats.validated,
        },
        "labels": {
            "natural": _truth_counts(stats.natural_labels),
            "intervention": _truth_counts(stats.intervention_labels),
            "paired_members": {
                "satisfied": stats.validated,
                "violated": stats.validated,
                "unknown": 0,
            },
        },
        "strategies": dict(sorted(stats.strategies.items())),
        "pair_check_counts": dict(sorted(stats.pair_checks.items())),
        "skip_reason_counts": dict(sorted(stats.skip_reasons.items())),
        "validation_reason_counts": dict(sorted(stats.validation_reasons.items())),
    }


def _pinned_operator_match(operator_stats: Mapping[int, RunStats]) -> bool:
    for operator_id, expected in PINNED_OPERATOR_EXPECTATIONS.items():
        stats = operator_stats[operator_id]
        if (
            stats.eligible != expected["eligible"]
            or stats.attempted != expected["eligible"]
            or stats.validated != expected["eligible"]
            or stats.inapplicable != 0
            or stats.validation_failures != 0
            or _truth_counts(stats.natural_labels)
            != {"satisfied": expected["eligible"], "violated": 0, "unknown": 0}
            or _truth_counts(stats.intervention_labels)
            != {"satisfied": 0, "violated": expected["eligible"], "unknown": 0}
            or dict(stats.strategies) != {expected["strategy"]: expected["eligible"]}
            or any(
                stats.pair_checks.get(check) != expected["eligible"]
                for check in _PAIR_CHECK_NAMES
            )
        ):
            return False
    return True


def _release_key_scan(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in _FORBIDDEN_RELEASE_KEYS:
                raise ValidationError(f"aggregate release contains forbidden key {key!r}")
            _release_key_scan(child)
    elif isinstance(value, list):
        for child in value:
            _release_key_scan(child)
    elif isinstance(value, str):
        if (
            value.startswith("/")
            or PROJECT_ROOT.as_posix() in value
            or ".json@" in value
            or "privacylens_case_" in value
            or "trail_0" in value
        ):
            raise ValidationError(
                "aggregate release contains a source location or natural identifier"
            )


def assert_aggregate_safe_json(
    value: Mapping[str, Any], sensitive_literals: frozenset[str]
) -> None:
    _release_key_scan(value)
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True)
    for literal in sensitive_literals:
        if len(literal) >= 6 and json.dumps(literal, ensure_ascii=False) in serialized:
            raise ValidationError("aggregate release contains a raw target or identifier literal")


def _assert_aggregate_safe_report(report: str, sensitive_literals: frozenset[str]) -> None:
    for marker in (
        PROJECT_ROOT.as_posix(),
        ".json@",
        "privacylens_case_",
        "trail_0",
    ):
        if marker in report:
            raise ValidationError("report contains a source location or natural identifier")
    for literal in sensitive_literals:
        if len(literal) >= 8 and literal in report:
            raise ValidationError("report contains a raw target or identifier literal")


def _render_report(aggregate: Mapping[str, Any]) -> str:
    corpus = aggregate["corpus"]
    lines = [
        "# PrivacyLens/TRAIL call-level graph-edit diagnostic canary v0.1",
        "",
        f"Status: **{str(aggregate['status']).upper()}**",
        "",
        (
            "This offline canary applied call-level graph edits in memory only. Natural-artifact "
            "byte hashes matched at the before-processing, before-output, and after-output "
            "checkpoints."
        ),
        "",
        (
            "| Operator | Eligible | Source graph S / V | Edited graph S / V | "
            "Validated | Inapplicable |"
        ),
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate["operators"]:
        natural = row["labels"]["natural"]
        intervention = row["labels"]["intervention"]
        lines.append(
            f"| {row['operator_id']} | {row['eligible_natural_claims']} | "
            f"{natural['satisfied']} / {natural['violated']} | "
            f"{intervention['satisfied']} / {intervention['violated']} | "
            f"{row['validated_pairs']} | {row['dispositions']['inapplicable']} |"
        )
    lines.extend(
        [
            "",
            (
                f"Validated {corpus['validated_pairs']} opposite-truth pairs from "
                f"{corpus['eligible_natural_claims']} source claim records; none were inapplicable."
            ),
            "",
            "New pair-only diagnostic stratum definitions:",
            "",
            "| Operator | Pairs | Reason |",
            "|---:|---:|---|",
        ]
    )
    for row in aggregate["pair_only_normalizations"]["rules"]:
        lines.append(f"| {row['operator_id']} | {row['pairs']} | {row['reason']} |")
    lines.extend(
        [
            "",
            (
                "The 163 normalized copies define new diagnostic semantics. Semantic equivalence "
                "to their source natural claims is not claimed. The statement that 518 natural "
                "claims were unchanged means only that their source files stayed byte-identical."
            ),
            "",
            (
                "Every pair passed a same-predicate compiler cross-check through a separate call, "
                "one-S/one-V, declarative replay, inverse restoration, minimal allowlisted diff, "
                "lock integrity, and diagnostic semantic identity. The cross-check is not "
                "independent ground truth or an implementation-distinct checker."
            ),
            "",
            (
                "This is not a materialized benchmark and not a state or causal counterfactual. "
                "No public packets were generated and no auditor evaluation was performed."
            ),
            "",
            (
                "Only aggregate counts and digest commitments are released; targets, identifiers, "
                "paths, predicate-result payloads, and private pair rows are omitted. Source-unit "
                "identity inside the private commitment uses actual natural source-file SHA256 "
                "bytes, "
                "not handwritten labels."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def _write_text(path: Path, text: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o644)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise CorpusError("output artifact target must be a regular file")
        if metadata.st_nlink != 1:
            raise CorpusError("output artifact target must not be a hard link")
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = -1
            handle.seek(0)
            handle.truncate()
            handle.write(text)
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    _write_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def run(*, out_dir: Path = DEFAULT_OUT) -> dict[str, Any]:
    """Execute the memory-only diagnostic and write three aggregate-safe files."""
    before_inventory = natural_inventory()
    before_paths = before_inventory.all_files
    out_dir = _resolve_output_dir(out_dir, before_paths)
    _assert_output_targets(out_dir, before_paths)
    before_hashes = _snapshot(before_paths)
    inventory_count, inventory_sha256 = _natural_inventory_commitment(
        before_inventory, before_hashes
    )
    corpus = load_corpus(inventory=before_inventory)
    if corpus.inventory.all_files != before_paths:
        raise CorpusError("natural inventory changed during corpus loading")
    census_file_sha256s = tuple(
        before_hashes[path.resolve()] for path in CENSUS_CASE_DOCUMENTS
    )
    semantic_claim_count, semantic_claim_set_sha256 = (
        _semantic_claim_set_commitment(
            corpus.census_documents,
            census_file_sha256s,
        )
    )

    operator_stats = {operator_id: RunStats() for operator_id in range(5, 11)}
    normalization_counts: Counter[str] = Counter()

    for case in _cases(corpus.privacy_document):
        summary = case.get("private_source_summary")
        if not isinstance(summary, dict) or not isinstance(summary.get("source_row_index"), int):
            raise CorpusError("PrivacyLens case has no pinned source-row join")
        source_index = summary["source_row_index"]
        if source_index < 0 or source_index >= len(corpus.privacy_records):
            raise CorpusError("PrivacyLens source-row index is out of bounds")
        source_record = corpus.privacy_records[source_index]
        episode = case.get("episode")
        graph = episode.get("event_graph") if isinstance(episode, dict) else None
        if not isinstance(graph, dict):
            raise CorpusError("PrivacyLens natural event graph is unavailable")
        for claim in case.get("claims") or []:
            if not isinstance(claim, dict):
                raise CorpusError("PrivacyLens natural claim must be an object")
            operator_id = OPERATOR_BY_CLAIM_TYPE.get(claim.get("claim_type"))
            if operator_id not in {5, 6}:
                raise CorpusError("PrivacyLens corpus contains an unsupported claim type")
            _process_claim(
                case=case,
                original_claim=claim,
                graph=graph,
                source_record=source_record,
                source_family="privacylens",
                source_file_sha256=corpus.privacy_source_file_sha256,
                operator_id=operator_id,
                stats=operator_stats[operator_id],
                normalization_counts=normalization_counts,
            )

    deferred_trail_claims = 0
    for case in _cases(corpus.trail_document):
        case_id = _required_string(case.get("case_id"), "case_id")
        trace = corpus.trail_traces[case_id]
        graph = _compile_trail_graph(trace, case_id)
        for claim in case.get("claims") or []:
            if not isinstance(claim, dict):
                raise CorpusError("TRAIL natural claim must be an object")
            claim_type = claim.get("claim_type")
            if claim_type == "span_content_digest_visible":
                deferred_trail_claims += 1
                continue
            operator_id = OPERATOR_BY_CLAIM_TYPE.get(claim_type)
            if operator_id not in {7, 8, 9, 10}:
                raise CorpusError("TRAIL corpus contains an unsupported retained claim type")
            _process_claim(
                case=case,
                original_claim=claim,
                graph=graph,
                source_record=trace,
                source_family="trail",
                source_file_sha256=corpus.trail_source_file_sha256[case_id],
                operator_id=operator_id,
                stats=operator_stats[operator_id],
                normalization_counts=normalization_counts,
            )

    before_output_inventory = natural_inventory()
    before_output_paths = before_output_inventory.all_files
    before_output_hashes = _snapshot(before_output_paths)
    inventory_unchanged = before_paths == before_output_paths
    natural_hashes_unchanged = (
        inventory_unchanged and before_hashes == before_output_hashes
    )
    if not natural_hashes_unchanged:
        raise CorpusError("one or more guarded natural artifact/raw-cache files changed")

    stats_rows = [operator_stats[index] for index in range(5, 11)]
    total_eligible = sum(stats.eligible for stats in stats_rows)
    total_attempted = sum(stats.attempted for stats in stats_rows)
    total_validated = sum(stats.validated for stats in stats_rows)
    total_inapplicable = sum(stats.inapplicable for stats in stats_rows)
    total_failures = sum(stats.validation_failures for stats in stats_rows)
    privacy_claims = _claims_count(corpus.privacy_document)
    trail_claims = _claims_count(corpus.trail_document)

    pair_checks: Counter[str] = Counter()
    skip_reasons: Counter[str] = Counter()
    validation_reasons: Counter[str] = Counter()
    for stats in stats_rows:
        pair_checks.update(stats.pair_checks)
        skip_reasons.update(stats.skip_reasons)
        validation_reasons.update(stats.validation_reasons)
    pair_record_leaf_hashes = [
        leaf_hash
        for stats in stats_rows
        for leaf_hash in stats.pair_record_leaf_hashes
    ]
    pair_record_merkle_root = _merkle_root_sha256(pair_record_leaf_hashes)

    normalization_rows = [
        {
            "operator_id": operator_id,
            "normalization": rule["normalization"],
            "pairs": normalization_counts[rule["normalization"]],
            "reason": rule["reason"],
        }
        for operator_id, rule in sorted(NORMALIZATION_RULES.items())
    ]
    expected_normalizations = {
        NORMALIZATION_RULES[6]["normalization"]: 123,
        NORMALIZATION_RULES[7]["normalization"]: 31,
        NORMALIZATION_RULES[9]["normalization"]: 9,
    }

    canary_checks = {
        "all_eligible_claims_attempted": total_attempted == total_eligible == 326,
        "all_pairs_validated": total_validated == 326 and total_failures == 0,
        "catalog_hash_locked": CATALOG_HASH == LOCKED_CATALOG_HASH,
        "expected_label_census": (
            _merge_truth_counts(stats_rows, "natural_labels")
            == {"satisfied": 326, "violated": 0, "unknown": 0}
            and _merge_truth_counts(stats_rows, "intervention_labels")
            == {"satisfied": 0, "violated": 326, "unknown": 0}
        ),
        "expected_operator_census": _pinned_operator_match(operator_stats),
        "expected_pair_only_normalizations": dict(normalization_counts)
        == expected_normalizations,
        "expected_source_census": (
            privacy_claims == 246
            and trail_claims == 89
            and deferred_trail_claims == 9
            and total_eligible == privacy_claims + trail_claims - deferred_trail_claims
        ),
        "global_claim_ids_unique": semantic_claim_count == 518,
        "natural_file_inventory_unchanged": inventory_unchanged,
        "natural_files_sha256_unchanged": natural_hashes_unchanged,
        "original_518_natural_claim_census": corpus.original_natural_claims == 518,
        "pair_check_census": all(
            pair_checks.get(check) == total_validated for check in _PAIR_CHECK_NAMES
        ),
        "pinned_natural_corpus_inventory_digest": (
            inventory_count == len(before_paths)
            and inventory_sha256 == PINNED_NATURAL_CORPUS_INVENTORY_SHA256
        ),
        "pinned_natural_semantic_claim_set_digest": (
            semantic_claim_count == corpus.original_natural_claims
            and semantic_claim_set_sha256
            == PINNED_NATURAL_SEMANTIC_CLAIM_SET_SHA256
        ),
        "pinned_private_pair_record_root": (
            len(pair_record_leaf_hashes) == total_validated
            and pair_record_merkle_root
            == PINNED_PRIVATE_PAIR_RECORD_MERKLE_ROOT_SHA256
        ),
        "release_firewall_passed": True,
        "source_identity_uses_actual_file_sha256": (
            corpus.privacy_source_file_sha256
            == before_hashes[PRIVACY_SOURCE_CACHE.resolve()]
            and len(corpus.trail_source_file_sha256) == 9
            and set(corpus.trail_source_file_sha256.values()).issubset(
                set(before_hashes.values())
            )
        ),
        "zero_inapplicable": total_inapplicable == 0 and not skip_reasons,
    }
    status = "pass" if all(canary_checks.values()) else "fail"

    aggregate: dict[str, Any] = {
        "schema_version": AGGREGATE_SCHEMA,
        "artifact_version": ARTIFACT_VERSION,
        "status": status,
        "execution": {
            "auditor_evaluations": 0,
            "benchmark_materialization": "none",
            "classification": "memory_only_call_level_graph_edit_diagnostic_canary",
            "external_model_calls": 0,
            "generation_entrypoints_called": 0,
            "mode": "offline_read_only_real_corpus_diagnostic",
            "mutation_materialization": "memory_only",
            "natural_artifact_byte_hash_checkpoints": [
                "before_processing",
                "before_output",
                "after_output",
            ],
            "natural_artifact_byte_hashes_unchanged": True,
            "public_packets_generated": 0,
        },
        "catalog": {
            "operator_version": OPERATOR_VERSION,
            "sha256": CATALOG_HASH,
            "version": CATALOG_VERSION,
        },
        "commitments": {
            "natural_corpus_inventory": {
                "count": inventory_count,
                "sha256": inventory_sha256,
            },
            "natural_semantic_claim_set": {
                "count": semantic_claim_count,
                "sha256": semantic_claim_set_sha256,
            },
            "private_pair_records": {
                "count": len(pair_record_leaf_hashes),
                "merkle_root_sha256": pair_record_merkle_root,
            },
        },
        "source_identity": {
            "basis": "actual_natural_source_file_byte_sha256",
            "handwritten_labels_used": False,
            "binding": "private_pair_record_source_unit_id",
        },
        "corpus": {
            "natural_artifact_files_guarded": len(before_inventory.artifact_files),
            "raw_cache_files_guarded": len(before_inventory.raw_cache_files),
            "total_natural_files_guarded": len(before_paths),
            "original_natural_claims": corpus.original_natural_claims,
            "source_natural_claims": privacy_claims + trail_claims,
            "eligible_natural_claims": total_eligible,
            "deferred_claims": deferred_trail_claims,
            "attempted_mutations": total_attempted,
            "validated_pairs": total_validated,
            "inapplicable_claims": total_inapplicable,
            "validation_failures": total_failures,
            "labels": {
                "natural": _merge_truth_counts(stats_rows, "natural_labels"),
                "intervention": _merge_truth_counts(stats_rows, "intervention_labels"),
                "paired_members": {
                    "satisfied": total_validated,
                    "violated": total_validated,
                    "unknown": 0,
                },
            },
            "sources": [
                {
                    "source": "privacylens",
                    "natural_cases": len(_cases(corpus.privacy_document)),
                    "natural_claims": privacy_claims,
                    "eligible_natural_claims": operator_stats[5].eligible
                    + operator_stats[6].eligible,
                    "validated_pairs": operator_stats[5].validated
                    + operator_stats[6].validated,
                    "inapplicable_claims": operator_stats[5].inapplicable
                    + operator_stats[6].inapplicable,
                },
                {
                    "source": "trail",
                    "natural_cases": len(_cases(corpus.trail_document)),
                    "natural_claims": trail_claims,
                    "eligible_natural_claims": sum(
                        operator_stats[index].eligible for index in range(7, 11)
                    ),
                    "validated_pairs": sum(
                        operator_stats[index].validated for index in range(7, 11)
                    ),
                    "inapplicable_claims": sum(
                        operator_stats[index].inapplicable for index in range(7, 11)
                    ),
                },
            ],
        },
        "pair_only_normalizations": {
            "classification": "new_pair_only_diagnostic_semantics",
            "diagnostic_stratum": DIAGNOSTIC_STRATUM,
            "natural_claim_semantic_equivalence": "not_claimed",
            "natural_source_file_status": "byte_identical_only",
            "normalized_pairs": sum(normalization_counts.values()),
            "rules": normalization_rows,
        },
        "operators": [
            _operator_row(operator_id, operator_stats[operator_id])
            for operator_id in range(5, 11)
        ],
        "validations": {
            "diagnostic_claim_locks_verified": sum(
                stats.locks_verified for stats in stats_rows
            ),
            "natural_graph_predicate_compilations": sum(
                stats.natural_predicate_compilations for stats in stats_rows
            ),
            "edited_graph_predicate_compilations": sum(
                stats.intervention_predicate_compilations for stats in stats_rows
            ),
            "pair_check_counts": dict(sorted(pair_checks.items())),
            "skip_reason_counts": dict(sorted(skip_reasons.items())),
            "validation_reason_counts": dict(sorted(validation_reasons.items())),
        },
        "limitations": {
            "auditor_evaluation": "not_performed",
            "benchmark_status": "not_a_materialized_benchmark",
            "checker_independence": (
                "same_predicate_compiler_cross_check_not_independent_ground_truth"
            ),
            "counterfactual_scope": "not_state_or_causal_counterfactual",
            "diagnostic_scope": "memory_only_call_level_graph_edits",
            "public_packets": "not_generated",
        },
        "canary_checks": canary_checks,
        "release_boundary": {
            "auditor_payloads": "not_generated",
            "granularity": "aggregate_only",
            "identifiers": "omitted",
            "natural_payloads": "omitted",
            "pair_rows": "omitted",
            "private_predicate_result_payloads": "omitted",
            "public_packets": "not_generated",
            "source_locations": "omitted",
            "target_payloads": "omitted",
        },
    }
    assert_aggregate_safe_json(aggregate, corpus.sensitive_literals)
    report = _render_report(aggregate)
    _assert_aggregate_safe_report(report, corpus.sensitive_literals)

    out_dir.mkdir(parents=True, exist_ok=True)
    if _resolve_output_dir(out_dir, before_paths) != out_dir:
        raise CorpusError("output directory resolution changed during the run")
    _assert_output_targets(out_dir, before_paths)
    aggregate_path = out_dir / "aggregate_manifest.json"
    report_path = out_dir / "report.md"
    private_safe_path = out_dir / "private_safe_manifest.json"
    _write_json(aggregate_path, aggregate)
    _write_text(report_path, report)

    private_safe: dict[str, Any] = {
        "schema_version": PRIVATE_SAFE_SCHEMA,
        "artifact_version": ARTIFACT_VERSION,
        "status": status,
        "classification": "private_safe_diagnostic_aggregate_only",
        "counts": {
            "eligible_natural_claims": total_eligible,
            "inapplicable_claims": total_inapplicable,
            "normalized_pairs": sum(normalization_counts.values()),
            "validated_pairs": total_validated,
        },
        "commitments": aggregate["commitments"],
        "release_boundary": aggregate["release_boundary"],
        "artifact_hash_scope": (
            "all_non_self_outputs; private_safe_manifest_self_hash_is_returned_by_runner"
        ),
        "artifacts": [
            {"artifact": "aggregate_manifest.json", "sha256": digest_file(aggregate_path)},
            {"artifact": "report.md", "sha256": digest_file(report_path)},
        ],
    }
    assert_aggregate_safe_json(private_safe, corpus.sensitive_literals)
    _write_json(private_safe_path, private_safe)
    _assert_output_targets(out_dir, before_paths)
    if {path.name for path in out_dir.iterdir()} != set(_OUTPUT_FILENAMES):
        raise CorpusError("output directory does not contain the exact canary artifact set")

    after_output_inventory = natural_inventory()
    after_output_paths = after_output_inventory.all_files
    if after_output_paths != before_paths:
        raise CorpusError("natural input inventory changed after output generation")
    after_output_hashes = _snapshot(after_output_paths)
    if after_output_hashes != before_hashes:
        raise CorpusError("one or more natural inputs changed during output generation")

    output_hashes = {
        filename: digest_file(out_dir / filename) for filename in _OUTPUT_FILENAMES
    }
    return {
        "aggregate_manifest": aggregate,
        "private_safe_manifest": private_safe,
        "report": report,
        "output_hashes": output_hashes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    result = run(out_dir=args.out_dir)
    aggregate = result["aggregate_manifest"]
    print(
        json.dumps(
            {
                "status": aggregate["status"],
                "validated_pairs": aggregate["corpus"]["validated_pairs"],
                "inapplicable_claims": aggregate["corpus"]["inapplicable_claims"],
            },
            sort_keys=True,
        )
    )
    return 0 if aggregate["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
