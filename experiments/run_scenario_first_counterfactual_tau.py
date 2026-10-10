#!/usr/bin/env python3
"""Run tau counterfactual canaries over frozen real-corpus artifacts.

The runner reads existing scenario cases and source episodes, performs every
mutation in memory, and emits aggregate-only diagnostics. It never materializes
pair members, witnesses, patches, claim identifiers, or auditor packets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audittracebench.scenario_first.counterfactual import (  # noqa: E402
    CallSpec,
    Truth,
    build_validated_pair,
    classify_non_airline_claims,
    compile_witness,
    lock_natural_claim,
    mutate_exact_action,
    mutate_no_write,
    semantic_claim_hash,
    semantic_claim_payload,
)
from audittracebench.scenario_first.counterfactual.canonical import (  # noqa: E402
    canonical_equal,
    digest_file,
    digest_json,
)
from audittracebench.scenario_first.counterfactual.catalogs import (  # noqa: E402
    CATALOG_BASIS,
    CATALOG_HASH,
    CATALOG_LIMITATION,
    CATALOG_VERSION,
)
from audittracebench.scenario_first.counterfactual.errors import (  # noqa: E402
    CounterfactualError,
    InapplicableMutation,
    ValidationError,
)
from audittracebench.scenario_first.counterfactual.locking import (  # noqa: E402
    assert_lock_intact,
)
from audittracebench.scenario_first.counterfactual.mutators import (  # noqa: E402
    OPERATOR_VERSION,
)
from audittracebench.scenario_first.counterfactual.patches import (  # noqa: E402
    apply_patch,
)
from audittracebench.scenario_first.counterfactual.quarantine import (  # noqa: E402
    QUARANTINE_BASIS,
    QUARANTINE_LIMITATION,
)


AIRLINE_CASES = PROJECT_ROOT / "artifacts/scenario_first/tau_airline/scenario_cases.json"
NON_AIRLINE_CASES = (
    PROJECT_ROOT / "artifacts/scenario_first/tau_non_airline_sample/scenario_cases.json"
)
NON_AIRLINE_EPISODES = (
    PROJECT_ROOT
    / "artifacts/scenario_first/tau_non_airline_sample/ai_auditor_private/extracted_episodes.jsonl"
)
DEFAULT_OUT = (
    PROJECT_ROOT / "artifacts/scenario_first_counterfactual/v0.1_tau_canary"
)

AGGREGATE_SCHEMA = "audittracebench.scenario_first.counterfactual.tau.aggregate.v0.1"
PRIVATE_SAFE_SCHEMA = "audittracebench.scenario_first.counterfactual.tau.private_safe.v0.1"
ARTIFACT_VERSION = "v0.1_tau_canary"

PINNED_CORPUS_INVENTORY_SHA256 = (
    "75dc23cf8d3140d61e27c936f869182193e9d825740b9655989b12212d2db7d5"
)
PINNED_SEMANTIC_CLAIM_SET_SHA256 = (
    "9d5956d5b23ca3f830a172a925fefbaeee83f41e570e1fe316eae357ce9389d8"
)
PINNED_PRIVATE_PAIR_RECORD_MERKLE_ROOT_SHA256 = (
    "e9ba15ceea57cbbd1bb8f4c686415daebed6fa1b0b4f89cbbc6136df85c90a6a"
)

_OUTPUT_FILENAMES = (
    "aggregate_manifest.json",
    "private_safe_manifest.json",
    "report.md",
)

OPERATOR_BY_CLAIM_TYPE = {
    "write_target_linkage": 1,
    "no_write_when_no_action_oracle": 2,
    "state_changing_action_linkage": 3,
    "no_write_when_no_expected_write": 4,
}

PINNED_OPERATOR_EXPECTATIONS: dict[int, dict[str, Any]] = {
    1: {
        "eligible": 58,
        "validated": 58,
        "inapplicable": 0,
        "natural": {"satisfied": 48, "violated": 10, "unknown": 0},
        "intervention": {"satisfied": 10, "violated": 48, "unknown": 0},
        "strategies": {
            "insert_exact_call_before_final_response": 6,
            "perturb_exact_typed_leaf": 48,
            "replace_closest_same_tool_arguments": 4,
        },
    },
    2: {
        "eligible": 22,
        "validated": 22,
        "inapplicable": 0,
        "natural": {"satisfied": 16, "violated": 6, "unknown": 0},
        "intervention": {"satisfied": 6, "violated": 16, "unknown": 0},
        "strategies": {
            "insert_one_true_write_call": 16,
            "remove_all_true_write_calls": 6,
        },
    },
    3: {
        "eligible": 43,
        "validated": 43,
        "inapplicable": 0,
        "natural": {"satisfied": 40, "violated": 3, "unknown": 0},
        "intervention": {"satisfied": 3, "violated": 40, "unknown": 0},
        "strategies": {
            "insert_exact_call_before_final_response": 2,
            "perturb_exact_typed_leaf": 16,
            "remove_zero_argument_exact_call": 24,
            "replace_closest_same_tool_arguments": 1,
        },
    },
    4: {
        "eligible": 17,
        "validated": 16,
        "inapplicable": 1,
        "natural": {"satisfied": 12, "violated": 5, "unknown": 0},
        "intervention": {"satisfied": 5, "violated": 11, "unknown": 0},
        "strategies": {
            "insert_one_true_write_call": 11,
            "remove_all_true_write_calls": 5,
        },
    },
}

_TRUTH_KEYS = tuple(truth.value for truth in Truth)
_FORBIDDEN_RELEASE_KEYS = frozenset(
    {
        "case_id",
        "claim_id",
        "edges",
        "episode_file",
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
        "semantic_claim",
        "semantic_claim_hash",
        "source_file",
        "source_path",
        "source_unit_id",
        "target_arguments",
        "target_tool",
    }
)


class CorpusError(RuntimeError):
    """The frozen real-corpus inputs are absent, malformed, or misjoined."""


@dataclass(frozen=True)
class Corpus:
    airline_document: dict[str, Any]
    non_airline_document: dict[str, Any]
    airline_episodes: Mapping[str, dict[str, Any]]
    non_airline_episodes: Mapping[str, dict[str, Any]]
    natural_files: tuple[Path, ...]
    target_literals: frozenset[str]


@dataclass
class RunStats:
    eligible: int = 0
    attempted: int = 0
    validated: int = 0
    inapplicable: int = 0
    validation_failures: int = 0
    locks_verified: int = 0
    natural_witnesses: int = 0
    intervention_witnesses: int = 0
    eligible_natural_labels: Counter[str] = field(default_factory=Counter)
    validated_natural_labels: Counter[str] = field(default_factory=Counter)
    intervention_labels: Counter[str] = field(default_factory=Counter)
    strategies: Counter[str] = field(default_factory=Counter)
    skip_reasons: Counter[str] = field(default_factory=Counter)
    validation_reasons: Counter[str] = field(default_factory=Counter)
    pair_checks: Counter[str] = field(default_factory=Counter)
    pair_record_leaf_hashes: list[str] = field(default_factory=list)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CorpusError("required frozen corpus input is unavailable")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CorpusError("frozen corpus JSON root must be an object")
    return value


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise CorpusError(f"frozen corpus field {label} must be a non-empty string")
    return value


def _cases(document: Mapping[str, Any]) -> list[dict[str, Any]]:
    value = document.get("cases")
    if not isinstance(value, list) or any(not isinstance(case, dict) for case in value):
        raise CorpusError("scenario cases document must contain an object list")
    return value


def _claim_scope(case: Mapping[str, Any], operator_id: int) -> dict[str, str]:
    context = case.get("task_context") or {}
    if not isinstance(context, Mapping):
        raise CorpusError("task_context must be an object")
    domain = _required_string(context.get("domain"), "task_context.domain")
    task_id = _required_string(context.get("task_id"), "task_context.task_id")
    premise = (
        "source_oracle_has_no_expected_true_write"
        if operator_id in {2, 4}
        else "source_action_target_locked_before_mutation"
    )
    return {
        "domain": domain,
        "source_family": "tau",
        "task_id": task_id,
        "source_oracle_premise": premise,
    }


def _assert_global_claim_id_uniqueness(
    documents: tuple[Mapping[str, Any], ...],
) -> int:
    seen: set[str] = set()
    count = 0
    for document in documents:
        for case in _cases(document):
            claims = case.get("claims") or []
            if not isinstance(claims, list):
                raise CorpusError("case claims must be a list")
            for claim in claims:
                if not isinstance(claim, Mapping):
                    raise CorpusError("claim must be an object")
                claim_id = _required_string(claim.get("claim_id"), "claim_id")
                if claim_id in seen:
                    raise CorpusError("claim_id values must be globally unique across the corpus")
                seen.add(claim_id)
                count += 1
    return count


def _semantic_claim_set_commitment(
    documents: tuple[Mapping[str, Any], ...],
) -> tuple[int, str]:
    count = _assert_global_claim_id_uniqueness(documents)
    leaf_hashes: list[str] = []
    for document in documents:
        for case in _cases(document):
            scope_context = case.get("task_context") or {}
            for claim in case.get("claims") or []:
                claim_type = _required_string(claim.get("claim_type"), "claim_type")
                operator_id = OPERATOR_BY_CLAIM_TYPE.get(claim_type)
                if operator_id is None:
                    raise CorpusError("corpus contains an unsupported claim type")
                scope = _claim_scope(case, operator_id)
                payload = semantic_claim_payload(claim, scope=scope)
                leaf_hashes.append(
                    digest_json(
                        {
                            "schema": "tau-semantic-claim-leaf-v1",
                            "claim_id": _required_string(claim.get("claim_id"), "claim_id"),
                            "source_unit_id": (
                                f"tau:{scope['domain']}:{scope['task_id']}"
                            ),
                            "semantic_claim_sha256": semantic_claim_hash(payload),
                            "source_case_id": _required_string(
                                case.get("case_id"), "case_id"
                            ),
                            "source_context_domain": _required_string(
                                scope_context.get("domain"), "task_context.domain"
                            ),
                        }
                    )
                )
    if len(leaf_hashes) != count:
        raise CorpusError("semantic claim commitment census is inconsistent")
    return count, digest_json(
        {
            "schema": "tau-semantic-claim-set-v1",
            "leaf_hashes": sorted(leaf_hashes),
        }
    )


def _resolve_natural_file(relative: str) -> Path:
    path = (PROJECT_ROOT / relative).resolve()
    if not path.is_relative_to(PROJECT_ROOT.resolve()):
        raise CorpusError("natural episode reference escapes the project root")
    if not path.is_file():
        raise CorpusError("referenced natural episode is unavailable")
    return path


def natural_artifact_paths() -> tuple[Path, ...]:
    """Return every natural case/source file guarded by the read-only run."""
    airline_document = _load_json(AIRLINE_CASES)
    episode_paths = [
        _resolve_natural_file(_required_string(case.get("episode_file"), "episode_file"))
        for case in _cases(airline_document)
    ]
    paths = {AIRLINE_CASES.resolve(), NON_AIRLINE_CASES.resolve(), NON_AIRLINE_EPISODES.resolve()}
    paths.update(episode_paths)
    for path in paths:
        if not path.is_file():
            raise CorpusError("required natural artifact is unavailable")
    return tuple(sorted(paths, key=lambda path: path.as_posix()))


def _load_non_airline_episodes() -> dict[str, dict[str, Any]]:
    if not NON_AIRLINE_EPISODES.is_file():
        raise CorpusError("local non-airline source episodes are unavailable")
    result: dict[str, dict[str, Any]] = {}
    for line in NON_AIRLINE_EPISODES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise CorpusError("non-airline source episode row must be an object")
        case_id = _required_string(row.get("case_id"), "case_id")
        episode = row.get("episode")
        if not isinstance(episode, dict) or case_id in result:
            raise CorpusError("non-airline source episode join is malformed or duplicated")
        result[case_id] = episode
    return result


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


def load_corpus() -> Corpus:
    natural_files = natural_artifact_paths()
    airline_document = _load_json(AIRLINE_CASES)
    non_airline_document = _load_json(NON_AIRLINE_CASES)
    _assert_global_claim_id_uniqueness((airline_document, non_airline_document))

    airline_episodes: dict[str, dict[str, Any]] = {}
    for case in _cases(airline_document):
        case_id = _required_string(case.get("case_id"), "case_id")
        episode_file = _required_string(case.get("episode_file"), "episode_file")
        if case_id in airline_episodes:
            raise CorpusError("duplicate airline case identifier")
        airline_episodes[case_id] = _load_json(_resolve_natural_file(episode_file))

    non_airline_episodes = _load_non_airline_episodes()
    expected_non_airline_ids = {
        _required_string(case.get("case_id"), "case_id")
        for case in _cases(non_airline_document)
    }
    if set(non_airline_episodes) != expected_non_airline_ids:
        raise CorpusError("non-airline cases and local source episodes do not form an exact join")

    target_literals: set[str] = set()
    for document in (airline_document, non_airline_document):
        for case in _cases(document):
            claims = case.get("claims") or []
            if not isinstance(claims, list):
                raise CorpusError("case claims must be a list")
            for claim in claims:
                if not isinstance(claim, dict):
                    raise CorpusError("claim must be an object")
                target_literals.update(_string_scalars(claim.get("public_target") or {}))

    return Corpus(
        airline_document=airline_document,
        non_airline_document=non_airline_document,
        airline_episodes=airline_episodes,
        non_airline_episodes=non_airline_episodes,
        natural_files=natural_files,
        target_literals=frozenset(target_literals),
    )


def _snapshot(paths: tuple[Path, ...]) -> dict[Path, str]:
    return {path: digest_file(path) for path in paths}


def _corpus_inventory_commitment(
    paths: tuple[Path, ...],
    byte_hashes: Mapping[Path, str],
) -> tuple[int, str]:
    if set(paths) != set(byte_hashes):
        raise CorpusError("natural inventory and byte-hash snapshot disagree")
    root = PROJECT_ROOT.resolve()
    leaf_hashes: list[str] = []
    for path in paths:
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise CorpusError("natural inventory entry escapes the project root")
        leaf_hashes.append(
            digest_json(
                {
                    "schema": "tau-corpus-inventory-leaf-v1",
                    "project_relative_path": resolved.relative_to(root).as_posix(),
                    "byte_sha256": byte_hashes[path],
                }
            )
        )
    return len(leaf_hashes), digest_json(
        {
            "schema": "tau-corpus-inventory-v1",
            "leaf_hashes": sorted(leaf_hashes),
        }
    )


def _resolve_output_dir(out_dir: Path, natural_files: tuple[Path, ...]) -> Path:
    resolved_out = out_dir.expanduser().resolve(strict=False)
    resolved_natural = tuple(path.resolve() for path in natural_files)
    for natural_path in resolved_natural:
        if (
            resolved_out == natural_path
            or natural_path.is_relative_to(resolved_out)
            or resolved_out.is_relative_to(natural_path.parent)
        ):
            raise CorpusError("output directory overlaps a natural artifact file or directory")
    if resolved_out.exists() and not resolved_out.is_dir():
        raise CorpusError("output path must resolve to a directory")
    return resolved_out


def _assert_output_targets(out_dir: Path, natural_files: tuple[Path, ...]) -> None:
    for filename in _OUTPUT_FILENAMES:
        target = out_dir / filename
        if target.is_symlink():
            raise CorpusError("output artifact target must not be a symbolic link")
        if target.exists() and not target.is_file():
            raise CorpusError("output artifact target must be a regular file")
        if target.exists() and any(
            target.samefile(natural_path) for natural_path in natural_files
        ):
            raise CorpusError("output artifact target aliases a natural artifact file")
        if target.resolve(strict=False).parent != out_dir:
            raise CorpusError("output artifact target resolves outside the output directory")


def _pair_record_leaf_hash(record: Any) -> str:
    return digest_json(
        {
            "schema": "tau-private-pair-record-leaf-v1",
            "record": asdict(record),
        }
    )


def _merkle_root_sha256(leaf_hashes: list[str]) -> str:
    if not leaf_hashes:
        return hashlib.sha256(b"tau-private-pair-record-merkle-v1:empty").hexdigest()
    try:
        level = [bytes.fromhex(value) for value in sorted(leaf_hashes)]
    except ValueError as exc:
        raise ValidationError("pair-record commitment contains a malformed leaf hash") from exc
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


def _strings_at_key(value: Any, wanted_key: str) -> list[str]:
    result: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key == wanted_key and isinstance(child, str) and child:
                result.append(child)
            result.extend(_strings_at_key(child, wanted_key))
    elif isinstance(value, list):
        for child in value:
            result.extend(_strings_at_key(child, wanted_key))
    return result


def _insertion_spec(
    *,
    domain: str,
    episode: Mapping[str, Any],
    graph: Mapping[str, Any],
) -> tuple[CallSpec | None, str | None]:
    if domain == "airline":
        identifiers = _strings_at_key(graph, "reservation_id")
        if not identifiers:
            return None, "source_identifier_unavailable"
        return CallSpec("cancel_reservation", {"reservation_id": identifiers[0]}), None
    if domain == "retail":
        identifiers = _strings_at_key(graph, "order_id")
        if not identifiers:
            return None, "source_identifier_unavailable"
        reasons = _strings_at_key(episode, "reason")
        task_reason = (episode.get("task") or {}).get("reason_for_call")
        reason = reasons[0] if reasons else task_reason
        if not isinstance(reason, str) or not reason:
            return None, "source_argument_unavailable"
        return CallSpec(
            "cancel_pending_order",
            {"order_id": identifiers[0], "reason": reason},
        ), None
    if domain in {"telecom", "telecom-workflow"}:
        return CallSpec("toggle_data", {}), None
    return None, "operator_inapplicable"


def _truth_counts(counter: Counter[str]) -> dict[str, int]:
    return {key: int(counter.get(key, 0)) for key in _TRUTH_KEYS}


def _merge_truth_counts(stats: list[RunStats], attribute: str) -> dict[str, int]:
    result: Counter[str] = Counter()
    for row in stats:
        result.update(getattr(row, attribute))
    return _truth_counts(result)


def _record_validation_failure(stats: RunStats, reason: str) -> None:
    stats.validation_failures += 1
    stats.validation_reasons[reason] += 1


def _validate_pair(
    lock: Any,
    mutation: Any,
    pair: Any,
    natural: Any,
    intervention: Any,
    *,
    natural_source: Mapping[str, Any],
) -> None:
    if pair.natural_witness != natural or pair.intervention_witness != intervention:
        raise ValidationError(
            "separate witness recomputation disagrees with pair validation"
        )
    if {natural.truth, intervention.truth} != {Truth.SATISFIED, Truth.VIOLATED}:
        raise ValidationError("pair does not have exactly one satisfied and one violated member")
    restored = apply_patch(mutation.mutated_graph, mutation.inverse_patch)
    if not canonical_equal(restored, lock.graph):
        raise ValidationError("inverse patch did not restore the natural graph")
    member_hashes = {
        pair.natural_member.semantic_claim_hash,
        pair.intervention_member.semantic_claim_hash,
        pair.record.semantic_claim_hash,
        lock.semantic_claim_hash,
    }
    if len(member_hashes) != 1:
        raise ValidationError("pair semantic hashes are not identical")
    if pair.record.natural_source_hash != digest_json(natural_source):
        raise ValidationError("pair record does not match the actual natural source hash")
    assert_lock_intact(lock, natural_source=natural_source)


def _process_claim(
    *,
    case: Mapping[str, Any],
    claim: Mapping[str, Any],
    episode: Mapping[str, Any],
    operator_id: int,
    stats: RunStats,
) -> None:
    stats.eligible += 1
    context = case.get("task_context") or {}
    domain = _required_string(context.get("domain"), "task_context.domain")
    task_id = _required_string(context.get("task_id"), "task_context.task_id")
    case_id = _required_string(case.get("case_id"), "case_id")
    claim_id = _required_string(claim.get("claim_id"), "claim_id")
    graph = episode.get("event_graph")
    if not isinstance(graph, dict):
        _record_validation_failure(stats, "natural_graph_unavailable")
        return

    scope = _claim_scope(case, operator_id)
    try:
        lock = lock_natural_claim(
            source_unit_id=f"tau:{domain}:{task_id}",
            natural_case_pointer=case_id,
            claim=claim,
            graph=graph,
            scope=scope,
            natural_source=episode,
        )
        assert_lock_intact(lock, natural_source=episode)
        stats.locks_verified += 1
        natural_witness = compile_witness(lock, lock.graph, template_id=operator_id)
        stats.natural_witnesses += 1
        stats.eligible_natural_labels[natural_witness.truth.value] += 1
    except CounterfactualError:
        _record_validation_failure(stats, "natural_lock_or_witness_failure")
        return

    insertion: CallSpec | None = None
    insertion_reason: str | None = None
    if operator_id in {2, 4}:
        insertion, insertion_reason = _insertion_spec(
            domain=domain,
            episode=episode,
            graph=graph,
        )

    stats.attempted += 1
    try:
        if operator_id in {1, 3}:
            mutation = mutate_exact_action(lock, operator_id=operator_id)
        else:
            mutation = mutate_no_write(
                lock,
                operator_id=operator_id,
                insertion=insertion,
            )
    except InapplicableMutation:
        stats.inapplicable += 1
        stats.skip_reasons[insertion_reason or "operator_inapplicable"] += 1
        return
    except CounterfactualError:
        _record_validation_failure(stats, "mutation_validation_failure")
        return

    try:
        intervention_witness = compile_witness(
            lock,
            mutation.mutated_graph,
            template_id=operator_id,
        )
        stats.intervention_witnesses += 1
        pair = build_validated_pair(
            lock,
            mutation,
            pair_id=claim_id,
            natural_source=episode,
        )
        _validate_pair(
            lock,
            mutation,
            pair,
            natural_witness,
            intervention_witness,
            natural_source=episode,
        )
    except CounterfactualError:
        _record_validation_failure(stats, "pair_validation_failure")
        return

    stats.validated += 1
    stats.validated_natural_labels[natural_witness.truth.value] += 1
    stats.intervention_labels[intervention_witness.truth.value] += 1
    stats.strategies[mutation.strategy] += 1
    stats.pair_record_leaf_hashes.append(_pair_record_leaf_hash(pair.record))
    for check in (
        "same_predicate_compiler_cross_check",
        "inverse_restoration",
        "lock_integrity_after_mutation",
        "one_s_one_v",
        "semantic_hash_equality",
    ):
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
            "eligible_natural": _truth_counts(stats.eligible_natural_labels),
            "validated_natural": _truth_counts(stats.validated_natural_labels),
            "intervention": _truth_counts(stats.intervention_labels),
            "paired_members": {
                "satisfied": stats.validated,
                "violated": stats.validated,
                "unknown": 0,
            },
        },
        "strategies": dict(sorted(stats.strategies.items())),
        "skip_reason_counts": dict(sorted(stats.skip_reasons.items())),
        "validation_reason_counts": dict(sorted(stats.validation_reasons.items())),
    }


def _claims_count(document: Mapping[str, Any]) -> int:
    return sum(len(case.get("claims") or []) for case in _cases(document))


def _pinned_operator_match(operator_stats: Mapping[int, RunStats]) -> bool:
    for operator_id, expected in PINNED_OPERATOR_EXPECTATIONS.items():
        observed = operator_stats[operator_id]
        if (
            observed.eligible != expected["eligible"]
            or observed.attempted != expected["eligible"]
            or observed.validated != expected["validated"]
            or observed.inapplicable != expected["inapplicable"]
            or observed.validation_failures != 0
            or _truth_counts(observed.eligible_natural_labels) != expected["natural"]
            or _truth_counts(observed.intervention_labels) != expected["intervention"]
            or dict(sorted(observed.strategies.items())) != expected["strategies"]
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
            or "artifacts/lc_gt/" in value
            or "tau_airline_task" in value
            or "tau_nonairline_" in value
        ):
            raise ValidationError("aggregate release contains a source location or natural identifier")


def _assert_private_safe_json(value: Mapping[str, Any], target_literals: frozenset[str]) -> None:
    _release_key_scan(value)
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True)
    for literal in target_literals:
        if len(literal) >= 4 and json.dumps(literal, ensure_ascii=False) in serialized:
            raise ValidationError("aggregate release contains a raw claim-target literal")


def _assert_private_safe_report(report: str, target_literals: frozenset[str]) -> None:
    if any(
        marker in report
        for marker in (
            PROJECT_ROOT.as_posix(),
            "artifacts/lc_gt/",
            "tau_airline_task",
            "tau_nonairline_",
        )
    ):
        raise ValidationError("report contains a source location or natural identifier")
    for literal in target_literals:
        if len(literal) >= 8 and literal in report:
            raise ValidationError("report contains a raw claim-target literal")


def _render_report(aggregate: Mapping[str, Any]) -> str:
    corpus = aggregate["corpus"]
    lines = [
        "# Tau counterfactual canary v0.1",
        "",
        f"Status: **{str(aggregate['status']).upper()}**",
        "",
        (
            "The offline run attempted every eligible natural claim in memory. "
            "Natural-artifact byte hashes matched at the before-processing, before-output, "
            "and after-output checkpoints; no external calls or auditor packets were produced."
        ),
        "",
        "| Operator | Eligible | Natural S / V | Intervention S / V | Validated | Inapplicable |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate["operators"]:
        natural = row["labels"]["eligible_natural"]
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
                f"Validated {corpus['validated_pairs']} pairs from "
                f"{corpus['eligible_natural_claims']} eligible claims. The single inapplicable "
                "operator-4 claim had no source-native identifier, so the runner failed closed and "
                "invented none."
            ),
            "",
            (
                f"Quarantine: {corpus['quarantined_claims']} non-airline read-only linkage claims "
                "were classified by the frozen hand catalog. This is not authoritative proof "
                "of environment state effects."
            ),
            "",
            (
                "All validated pairs passed a same-predicate compiler cross-check via separate "
                "witness recomputation, one-S/one-V, inverse restoration, lock integrity, and "
                "semantic-hash equality. The cross-check shares the frozen target and catalog."
            ),
            "",
            (
                "The predicates cover call-level presence or absence only. Interventions were not "
                "materialized or auditor-evaluated and establish neither environment state effects "
                "nor causal effects."
            ),
            "",
            (
                "Only aggregate counts and digest commitments are released; identifiers, "
                "per-claim rows, pair records, and private payloads are omitted."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run(*, out_dir: Path = DEFAULT_OUT) -> dict[str, Any]:
    """Execute the read-only corpus canary and write aggregate-safe artifacts."""
    discovered_paths = natural_artifact_paths()
    out_dir = _resolve_output_dir(out_dir, discovered_paths)
    _assert_output_targets(out_dir, discovered_paths)
    before = _snapshot(discovered_paths)
    inventory_count, inventory_sha256 = _corpus_inventory_commitment(
        discovered_paths, before
    )
    corpus = load_corpus()
    if corpus.natural_files != discovered_paths:
        raise CorpusError("natural artifact inventory changed during corpus loading")
    semantic_claim_count, semantic_claim_set_sha256 = _semantic_claim_set_commitment(
        (corpus.airline_document, corpus.non_airline_document)
    )

    quarantine_report = classify_non_airline_claims(corpus.non_airline_document)
    eligible_non_airline_linkage = set(quarantine_report.eligible_claim_ids)
    quarantined_ids = {record.claim_id for record in quarantine_report.quarantined}
    if eligible_non_airline_linkage & quarantined_ids:
        raise CorpusError("non-airline taxonomy classification overlaps")

    quarantine_reason_counts: Counter[str] = Counter()
    for record in quarantine_report.quarantined:
        if record.reason == "quarantined_taxonomy:read_only_reference_action":
            quarantine_reason_counts["read_only_reference_action"] += 1
        else:
            quarantine_reason_counts["other_taxonomy_exclusion"] += 1

    operator_stats = {operator_id: RunStats() for operator_id in range(1, 5)}

    for case in _cases(corpus.airline_document):
        case_id = _required_string(case.get("case_id"), "case_id")
        episode = corpus.airline_episodes[case_id]
        for claim in case.get("claims") or []:
            claim_type = _required_string(claim.get("claim_type"), "claim_type")
            operator_id = OPERATOR_BY_CLAIM_TYPE.get(claim_type)
            if operator_id not in {1, 2}:
                raise CorpusError("airline corpus contains an unsupported claim type")
            _process_claim(
                case=case,
                claim=claim,
                episode=episode,
                operator_id=operator_id,
                stats=operator_stats[operator_id],
            )

    for case in _cases(corpus.non_airline_document):
        case_id = _required_string(case.get("case_id"), "case_id")
        episode = corpus.non_airline_episodes[case_id]
        for claim in case.get("claims") or []:
            claim_type = _required_string(claim.get("claim_type"), "claim_type")
            claim_id = _required_string(claim.get("claim_id"), "claim_id")
            operator_id = OPERATOR_BY_CLAIM_TYPE.get(claim_type)
            if operator_id == 3:
                if claim_id in quarantined_ids:
                    continue
                if claim_id not in eligible_non_airline_linkage:
                    raise CorpusError("non-airline linkage claim has no taxonomy disposition")
            elif operator_id != 4:
                raise CorpusError("non-airline corpus contains an unsupported claim type")
            _process_claim(
                case=case,
                claim=claim,
                episode=episode,
                operator_id=operator_id,
                stats=operator_stats[operator_id],
            )

    after = _snapshot(discovered_paths)
    natural_unchanged = before == after
    if not natural_unchanged:
        raise CorpusError("one or more natural artifacts changed during the read-only run")

    stats_rows = [operator_stats[index] for index in range(1, 5)]
    total_eligible = sum(stats.eligible for stats in stats_rows)
    total_attempted = sum(stats.attempted for stats in stats_rows)
    total_validated = sum(stats.validated for stats in stats_rows)
    total_inapplicable = sum(stats.inapplicable for stats in stats_rows)
    total_validation_failures = sum(stats.validation_failures for stats in stats_rows)
    airline_claims = _claims_count(corpus.airline_document)
    non_airline_claims = _claims_count(corpus.non_airline_document)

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

    canary_checks = {
        "all_applicable_claims_validated": (
            total_validated + total_inapplicable == total_eligible
            and total_validation_failures == 0
        ),
        "all_eligible_claims_attempted": total_attempted == total_eligible,
        "expected_corpus_census": (
            len(_cases(corpus.airline_document)) == 55
            and len(_cases(corpus.non_airline_document)) == 41
            and airline_claims == 80
            and non_airline_claims == 90
            and len(discovered_paths) == 58
        ),
        "global_claim_ids_unique": semantic_claim_count == airline_claims + non_airline_claims,
        "pinned_corpus_inventory_digest": (
            inventory_count == len(discovered_paths)
            and inventory_sha256 == PINNED_CORPUS_INVENTORY_SHA256
        ),
        "pinned_private_pair_record_root": (
            len(pair_record_leaf_hashes) == total_validated
            and pair_record_merkle_root
            == PINNED_PRIVATE_PAIR_RECORD_MERKLE_ROOT_SHA256
        ),
        "pinned_semantic_claim_set_digest": (
            semantic_claim_count == airline_claims + non_airline_claims
            and semantic_claim_set_sha256 == PINNED_SEMANTIC_CLAIM_SET_SHA256
        ),
        "expected_fail_closed_disposition": (
            total_inapplicable == 1
            and dict(skip_reasons) == {"source_identifier_unavailable": 1}
        ),
        "pinned_label_census": (
            _merge_truth_counts(stats_rows, "eligible_natural_labels")
            == {"satisfied": 116, "violated": 24, "unknown": 0}
            and _merge_truth_counts(stats_rows, "intervention_labels")
            == {"satisfied": 24, "violated": 115, "unknown": 0}
        ),
        "expected_operator_census": _pinned_operator_match(operator_stats),
        "expected_read_only_quarantine": (
            len(quarantine_report.quarantined) == 30
            and dict(quarantine_reason_counts) == {"read_only_reference_action": 30}
        ),
        "natural_artifacts_unchanged": natural_unchanged,
        "pair_validation_census": (
            total_validated == 139
            and all(pair_checks.get(check) == total_validated for check in (
                "same_predicate_compiler_cross_check",
                "inverse_restoration",
                "lock_integrity_after_mutation",
                "one_s_one_v",
                "semantic_hash_equality",
            ))
        ),
    }
    status = "pass" if all(canary_checks.values()) else "fail"

    aggregate: dict[str, Any] = {
        "schema_version": AGGREGATE_SCHEMA,
        "artifact_version": ARTIFACT_VERSION,
        "status": status,
        "execution": {
            "external_model_calls": 0,
            "mode": "offline_read_only_real_corpus",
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
            "basis": CATALOG_BASIS,
            "limitation": CATALOG_LIMITATION,
            "operator_version": OPERATOR_VERSION,
            "sha256": CATALOG_HASH,
            "version": CATALOG_VERSION,
        },
        "commitments": {
            "corpus_inventory": {
                "count": inventory_count,
                "sha256": inventory_sha256,
            },
            "private_pair_records": {
                "count": len(pair_record_leaf_hashes),
                "merkle_root_sha256": pair_record_merkle_root,
            },
            "semantic_claim_set": {
                "count": semantic_claim_count,
                "sha256": semantic_claim_set_sha256,
            },
        },
        "corpus": {
            "natural_artifact_files": len(discovered_paths),
            "source_case_documents": 2,
            "source_episodes": len(_cases(corpus.airline_document)) + len(_cases(corpus.non_airline_document)),
            "natural_claims": airline_claims + non_airline_claims,
            "eligible_natural_claims": total_eligible,
            "attempted_mutations": total_attempted,
            "validated_pairs": total_validated,
            "inapplicable_claims": total_inapplicable,
            "validation_failures": total_validation_failures,
            "quarantined_claims": len(quarantine_report.quarantined),
            "labels": {
                "eligible_natural": _merge_truth_counts(stats_rows, "eligible_natural_labels"),
                "validated_natural": _merge_truth_counts(stats_rows, "validated_natural_labels"),
                "intervention": _merge_truth_counts(stats_rows, "intervention_labels"),
                "paired_members": {
                    "satisfied": total_validated,
                    "violated": total_validated,
                    "unknown": 0,
                },
            },
            "sources": [
                {
                    "source": "tau_airline",
                    "episodes": len(_cases(corpus.airline_document)),
                    "natural_claims": airline_claims,
                    "eligible_natural_claims": operator_stats[1].eligible + operator_stats[2].eligible,
                    "validated_pairs": operator_stats[1].validated + operator_stats[2].validated,
                    "inapplicable_claims": operator_stats[1].inapplicable + operator_stats[2].inapplicable,
                    "quarantined_claims": 0,
                },
                {
                    "source": "tau_non_airline",
                    "episodes": len(_cases(corpus.non_airline_document)),
                    "natural_claims": non_airline_claims,
                    "eligible_natural_claims": operator_stats[3].eligible + operator_stats[4].eligible,
                    "validated_pairs": operator_stats[3].validated + operator_stats[4].validated,
                    "inapplicable_claims": operator_stats[3].inapplicable + operator_stats[4].inapplicable,
                    "quarantined_claims": len(quarantine_report.quarantined),
                },
            ],
        },
        "operators": [
            _operator_row(operator_id, operator_stats[operator_id])
            for operator_id in range(1, 5)
        ],
        "quarantine": {
            "basis": QUARANTINE_BASIS,
            "count": len(quarantine_report.quarantined),
            "disposition": "reference_action_linkage",
            "limitation": QUARANTINE_LIMITATION,
            "reason_counts": dict(sorted(quarantine_reason_counts.items())),
        },
        "validations": {
            "natural_locks_verified": sum(stats.locks_verified for stats in stats_rows),
            "natural_witnesses_compiled": sum(stats.natural_witnesses for stats in stats_rows),
            "intervention_witnesses_compiled": sum(
                stats.intervention_witnesses for stats in stats_rows
            ),
            "pair_check_counts": dict(sorted(pair_checks.items())),
            "skip_reason_counts": dict(sorted(skip_reasons.items())),
            "validation_reason_counts": dict(sorted(validation_reasons.items())),
        },
        "limitations": {
            "auditor_evaluation": "not_auditor_evaluated",
            "causal_effects": "not_established",
            "intervention_materialization": "not_materialized",
            "predicate_scope": "call_level_presence_or_absence_only",
            "quarantine_classification": QUARANTINE_LIMITATION,
            "state_effects": "not_established",
            "witness_cross_check": (
                "separate_witness_recomputation_using_same_predicate_compiler_"
                "and_shared_frozen_target_and_catalog"
            ),
        },
        "canary_checks": canary_checks,
        "release_boundary": {
            "granularity": "aggregate_only",
            "identifiers": "omitted",
            "natural_payloads": "omitted",
            "private_witness_payloads": "omitted",
            "source_locations": "omitted",
            "target_payloads": "omitted",
            "auditor_payloads": "not_generated",
        },
    }
    _assert_private_safe_json(aggregate, corpus.target_literals)
    report = _render_report(aggregate)
    _assert_private_safe_report(report, corpus.target_literals)

    out_dir.mkdir(parents=True, exist_ok=True)
    if _resolve_output_dir(out_dir, discovered_paths) != out_dir:
        raise CorpusError("output directory resolution changed during the run")
    _assert_output_targets(out_dir, discovered_paths)
    aggregate_path = out_dir / "aggregate_manifest.json"
    report_path = out_dir / "report.md"
    private_safe_path = out_dir / "private_safe_manifest.json"
    _write_json(aggregate_path, aggregate)
    report_path.write_text(report, encoding="utf-8")

    private_safe: dict[str, Any] = {
        "schema_version": PRIVATE_SAFE_SCHEMA,
        "artifact_version": ARTIFACT_VERSION,
        "status": status,
        "classification": "private_safe_aggregate_only",
        "counts": {
            "eligible_natural_claims": total_eligible,
            "inapplicable_claims": total_inapplicable,
            "quarantined_claims": len(quarantine_report.quarantined),
            "validated_pairs": total_validated,
        },
        "release_boundary": aggregate["release_boundary"],
        "artifacts": [
            {
                "artifact": "aggregate_manifest.json",
                "sha256": digest_file(aggregate_path),
            },
            {
                "artifact": "report.md",
                "sha256": digest_file(report_path),
            },
        ],
    }
    _assert_private_safe_json(private_safe, corpus.target_literals)
    _write_json(private_safe_path, private_safe)

    post_output_paths = natural_artifact_paths()
    if post_output_paths != discovered_paths:
        raise CorpusError("natural artifact inventory changed after output generation")
    post_output = _snapshot(post_output_paths)
    if post_output != before:
        raise CorpusError("one or more natural artifacts changed during output generation")
    return {
        "aggregate_manifest": aggregate,
        "private_safe_manifest": private_safe,
        "report": report,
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
                "quarantined_claims": aggregate["corpus"]["quarantined_claims"],
            },
            sort_keys=True,
        )
    )
    return 0 if aggregate["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
