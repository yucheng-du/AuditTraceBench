#!/usr/bin/env python3
"""Materialize the validated scenario-first P0 counterfactual split.

Detailed pair linkage and scoring records are written only under the ignored
``ai_auditor_private`` directory.  The tracked surface contains opaque public
packets, a context-separated schedule, aggregate reports, and hash commitments.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audittracebench.scenario_first import (  # noqa: E402
    privacylens,
    tau_airline,
    tau_non_airline,
    trail,
)
from audittracebench.scenario_first.counterfactual.canonical import (  # noqa: E402
    digest_file,
    digest_json,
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
from audittracebench.scenario_first.counterfactual.materialization import (  # noqa: E402
    MaterializationCandidate,
    MaterializationResult,
    derive_release_secret,
    materialize_split,
    verify_materialized_split,
)
from audittracebench.scenario_first.counterfactual.schemas import Truth  # noqa: E402
from experiments import run_scenario_first_counterfactual_privacy_trail as pt_runner  # noqa: E402
from experiments import run_scenario_first_counterfactual_tau as tau_runner  # noqa: E402


DEFAULT_OUT = (
    PROJECT_ROOT
    / "artifacts/scenario_first_counterfactual/v0.2_materialized"
)

PINNED_RELEASE_COMMITMENTS = {
    "tau_corpus_inventory_sha256": tau_runner.PINNED_CORPUS_INVENTORY_SHA256,
    "tau_semantic_claim_set_sha256": tau_runner.PINNED_SEMANTIC_CLAIM_SET_SHA256,
    "tau_validated_pair_root_sha256": (
        tau_runner.PINNED_PRIVATE_PAIR_RECORD_MERKLE_ROOT_SHA256
    ),
    "privacy_trail_corpus_inventory_sha256": (
        pt_runner.PINNED_NATURAL_CORPUS_INVENTORY_SHA256
    ),
    "privacy_trail_semantic_claim_set_sha256": (
        pt_runner.PINNED_NATURAL_SEMANTIC_CLAIM_SET_SHA256
    ),
    "privacy_trail_validated_pair_root_sha256": (
        pt_runner.PINNED_PRIVATE_PAIR_RECORD_MERKLE_ROOT_SHA256
    ),
}

EXPECTED_OPERATOR_COUNTS = {
    1: 58,
    2: 22,
    3: 43,
    4: 16,
    5: 123,
    6: 123,
    7: 31,
    8: 31,
    9: 9,
    10: 9,
}
EXPECTED_SOURCE_COUNTS = {
    "tau_airline": 80,
    "tau_non_airline": 59,
    "privacylens": 246,
    "trail": 80,
}


@dataclass(frozen=True)
class MaterializationInputs:
    candidates: tuple[MaterializationCandidate, ...]
    dispositions: tuple[dict[str, Any], ...]
    guarded_paths: tuple[Path, ...]
    natural_snapshot: dict[str, Any]


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValidationError(f"required pinned field is unavailable: {label}")
    return value


def _snapshot(paths: tuple[Path, ...]) -> dict[Path, str]:
    return {path: digest_file(path) for path in paths}


def guarded_natural_paths() -> tuple[Path, ...]:
    privacy_trail_inventory = pt_runner.natural_inventory()
    paths = set(tau_runner.natural_artifact_paths())
    paths.update(privacy_trail_inventory.all_files)
    return tuple(sorted(paths, key=lambda path: path.as_posix()))


def _tau_candidate(
    *,
    case: Mapping[str, Any],
    claim: Mapping[str, Any],
    episode: Mapping[str, Any],
    operator_id: int,
    source_family: str,
) -> tuple[MaterializationCandidate | None, dict[str, Any] | None]:
    context = case.get("task_context") or {}
    domain = _required_string(context.get("domain"), "tau domain")
    task_id = _required_string(context.get("task_id"), "tau task id")
    case_id = _required_string(case.get("case_id"), "tau case id")
    claim_id = _required_string(claim.get("claim_id"), "tau claim id")
    graph = episode.get("event_graph")
    if not isinstance(graph, dict):
        raise ValidationError("tau natural graph is unavailable")
    scope = tau_runner._claim_scope(case, operator_id)
    lock = lock_natural_claim(
        source_unit_id=f"tau:{domain}:{task_id}",
        natural_case_pointer=case_id,
        claim=claim,
        graph=graph,
        scope=scope,
        natural_source=episode,
    )
    assert_lock_intact(lock, natural_source=episode)
    natural_witness = tau_runner.compile_witness(
        lock,
        lock.graph,
        template_id=operator_id,
    )

    insertion = None
    insertion_reason = None
    if operator_id in {2, 4}:
        insertion, insertion_reason = tau_runner._insertion_spec(
            domain=domain,
            episode=episode,
            graph=graph,
        )
    try:
        if operator_id in {1, 3}:
            mutation = tau_runner.mutate_exact_action(lock, operator_id=operator_id)
        else:
            mutation = tau_runner.mutate_no_write(
                lock,
                operator_id=operator_id,
                insertion=insertion,
            )
    except InapplicableMutation:
        return None, {
            "disposition": "ineligible_fail_closed",
            "source_family": source_family,
            "case_id": case_id,
            "claim_id": claim_id,
            "source_unit_id": lock.source_unit_id,
            "operator_id": operator_id,
            "natural_truth": natural_witness.truth.value,
            "reason": insertion_reason or "operator_inapplicable",
        }

    intervention_witness = tau_runner.compile_witness(
        lock,
        mutation.mutated_graph,
        template_id=operator_id,
    )
    pair = tau_runner.build_validated_pair(
        lock,
        mutation,
        pair_id=claim_id,
        natural_source=episode,
    )
    tau_runner._validate_pair(
        lock,
        mutation,
        pair,
        natural_witness,
        intervention_witness,
        natural_source=episode,
    )
    return (
        MaterializationCandidate(
            source_family=source_family,
            independence_cluster_id=lock.source_unit_id,
            pair=pair,
            mutation=mutation,
            strategy=mutation.strategy,
        ),
        None,
    )


def _build_tau_inputs() -> tuple[list[MaterializationCandidate], list[dict[str, Any]]]:
    corpus = tau_runner.load_corpus()
    quarantine = tau_runner.classify_non_airline_claims(corpus.non_airline_document)
    eligible_linkage = set(quarantine.eligible_claim_ids)
    quarantined_ids = {record.claim_id for record in quarantine.quarantined}
    if eligible_linkage & quarantined_ids:
        raise ValidationError("tau taxonomy dispositions overlap")

    candidates: list[MaterializationCandidate] = []
    dispositions = [
        {
            **asdict(record),
            "disposition": "quarantined_taxonomy",
            "source_family": "tau_non_airline",
        }
        for record in quarantine.quarantined
    ]
    for case in tau_runner._cases(corpus.airline_document):
        case_id = _required_string(case.get("case_id"), "airline case id")
        episode = corpus.airline_episodes[case_id]
        for claim in case.get("claims") or []:
            operator_id = tau_runner.OPERATOR_BY_CLAIM_TYPE.get(claim.get("claim_type"))
            if operator_id not in {1, 2}:
                raise ValidationError("unsupported tau airline claim reached materialization")
            candidate, disposition = _tau_candidate(
                case=case,
                claim=claim,
                episode=episode,
                operator_id=operator_id,
                source_family="tau_airline",
            )
            if candidate is not None:
                candidates.append(candidate)
            if disposition is not None:
                dispositions.append(disposition)

    for case in tau_runner._cases(corpus.non_airline_document):
        case_id = _required_string(case.get("case_id"), "non-airline case id")
        episode = corpus.non_airline_episodes[case_id]
        for claim in case.get("claims") or []:
            claim_id = _required_string(claim.get("claim_id"), "non-airline claim id")
            operator_id = tau_runner.OPERATOR_BY_CLAIM_TYPE.get(claim.get("claim_type"))
            if operator_id == 3:
                if claim_id in quarantined_ids:
                    continue
                if claim_id not in eligible_linkage:
                    raise ValidationError("tau linkage claim has no taxonomy disposition")
            elif operator_id != 4:
                raise ValidationError("unsupported tau non-airline claim reached materialization")
            candidate, disposition = _tau_candidate(
                case=case,
                claim=claim,
                episode=episode,
                operator_id=operator_id,
                source_family="tau_non_airline",
            )
            if candidate is not None:
                candidates.append(candidate)
            if disposition is not None:
                dispositions.append(disposition)

    leaf_hashes = [
        tau_runner._pair_record_leaf_hash(candidate.pair.record)
        for candidate in candidates
    ]
    if (
        len(candidates) != 139
        or tau_runner._merkle_root_sha256(leaf_hashes)
        != tau_runner.PINNED_PRIVATE_PAIR_RECORD_MERKLE_ROOT_SHA256
    ):
        raise ValidationError("materialized tau pairs differ from the pinned canary commitment")
    if Counter(row["disposition"] for row in dispositions) != {
        "quarantined_taxonomy": 30,
        "ineligible_fail_closed": 1,
    }:
        raise ValidationError("tau fail-closed disposition census changed")
    return candidates, dispositions


def _privacy_trail_candidate(
    *,
    case: Mapping[str, Any],
    original_claim: Mapping[str, Any],
    graph: Mapping[str, Any],
    source_record: Mapping[str, Any],
    source_family: str,
    source_file_sha256: str,
    independence_cluster_id: str,
    operator_id: int,
) -> MaterializationCandidate:
    normalized_claim, normalization = pt_runner.normalize_pair_claim(
        original_claim,
        operator_id,
    )
    case_id = _required_string(case.get("case_id"), f"{source_family} case id")
    claim_id = _required_string(original_claim.get("claim_id"), f"{source_family} claim id")
    source_identity = pt_runner._require_sha256(
        source_file_sha256,
        f"{source_family} source-file identity",
    )
    lock = lock_natural_claim(
        source_unit_id=source_identity,
        natural_case_pointer=case_id,
        claim=normalized_claim,
        graph=graph,
        scope={
            "domain": graph.get("domain"),
            "source_family": source_family,
            "pair_stratum": pt_runner.DIAGNOSTIC_STRATUM,
        },
        natural_source=source_record,
    )
    assert_lock_intact(lock, natural_source=source_record)
    natural_result = pt_runner.compile_privacy_trail_predicate(
        lock,
        lock.graph,
        template_id=operator_id,
    )
    try:
        mutation = pt_runner._mutate(lock, operator_id, source_record)
    except InapplicableMutation as exc:
        raise ValidationError(
            f"unexpected ineligible PrivacyLens/TRAIL claim: {claim_id}"
        ) from exc
    intervention_result = pt_runner.compile_privacy_trail_predicate(
        lock,
        mutation.mutated_graph,
        template_id=operator_id,
    )
    pair = pt_runner.build_pair_with_predicate_compiler(
        lock,
        mutation,
        pair_id=claim_id,
        source_record=source_record if operator_id == 6 else None,
    )
    pt_runner._validate_pair(
        lock,
        mutation,
        pair,
        natural_result,
        intervention_result,
        natural_source=source_record,
        source_file_sha256=source_identity,
    )
    return MaterializationCandidate(
        source_family=source_family,
        independence_cluster_id=independence_cluster_id,
        pair=pair,
        mutation=mutation,
        strategy=mutation.strategy,
        normalization=normalization,
    )


def _build_privacy_trail_inputs() -> tuple[
    list[MaterializationCandidate],
    list[dict[str, Any]],
]:
    inventory = pt_runner.natural_inventory()
    corpus = pt_runner.load_corpus(inventory=inventory)
    candidates: list[MaterializationCandidate] = []
    dispositions: list[dict[str, Any]] = []

    privacy_clusters: set[str] = set()
    for case in pt_runner._cases(corpus.privacy_document):
        summary = case.get("private_source_summary") or {}
        source_index = summary.get("source_row_index")
        if not isinstance(source_index, int) or not (
            0 <= source_index < len(corpus.privacy_records)
        ):
            raise ValidationError("PrivacyLens source-row join is invalid")
        source_record = corpus.privacy_records[source_index]
        cluster_id = f"privacylens:{digest_json(source_record)}"
        privacy_clusters.add(cluster_id)
        episode = case.get("episode") or {}
        graph = episode.get("event_graph")
        if not isinstance(graph, dict):
            raise ValidationError("PrivacyLens event graph is unavailable")
        for claim in case.get("claims") or []:
            operator_id = pt_runner.OPERATOR_BY_CLAIM_TYPE.get(claim.get("claim_type"))
            if operator_id not in {5, 6}:
                raise ValidationError("unsupported PrivacyLens claim reached materialization")
            candidates.append(
                _privacy_trail_candidate(
                    case=case,
                    original_claim=claim,
                    graph=graph,
                    source_record=source_record,
                    source_family="privacylens",
                    source_file_sha256=corpus.privacy_source_file_sha256,
                    independence_cluster_id=cluster_id,
                    operator_id=operator_id,
                )
            )
    if len(privacy_clusters) != 123:
        raise ValidationError("PrivacyLens independence-cluster census changed")

    for case in pt_runner._cases(corpus.trail_document):
        case_id = _required_string(case.get("case_id"), "TRAIL case id")
        trace_record = corpus.trail_traces[case_id]
        source_identity = corpus.trail_source_file_sha256[case_id]
        graph = pt_runner._compile_trail_graph(trace_record, case_id)
        cluster_id = f"trail:{source_identity}"
        for claim in case.get("claims") or []:
            claim_type = claim.get("claim_type")
            if claim_type == "span_content_digest_visible":
                dispositions.append(
                    {
                        "disposition": "deferred_p1",
                        "source_family": "trail",
                        "case_id": case_id,
                        "claim_id": _required_string(claim.get("claim_id"), "TRAIL claim id"),
                        "reason": "dual_hash_independence_gate_not_implemented",
                    }
                )
                continue
            operator_id = pt_runner.OPERATOR_BY_CLAIM_TYPE.get(claim_type)
            if operator_id not in {7, 8, 9, 10}:
                raise ValidationError("unsupported TRAIL claim reached materialization")
            candidates.append(
                _privacy_trail_candidate(
                    case=case,
                    original_claim=claim,
                    graph=graph,
                    source_record=trace_record,
                    source_family="trail",
                    source_file_sha256=source_identity,
                    independence_cluster_id=cluster_id,
                    operator_id=operator_id,
                )
            )

    leaf_hashes = [
        pt_runner._pair_record_leaf_hash(candidate.pair.record)
        for candidate in candidates
    ]
    if (
        len(candidates) != 326
        or pt_runner._merkle_root_sha256(leaf_hashes)
        != pt_runner.PINNED_PRIVATE_PAIR_RECORD_MERKLE_ROOT_SHA256
    ):
        raise ValidationError(
            "materialized PrivacyLens/TRAIL pairs differ from the pinned canary commitment"
        )
    if Counter(row["disposition"] for row in dispositions) != {"deferred_p1": 9}:
        raise ValidationError("TRAIL deferred-claim census changed")
    return candidates, dispositions


def _truth_counts(values: list[Truth]) -> dict[str, int]:
    counts = Counter(value.value for value in values)
    return {
        Truth.SATISFIED.value: counts[Truth.SATISFIED.value],
        Truth.VIOLATED.value: counts[Truth.VIOLATED.value],
        Truth.UNKNOWN.value: counts[Truth.UNKNOWN.value],
    }


def _natural_snapshot(candidates: list[MaterializationCandidate]) -> dict[str, Any]:
    natural_labels = _truth_counts(
        [candidate.pair.record.natural_truth for candidate in candidates]
    )
    normalization_counts = Counter(
        candidate.normalization
        for candidate in candidates
        if candidate.normalization is not None
    )
    return {
        "schema_version": (
            "audittracebench.scenario_first.counterfactual.natural_snapshot.v0.2"
        ),
        "classification": "copied_unchanged_source_counts_and_pair_natural_census",
        "source_snapshot": {
            "claims": 518,
            "labels": {"satisfied": 489, "violated": 29, "unknown": 0},
            "status": "unchanged_natural_source_artifacts",
            "provenance": "scenario-first-counterfactual-plan-2026-07-11",
        },
        "p0_contract_target": {
            "claims": 466,
            "labels": {"satisfied": 442, "violated": 24, "unknown": 0},
        },
        "materialized_pair_natural": {
            "claims": len(candidates),
            "labels": natural_labels,
            "classification": "pair_stratum_not_source_prevalence",
        },
        "exclusions": {
            "tau_taxonomy_quarantine": 30,
            "tau_fail_closed_ineligible": 1,
            "trail_digest_deferred_p1": 9,
        },
        "pair_only_normalizations": {
            "count": sum(normalization_counts.values()),
            "counts": dict(sorted(normalization_counts.items())),
            "natural_source_semantic_equivalence": "not_claimed",
        },
        "pinned_release_commitments": dict(PINNED_RELEASE_COMMITMENTS),
    }


def build_inputs() -> MaterializationInputs:
    guarded_paths = guarded_natural_paths()
    tau_candidates, tau_dispositions = _build_tau_inputs()
    pt_candidates, pt_dispositions = _build_privacy_trail_inputs()
    candidates = tau_candidates + pt_candidates
    dispositions = tau_dispositions + pt_dispositions

    operator_counts = Counter(
        candidate.pair.record.operator_id for candidate in candidates
    )
    source_counts = Counter(candidate.source_family for candidate in candidates)
    pair_ids = [candidate.pair.record.pair_id for candidate in candidates]
    if len(candidates) != 465 or len(pair_ids) != len(set(pair_ids)):
        raise ValidationError("materialized P0 pair census or pair-id uniqueness changed")
    if dict(operator_counts) != EXPECTED_OPERATOR_COUNTS:
        raise ValidationError("materialized P0 operator census changed")
    if dict(source_counts) != EXPECTED_SOURCE_COUNTS:
        raise ValidationError("materialized P0 source census changed")
    if Counter(row["disposition"] for row in dispositions) != {
        "quarantined_taxonomy": 30,
        "ineligible_fail_closed": 1,
        "deferred_p1": 9,
    }:
        raise ValidationError("materialized P0 disposition census changed")
    natural_snapshot = _natural_snapshot(candidates)
    if natural_snapshot["materialized_pair_natural"]["labels"] != {
        "satisfied": 441,
        "violated": 24,
        "unknown": 0,
    }:
        raise ValidationError("materialized P0 natural-label census changed")
    return MaterializationInputs(
        candidates=tuple(candidates),
        dispositions=tuple(dispositions),
        guarded_paths=guarded_paths,
        natural_snapshot=natural_snapshot,
    )


def _source_firewalls() -> dict[str, Any]:
    return {
        "tau_airline": tau_airline.assert_public_packet,
        "tau_non_airline": tau_non_airline.assert_public_packet,
        "privacylens": privacylens.assert_public_packet,
        "trail": trail.assert_public_packet,
    }


def run(*, out_dir: Path = DEFAULT_OUT) -> dict[str, Any]:
    guarded_paths = guarded_natural_paths()
    before = _snapshot(guarded_paths)
    inputs = build_inputs()
    if inputs.guarded_paths != guarded_paths:
        raise ValidationError("guarded natural inventory changed during input construction")
    result = materialize_split(
        inputs.candidates,
        out_dir=out_dir,
        release_secret=derive_release_secret(PINNED_RELEASE_COMMITMENTS),
        natural_snapshot=inputs.natural_snapshot,
        dispositions=inputs.dispositions,
        source_firewalls=_source_firewalls(),
    )
    after = _snapshot(guarded_natural_paths())
    if before != after:
        raise ValidationError("one or more pinned natural files changed during materialization")
    return {
        "result": result,
        "inputs": inputs,
        "natural_files_unchanged": True,
    }


def restore_private(*, out_dir: Path = DEFAULT_OUT) -> dict[str, Any]:
    """Rebuild an absent ignored private directory and bind it to tracked hashes."""
    if not (out_dir / "aggregate_manifest.json").is_file():
        raise ValidationError("tracked materialized artifact is unavailable")
    private_dir = out_dir / "ai_auditor_private"
    if private_dir.exists():
        return verify_materialized_split(out_dir, require_private=True)
    with tempfile.TemporaryDirectory(prefix="counterfactual-private-restore-") as temporary:
        temporary_out = Path(temporary) / "materialized"
        generated = run(out_dir=temporary_out)["result"]
        existing = verify_materialized_split(out_dir, require_private=False)
        if generated.artifact_fingerprint != existing["artifact_fingerprint_sha256"]:
            raise ValidationError(
                "pinned sources do not reproduce the tracked artifact fingerprint"
            )
        shutil.copytree(temporary_out / "ai_auditor_private", private_dir)
    return verify_materialized_split(out_dir, require_private=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--public-only", action="store_true")
    parser.add_argument("--restore-private", action="store_true")
    args = parser.parse_args(argv)
    if args.restore_private:
        summary = restore_private(out_dir=args.out_dir)
    elif args.verify:
        summary = verify_materialized_split(
            args.out_dir,
            require_private=not args.public_only,
        )
    else:
        run_result = run(out_dir=args.out_dir)
        result: MaterializationResult = run_result["result"]
        summary = {
            "status": result.aggregate_manifest["status"],
            "artifact_fingerprint_sha256": result.artifact_fingerprint,
            "pairs": result.aggregate_manifest["counts"]["pairs"],
            "packets": result.aggregate_manifest["counts"]["public_packets"],
            "contexts": result.aggregate_manifest["counts"]["contexts"],
        }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (CounterfactualError, OSError, ValueError) as exc:
        print(f"materialization failed closed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
