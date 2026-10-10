"""Focused release gates for the materialized scenario-first P0 split."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audittracebench.scenario_first.counterfactual.errors import (
    FirewallError,
    ValidationError,
)
from audittracebench.scenario_first.counterfactual.firewall import assert_public_packet
from audittracebench.scenario_first.counterfactual.materialization import (
    derive_release_secret,
    materialize_split,
    validate_candidate,
    verify_materialized_split,
)
from audittracebench.scenario_first.counterfactual.patches import apply_patch
from audittracebench.scenario_first.counterfactual.schemas import Truth
from experiments import materialize_scenario_first_counterfactual_split as runner


OPAQUE_PACKET_FILE = re.compile(r"^pkt_[0-9a-f]{20}\.json$")
OPAQUE_CONTEXT = re.compile(r"^ctx_[0-9a-f]{20}$")
FORBIDDEN_HANDLE_CUE = re.compile(
    r"(?:^|[_\-.])(natural|counterfactual|intervention|pair|positive|negative|"
    r"operator|satisfied|violated)(?:$|[_\-.])",
    re.IGNORECASE,
)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.fixture(scope="module")
def materialized(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    if not runner.tau_runner.NON_AIRLINE_EPISODES.is_file():
        pytest.skip("pinned tau source episodes are unavailable")
    if not runner.pt_runner.PRIVACY_SOURCE_CACHE.is_file():
        pytest.skip("pinned PrivacyLens source rows are unavailable")
    out_dir = tmp_path_factory.mktemp("counterfactual-materialized") / "split"
    run_result = runner.run(out_dir=out_dir)
    return {"out_dir": out_dir, **run_result}


@pytest.fixture(scope="module")
def deterministic_copy(
    materialized: dict[str, Any],
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    inputs = materialized["inputs"]
    out_dir = tmp_path_factory.mktemp("counterfactual-deterministic-copy") / "split"
    materialize_split(
        inputs.candidates,
        out_dir=out_dir,
        release_secret=derive_release_secret(runner.PINNED_RELEASE_COMMITMENTS),
        natural_snapshot=inputs.natural_snapshot,
        dispositions=inputs.dispositions,
        source_firewalls=runner._source_firewalls(),
    )
    return out_dir


def test_exact_fail_closed_census_and_private_scoring_strata(
    materialized: dict[str, Any],
) -> None:
    out_dir = materialized["out_dir"]
    aggregate = _json(out_dir / "aggregate_manifest.json")
    scoring = _jsonl(out_dir / "ai_auditor_private/scoring.jsonl")
    dispositions = _jsonl(out_dir / "ai_auditor_private/dispositions.jsonl")

    assert aggregate["status"] == "pass"
    assert aggregate["counts"] == {
        "pairs": 465,
        "public_packets": 930,
        "dispositions": 40,
        "contexts": 59,
        "independence_clusters": 220,
    }
    assert aggregate["operator_pair_counts"] == {
        str(operator_id): count
        for operator_id, count in runner.EXPECTED_OPERATOR_COUNTS.items()
    }
    assert aggregate["labels"] == {
        "natural": {"satisfied": 441, "violated": 24, "unknown": 0},
        "intervention": {"satisfied": 24, "violated": 441, "unknown": 0},
        "paired": {"satisfied": 465, "violated": 465, "unknown": 0},
    }
    assert Counter(row["variant"] for row in scoring) == {
        "natural": 465,
        "intervention": 465,
    }
    assert Counter(row["truth"] for row in scoring) == {
        "satisfied": 465,
        "violated": 465,
    }
    assert Counter(row["disposition"] for row in dispositions) == {
        "quarantined_taxonomy": 30,
        "ineligible_fail_closed": 1,
        "deferred_p1": 9,
    }
    assert aggregate["ground_truth_status"].endswith("not_independent_ground_truth")


def test_label_flip_gate_uses_private_truth_instead_of_regenerating_it(
    materialized: dict[str, Any],
) -> None:
    out_dir = materialized["out_dir"]
    aggregate = _json(out_dir / "aggregate_manifest.json")
    scoring = _jsonl(out_dir / "ai_auditor_private/scoring.jsonl")
    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in scoring:
        by_pair[row["pair_id"]][row["variant"]] = row

    fixed_correct = 0
    swapped_correct = 0
    for members in by_pair.values():
        natural = members["natural"]
        intervention = members["intervention"]
        assert {natural["truth"], intervention["truth"]} == {
            Truth.SATISFIED.value,
            Truth.VIOLATED.value,
        }
        fixed_predictions = {
            "natural": natural["truth"],
            "intervention": intervention["truth"],
        }
        fixed_correct += int(fixed_predictions["natural"] == natural["truth"])
        fixed_correct += int(fixed_predictions["intervention"] == intervention["truth"])
        swapped_correct += int(fixed_predictions["natural"] == intervention["truth"])
        swapped_correct += int(fixed_predictions["intervention"] == natural["truth"])

    assert fixed_correct == aggregate["validations"]["label_flip_fixed_correct"] == 930
    assert swapped_correct == aggregate["validations"]["label_flip_swapped_correct"] == 0


def test_mutation_locality_inverse_and_semantic_freeze_are_rechecked(
    materialized: dict[str, Any],
) -> None:
    candidates = materialized["inputs"].candidates
    for candidate in candidates:
        validate_candidate(candidate)
        natural = candidate.pair.natural_member.graph
        intervention = candidate.pair.intervention_member.graph
        assert apply_patch(natural, candidate.mutation.patch) == intervention
        assert apply_patch(intervention, candidate.mutation.inverse_patch) == natural
        assert (
            candidate.pair.natural_member.semantic_claim_hash
            == candidate.pair.intervention_member.semantic_claim_hash
            == candidate.pair.record.semantic_claim_hash
        )

    first = candidates[0]
    tampered = replace(
        first,
        mutation=replace(first.mutation, inverse_patch=first.mutation.patch),
    )
    with pytest.raises(ValidationError, match="patch metadata disagrees|inverse patch"):
        validate_candidate(tampered)


def test_public_packets_are_focal_opaque_and_pass_every_source_firewall(
    materialized: dict[str, Any],
) -> None:
    out_dir = materialized["out_dir"]
    public_dir = out_dir / "ai_auditor_public"
    scoring = _jsonl(out_dir / "ai_auditor_private/scoring.jsonl")
    source_by_packet = {row["packet_id"]: row["source_family"] for row in scoring}
    firewalls = runner._source_firewalls()

    packet_paths = sorted((public_dir / "packets").glob("*.json"))
    assert len(packet_paths) == 930
    for path in packet_paths:
        assert OPAQUE_PACKET_FILE.fullmatch(path.name)
        assert FORBIDDEN_HANDLE_CUE.search(path.stem) is None
        packet = _json(path)
        assert len(packet["claims"]) == 1
        assert packet["view"] == "FullTrace"
        assert_public_packet(packet)
        firewalls[source_by_packet[packet["packet_id"]]](packet)

    leaked = _json(packet_paths[0])
    leaked["pair_id"] = "private-pair"
    with pytest.raises(FirewallError, match="private counterfactual key"):
        assert_public_packet(leaked)


def test_schedule_is_sibling_and_cluster_blind_and_control_plane_has_no_cues(
    materialized: dict[str, Any],
) -> None:
    out_dir = materialized["out_dir"]
    schedule = _json(out_dir / "ai_auditor_public/schedule.json")
    manifest = _json(out_dir / "ai_auditor_public/manifest.json")
    scoring = _jsonl(out_dir / "ai_auditor_private/scoring.jsonl")
    scoring_by_packet = {row["packet_id"]: row for row in scoring}

    seen: set[str] = set()
    for context in schedule["contexts"]:
        assert OPAQUE_CONTEXT.fullmatch(context["context_id"])
        assert FORBIDDEN_HANDLE_CUE.search(context["context_id"]) is None
        rows = [scoring_by_packet[Path(name).stem] for name in context["packet_files"]]
        assert len({row["pair_id"] for row in rows}) == len(rows)
        assert len({row["independence_cluster_id"] for row in rows}) == len(rows)
        for filename in context["packet_files"]:
            assert FORBIDDEN_HANDLE_CUE.search(filename) is None
            assert filename not in seen
            seen.add(filename)
    assert seen == {row["file"] for row in manifest["packet_files"]}
    assert all(
        aggregate_value <= 0.55
        for key, aggregate_value in _json(out_dir / "aggregate_manifest.json")[
            "validations"
        ].items()
        if key.endswith("_auc")
    )


def test_private_material_is_ignored_and_only_aggregate_commitments_cross_boundary(
    materialized: dict[str, Any],
) -> None:
    out_dir = materialized["out_dir"]
    aggregate = _json(out_dir / "aggregate_manifest.json")
    public_blob = b"".join(
        path.read_bytes()
        for path in sorted((out_dir / "ai_auditor_public").rglob("*"))
        if path.is_file()
    )
    pair_rows = _jsonl(out_dir / "ai_auditor_private/pairs.jsonl")

    assert "**/ai_auditor_private/" in (
        Path(runner.PROJECT_ROOT) / ".gitignore"
    ).read_text(encoding="utf-8")
    assert not any(
        str(path).startswith("ai_auditor_private/") for path in aggregate["files"]
    )
    assert set(aggregate["private_commitments"]) == {
        "pair_records",
        "witness_records",
        "scoring_records",
        "disposition_records",
    }
    for row in pair_rows:
        assert row["pair_id"].encode() not in public_blob
        assert row["semantic_claim_hash"].encode() not in public_blob
        assert row["source_unit_id"].encode() not in public_blob


def test_same_pinned_inputs_and_release_derivation_are_byte_deterministic(
    materialized: dict[str, Any],
    deterministic_copy: Path,
) -> None:
    assert derive_release_secret(runner.PINNED_RELEASE_COMMITMENTS) == derive_release_secret(
        copy.deepcopy(runner.PINNED_RELEASE_COMMITMENTS)
    )
    assert _tree_hashes(materialized["out_dir"]) == _tree_hashes(deterministic_copy)


def test_ignored_private_contexts_restore_from_pinned_sources(
    materialized: dict[str, Any],
    tmp_path: Path,
) -> None:
    tracked_only = tmp_path / "tracked-only"
    shutil.copytree(
        materialized["out_dir"],
        tracked_only,
        ignore=shutil.ignore_patterns("ai_auditor_private"),
    )
    assert not (tracked_only / "ai_auditor_private").exists()
    restored = runner.restore_private(out_dir=tracked_only)
    assert restored["private_verified"] is True
    assert _tree_hashes(tracked_only / "ai_auditor_private") == _tree_hashes(
        materialized["out_dir"] / "ai_auditor_private"
    )


def test_manifest_integrity_detects_packet_tampering_and_supports_public_only_verify(
    materialized: dict[str, Any],
) -> None:
    out_dir = materialized["out_dir"]
    assert verify_materialized_split(out_dir)["status"] == "pass"
    assert verify_materialized_split(out_dir, require_private=False)["private_verified"] is False

    packet_path = next((out_dir / "ai_auditor_public/packets").glob("*.json"))
    original = packet_path.read_bytes()
    try:
        packet_path.write_bytes(original + b" ")
        with pytest.raises(ValidationError, match="public packet hash mismatch"):
            verify_materialized_split(out_dir)
    finally:
        packet_path.write_bytes(original)
    assert verify_materialized_split(out_dir)["status"] == "pass"
