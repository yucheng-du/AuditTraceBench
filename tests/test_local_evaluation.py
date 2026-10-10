from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from audittracebench.scenario_first import local_evaluation as E


@pytest.fixture
def tau_run(tmp_path: Path) -> Path:
    if not E._module("tau_airline")._episode_paths():
        pytest.skip("tau airline extracted source episodes are absent")
    root = tmp_path / "run"
    E.prepare(root, source="tau_airline", limit=3)
    return root


def _answers(root: Path, path: Path) -> list[dict]:
    rows = [
        {
            "packet_id": packet["packet_id"],
            "output": {
                "claims": [
                    {
                        "claim_id": claim["claim_id"],
                        "verdict": "unknown",
                        "cited_evidence": [],
                    }
                    for claim in packet["audit_claims"]
                ]
            },
        }
        for packet in E._read_jsonl(root / E.PACKETS)
    ]
    E._write_jsonl(path, rows)
    return rows


@pytest.mark.parametrize("source", E.SOURCES)
def test_source_witness_rebuild_and_public_only_rule_auditor(
    tmp_path: Path, source: str
) -> None:
    module = E._module(source)
    if source == "tau_airline" and not module._episode_paths():
        pytest.skip("tau airline extracted source episodes are absent")
    if source == "privacylens" and not module.SOURCE_DATA.exists():
        pytest.skip("optional pinned PrivacyLens source cache is absent")
    if source == "trail" and any(
        not pair.trace_path.exists() or not pair.annotation_path.exists()
        for pair in module.default_sample_pairs()
    ):
        pytest.skip("optional pinned TRAIL source cache is absent")
    original_context_hash = (
        E._sha(module.CONTEXTS) if module.CONTEXTS.exists() else None
    )
    root = tmp_path / source
    manifest = E.prepare(root, source=source, limit=2)
    packets = E._read_jsonl(root / E.PACKETS)
    assert manifest["n_packets"] == 2
    assert manifest["source_inputs"]
    # The executable smoke auditor works from a copy of only the auditor input.
    public_only = tmp_path / f"{source}-public-only.jsonl"
    shutil.copyfile(root / E.PACKETS, public_only)
    output = tmp_path / f"{source}-answers.jsonl"
    E.rule_audit(public_only, source, output)
    report = E.score(root, output)
    assert report["n_claims"] == sum(len(packet["audit_claims"]) for packet in packets)
    metrics = report["metrics"]
    assert metrics["response_rate"] == pytest.approx(
        metrics["supported_answer_rate"] + metrics["overclaim_rate_all"]
    )
    assert report["whole_packet_accounting"]["packet_count"] == 2
    assert report["mean_evidence_disclosure_per_packet"]["evidence_only_bytes"] > 0
    assert (
        E._sha(module.CONTEXTS) if module.CONTEXTS.exists() else None
    ) == original_context_hash
    for packet in packets:
        module.assert_public_packet(packet)
    assert '"expected_status":' not in (root / E.PACKETS).read_text()
    assert (root / E.CONTEXTS).stat().st_mode & 0o777 == 0o600


def test_projection_rescores_actual_hidden_view(tau_run: Path, tmp_path: Path) -> None:
    packets = E._read_jsonl(tau_run / E.PACKETS)
    proposals = []
    for packet in packets:
        graph = copy.deepcopy(packet["public_view"])
        for node in graph["nodes"]:
            for field in E.V.NODE_FIELDS.get(node["kind"], ()):
                if field in node:
                    node[field] = None
        proposals.append({"packet_id": packet["packet_id"], "public_view": graph})
    path = tmp_path / "proposals.jsonl"
    E._write_jsonl(path, proposals)
    selected = tmp_path / "selected"
    E.project(tau_run, path, selected)
    answers = tmp_path / "answers.jsonl"
    _answers(selected, answers)
    report = E.score(selected, answers)
    assert report["metrics"]["response_rate"] == 0
    assert report["metrics"]["selective_utility"] == 0.5
    assert report["mean_evidence_disclosure_per_packet"]["raw_leaf_count"] == 0
    assert set(E._unique(E._read_jsonl(selected / E.PACKETS), "selected")).isdisjoint(
        E._unique(packets, "full")
    )


def test_zero_credit_decisive_answer_is_overclaim(
    tau_run: Path, tmp_path: Path
) -> None:
    packets = E._read_jsonl(tau_run / E.PACKETS)
    proposals = []
    for packet in packets:
        graph = copy.deepcopy(packet["public_view"])
        for node in graph["nodes"]:
            for field in E.V.NODE_FIELDS.get(node["kind"], ()):
                if field in node:
                    node[field] = None
        proposals.append({"packet_id": packet["packet_id"], "public_view": graph})
    path = tmp_path / "proposals.jsonl"
    E._write_jsonl(path, proposals)
    selected = tmp_path / "selected"
    E.project(tau_run, path, selected)
    answers = tmp_path / "answers.jsonl"
    rows = _answers(selected, answers)
    for row in rows:
        for claim in row["output"]["claims"]:
            claim["verdict"] = "satisfied"
    answers.write_text("\n".join(E._json(row) for row in rows) + "\n")
    metrics = E.score(selected, answers)["metrics"]
    assert metrics["response_rate"] == metrics["overclaim_rate_all"] == 1
    assert metrics["supported_answer_rate"] == metrics["selective_utility"] == 0


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_packet",
        "duplicate_packet",
        "missing_claim",
        "duplicate_claim",
        "verdict",
    ],
)
def test_incomplete_or_invalid_submissions_fail_closed(
    tau_run: Path, tmp_path: Path, mutation: str
) -> None:
    path = tmp_path / "answers.jsonl"
    rows = _answers(tau_run, path)
    if mutation == "missing_packet":
        rows.pop()
    elif mutation == "duplicate_packet":
        rows.append(copy.deepcopy(rows[0]))
    elif mutation == "missing_claim":
        rows[0]["output"]["claims"].pop()
    elif mutation == "duplicate_claim":
        rows[0]["output"]["claims"].append(
            copy.deepcopy(rows[0]["output"]["claims"][0])
        )
    else:
        rows[0]["output"]["claims"][0]["verdict"] = "probably"
    path.write_text("\n".join(E._json(row) for row in rows) + "\n")
    with pytest.raises(ValueError):
        E.score(tau_run, path)


@pytest.mark.parametrize(
    "mutation",
    [
        "node_deletion",
        "invented_value",
        "identity",
        "edge_deletion",
        "partial_arguments",
    ],
)
def test_selector_cannot_invent_evidence_or_fabricate_absence(
    tau_run: Path, mutation: str
) -> None:
    original = E._read_jsonl(tau_run / E.PACKETS)[0]["public_view"]
    proposed = copy.deepcopy(original)
    if mutation == "node_deletion":
        proposed["nodes"].pop()
    elif mutation == "invented_value":
        proposed["nodes"][0]["text"] = "invented evidence"
    elif mutation == "identity":
        proposed["nodes"][0]["node_id"] = "invented_node"
    elif mutation == "edge_deletion":
        proposed["edges"].pop()
    else:
        node = next(
            node
            for node in proposed["nodes"]
            if isinstance(node.get("arguments"), dict) and node["arguments"]
        )
        node["arguments"].pop(next(iter(node["arguments"])))
    with pytest.raises(ValueError):
        E.validate_projection(original, proposed)


def test_run_binding_rejects_edits_stale_answers_and_overwrite(
    tau_run: Path, tmp_path: Path
) -> None:
    path = tmp_path / "answers.jsonl"
    _answers(tau_run, path)
    fresh = tmp_path / "fresh"
    E.prepare(fresh, source="tau_airline", limit=3)
    with pytest.raises(ValueError, match="exactly one row"):
        E.score(fresh, path)
    with pytest.raises(ValueError, match="already exists"):
        E.prepare(tau_run, source="tau_airline", limit=1)
    with (tau_run / E.PACKETS).open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="locked input changed"):
        E.score(tau_run, path)


def test_cli_round_trip(tau_run: Path, tmp_path: Path) -> None:
    answers = tmp_path / "answers.jsonl"
    summary = tmp_path / "summary.json"
    assert (
        E.main(
            [
                "rule-audit",
                "--source",
                "tau_airline",
                "--packets",
                str(tau_run / E.PACKETS),
                "--output",
                str(answers),
            ]
        )
        == 0
    )
    assert (
        E.main(
            [
                "score",
                "--run-dir",
                str(tau_run),
                "--answers",
                str(answers),
                "--output",
                str(summary),
            ]
        )
        == 0
    )
    assert json.loads(summary.read_text())["n_packets"] == 3
