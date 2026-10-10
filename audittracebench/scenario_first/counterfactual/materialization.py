"""Deterministic, context-separated release materialization for validated pairs.

This module does not construct mutations or compile truth.  It accepts only
``ValidatedPair`` objects produced by the source-specific validation paths and
turns them into physically separated public auditor packets and private scoring
artifacts.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .canonical import canonical_equal, canonical_json, digest_file, digest_json
from .errors import FirewallError, ValidationError
from .firewall import (
    FORBIDDEN_PUBLIC_KEYS,
    assert_public_packet,
    build_focal_packet,
    opaque_packet_id,
)
from .patches import apply_patch, validate_patch
from .schemas import MutationResult, PairMember, Truth, ValidatedPair


ARTIFACT_VERSION = "v0.2_materialized"
PUBLIC_PACKET_SCHEMA = "audittracebench.scenario_first.opaque_split.packet.v0.2"
PUBLIC_MANIFEST_SCHEMA = "audittracebench.scenario_first.opaque_split.manifest.v0.2"
PUBLIC_SCHEDULE_SCHEMA = "audittracebench.scenario_first.opaque_split.schedule.v0.2"
PRIVATE_MANIFEST_SCHEMA = (
    "audittracebench.scenario_first.counterfactual.private_manifest.v0.2"
)
AGGREGATE_MANIFEST_SCHEMA = (
    "audittracebench.scenario_first.counterfactual.aggregate_manifest.v0.2"
)

OPAQUE_CLAIM_RE = re.compile(r"^clm_[0-9a-f]{20}$")
OPAQUE_TRACE_RE = re.compile(r"^trc_[0-9a-f]{20}$")
OPAQUE_TASK_RE = re.compile(r"^tsk_[0-9a-f]{20}$")
OPAQUE_NODE_RE = re.compile(r"^evt_[0-9a-f]{20}$")
OPAQUE_CONTEXT_RE = re.compile(r"^ctx_[0-9a-f]{20}$")
PACKET_FILE_RE = re.compile(r"^packets/pkt_[0-9a-f]{20}\.json$")

_PRIVATE_CONTROL_KEYS = frozenset(
    {
        "allowed_paths",
        "answerability_by_view",
        "cluster_id",
        "expected",
        "ground_truth",
        "intervention_truth",
        "inverse_patch",
        "label",
        "natural_case_pointer",
        "natural_source_hash",
        "natural_truth",
        "operator_id",
        "operator_version",
        "pair_id",
        "patch",
        "semantic_claim_hash",
        "source_unit_id",
        "strategy",
        "truth",
        "variant",
        "witness",
    }
)


@dataclass(frozen=True)
class MaterializationCandidate:
    """A validated pair plus private release metadata.

    ``independence_cluster_id`` can be finer grained than the source identity
    committed by an older canary.  It is used only by the private scorer and
    scheduler and never enters a public packet.
    """

    source_family: str
    independence_cluster_id: str
    pair: ValidatedPair
    mutation: MutationResult
    strategy: str
    normalization: str | None = None


@dataclass(frozen=True)
class MaterializationResult:
    out_dir: Path
    public_manifest: dict[str, Any]
    aggregate_manifest: dict[str, Any]
    private_manifest: dict[str, Any]
    artifact_fingerprint: str


@dataclass(frozen=True)
class _MemberRelease:
    candidate: MaterializationCandidate
    variant: str
    truth: Truth
    member: PairMember
    private_key: str
    packet_id: str

    @property
    def pair_id(self) -> str:
        return self.candidate.pair.record.pair_id

    @property
    def cluster_id(self) -> str:
        return self.candidate.independence_cluster_id


def derive_release_secret(pinned_commitments: Mapping[str, Any]) -> bytes:
    """Derive the reproducible release key from reviewed, pinned commitments."""
    if not pinned_commitments:
        raise ValidationError("pinned release commitments are required")
    payload = {
        "domain": "audittracebench-scenario-first-materialized-v0.2",
        "pinned_commitments": dict(pinned_commitments),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).digest()


def _opaque_handle(secret: bytes, prefix: str, private_key: str) -> str:
    if not secret or not private_key:
        raise ValidationError("opaque handles require a release secret and private key")
    digest = hmac.new(
        secret,
        f"{prefix}\x00{private_key}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:20]
    return f"{prefix}_{digest}"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(value) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(canonical_json(dict(row)) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValidationError(f"JSONL row in {path} is not an object")
            rows.append(value)
    return rows


def _assert_output_is_new(out_dir: Path) -> None:
    if out_dir.exists():
        if not out_dir.is_dir():
            raise ValidationError("materialization output path is not a directory")
        if any(out_dir.iterdir()):
            raise ValidationError("materialization output directory must be empty")


def validate_candidate(candidate: MaterializationCandidate) -> None:
    """Recheck release-critical gates without recompiling source-specific truth."""
    pair = candidate.pair
    record = pair.record
    mutation = candidate.mutation
    if not candidate.source_family or not candidate.independence_cluster_id:
        raise ValidationError("candidate source and independence cluster are required")
    if not candidate.strategy:
        raise ValidationError("candidate mutation strategy is required")
    if record.pair_id == "":
        raise ValidationError("private pair id is required")
    if (
        mutation.operator_id != record.operator_id
        or mutation.operator_version != record.operator_version
    ):
        raise ValidationError("materialization candidate operator metadata disagrees")
    if mutation.patch != record.patch or mutation.inverse_patch != record.inverse_patch:
        raise ValidationError("materialization candidate patch metadata disagrees")
    if tuple(record.allowed_paths) != mutation.patch.allowed_paths:
        raise ValidationError("private pair allowlist differs from its patch")
    validate_patch(mutation.patch)
    if mutation.natural_graph_hash != digest_json(pair.natural_member.graph):
        raise ValidationError("mutation is not bound to the materialized natural graph")
    if not canonical_equal(
        apply_patch(pair.natural_member.graph, mutation.patch),
        pair.intervention_member.graph,
    ):
        raise ValidationError("declarative patch does not produce the intervention member")
    if not canonical_equal(
        apply_patch(pair.intervention_member.graph, mutation.inverse_patch),
        pair.natural_member.graph,
    ):
        raise ValidationError("inverse patch does not restore the natural member")
    semantic_hashes = {
        record.semantic_claim_hash,
        pair.natural_member.semantic_claim_hash,
        pair.intervention_member.semantic_claim_hash,
        digest_json(pair.natural_member.semantic_claim),
        digest_json(pair.intervention_member.semantic_claim),
    }
    if len(semantic_hashes) != 1:
        raise ValidationError("pair members do not share one frozen semantic claim")
    if not canonical_equal(
        pair.natural_member.semantic_claim,
        pair.intervention_member.semantic_claim,
    ):
        raise ValidationError("natural and intervention semantic claims differ")
    if pair.natural_member.source_unit_id != pair.intervention_member.source_unit_id:
        raise ValidationError("pair members left their private source unit")
    if pair.natural_member.source_unit_id != record.source_unit_id:
        raise ValidationError("pair record source unit disagrees with its members")
    truths = {
        pair.natural_witness.truth,
        pair.intervention_witness.truth,
        record.natural_truth,
        record.intervention_truth,
    }
    if truths != {Truth.SATISFIED, Truth.VIOLATED}:
        raise ValidationError(
            "candidate does not contain exactly one satisfied and one violated truth"
        )
    if pair.natural_witness.truth is not record.natural_truth:
        raise ValidationError("natural private truth disagrees with its witness")
    if pair.intervention_witness.truth is not record.intervention_truth:
        raise ValidationError("intervention private truth disagrees with its witness")
    full_trace = record.answerability_by_view.get("FullTrace")
    if full_trace is None or not full_trace.natural or not full_trace.intervention:
        raise ValidationError("materialized FullTrace pair must be answerable for both members")


def _cue_auc(scores: Sequence[int], binary_labels: Sequence[int]) -> float:
    if len(scores) != len(binary_labels) or not scores:
        raise ValidationError("cue AUC inputs are empty or misaligned")
    positives = [score for score, label in zip(scores, binary_labels, strict=True) if label]
    negatives = [score for score, label in zip(scores, binary_labels, strict=True) if not label]
    if not positives or not negatives:
        raise ValidationError("cue AUC requires both binary classes")
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    auc = wins / (len(positives) * len(negatives))
    return max(auc, 1.0 - auc)


def _release_cue_auc(releases: Sequence[_MemberRelease], scores: Sequence[int]) -> dict[str, float]:
    variants = [1 if release.variant == "intervention" else 0 for release in releases]
    truths = [1 if release.truth is Truth.VIOLATED else 0 for release in releases]
    return {
        "private_variant_auc": _cue_auc(scores, variants),
        "private_truth_auc": _cue_auc(scores, truths),
    }


def _member_specs(candidate: MaterializationCandidate) -> tuple[tuple[str, Truth, PairMember], ...]:
    pair = candidate.pair
    return (
        ("natural", pair.record.natural_truth, pair.natural_member),
        ("intervention", pair.record.intervention_truth, pair.intervention_member),
    )


def _make_releases(
    candidates: Sequence[MaterializationCandidate],
    secret: bytes,
) -> tuple[list[_MemberRelease], int, dict[str, float]]:
    for nonce in range(10_000):
        releases: list[_MemberRelease] = []
        packet_ids: set[str] = set()
        for candidate in candidates:
            for variant, truth, member in _member_specs(candidate):
                private_key = (
                    f"{candidate.pair.record.pair_id}\x00{variant}\x00"
                    f"{candidate.pair.record.semantic_claim_hash}"
                )
                packet_id = opaque_packet_id(secret, f"{nonce}\x00{private_key}")
                if packet_id in packet_ids:
                    break
                packet_ids.add(packet_id)
                releases.append(
                    _MemberRelease(
                        candidate=candidate,
                        variant=variant,
                        truth=truth,
                        member=member,
                        private_key=private_key,
                        packet_id=packet_id,
                    )
                )
            else:
                continue
            break
        if len(releases) != len(candidates) * 2:
            continue
        id_scores = [
            int(release.packet_id.removeprefix("pkt_"), 16) for release in releases
        ]
        cue = _release_cue_auc(releases, id_scores)
        if max(cue.values()) <= 0.55:
            return releases, nonce, cue
    raise ValidationError("could not derive collision-free, cue-balanced opaque packet ids")


def _pseudonymize_graph(
    graph: Mapping[str, Any],
    secret: bytes,
    private_key: str,
) -> dict[str, Any]:
    result = copy.deepcopy(dict(graph))
    if "trace_id" in result:
        result["trace_id"] = _opaque_handle(secret, "trc", private_key)
    if "task_id" in result:
        result["task_id"] = _opaque_handle(secret, "tsk", private_key)

    nodes = result.get("nodes")
    edges = result.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValidationError("public event graph must contain node and edge lists")
    node_ids: dict[str, str] = {}
    tool_ids: dict[str, str] = {}
    for node in nodes:
        if not isinstance(node, dict) or not isinstance(node.get("node_id"), str):
            raise ValidationError("public event graph node lacks a string id")
        old_node_id = node["node_id"]
        if old_node_id in node_ids:
            raise ValidationError("public event graph contains duplicate node ids")
        node_ids[old_node_id] = _opaque_handle(
            secret, "evt", f"{private_key}\x00node\x00{old_node_id}"
        )
        tool_id = node.get("tool_id")
        if isinstance(tool_id, str) and tool_id:
            tool_ids.setdefault(
                tool_id,
                _opaque_handle(secret, "tol", f"{private_key}\x00tool\x00{tool_id}"),
            )
        bound_id = node.get("binds_tool_id")
        if isinstance(bound_id, str) and bound_id:
            tool_ids.setdefault(
                bound_id,
                _opaque_handle(secret, "tol", f"{private_key}\x00tool\x00{bound_id}"),
            )
    for node in nodes:
        node["node_id"] = node_ids[str(node["node_id"])]
        for payload_field in ("arguments", "output", "error", "text"):
            if payload_field in node:
                node[payload_field] = _escape_payload_key_collisions(
                    node[payload_field]
                )
        if isinstance(node.get("tool_id"), str) and node["tool_id"]:
            node["tool_id"] = tool_ids[node["tool_id"]]
        if isinstance(node.get("binds_tool_id"), str) and node["binds_tool_id"]:
            node["binds_tool_id"] = tool_ids[node["binds_tool_id"]]
    for edge in edges:
        if (
            not isinstance(edge, dict)
            or edge.get("src") not in node_ids
            or edge.get("dst") not in node_ids
        ):
            raise ValidationError("public event graph contains a dangling edge")
        edge["src"] = node_ids[str(edge["src"])]
        edge["dst"] = node_ids[str(edge["dst"])]
    return result


def _escape_payload_key_collisions(value: Any) -> Any:
    if isinstance(value, dict):
        escaped: dict[str, Any] = {}
        for raw_key, child in value.items():
            key = str(raw_key)
            public_key = (
                f"payload_{key.lstrip('_')}"
                if key in FORBIDDEN_PUBLIC_KEYS or key.startswith("_")
                else key
            )
            if public_key in escaped:
                raise FirewallError("payload key escaping produced a collision")
            escaped[public_key] = _escape_payload_key_collisions(child)
        return escaped
    if isinstance(value, list):
        return [_escape_payload_key_collisions(child) for child in value]
    return value


def build_opaque_focal_packet(release: _MemberRelease, secret: bytes) -> dict[str, Any]:
    claim_id = _opaque_handle(secret, "clm", release.private_key)
    graph = _pseudonymize_graph(release.member.graph, secret, release.private_key)
    public_semantic = copy.deepcopy(release.member.semantic_claim)
    public_target = public_semantic.get("public_target")
    if isinstance(public_target, dict):
        # The packet itself defines the visible boundary; the frozen scope stays
        # in the private semantic lock and must not cross the firewall.
        public_target.pop("scope", None)
    public_member = replace(
        release.member,
        claim_id=claim_id,
        semantic_claim=public_semantic,
        graph=graph,
    )
    packet = build_focal_packet(packet_id=release.packet_id, member=public_member)
    packet["schema_version"] = PUBLIC_PACKET_SCHEMA
    packet["view"] = "FullTrace"
    assert_public_packet(packet)
    _assert_opaque_packet_handles(packet)
    return packet


def _assert_opaque_packet_handles(packet: Mapping[str, Any]) -> None:
    claims = packet.get("claims")
    if not isinstance(claims, list) or len(claims) != 1:
        raise FirewallError("public packet is not focal-claim only")
    if not OPAQUE_CLAIM_RE.fullmatch(str(claims[0].get("claim_id") or "")):
        raise FirewallError("public claim id is not opaque")
    graph = packet.get("event_graph")
    if not isinstance(graph, Mapping):
        raise FirewallError("public packet event graph is unavailable")
    if "trace_id" in graph and not OPAQUE_TRACE_RE.fullmatch(str(graph["trace_id"])):
        raise FirewallError("public trace handle is not opaque")
    if "task_id" in graph and not OPAQUE_TASK_RE.fullmatch(str(graph["task_id"])):
        raise FirewallError("public task handle is not opaque")
    node_ids = {
        str(node.get("node_id"))
        for node in graph.get("nodes") or []
        if isinstance(node, Mapping)
    }
    if not node_ids or any(
        not OPAQUE_NODE_RE.fullmatch(node_id) for node_id in node_ids
    ):
        raise FirewallError("public graph node handles are not opaque")
    for edge in graph.get("edges") or []:
        if (
            not isinstance(edge, Mapping)
            or edge.get("src") not in node_ids
            or edge.get("dst") not in node_ids
        ):
            raise FirewallError("public graph edge does not use opaque node handles")


def _walk_public_control(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key) in _PRIVATE_CONTROL_KEYS:
                raise FirewallError(f"private key leaked into public control plane: {key}")
            _walk_public_control(child)
    elif isinstance(value, list):
        for child in value:
            _walk_public_control(child)


def _schedule_once(
    releases: Sequence[_MemberRelease],
    secret: bytes,
    *,
    max_context_size: int,
    nonce: int,
) -> list[dict[str, Any]]:
    if max_context_size < 1:
        raise ValidationError("maximum context size must be positive")
    ranked = sorted(
        releases,
        key=lambda release: hmac.new(
            secret,
            f"schedule\x00{nonce}\x00{release.private_key}".encode("utf-8"),
            hashlib.sha256,
        ).digest(),
    )
    initial_count = max(1, math.ceil(len(ranked) / max_context_size))
    contexts: list[dict[str, Any]] = [
        {"packets": [], "pairs": set(), "clusters": set()} for _ in range(initial_count)
    ]
    for release in ranked:
        choices = [
            (index, context)
            for index, context in enumerate(contexts)
            if len(context["packets"]) < max_context_size
            and release.pair_id not in context["pairs"]
            and release.cluster_id not in context["clusters"]
        ]
        if not choices:
            contexts.append({"packets": [], "pairs": set(), "clusters": set()})
            choices = [(len(contexts) - 1, contexts[-1])]
        index, selected = min(
            choices,
            key=lambda item: (
                len(item[1]["packets"]),
                hmac.new(
                    secret,
                    f"assign\x00{nonce}\x00{release.private_key}\x00{item[0]}".encode("utf-8"),
                    hashlib.sha256,
                ).digest(),
            ),
        )
        selected["packets"].append(release)
        selected["pairs"].add(release.pair_id)
        selected["clusters"].add(release.cluster_id)

    public_contexts: list[dict[str, Any]] = []
    for index, context in enumerate(contexts):
        if not context["packets"]:
            continue
        context_id = _opaque_handle(secret, "ctx", f"{nonce}\x00{index}")
        packet_files = sorted(
            f"packets/{release.packet_id}.json" for release in context["packets"]
        )
        public_contexts.append(
            {"context_id": context_id, "packet_files": packet_files}
        )
    return sorted(public_contexts, key=lambda row: row["context_id"])


def _make_schedule(
    releases: Sequence[_MemberRelease],
    secret: bytes,
    *,
    max_context_size: int,
) -> tuple[dict[str, Any], int, dict[str, float]]:
    by_packet = {release.packet_id: release for release in releases}
    for nonce in range(10_000):
        contexts = _schedule_once(
            releases,
            secret,
            max_context_size=max_context_size,
            nonce=nonce,
        )
        ordered = [
            by_packet[Path(filename).stem]
            for context in contexts
            for filename in context["packet_files"]
        ]
        scores = list(range(len(ordered)))
        cue = _release_cue_auc(ordered, scores)
        if max(cue.values()) <= 0.55:
            schedule = {
                "schema_version": PUBLIC_SCHEDULE_SCHEMA,
                "context_count": len(contexts),
                "max_context_size": max_context_size,
                "packet_count": len(releases),
                "contexts": contexts,
            }
            _walk_public_control(schedule)
            return schedule, nonce, cue
    raise ValidationError("could not derive a cue-balanced context-separated schedule")


def _pair_private_row(
    candidate: MaterializationCandidate,
    packet_ids: Mapping[str, str],
) -> dict[str, Any]:
    record = candidate.pair.record
    return {
        "pair_id": record.pair_id,
        "source_family": candidate.source_family,
        "source_unit_id": record.source_unit_id,
        "independence_cluster_id": candidate.independence_cluster_id,
        "natural_case_pointer": record.natural_case_pointer,
        "template_id": record.template_id,
        "semantic_claim_hash": record.semantic_claim_hash,
        "natural_source_hash": record.natural_source_hash,
        "operator_id": record.operator_id,
        "operator_version": record.operator_version,
        "strategy": candidate.strategy,
        "normalization": candidate.normalization,
        "patch": record.patch.to_dict(),
        "allowed_paths": list(record.allowed_paths),
        "inverse_patch": record.inverse_patch.to_dict(),
        "natural_truth": record.natural_truth.value,
        "intervention_truth": record.intervention_truth.value,
        "answerability_by_view": {
            view: asdict(bits) | {"pair": bits.pair}
            for view, bits in sorted(record.answerability_by_view.items())
        },
        "packet_ids": dict(packet_ids),
    }


def _witness_private_row(candidate: MaterializationCandidate) -> dict[str, Any]:
    pair = candidate.pair
    natural = asdict(pair.natural_witness)
    intervention = asdict(pair.intervention_witness)
    natural["truth"] = pair.natural_witness.truth.value
    intervention["truth"] = pair.intervention_witness.truth.value
    return {
        "pair_id": pair.record.pair_id,
        "ground_truth_status": "checker_compiled_cross_check_not_independent_ground_truth",
        "natural": natural,
        "intervention": intervention,
    }


def _truth_counts(values: Iterable[Truth]) -> dict[str, int]:
    counts = Counter(value.value for value in values)
    return {
        Truth.SATISFIED.value: counts[Truth.SATISFIED.value],
        Truth.VIOLATED.value: counts[Truth.VIOLATED.value],
        Truth.UNKNOWN.value: counts[Truth.UNKNOWN.value],
    }


def _derived_reports(
    candidates: Sequence[MaterializationCandidate],
) -> tuple[dict[str, Any], dict[str, Any]]:
    source_rows: list[dict[str, Any]] = []
    for source in sorted({candidate.source_family for candidate in candidates}):
        selected = [
            candidate for candidate in candidates if candidate.source_family == source
        ]
        source_rows.append(
            {
                "source": source,
                "pairs": len(selected),
                "natural": _truth_counts(
                    candidate.pair.record.natural_truth for candidate in selected
                ),
                "intervention": _truth_counts(
                    candidate.pair.record.intervention_truth for candidate in selected
                ),
                "independence_clusters": len(
                    {candidate.independence_cluster_id for candidate in selected}
                ),
            }
        )
    intervention = {
        "schema_version": "audittracebench.scenario_first.counterfactual.intervention.v0.2",
        "classification": "synthetic_graph_edit_intervention_stratum",
        "pairs": len(candidates),
        "labels": _truth_counts(
            candidate.pair.record.intervention_truth for candidate in candidates
        ),
        "sources": source_rows,
        "auditor_evaluations": 0,
    }
    paired = {
        "schema_version": "audittracebench.scenario_first.counterfactual.paired.v0.2",
        "classification": "balanced_paired_diagnostic_not_natural_prevalence",
        "pairs": len(candidates),
        "members": len(candidates) * 2,
        "labels": _truth_counts(
            truth
            for candidate in candidates
            for truth in (
                candidate.pair.record.natural_truth,
                candidate.pair.record.intervention_truth,
            )
        ),
        "all_pairs_one_s_one_v": True,
        "auditor_evaluations": 0,
    }
    return intervention, paired


def _render_report(
    *,
    candidates: Sequence[MaterializationCandidate],
    natural_snapshot: Mapping[str, Any],
    intervention: Mapping[str, Any],
    paired: Mapping[str, Any],
    schedule: Mapping[str, Any],
) -> str:
    natural_labels = natural_snapshot["materialized_pair_natural"]["labels"]
    intervention_labels = intervention["labels"]
    paired_labels = paired["labels"]
    return "\n".join(
        (
            "# Scenario-First Counterfactual Materialized Split",
            "",
            f"Artifact: `{ARTIFACT_VERSION}`",
            "",
            "## Census",
            "",
            "| Stratum | Instances | Satisfied | Violated | Unknown |",
            "|---|---:|---:|---:|---:|",
            (
                f"| Pair-natural | {len(candidates)} | {natural_labels['satisfied']} | "
                f"{natural_labels['violated']} | {natural_labels['unknown']} |"
            ),
            (
                f"| Intervention | {len(candidates)} | {intervention_labels['satisfied']} | "
                f"{intervention_labels['violated']} | {intervention_labels['unknown']} |"
            ),
            (
                f"| Paired members | {len(candidates) * 2} | {paired_labels['satisfied']} | "
                f"{paired_labels['violated']} | {paired_labels['unknown']} |"
            ),
            "",
            "## Release Boundary",
            "",
            (
                f"The public release contains {len(candidates) * 2} opaque, focal-claim FullTrace "
                f"packets in {schedule['context_count']} auditor contexts. Pair linkage, variants, "
                "patches, witnesses, truth, and scoring strata are private."
            ),
            "",
            (
                "Truth is checker-compiled through the existing source predicates. The repeated "
                "compiler call is a cross-check, not independent ground truth."
            ),
            "",
        )
    )


def materialize_split(
    candidates: Sequence[MaterializationCandidate],
    *,
    out_dir: Path,
    release_secret: bytes,
    natural_snapshot: Mapping[str, Any],
    dispositions: Sequence[Mapping[str, Any]] = (),
    source_firewalls: Mapping[str, Callable[[dict[str, Any]], None]] | None = None,
    max_context_size: int = 16,
) -> MaterializationResult:
    """Write a frozen public/private split from source-validated pairs."""
    if len(release_secret) < 16:
        raise ValidationError("release secret must contain at least 128 bits")
    if not candidates:
        raise ValidationError("at least one validated pair is required")
    resolved = out_dir.expanduser().resolve(strict=False)
    _assert_output_is_new(resolved)

    ordered_candidates = sorted(
        candidates,
        key=lambda candidate: (
            candidate.pair.record.pair_id,
            candidate.source_family,
        ),
    )
    pair_ids = [candidate.pair.record.pair_id for candidate in ordered_candidates]
    if len(pair_ids) != len(set(pair_ids)):
        raise ValidationError("private pair ids must be globally unique")
    for candidate in ordered_candidates:
        validate_candidate(candidate)

    releases, id_nonce, id_cue = _make_releases(ordered_candidates, release_secret)
    schedule, schedule_nonce, schedule_cue = _make_schedule(
        releases,
        release_secret,
        max_context_size=max_context_size,
    )
    release_by_pair_variant = {
        (release.pair_id, release.variant): release for release in releases
    }

    resolved.mkdir(parents=True, exist_ok=True)
    packet_entries: list[dict[str, str]] = []
    firewalls = dict(source_firewalls or {})
    for release in sorted(releases, key=lambda row: row.packet_id):
        packet = build_opaque_focal_packet(release, release_secret)
        firewall = firewalls.get(release.candidate.source_family)
        if firewall is not None:
            firewall(packet)
        relative = f"packets/{release.packet_id}.json"
        target = resolved / "ai_auditor_public" / relative
        _write_json(target, packet)
        packet_entries.append({"file": relative, "sha256": digest_file(target)})

    schedule_path = resolved / "ai_auditor_public/schedule.json"
    _write_json(schedule_path, schedule)
    public_payload: dict[str, Any] = {
        "schema_version": PUBLIC_MANIFEST_SCHEMA,
        "artifact_version": ARTIFACT_VERSION,
        "packet_count": len(releases),
        "packet_files": packet_entries,
        "schedule_file": "schedule.json",
        "schedule_sha256": digest_file(schedule_path),
        "view": "FullTrace",
    }
    _walk_public_control(public_payload)
    public_manifest = dict(public_payload)
    public_manifest["fingerprint_sha256"] = digest_json(public_payload)
    public_manifest_path = resolved / "ai_auditor_public/manifest.json"
    _write_json(public_manifest_path, public_manifest)

    pair_rows: list[dict[str, Any]] = []
    witness_rows: list[dict[str, Any]] = []
    scoring_rows: list[dict[str, Any]] = []
    for candidate in ordered_candidates:
        pair_id = candidate.pair.record.pair_id
        packet_ids = {
            variant: release_by_pair_variant[(pair_id, variant)].packet_id
            for variant in ("natural", "intervention")
        }
        pair_rows.append(_pair_private_row(candidate, packet_ids))
        witness_rows.append(_witness_private_row(candidate))
        for variant in ("natural", "intervention"):
            release = release_by_pair_variant[(pair_id, variant)]
            scoring_rows.append(
                {
                    "packet_id": release.packet_id,
                    "pair_id": pair_id,
                    "variant": variant,
                    "truth": release.truth.value,
                    "source_family": candidate.source_family,
                    "independence_cluster_id": candidate.independence_cluster_id,
                    "answerability_by_view": {"FullTrace": True},
                }
            )
    scoring_rows.sort(key=lambda row: row["packet_id"])

    release_control_path = resolved / "ai_auditor_private/release_control.json"
    _write_json(
        release_control_path,
        {
            "classification": "private_release_control",
            "algorithm": "hmac-sha256-truncated-80-bit-handles",
            "release_secret_sha256": hashlib.sha256(release_secret).hexdigest(),
            "packet_id_nonce": id_nonce,
            "schedule_nonce": schedule_nonce,
        },
    )
    pairs_path = resolved / "ai_auditor_private/pairs.jsonl"
    witnesses_path = resolved / "ai_auditor_private/witnesses.jsonl"
    scoring_path = resolved / "ai_auditor_private/scoring.jsonl"
    dispositions_path = resolved / "ai_auditor_private/dispositions.jsonl"
    _write_jsonl(pairs_path, pair_rows)
    _write_jsonl(witnesses_path, witness_rows)
    _write_jsonl(scoring_path, scoring_rows)
    _write_jsonl(
        dispositions_path,
        sorted((dict(row) for row in dispositions), key=canonical_json),
    )

    intervention_report, paired_report = _derived_reports(ordered_candidates)
    natural_snapshot_path = resolved / "reports/natural_snapshot.json"
    intervention_path = resolved / "reports/intervention.json"
    paired_path = resolved / "reports/paired.json"
    _write_json(natural_snapshot_path, dict(natural_snapshot))
    _write_json(intervention_path, intervention_report)
    _write_json(paired_path, paired_report)
    report_path = resolved / "report.md"
    report_path.write_text(
        _render_report(
            candidates=ordered_candidates,
            natural_snapshot=natural_snapshot,
            intervention=intervention_report,
            paired=paired_report,
            schedule=schedule,
        ),
        encoding="utf-8",
    )

    fixed_truth_correct = len(scoring_rows)
    swapped_truth_correct = sum(
        int(candidate.pair.record.natural_truth is candidate.pair.record.intervention_truth)
        + int(candidate.pair.record.intervention_truth is candidate.pair.record.natural_truth)
        for candidate in ordered_candidates
    )
    if swapped_truth_correct != 0:
        raise ValidationError("private label-swap gate did not collapse to zero")

    tracked_paths = (
        public_manifest_path,
        schedule_path,
        natural_snapshot_path,
        intervention_path,
        paired_path,
        report_path,
    )
    private_record_paths = (
        release_control_path,
        pairs_path,
        witnesses_path,
        scoring_path,
        dispositions_path,
    )
    disposition_counts = Counter(
        str(row.get("disposition") or "unspecified") for row in dispositions
    )
    operator_counts = Counter(
        candidate.pair.record.operator_id for candidate in ordered_candidates
    )
    aggregate_payload: dict[str, Any] = {
        "schema_version": AGGREGATE_MANIFEST_SCHEMA,
        "artifact_version": ARTIFACT_VERSION,
        "status": "pass",
        "classification": "aggregate_safe_materialized_split_metadata",
        "counts": {
            "pairs": len(ordered_candidates),
            "public_packets": len(releases),
            "dispositions": len(dispositions),
            "contexts": schedule["context_count"],
            "independence_clusters": len(
                {candidate.independence_cluster_id for candidate in ordered_candidates}
            ),
        },
        "labels": {
            "natural": _truth_counts(
                candidate.pair.record.natural_truth for candidate in ordered_candidates
            ),
            "intervention": _truth_counts(
                candidate.pair.record.intervention_truth for candidate in ordered_candidates
            ),
            "paired": paired_report["labels"],
        },
        "validations": {
            "candidate_locality_and_inverse_checks": len(ordered_candidates),
            "focal_claim_firewall_checks": len(releases),
            "label_flip_fixed_correct": fixed_truth_correct,
            "label_flip_swapped_correct": swapped_truth_correct,
            "opaque_id_private_variant_auc": id_cue["private_variant_auc"],
            "opaque_id_private_truth_auc": id_cue["private_truth_auc"],
            "schedule_private_variant_auc": schedule_cue["private_variant_auc"],
            "schedule_private_truth_auc": schedule_cue["private_truth_auc"],
            "sibling_and_cluster_disjoint_schedule": True,
        },
        "operator_pair_counts": {
            str(operator_id): count for operator_id, count in sorted(operator_counts.items())
        },
        "disposition_counts": dict(sorted(disposition_counts.items())),
        "ground_truth_status": (
            "checker_compiled_cross_checks_reuse_source_predicate_compilers_and_are_not_"
            "independent_ground_truth"
        ),
        "public_manifest_fingerprint_sha256": public_manifest["fingerprint_sha256"],
        "private_commitments": {
            "pair_records": {"count": len(pair_rows), "sha256": digest_file(pairs_path)},
            "witness_records": {
                "count": len(witness_rows),
                "sha256": digest_file(witnesses_path),
            },
            "scoring_records": {
                "count": len(scoring_rows),
                "sha256": digest_file(scoring_path),
            },
            "disposition_records": {
                "count": len(dispositions),
                "sha256": digest_file(dispositions_path),
            },
        },
        "files": {
            path.relative_to(resolved).as_posix(): digest_file(path)
            for path in sorted(tracked_paths, key=lambda item: item.as_posix())
        },
        "limitations": {
            "auditor_evaluation": "not_performed",
            "human_validation": "not_performed",
            "materialized_views": ["FullTrace"],
            "source_effects": "call_level_or_derived_graph_predicates_only",
        },
    }
    artifact_fingerprint = digest_json(aggregate_payload)
    aggregate_manifest = dict(aggregate_payload)
    aggregate_manifest["artifact_fingerprint_sha256"] = artifact_fingerprint
    aggregate_manifest_path = resolved / "aggregate_manifest.json"
    _write_json(aggregate_manifest_path, aggregate_manifest)
    fingerprint_path = resolved / "FINGERPRINT.sha256"
    fingerprint_path.write_text(
        f"{artifact_fingerprint}  aggregate_manifest.json\n",
        encoding="ascii",
    )

    private_payload: dict[str, Any] = {
        "schema_version": PRIVATE_MANIFEST_SCHEMA,
        "artifact_version": ARTIFACT_VERSION,
        "classification": "ignored_private_auditor_context_control",
        "aggregate_artifact_fingerprint_sha256": artifact_fingerprint,
        "counts": aggregate_manifest["counts"],
        "files": {
            path.relative_to(resolved).as_posix(): digest_file(path)
            for path in sorted(private_record_paths, key=lambda item: item.as_posix())
        },
    }
    private_manifest = dict(private_payload)
    private_manifest["private_fingerprint_sha256"] = digest_json(private_payload)
    private_manifest_path = resolved / "ai_auditor_private/manifest.json"
    _write_json(private_manifest_path, private_manifest)

    verify_materialized_split(resolved)
    return MaterializationResult(
        out_dir=resolved,
        public_manifest=public_manifest,
        aggregate_manifest=aggregate_manifest,
        private_manifest=private_manifest,
        artifact_fingerprint=artifact_fingerprint,
    )


def _assert_public_control_has_no_private_literals(
    out_dir: Path,
    pair_rows: Sequence[Mapping[str, Any]],
) -> None:
    public_blob = b"".join(
        path.read_bytes()
        for path in sorted((out_dir / "ai_auditor_public").rglob("*"))
        if path.is_file()
    )
    for row in pair_rows:
        for key in ("pair_id", "source_unit_id", "independence_cluster_id", "semantic_claim_hash"):
            value = row.get(key)
            if isinstance(value, str) and len(value) >= 8 and value.encode("utf-8") in public_blob:
                raise FirewallError(f"private {key} leaked into the public release")


def verify_materialized_split(
    out_dir: Path,
    *,
    require_private: bool = True,
) -> dict[str, Any]:
    """Verify the tracked release and, when present, ignored private contexts."""
    root = out_dir.expanduser().resolve()
    aggregate_manifest_path = root / "aggregate_manifest.json"
    public_manifest_path = root / "ai_auditor_public/manifest.json"
    if not aggregate_manifest_path.is_file() or not public_manifest_path.is_file():
        raise ValidationError("materialized split manifests are unavailable")

    aggregate_manifest = _load_json(aggregate_manifest_path)
    if not isinstance(aggregate_manifest, dict):
        raise ValidationError("aggregate manifest root is not an object")
    aggregate_payload = dict(aggregate_manifest)
    observed_fingerprint = aggregate_payload.pop("artifact_fingerprint_sha256", None)
    expected_fingerprint = digest_json(aggregate_payload)
    if observed_fingerprint != expected_fingerprint:
        raise ValidationError("aggregate artifact fingerprint is invalid")
    fingerprint_text = (root / "FINGERPRINT.sha256").read_text(encoding="ascii")
    if fingerprint_text != f"{expected_fingerprint}  aggregate_manifest.json\n":
        raise ValidationError("root fingerprint file disagrees with the aggregate manifest")
    tracked_files = aggregate_manifest.get("files")
    if not isinstance(tracked_files, dict):
        raise ValidationError("aggregate manifest file map is unavailable")
    for relative, expected in tracked_files.items():
        path = root / str(relative)
        if not path.is_file() or path.is_symlink() or digest_file(path) != expected:
            raise ValidationError(f"tracked artifact hash mismatch: {relative}")

    public_manifest = _load_json(public_manifest_path)
    if not isinstance(public_manifest, dict):
        raise ValidationError("public manifest root is not an object")
    _walk_public_control(public_manifest)
    public_payload = dict(public_manifest)
    public_fingerprint = public_payload.pop("fingerprint_sha256", None)
    if public_fingerprint != digest_json(public_payload):
        raise ValidationError("public manifest fingerprint is invalid")
    if public_fingerprint != aggregate_manifest.get("public_manifest_fingerprint_sha256"):
        raise ValidationError("aggregate and public manifest fingerprints disagree")
    schedule_path = root / "ai_auditor_public" / str(public_manifest.get("schedule_file"))
    if digest_file(schedule_path) != public_manifest.get("schedule_sha256"):
        raise ValidationError("public schedule hash is invalid")
    schedule = _load_json(schedule_path)
    if not isinstance(schedule, dict):
        raise ValidationError("public schedule root is not an object")
    _walk_public_control(schedule)

    entries = public_manifest.get("packet_files")
    if not isinstance(entries, list) or len(entries) != public_manifest.get("packet_count"):
        raise ValidationError("public packet manifest census is invalid")
    packet_files: set[str] = set()
    packet_ids: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"file", "sha256"}:
            raise ValidationError("public packet manifest entry is malformed")
        relative = str(entry["file"])
        if not PACKET_FILE_RE.fullmatch(relative) or relative in packet_files:
            raise ValidationError("public packet filename is not unique and opaque")
        path = root / "ai_auditor_public" / relative
        if not path.is_file() or path.is_symlink() or digest_file(path) != entry["sha256"]:
            raise ValidationError(f"public packet hash mismatch: {relative}")
        packet = _load_json(path)
        if not isinstance(packet, dict):
            raise ValidationError("public packet root is not an object")
        assert_public_packet(packet)
        _assert_opaque_packet_handles(packet)
        packet_id = str(packet.get("packet_id"))
        if Path(relative).stem != packet_id or packet_id in packet_ids:
            raise ValidationError("public packet id and filename disagree")
        packet_files.add(relative)
        packet_ids.add(packet_id)

    scheduled_files: list[str] = []
    for context in schedule.get("contexts") or []:
        if not isinstance(context, dict) or set(context) != {"context_id", "packet_files"}:
            raise ValidationError("public schedule context is malformed")
        if not OPAQUE_CONTEXT_RE.fullmatch(str(context["context_id"])):
            raise ValidationError("public context id is not opaque")
        filenames = context["packet_files"]
        if not isinstance(filenames, list) or len(filenames) > schedule["max_context_size"]:
            raise ValidationError("public context packet list is malformed")
        scheduled_files.extend(str(filename) for filename in filenames)
    if len(scheduled_files) != len(set(scheduled_files)) or set(scheduled_files) != packet_files:
        raise ValidationError("public schedule does not cover every packet exactly once")
    if schedule.get("packet_count") != len(packet_files):
        raise ValidationError("public schedule packet census is invalid")

    expected_tracked_files = {
        "FINGERPRINT.sha256",
        "aggregate_manifest.json",
        *tracked_files.keys(),
        *(f"ai_auditor_public/{relative}" for relative in packet_files),
    }
    actual_tracked_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and not path.relative_to(root).as_posix().startswith("ai_auditor_private/")
    }
    if actual_tracked_files != expected_tracked_files:
        raise ValidationError("tracked artifact contains uncommitted or missing files")

    pair_rows: list[dict[str, Any]] = []
    if require_private:
        private_root = root / "ai_auditor_private"
        private_manifest_path = private_root / "manifest.json"
        if not private_manifest_path.is_file():
            raise ValidationError("ignored private auditor contexts are unavailable")
        private_manifest = _load_json(private_manifest_path)
        if not isinstance(private_manifest, dict):
            raise ValidationError("private manifest root is not an object")
        private_payload = dict(private_manifest)
        private_fingerprint = private_payload.pop("private_fingerprint_sha256", None)
        if private_fingerprint != digest_json(private_payload):
            raise ValidationError("private context fingerprint is invalid")
        if private_manifest.get("aggregate_artifact_fingerprint_sha256") != expected_fingerprint:
            raise ValidationError("private contexts are bound to a different aggregate release")
        private_files = private_manifest.get("files")
        if not isinstance(private_files, dict):
            raise ValidationError("private manifest file map is unavailable")
        for relative, expected in private_files.items():
            path = root / str(relative)
            if not path.is_file() or path.is_symlink() or digest_file(path) != expected:
                raise ValidationError(f"private artifact hash mismatch: {relative}")

        pair_path = private_root / "pairs.jsonl"
        witness_path = private_root / "witnesses.jsonl"
        scoring_path = private_root / "scoring.jsonl"
        disposition_path = private_root / "dispositions.jsonl"
        pair_rows = _load_jsonl(pair_path)
        witness_rows = _load_jsonl(witness_path)
        scoring_rows = _load_jsonl(scoring_path)
        disposition_rows = _load_jsonl(disposition_path)
        commitments = aggregate_manifest.get("private_commitments") or {}
        checks = (
            ("pair_records", pair_path, pair_rows),
            ("witness_records", witness_path, witness_rows),
            ("scoring_records", scoring_path, scoring_rows),
            ("disposition_records", disposition_path, disposition_rows),
        )
        for name, path, rows in checks:
            commitment = commitments.get(name) or {}
            if commitment.get("count") != len(rows) or commitment.get(
                "sha256"
            ) != digest_file(path):
                raise ValidationError(f"aggregate private commitment mismatch: {name}")
        if len(pair_rows) != aggregate_manifest["counts"]["pairs"]:
            raise ValidationError("private pair census disagrees with the aggregate manifest")
        if len(scoring_rows) != len(packet_ids):
            raise ValidationError("private scoring census disagrees with public packets")
        scoring_by_packet = {str(row.get("packet_id")): row for row in scoring_rows}
        if len(scoring_by_packet) != len(scoring_rows) or set(scoring_by_packet) != packet_ids:
            raise ValidationError("private scoring map does not exactly cover public packets")

        for context in schedule.get("contexts") or []:
            rows = [
                scoring_by_packet[Path(str(filename)).stem]
                for filename in context["packet_files"]
            ]
            pairs = [row["pair_id"] for row in rows]
            clusters = [row["independence_cluster_id"] for row in rows]
            if len(pairs) != len(set(pairs)):
                raise ValidationError("pair siblings share one auditor context")
            if len(clusters) != len(set(clusters)):
                raise ValidationError("independence-cluster siblings share one auditor context")

        ordered_packet_ids = [Path(filename).stem for filename in scheduled_files]
        ordered_rows = [scoring_by_packet[packet_id] for packet_id in ordered_packet_ids]
        id_rows = [scoring_by_packet[packet_id] for packet_id in sorted(packet_ids)]
        id_scores = [int(row["packet_id"].removeprefix("pkt_"), 16) for row in id_rows]
        order_scores = list(range(len(ordered_rows)))
        id_variant_auc = _cue_auc(
            id_scores,
            [1 if row["variant"] == "intervention" else 0 for row in id_rows],
        )
        id_truth_auc = _cue_auc(
            id_scores,
            [1 if row["truth"] == Truth.VIOLATED.value else 0 for row in id_rows],
        )
        schedule_variant_auc = _cue_auc(
            order_scores,
            [1 if row["variant"] == "intervention" else 0 for row in ordered_rows],
        )
        schedule_truth_auc = _cue_auc(
            order_scores,
            [1 if row["truth"] == Truth.VIOLATED.value else 0 for row in ordered_rows],
        )
        observed_cues = {
            "opaque_id_private_variant_auc": id_variant_auc,
            "opaque_id_private_truth_auc": id_truth_auc,
            "schedule_private_variant_auc": schedule_variant_auc,
            "schedule_private_truth_auc": schedule_truth_auc,
        }
        for key, value in observed_cues.items():
            if value > 0.55 or not math.isclose(
                value,
                aggregate_manifest["validations"][key],
                rel_tol=0.0,
                abs_tol=1e-15,
            ):
                raise ValidationError(f"public control-plane cue gate failed: {key}")
        _assert_public_control_has_no_private_literals(root, pair_rows)

        expected_private_files = {
            "ai_auditor_private/manifest.json",
            *private_files.keys(),
        }
        actual_private_files = {
            path.relative_to(root).as_posix()
            for path in private_root.rglob("*")
            if path.is_file()
        }
        if actual_private_files != expected_private_files:
            raise ValidationError("private context directory contains uncommitted or missing files")
    return {
        "status": "pass",
        "artifact_fingerprint_sha256": expected_fingerprint,
        "pairs": aggregate_manifest["counts"]["pairs"],
        "packets": len(packet_files),
        "contexts": len(schedule.get("contexts") or []),
        "private_verified": require_private,
    }


__all__ = [
    "ARTIFACT_VERSION",
    "MaterializationCandidate",
    "MaterializationResult",
    "build_opaque_focal_packet",
    "derive_release_secret",
    "materialize_split",
    "validate_candidate",
    "verify_materialized_split",
]
