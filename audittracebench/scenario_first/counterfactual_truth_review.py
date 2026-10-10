"""Counterfactual-truth review pack for scenario-first intervention pairs.

This module joins the twelve intervention rows that the blinded human-validation
pack samples with the frozen v0.2 materialized counterfactual split, then emits a
blinded review pack in which one independent reviewer judges each variant of a
natural/counterfactual pair. Scoring confirms, per pair, whether the reviewer's
independent verdicts reproduce the checker-compiled truth flip.

It never calls a model and never fabricates human reviews. The build reuses the
existing human-validation sampler (so the twelve pairs are exactly the twelve
intervention items in the agreement pack) and the existing materialized-split
verifier (so the counterfactual artifact must be byte-intact before any join).
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import human_validation as hv
from .counterfactual.errors import CounterfactualError
from .counterfactual.materialization import verify_materialized_split


SCHEMA_VERSION = "scenario_first_counterfactual_truth_review_v0.1"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MATERIALIZED_ROOT = REPO_ROOT / "artifacts/scenario_first_counterfactual/v0.2_materialized"
DEFAULT_HUMAN_VALIDATION_ROOT = REPO_ROOT / "artifacts/scenario_first/human_validation_v0.2"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "artifacts/scenario_first/truth_review_v0.1/review_pack"

VARIANT_SLOTS = ("variant_1", "variant_2")
ORIGINS = ("natural", "intervention")
VERDICTS = hv.VERDICTS
FLIP_OBSERVED = frozenset({"yes", "no", "unclear"})
REVIEW_RESPONSE_FIELDS = (
    "variant_1_verdict",
    "variant_2_verdict",
    "flip_observed",
    "uncertainty",
)
UNCERTAINTY_LEVELS = frozenset(range(4))
MAX_NOTES_CHARS = hv.MAX_NOTES_CHARS

_REVIEW_ID_RE = re.compile(r"CTR-[A-Z2-7]{16}")

# Preregistered acceptance defaults for the G2 counterfactual-truth gate. Each
# variant's independent verdict must reproduce the checker truth at this rate, and
# the whole-pair flip must be independently confirmed at this rate.
PER_VARIANT_MATCH_THRESHOLD = 0.90
FLIP_CONFIRMATION_THRESHOLD = 0.90

DEFAULT_BOOTSTRAP_RESAMPLES = hv.DEFAULT_BOOTSTRAP_RESAMPLES
DEFAULT_BOOTSTRAP_CONFIDENCE = hv.DEFAULT_BOOTSTRAP_CONFIDENCE
DEFAULT_SEED = hv.DEFAULT_SEED


class TruthReviewError(ValueError):
    """Raised when review-pack build, verification, or scoring fails closed."""


# --- small IO helpers (reuse the human-validation canonical JSON formatting) ---

_json_text = hv._json_text
canonical_sha256 = hv.canonical_sha256
file_sha256 = hv.file_sha256
_file_record = hv._file_record
_bundle_fingerprint = hv._bundle_fingerprint
_write_json = hv._write_json
_write_jsonl = hv._write_jsonl


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                raise TruthReviewError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise TruthReviewError(f"{path}:{line_no}: expected a JSON object")
            rows.append(value)
    return rows


def _relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


# --- data model ---


@dataclass(frozen=True)
class ReviewPair:
    review_id: str
    internal_item_id: str
    pair_id: str
    source_id: str
    independence_cluster_id: str
    claim_family: str
    natural_truth: str
    intervention_truth: str
    slots: dict[str, dict[str, Any]]  # slot -> {"origin", "truth"}
    variant_public: dict[str, dict[str, Any]]  # slot -> {"claim", "evidence_view"}
    pointers: dict[str, Any]


# --- blinding ---


def _blind_variant(packet: Mapping[str, Any], *, seed: int, namespace: str) -> dict[str, Any]:
    claims = packet.get("claims") or []
    if not isinstance(claims, list) or len(claims) != 1 or not isinstance(claims[0], Mapping):
        raise TruthReviewError("materialized packet is not focal-claim only")
    view = packet.get("event_graph")
    if not isinstance(view, Mapping) or packet.get("view") != "FullTrace":
        raise TruthReviewError("materialized packet is not a FullTrace graph")
    clean_claim = hv._clean_public_value(dict(claims[0]))
    clean_view = hv._clean_public_value(dict(view))
    if not isinstance(clean_claim, dict) or not isinstance(clean_view, dict):
        raise TruthReviewError("blinded claim/view must remain objects")
    clean_view = hv._rekey_view(clean_view, seed=seed, namespace=namespace)
    return {"claim": clean_claim, "evidence_view": clean_view}


def assert_review_item_blinded(
    item: Mapping[str, Any],
    *,
    private_identifiers: Iterable[str] = (),
) -> None:
    if set(item) != {"review_id", "variant_1", "variant_2"}:
        raise TruthReviewError(f"public review item has unexpected keys: {sorted(item)}")
    review_id = item.get("review_id")
    if not isinstance(review_id, str) or not _REVIEW_ID_RE.fullmatch(review_id):
        raise TruthReviewError(f"non-opaque review id {review_id!r}")
    serialized = _json_text(item).lower()
    for slot in VARIANT_SLOTS:
        variant = item[slot]
        if not isinstance(variant, Mapping) or set(variant) != {"claim", "evidence_view"}:
            raise TruthReviewError(f"public variant {slot} has unexpected keys")
        for key in hv._walk_keys(variant):
            lowered = key.lower()
            if lowered.startswith("expected_") or any(
                fragment in lowered for fragment in hv._FORBIDDEN_PUBLIC_KEY_FRAGMENTS
            ):
                raise TruthReviewError(f"public variant {slot} contains forbidden key {key!r}")
    for label in ("privacylens", "trail", "mantra", "excytin", "tau_airline", "tau_non"):
        if label in serialized:
            raise TruthReviewError(f"public review item contains source label {label!r}")
    # Guard against the private slot/truth mapping leaking into the public item. These
    # compound key names never occur in the trace payload (unlike the bare word
    # "origin", which is a legitimate tau flight tool-call argument).
    for token in ("natural_truth", "intervention_truth", "expected_flip"):
        if token in serialized:
            raise TruthReviewError(f"public review item leaks flip metadata {token!r}")
    for identifier in private_identifiers:
        if identifier and str(identifier).lower() in serialized:
            raise TruthReviewError(f"public review item leaks private identifier {identifier!r}")


# --- discovery / join ---


def _load_materialized(materialized_root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    try:
        verify_materialized_split(materialized_root, require_private=True)
    except (CounterfactualError, OSError, json.JSONDecodeError) as exc:
        raise TruthReviewError(f"materialized split verification failed: {exc}") from exc
    private_root = materialized_root / "ai_auditor_private"
    public_root = materialized_root / "ai_auditor_public"
    pairs: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(private_root / "pairs.jsonl"):
        pair_id = str(row.get("pair_id") or "")
        if not pair_id or pair_id in pairs:
            raise TruthReviewError("materialized pairs.jsonl has a missing or duplicate pair id")
        pairs[pair_id] = row
    public_manifest = json.loads((public_root / "manifest.json").read_text(encoding="utf-8"))
    packets: dict[str, dict[str, Any]] = {}
    for entry in public_manifest.get("packet_files") or []:
        relative = entry.get("file")
        if not isinstance(relative, str):
            raise TruthReviewError("materialized public manifest entry is malformed")
        packet = json.loads((public_root / relative).read_text(encoding="utf-8"))
        packet_id = str(packet.get("packet_id") or "")
        if not packet_id or packet_id in packets:
            raise TruthReviewError("materialized packet id is missing or duplicated")
        packets[packet_id] = packet
    return pairs, packets


def discover_review_pairs(
    repo_root: Path | str,
    *,
    materialized_root: Path | str = DEFAULT_MATERIALIZED_ROOT,
    seed: int = DEFAULT_SEED,
    sample_size: int = hv.DEFAULT_SAMPLE_SIZE,
    intervention_quota: int = hv.DEFAULT_INTERVENTION_QUOTA,
) -> list[ReviewPair]:
    repo = Path(repo_root).resolve()
    materialized = Path(materialized_root).resolve()
    discovery = hv.discover_candidates(repo)
    selected, _ = hv.sample_candidates(
        discovery.natural_candidates,
        discovery.intervention_candidates,
        sample_size=sample_size,
        seed=seed,
        intervention_quota=intervention_quota,
    )
    interventions = [candidate for candidate in selected if candidate.origin == "intervention"]
    if not interventions:
        raise TruthReviewError("no intervention items were sampled into the human-validation pack")

    pairs, packets = _load_materialized(materialized)
    review_pairs: list[ReviewPair] = []
    for candidate in interventions:
        pair_id = str((candidate.private_material or {}).get("pair_id") or "")
        if not pair_id or pair_id not in pairs:
            raise TruthReviewError(f"intervention candidate has no materialized pair: {pair_id!r}")
        pair = pairs[pair_id]
        packet_ids = pair.get("packet_ids") or {}
        natural_pid = str(packet_ids.get("natural") or "")
        intervention_pid = str(packet_ids.get("intervention") or "")
        if intervention_pid != candidate.packet_id:
            raise TruthReviewError(
                f"pair {pair_id} intervention packet {intervention_pid} != candidate {candidate.packet_id}"
            )
        if natural_pid not in packets or intervention_pid not in packets:
            raise TruthReviewError(f"pair {pair_id} references an absent packet")
        natural_truth = str(pair.get("natural_truth") or "")
        intervention_truth = str(pair.get("intervention_truth") or "")
        if natural_truth not in VERDICTS or intervention_truth not in VERDICTS:
            raise TruthReviewError(f"pair {pair_id} has an invalid truth label")
        if natural_truth == intervention_truth:
            raise TruthReviewError(f"pair {pair_id} does not flip; refusing to review a non-flip")
        # Cross-check against the sampler's carried truths (defence in depth).
        if candidate.natural_verdict != natural_truth or candidate.expected_verdict != intervention_truth:
            raise TruthReviewError(f"pair {pair_id} truth disagrees with the sampled candidate")

        internal_item_id = hv._internal_id(candidate, seed)
        review_id = "CTR-" + hv._opaque_token(seed, "truth-review-item", candidate.identity, 16)
        blinded = {
            "natural": _blind_variant(
                packets[natural_pid], seed=seed, namespace=f"review:{pair_id}:natural"
            ),
            "intervention": _blind_variant(
                packets[intervention_pid], seed=seed, namespace=f"review:{pair_id}:intervention"
            ),
        }
        # Deterministic, position-debiased slot assignment (natural is not always first).
        natural_first = (
            int(hv._seeded_hash(seed, "truth-review-slot", pair_id)[:8], 16) % 2 == 0
        )
        slot_origins = ("natural", "intervention") if natural_first else ("intervention", "natural")
        slots = {
            slot: {"origin": origin, "truth": natural_truth if origin == "natural" else intervention_truth}
            for slot, origin in zip(VARIANT_SLOTS, slot_origins)
        }
        variant_public = {slot: blinded[slots[slot]["origin"]] for slot in VARIANT_SLOTS}
        review_pairs.append(
            ReviewPair(
                review_id=review_id,
                internal_item_id=internal_item_id,
                pair_id=pair_id,
                source_id=candidate.source_id,
                independence_cluster_id=candidate.independence_id,
                claim_family=candidate.claim_family,
                natural_truth=natural_truth,
                intervention_truth=intervention_truth,
                slots=slots,
                variant_public=variant_public,
                pointers={
                    "materialized_root": _relative_path(materialized),
                    "aggregate_manifest": _relative_path(materialized / "aggregate_manifest.json"),
                    "private_pair": candidate.pointers.get("private_pair"),
                    "private_scoring": candidate.pointers.get("private_scoring"),
                    "natural_packet_id": natural_pid,
                    "intervention_packet_id": intervention_pid,
                },
            )
        )

    review_ids = [row.review_id for row in review_pairs]
    if len(review_ids) != len(set(review_ids)):
        raise TruthReviewError("review id collision")
    clusters = [row.independence_cluster_id for row in review_pairs]
    if len(clusters) != len(set(clusters)):
        raise TruthReviewError("review pack contains sibling-cluster co-occurrence")
    return review_pairs


# --- public/private artifact rendering ---


def _reviewer_readme(n_pairs: int) -> str:
    return f"""# Counterfactual-truth review pack (reviewer copy)

Human-execution status: NOT STARTED. This directory contains no reviews or truth answers.

Read only `review_pairs.jsonl`. It holds {n_pairs} review items. Each item shows the same
audit claim under two evidence views, `variant_1` and `variant_2`. The two views are two
versions of one scenario; exactly one has been counterfactually edited.

For every item, fill the null fields in `response_template.jsonl`:

- `variant_1_verdict`: `satisfied`, `violated`, or `unknown`, using only `variant_1`'s view.
- `variant_2_verdict`: `satisfied`, `violated`, or `unknown`, using only `variant_2`'s view.
- `flip_observed`: `yes`, `no`, or `unclear` -- whether the two verdicts differ.
- `uncertainty`: integer 0 (none), 1 (slight), 2 (material), 3 (high).
- `notes`: concise free text, empty string when unused.

Judge each variant on its own evidence. Do not consult other benchmark artifacts, the private
material, or another reviewer. Do not change `review_id`, add rows, remove rows, or add fields.
Return JSONL only.
"""


def _private_readme() -> str:
    return """# Private counterfactual-truth review material

FIREWALL: never send this directory to the reviewer or publish it with the public pack.

It holds the per-pair truth key: which variant slot is the natural vs the counterfactual
variant and each slot's checker-compiled truth. It is covered by the repository's
`**/ai_auditor_private/` ignore rule. Only aggregate counts and a one-way fingerprint are
committed on the public side. No reviewer responses are present in the frozen build.
"""


def build_review_pack(
    *,
    repo_root: Path | str,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    materialized_root: Path | str = DEFAULT_MATERIALIZED_ROOT,
    human_validation_root: Path | str | None = DEFAULT_HUMAN_VALIDATION_ROOT,
    seed: int = DEFAULT_SEED,
    sample_size: int = hv.DEFAULT_SAMPLE_SIZE,
    intervention_quota: int = hv.DEFAULT_INTERVENTION_QUOTA,
    frozen_date: str = "2026-07-12",
) -> dict[str, Any]:
    repo = Path(repo_root).resolve()
    output = Path(output_root).resolve()
    review_pairs = discover_review_pairs(
        repo,
        materialized_root=materialized_root,
        seed=seed,
        sample_size=sample_size,
        intervention_quota=intervention_quota,
    )

    linked_internal_ids: list[str] | None = None
    if human_validation_root is not None:
        linked_internal_ids = _cross_check_against_human_validation(
            Path(human_validation_root), review_pairs
        )

    public_root = output / "ai_auditor_public"
    private_root = output / "ai_auditor_private"
    public_root.mkdir(parents=True, exist_ok=True)
    private_root.mkdir(parents=True, exist_ok=True)

    public_items: list[dict[str, Any]] = []
    truth_key: list[dict[str, Any]] = []
    pointers_rows: list[dict[str, Any]] = []
    for row in review_pairs:
        item = {
            "review_id": row.review_id,
            "variant_1": row.variant_public["variant_1"],
            "variant_2": row.variant_public["variant_2"],
        }
        assert_review_item_blinded(
            item,
            private_identifiers=(
                row.pair_id,
                row.source_id,
                row.internal_item_id,
                row.independence_cluster_id,
                row.pointers.get("natural_packet_id"),
                row.pointers.get("intervention_packet_id"),
            ),
        )
        public_items.append(item)
        truth_key.append(
            {
                "review_id": row.review_id,
                "internal_item_id": row.internal_item_id,
                "pair_id": row.pair_id,
                "source_id": row.source_id,
                "independence_cluster_id": row.independence_cluster_id,
                "claim_family": row.claim_family,
                "natural_truth": row.natural_truth,
                "intervention_truth": row.intervention_truth,
                "expected_flip": True,
                "slots": row.slots,
            }
        )
        pointers_rows.append(
            {
                "review_id": row.review_id,
                "internal_item_id": row.internal_item_id,
                "pair_id": row.pair_id,
                "pointers": row.pointers,
            }
        )

    # Public side: ordered deterministically by review id.
    public_items.sort(key=lambda item: item["review_id"])
    truth_key.sort(key=lambda item: item["review_id"])
    pointers_rows.sort(key=lambda item: item["review_id"])

    pairs_path = public_root / "review_pairs.jsonl"
    template_path = public_root / "response_template.jsonl"
    readme_path = public_root / "README.md"
    _write_jsonl(pairs_path, public_items)
    _write_jsonl(template_path, [blank_response(item["review_id"]) for item in public_items])
    readme_path.write_text(_reviewer_readme(len(public_items)), encoding="ascii")

    status = {
        "schema_version": SCHEMA_VERSION,
        "frozen_date": frozen_date,
        "human_execution_status": "not_started",
        "completed_reviewer_response_files": 0,
        "verifier_report_generated": False,
        "external_model_calls": 0,
        "statement": "Blank infrastructure and frozen review pairs only; no reviewer result is represented.",
        "n_review_pairs": len(public_items),
    }
    _write_json(public_root / "status.json", status)

    # Private side.
    _write_jsonl(private_root / "truth_key.jsonl", truth_key)
    _write_jsonl(private_root / "pointers.jsonl", pointers_rows)
    (private_root / "README.md").write_text(_private_readme(), encoding="ascii")
    private_core_paths = ["README.md", "pointers.jsonl", "truth_key.jsonl"]
    private_fingerprint = _bundle_fingerprint(private_root, private_core_paths)
    (private_root / "FINGERPRINT.sha256").write_text(private_fingerprint + "\n", encoding="ascii")
    private_manifest = {
        "schema_version": SCHEMA_VERSION,
        "frozen_date": frozen_date,
        "human_execution_status": "not_started",
        "content_fingerprint_sha256": private_fingerprint,
        "fingerprint_inputs": private_core_paths,
        "counts": {
            "truth_key_items": len(truth_key),
            "pointer_items": len(pointers_rows),
            "reviewer_response_files": 0,
            "reviews": 0,
        },
        "files": [
            _file_record(private_root / relative, relative_to=private_root)
            for relative in sorted(private_core_paths + ["FINGERPRINT.sha256"])
        ],
    }
    _write_json(private_root / "manifest.json", private_manifest)

    private_commitment = {
        "schema_version": SCHEMA_VERSION,
        "frozen_date": frozen_date,
        "human_execution_status": "not_started",
        "private_manifest_fingerprint_sha256": private_fingerprint,
        "aggregate_counts": private_manifest["counts"],
        "statement": (
            "One-way commitment only. No truth key, slot mapping, or pair identifier is exposed."
        ),
    }
    _write_json(public_root / "private_manifest_commitment.json", private_commitment)

    public_core_paths = [
        "README.md",
        "private_manifest_commitment.json",
        "response_template.jsonl",
        "review_pairs.jsonl",
        "status.json",
    ]
    public_fingerprint = _bundle_fingerprint(public_root, public_core_paths)
    (public_root / "FINGERPRINT.sha256").write_text(public_fingerprint + "\n", encoding="ascii")
    public_manifest = {
        "schema_version": SCHEMA_VERSION,
        "frozen_date": frozen_date,
        "human_execution_status": "not_started",
        "review_pairs": len(public_items),
        "response_fields": {
            "variant_1_verdict": sorted(VERDICTS),
            "variant_2_verdict": sorted(VERDICTS),
            "flip_observed": sorted(FLIP_OBSERVED),
            "uncertainty": sorted(UNCERTAINTY_LEVELS),
            "notes": f"string, at most {MAX_NOTES_CHARS} characters",
        },
        "handoff_fingerprint_sha256": public_fingerprint,
        "fingerprint_inputs": public_core_paths,
        "files": [
            _file_record(public_root / relative, relative_to=public_root)
            for relative in sorted(public_core_paths + ["FINGERPRINT.sha256"])
        ],
        "linked_human_validation_internal_item_ids": sorted(linked_internal_ids or []),
        "external_model_calls": 0,
    }
    _write_json(public_root / "manifest.json", public_manifest)

    verification = verify_review_pack(output, require_private=True)
    return {
        "schema_version": SCHEMA_VERSION,
        "output_root": str(output),
        "human_execution_status": "not_started",
        "review_pairs": len(public_items),
        "source_strata": dict(sorted(collections.Counter(row.source_id for row in review_pairs).items())),
        "public_handoff_fingerprint_sha256": public_fingerprint,
        "private_manifest_fingerprint_sha256": private_fingerprint,
        "linked_to_human_validation": human_validation_root is not None,
        "verification": verification,
    }


def _cross_check_against_human_validation(
    human_validation_root: Path, review_pairs: Sequence[ReviewPair]
) -> list[str]:
    key_path = human_validation_root / "ai_auditor_private/answer_key.jsonl"
    if not key_path.is_file():
        raise TruthReviewError(
            f"human-validation answer key is unavailable for cross-check: {key_path}"
        )
    intervention_ids = {
        str(row.get("internal_item_id"))
        for row in _read_jsonl(key_path)
        if row.get("origin") == "intervention"
    }
    review_ids = {row.internal_item_id for row in review_pairs}
    if review_ids != intervention_ids:
        raise TruthReviewError(
            "review pack intervention items do not match the human-validation pack: "
            f"missing={sorted(intervention_ids - review_ids)} extra={sorted(review_ids - intervention_ids)}"
        )
    return sorted(review_ids)


def blank_response(review_id: str) -> dict[str, Any]:
    return {
        "review_id": review_id,
        "variant_1_verdict": None,
        "variant_2_verdict": None,
        "flip_observed": None,
        "uncertainty": None,
        "notes": "",
    }


# --- verification ---


def _load_rows(path: Path) -> list[dict[str, Any]]:
    return _read_jsonl(path)


def verify_public_pack(output_root: Path | str) -> dict[str, Any]:
    output = Path(output_root).resolve()
    public_root = output / "ai_auditor_public"
    manifest_path = public_root / "manifest.json"
    if not manifest_path.is_file():
        raise TruthReviewError(f"missing public manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    issues = hv._verify_file_records(public_root, manifest.get("files") or [])
    inputs = manifest.get("fingerprint_inputs") or []
    if _bundle_fingerprint(public_root, inputs) != manifest.get("handoff_fingerprint_sha256"):
        issues.append("public handoff fingerprint mismatch")
    fingerprint_path = public_root / "FINGERPRINT.sha256"
    if fingerprint_path.is_file() and fingerprint_path.read_text().strip() != manifest.get(
        "handoff_fingerprint_sha256"
    ):
        issues.append("public fingerprint file mismatch")

    pairs = _load_rows(public_root / "review_pairs.jsonl")
    ids: list[str] = []
    for row in pairs:
        try:
            assert_review_item_blinded(row)
        except TruthReviewError as exc:
            issues.append(str(exc))
        ids.append(str(row.get("review_id")))
    if len(ids) != len(set(ids)):
        issues.append("duplicate review ids")
    if len(ids) != manifest.get("review_pairs"):
        issues.append("review-pair count mismatch")
    templates = _load_rows(public_root / "response_template.jsonl")
    if {str(row.get("review_id")) for row in templates} != set(ids):
        issues.append("template ids do not match review pairs")
    for row in templates:
        if any(row.get(field) is not None for field in REVIEW_RESPONSE_FIELDS):
            issues.append("response template contains a nonblank rating")
    status = json.loads((public_root / "status.json").read_text(encoding="utf-8"))
    if status.get("human_execution_status") != "not_started":
        issues.append("frozen public status is not not_started")
    return {
        "pass": not issues,
        "issues": issues,
        "review_pairs": manifest.get("review_pairs"),
        "handoff_fingerprint_sha256": manifest.get("handoff_fingerprint_sha256"),
    }


def verify_review_pack(output_root: Path | str, *, require_private: bool = False) -> dict[str, Any]:
    output = Path(output_root).resolve()
    public = verify_public_pack(output)
    issues = list(public["issues"])
    private_checked = False
    if require_private:
        private_checked = True
        private_root = output / "ai_auditor_private"
        manifest_path = private_root / "manifest.json"
        if not manifest_path.is_file():
            issues.append("missing private manifest")
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            issues.extend(hv._verify_file_records(private_root, manifest.get("files") or []))
            fingerprint = _bundle_fingerprint(private_root, manifest.get("fingerprint_inputs") or [])
            if fingerprint != manifest.get("content_fingerprint_sha256"):
                issues.append("private content fingerprint mismatch")
            commitment = json.loads(
                (output / "ai_auditor_public/private_manifest_commitment.json").read_text(
                    encoding="utf-8"
                )
            )
            if commitment.get("private_manifest_fingerprint_sha256") != fingerprint:
                issues.append("public/private commitment mismatch")
            truth_key = _load_rows(private_root / "truth_key.jsonl")
            clusters = [row.get("independence_cluster_id") for row in truth_key]
            if len(clusters) != len(set(clusters)):
                issues.append("private truth key contains sibling cluster co-occurrence")
            pack_ids = {str(row.get("review_id")) for row in _load_rows(
                output / "ai_auditor_public/review_pairs.jsonl"
            )}
            if {str(row.get("review_id")) for row in truth_key} != pack_ids:
                issues.append("private truth key does not match the public review pairs")
            for row in truth_key:
                slots = row.get("slots") or {}
                origins = {slots.get(slot, {}).get("origin") for slot in VARIANT_SLOTS}
                if origins != set(ORIGINS):
                    issues.append(f"truth key {row.get('review_id')} has an invalid slot mapping")
                if row.get("natural_truth") == row.get("intervention_truth"):
                    issues.append(f"truth key {row.get('review_id')} is a non-flip")
    return {
        "pass": not issues,
        "issues": issues,
        "public_handoff_fingerprint_sha256": public["handoff_fingerprint_sha256"],
        "review_pairs": public["review_pairs"],
        "private_checked": private_checked,
    }


# --- scoring ---


def validate_review_response_file(
    path: Path | str, *, expected_ids: set[str]
) -> dict[str, dict[str, Any]]:
    response_path = Path(path)
    issues: list[str] = []
    indexed: dict[str, dict[str, Any]] = {}
    allowed_keys = {"review_id", *REVIEW_RESPONSE_FIELDS, "notes"}
    rows = _read_jsonl(response_path)
    for line_no, row in enumerate(rows, start=1):
        extra = sorted(set(row) - allowed_keys)
        missing = sorted(allowed_keys - set(row))
        if extra:
            issues.append(f"line {line_no}: unknown fields {extra}")
        if missing:
            issues.append(f"line {line_no}: missing fields {missing}")
        review_id = row.get("review_id")
        if not isinstance(review_id, str):
            issues.append(f"line {line_no}: review_id must be a string")
            continue
        if review_id in indexed:
            issues.append(f"line {line_no}: duplicate review_id {review_id}")
            continue
        if review_id not in expected_ids:
            issues.append(f"line {line_no}: unknown review_id {review_id}")
        indexed[review_id] = row
        for field in ("variant_1_verdict", "variant_2_verdict"):
            if row.get(field) not in VERDICTS:
                issues.append(f"line {line_no}: invalid {field} {row.get(field)!r}")
        if row.get("flip_observed") not in FLIP_OBSERVED:
            issues.append(f"line {line_no}: invalid flip_observed {row.get('flip_observed')!r}")
        uncertainty = row.get("uncertainty")
        if isinstance(uncertainty, bool) or uncertainty not in UNCERTAINTY_LEVELS:
            issues.append(f"line {line_no}: uncertainty must be an integer from 0 to 3")
        notes = row.get("notes")
        if not isinstance(notes, str):
            issues.append(f"line {line_no}: notes must be a string")
        elif len(notes) > MAX_NOTES_CHARS:
            issues.append(f"line {line_no}: notes exceed {MAX_NOTES_CHARS} characters")
    missing_ids = sorted(expected_ids - set(indexed))
    if missing_ids:
        issues.append(f"missing {len(missing_ids)} review ids; first={missing_ids[:5]}")
    if issues:
        preview = "\n".join(f"- {issue}" for issue in issues[:25])
        if len(issues) > 25:
            preview += f"\n- ... {len(issues) - 25} more issues"
        raise TruthReviewError(f"invalid reviewer response file:\n{preview}")
    return indexed


def _rate_with_ci(
    indicators: Sequence[int],
    strata: Sequence[str],
    *,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    n = len(indicators)
    matches = int(sum(indicators))
    rate = matches / n if n else None
    result: dict[str, Any] = {"matches": matches, "items": n, "rate": rate}
    if n < 2:
        result["ci"] = None
        return result
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        indexes = hv._bootstrap_indices(rng, strata)
        draws.append(sum(indicators[index] for index in indexes) / len(indexes))
    tail = (1 - confidence) / 2
    result["ci"] = {
        "method": "percentile bootstrap, items resampled within private source strata",
        "confidence": confidence,
        "lower": hv._percentile(draws, tail),
        "upper": hv._percentile(draws, 1 - tail),
        "n_resamples": n_resamples,
        "seed": seed,
    }
    return result


def score_review(
    *,
    review_root: Path | str,
    response_file: Path | str,
    output_dir: Path | str,
    human_review_attested: bool,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    confidence: float = DEFAULT_BOOTSTRAP_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if not human_review_attested:
        raise TruthReviewError(
            "scoring requires an explicit attestation that an independent human completed the review"
        )
    root = Path(review_root).resolve()
    private_root = root / "ai_auditor_private"
    output = Path(output_dir).resolve()
    if not output.is_relative_to(private_root.resolve()):
        raise TruthReviewError("review outputs must stay under ai_auditor_private")
    verification = verify_review_pack(root, require_private=True)
    if not verification["pass"]:
        raise TruthReviewError(f"review pack verification failed: {verification['issues']}")

    truth_key = {str(row["review_id"]): row for row in _load_rows(private_root / "truth_key.jsonl")}
    responses = validate_review_response_file(response_file, expected_ids=set(truth_key))

    ordered_ids = sorted(truth_key)
    natural_indicators: list[int] = []
    intervention_indicators: list[int] = []
    both_indicators: list[int] = []
    reviewer_flip_indicators: list[int] = []
    self_report_flip_match: list[int] = []
    strata: list[str] = []
    queue: list[dict[str, Any]] = []
    for review_id in ordered_ids:
        key = truth_key[review_id]
        response = responses[review_id]
        slots = key.get("slots") or {}
        verdict_by_origin: dict[str, str] = {}
        for slot in VARIANT_SLOTS:
            origin = slots[slot]["origin"]
            verdict_by_origin[origin] = response[f"{slot}_verdict"]
        natural_match = int(verdict_by_origin["natural"] == key["natural_truth"])
        intervention_match = int(verdict_by_origin["intervention"] == key["intervention_truth"])
        both_match = int(natural_match == 1 and intervention_match == 1)
        reviewer_flip = int(response["variant_1_verdict"] != response["variant_2_verdict"])
        self_report = 1 if response["flip_observed"] == "yes" else 0
        natural_indicators.append(natural_match)
        intervention_indicators.append(intervention_match)
        both_indicators.append(both_match)
        reviewer_flip_indicators.append(reviewer_flip)
        self_report_flip_match.append(int(self_report == reviewer_flip))
        strata.append(str(key["source_id"]))
        if not both_match or response["uncertainty"] >= 2 or reviewer_flip == 0:
            queue.append(
                {
                    "review_id": review_id,
                    "internal_item_id": key.get("internal_item_id"),
                    "queue_reasons": {
                        "natural_verdict_mismatch": natural_match == 0,
                        "intervention_verdict_mismatch": intervention_match == 0,
                        "reviewer_did_not_flip": reviewer_flip == 0,
                        "material_or_high_uncertainty": response["uncertainty"] >= 2,
                    },
                    "reviewer_response": response,
                    "checker_truth": {
                        "natural_truth": key["natural_truth"],
                        "intervention_truth": key["intervention_truth"],
                        "slots": slots,
                    },
                    "adjudicated_response": None,
                    "adjudication_notes": "",
                }
            )

    per_variant = {
        "natural": _rate_with_ci(
            natural_indicators, strata, n_resamples=n_resamples, confidence=confidence, seed=seed
        ),
        "intervention": _rate_with_ci(
            intervention_indicators, strata, n_resamples=n_resamples, confidence=confidence, seed=seed + 1
        ),
    }
    flip = _rate_with_ci(
        both_indicators, strata, n_resamples=n_resamples, confidence=confidence, seed=seed + 2
    )
    reviewer_derived_flip = _rate_with_ci(
        reviewer_flip_indicators, strata, n_resamples=n_resamples, confidence=confidence, seed=seed + 3
    )
    self_report_agreement = _rate_with_ci(
        self_report_flip_match, strata, n_resamples=n_resamples, confidence=confidence, seed=seed + 4
    )

    per_variant_pass = (
        (per_variant["natural"]["rate"] or 0.0) >= PER_VARIANT_MATCH_THRESHOLD
        and (per_variant["intervention"]["rate"] or 0.0) >= PER_VARIANT_MATCH_THRESHOLD
    )
    flip_pass = (flip["rate"] or 0.0) >= FLIP_CONFIRMATION_THRESHOLD
    acceptance = {
        "rule": (
            "each variant's independent verdict must reproduce the checker truth at "
            f">= {PER_VARIANT_MATCH_THRESHOLD}, and the whole-pair flip must be independently "
            f"confirmed at >= {FLIP_CONFIRMATION_THRESHOLD}"
        ),
        "thresholds": {
            "per_variant_match": PER_VARIANT_MATCH_THRESHOLD,
            "independent_flip_confirmation": FLIP_CONFIRMATION_THRESHOLD,
        },
        "per_variant_pass": per_variant_pass,
        "flip_confirmation_pass": flip_pass,
        "pass": bool(per_variant_pass and flip_pass),
    }

    output.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": SCHEMA_VERSION,
        "human_execution_status": "reviewer_response_scored_pending_adjudication",
        "human_review_attestation": True,
        "review_pack_handoff_fingerprint_sha256": verification["public_handoff_fingerprint_sha256"],
        "n_review_pairs": len(ordered_ids),
        "response_file": {
            "path": str(Path(response_file).resolve()),
            "sha256": file_sha256(Path(response_file)),
        },
        "per_variant_verdict_match": per_variant,
        "independent_flip_confirmation": flip,
        "reviewer_derived_flip_rate": reviewer_derived_flip,
        "self_reported_flip_agreement": self_report_agreement,
        "acceptance": acceptance,
        "bootstrap": {
            "confidence": confidence,
            "n_resamples": n_resamples,
            "base_seed": seed,
            "resampling_unit": "independent review pair within private source stratum",
        },
        "adjudication": {
            "status": "pending",
            "queue_items": len(queue),
        },
        "external_model_calls": 0,
    }
    report_path = output / "verifier_report.json"
    queue_path = output / "review_adjudication_queue.jsonl"
    _write_json(report_path, report)
    _write_jsonl(queue_path, queue)
    _write_json(
        output / "run_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "files": [
                _file_record(report_path, relative_to=output),
                _file_record(queue_path, relative_to=output),
            ],
            "response_sha256": file_sha256(Path(response_file)),
            "human_review_attestation": True,
        },
    )
    return report


# --- CLI ---


def _path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def build_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build the blinded counterfactual-truth review pack by joining the twelve sampled "
            "intervention pairs. Offline; emits blank templates only."
        )
    )
    parser.add_argument("--output-root", type=_path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--materialized-root", type=_path, default=DEFAULT_MATERIALIZED_ROOT)
    parser.add_argument(
        "--human-validation-root",
        type=_path,
        default=DEFAULT_HUMAN_VALIDATION_ROOT,
        help="answer key used only to assert the twelve pairs match the agreement pack",
    )
    parser.add_argument("--no-human-validation-link", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sample-size", type=int, default=hv.DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--intervention-quota", type=int, default=hv.DEFAULT_INTERVENTION_QUOTA)
    parser.add_argument("--frozen-date", default="2026-07-12")
    verification = parser.add_mutually_exclusive_group()
    verification.add_argument("--verify-only", action="store_true")
    verification.add_argument("--public-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.public_only:
            result = verify_public_pack(args.output_root)
        elif args.verify_only:
            result = verify_review_pack(args.output_root, require_private=True)
        else:
            result = build_review_pack(
                repo_root=REPO_ROOT,
                output_root=args.output_root,
                materialized_root=args.materialized_root,
                human_validation_root=(
                    None if args.no_human_validation_link else args.human_validation_root
                ),
                seed=args.seed,
                sample_size=args.sample_size,
                intervention_quota=args.intervention_quota,
                frozen_date=args.frozen_date,
            )
    except TruthReviewError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("pass", result.get("verification", {}).get("pass", False)) else 1


def score_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Score one completed independent-reviewer JSONL file against the checker-compiled "
            "truth flip. Never creates reviews."
        )
    )
    parser.add_argument("--review-root", type=_path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--responses", type=_path, required=True)
    parser.add_argument(
        "--out-dir", type=_path, required=True, help="must be below REVIEW_ROOT/ai_auditor_private"
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--confidence", type=float, default=DEFAULT_BOOTSTRAP_CONFIDENCE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--confirm-independent-human-reviewer",
        action="store_true",
        help="required attestation that an independent human completed the review",
    )
    args = parser.parse_args(argv)
    try:
        report = score_review(
            review_root=args.review_root,
            response_file=args.responses,
            output_dir=args.out_dir,
            human_review_attested=args.confirm_independent_human_reviewer,
            n_resamples=args.bootstrap_resamples,
            confidence=args.confidence,
            seed=args.seed,
        )
    except TruthReviewError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0
