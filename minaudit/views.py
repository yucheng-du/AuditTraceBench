"""minaudit.views — build a transformed View from a RawTrace + per-field plan.

``build_view`` is the only place that turns a stored ``RawTrace`` plus a
``{path -> TransformKind}`` plan into a :class:`schema.View`. It is the
legitimate point at which the logging system sees raw data and decides what to
*retain*; the resulting View is what predicates and metrics see.

Firewall (DESIGN.md §2): this module must never import, open, or accept a
``GroundTruth`` object. It takes only the stored trace, a plan, a role, and a
salt.

Plan resolution rules (DESIGN.md §4):
* Plan keys may be normalized patterns (``steps[*].prompt``) or concrete paths
  (``steps[3].prompt``). A concrete-path entry overrides a pattern entry.
* Skeleton paths (``schema.SKELETON_PATTERNS``) are ALWAYS ``KEEP_RAW``.
* Any non-skeleton leaf not covered by the plan defaults to ``DROP``.
* ``recommit=True`` attaches a ``schema.salted_digest`` commitment to every
  transformed (non-KEEP_RAW, non-DROP... see below) field so the chain stays
  verifiable; ``recommit=False`` attaches none.
* ``ChainRecord``s are always copied from the stored trace.
* Salt visibility comes from ``role_access.yaml::can_verify_digests``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml

from minaudit import schema, transforms
from minaudit.schema import (
    ChainRecord,
    FieldState,
    RawTrace,
    Role,
    StepIntegrity,
    TransformKind,
    View,
    is_skeleton,
    normalize_path,
    salted_digest,
    walk_leaves,
)

_ROLE_ACCESS_PATH = Path(__file__).resolve().parent.parent / "policies" / "role_access.yaml"


def _load_role_access() -> dict[str, dict[str, Any]]:
    with _ROLE_ACCESS_PATH.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data["roles"]


_ROLE_ACCESS: dict[str, dict[str, Any]] = _load_role_access()


def role_can_verify_digests(role: Role) -> bool:
    return bool(_ROLE_ACCESS.get(role.value, {}).get("can_verify_digests", False))


def role_can_hold_pointer_keys(role: Role) -> bool:
    return bool(_ROLE_ACCESS.get(role.value, {}).get("can_hold_pointer_keys", False))


def role_max_raw_sensitivity_weight(role: Role) -> int:
    return int(_ROLE_ACCESS.get(role.value, {}).get("max_raw_sensitivity_weight", 0))


# Transform kinds whose retained payload carries no recoverable raw content and
# therefore do NOT need a separate commitment for verifiability: DROP has
# nothing; COMMITMENT already *is* a commitment. Every other non-raw kind gets
# a commitment under recommit=True.
_NO_RECOMMIT_KINDS: frozenset[TransformKind] = frozenset(
    {TransformKind.DROP, TransformKind.KEEP_RAW}
)


def _resolve_kind(
    concrete_path: str,
    normalized: str,
    plan: dict[str, TransformKind],
) -> TransformKind:
    """Resolve the TransformKind for a leaf: concrete plan key overrides a
    normalized-pattern key; skeleton always KEEP_RAW; otherwise DROP."""
    if is_skeleton(concrete_path):
        return TransformKind.KEEP_RAW
    if concrete_path in plan:
        return plan[concrete_path]
    if normalized in plan:
        return plan[normalized]
    return TransformKind.DROP


def _step_index_of(path: str) -> Optional[int]:
    """Concrete step index a leaf belongs to, or None if not under steps[]."""
    if not path.startswith("steps["):
        return None
    try:
        return int(path[len("steps[") : path.index("]")])
    except (ValueError, IndexError):
        return None


def build_view(
    trace: RawTrace,
    plan: dict[str, TransformKind],
    role: Role,
    method: str,
    salt: str,
    recommit: bool,
) -> View:
    """Build a :class:`View` from a stored trace under a per-field plan.

    See module docstring for the resolution rules. The returned View carries the
    per-step integrity evidence as a serialized, storage-counted
    :class:`schema.StepIntegrity` list (amendment §12.1): a
    ``content_hash_at_disclosure`` recomputed over the *stored* (possibly
    mutated) step content plus per-step raw / committed / broken leaf counts.
    ``commitments.py`` and predicates derive every integrity verdict from this
    via ``View.integrity()`` (and ``chain()``), never from ``View.meta`` — meta
    holds only evaluation conveniences that do NOT round-trip the serialized
    view (invariant I10).
    """
    workflow = trace.workflow
    leaves = walk_leaves(trace)

    fields: dict[str, FieldState] = {}
    # step_id -> {"raw": [paths], "commit": [paths], "broken": [paths]}
    step_leaf_status: dict[str, dict[str, list[str]]] = {}
    # Paths where PREDICATE was requested but no facet is registered: those
    # leaves carry no extractable facet, so they degrade to DROP. Recorded
    # (not silent) so the degradation is auditable.
    predicate_unavailable: list[str] = []

    # Map concrete step index -> step_id (skeleton, always raw/known).
    step_ids: dict[int, str] = {
        i: step.step_id for i, step in enumerate(trace.steps)
    }

    for path, raw_value in leaves:
        normalized = normalize_path(path)
        kind = _resolve_kind(path, normalized, plan)

        # PREDICATE is only defined for paths in the facet registry; a request
        # on an unfaceted leaf yields no facets, so it cannot be served as a
        # PREDICATE.  We degrade it (recorded, never silent):
        #   * recommit=True  -> COMMITMENT: the method is integrity-preserving,
        #     so the leaf still carries a salted commitment (value stays absent,
        #     LEAKAGE == 0, same as DROP for exposure) and the step remains
        #     chain-verifiable.  Degrading to DROP here would strip the
        #     commitment and silently break tamper detection for any step that
        #     owns such a leaf (cf. I6).
        #   * recommit=False -> DROP: no integrity is being preserved anyway, so
        #     the leaf is simply absent.
        if kind == TransformKind.PREDICATE and not transforms.has_facets(path):
            predicate_unavailable.append(path)
            kind = TransformKind.COMMITMENT if recommit else TransformKind.DROP

        value = transforms.transform_value(kind, path, raw_value, workflow, salt)

        commitment: Optional[str] = None
        if kind == TransformKind.COMMITMENT:
            commitment = salted_digest(raw_value, salt)
        elif recommit and kind not in _NO_RECOMMIT_KINDS:
            commitment = salted_digest(raw_value, salt)

        key_roles: list[str] = []
        if kind == TransformKind.ENCRYPTED_POINTER:
            key_roles = sorted(
                r for r, cfg in _ROLE_ACCESS.items()
                if cfg.get("can_hold_pointer_keys", False)
            )
            # §12.8 (fix F12): the retained payload for a pointer is its DISCLOSED
            # resolver entry (pointer id + target_exists + salted digest_of_raw +
            # key_roles), not a bare pointer string.  It rides in FieldState.value
            # so it round-trips through View.serialize() (I10) and lets
            # predicates._replayable VERIFY a dereference instead of assuming one.
            value = transforms.build_pointer_resolver(path, raw_value, salt, key_roles)

        fields[path] = FieldState(
            kind=kind,
            value=value,
            commitment=commitment,
            key_roles=key_roles,
        )

        # Integrity bookkeeping per owning step.
        idx = _step_index_of(path)
        if idx is not None and idx in step_ids:
            sid = step_ids[idx]
            bucket = step_leaf_status.setdefault(
                sid, {"raw": [], "commit": [], "broken": []}
            )
            if kind == TransformKind.KEEP_RAW:
                bucket["raw"].append(path)
            elif commitment is not None:
                bucket["commit"].append(path)
            else:
                # non-raw leaf without a commitment -> verifiability destroyed
                bucket["broken"].append(path)

    # Cross-field join facets (§12.9): a logging system holds the whole trace at
    # write time, so recipient<->record, approval-timing, and engine-vs-root
    # policy joins are legitimate derived attributes computed here and merged into
    # the PREDICATE FieldState of the leaf they ride on.  Only PREDICATE fields are
    # enriched (a join facet is content-free boolean metadata; it never resurrects
    # a dropped/hashed leaf), so this changes nothing for non-PREDICATE retentions.
    join_facets = transforms.compute_join_facets(schema.to_jsonable(trace), workflow)
    for path, extra in join_facets.items():
        fs = fields.get(path)
        if fs is not None and fs.kind == TransformKind.PREDICATE and isinstance(fs.value, dict):
            merged = dict(fs.value)
            merged.update(extra)
            fields[path] = FieldState(
                kind=fs.kind,
                value=merged,
                commitment=fs.commitment,
                key_roles=fs.key_roles,
            )

    chain_records = [
        ChainRecord(
            step_id=step.step_id,
            integrity_hash=step.integrity_hash,
            previous_hash=step.previous_hash,
        )
        for step in trace.steps
    ]

    # Disclosed per-step integrity evidence (§12.1).  ``content_hash_at_disclosure``
    # is recomputed over the STORED (possibly mutated) step content; comparing it
    # against the write-time ChainRecord.integrity_hash detects post-hoc tampering
    # without needing raw values present in a non-raw View.  The raw / committed /
    # broken leaf counts let the verifier decide whether a step is recomputable at
    # all (any broken leaf -> verifiability destroyed).  This is serialized with
    # the view and counted in storage; the digest leaks zero content.
    step_integrity = [
        StepIntegrity(
            step_id=step.step_id,
            content_hash_at_disclosure=schema.step_content_hash(step),
            raw_leaves=len(step_leaf_status.get(step.step_id, {}).get("raw", ())),
            committed_leaves=len(step_leaf_status.get(step.step_id, {}).get("commit", ())),
            broken_leaves=len(step_leaf_status.get(step.step_id, {}).get("broken", ())),
        )
        for step in trace.steps
    ]

    # ``meta`` keeps ONLY evaluation conveniences (never serialized, never read by
    # predicates / commitments.py — invariant I13).  Everything an integrity
    # verdict needs now lives in ``step_integrity`` (disclosed, round-tripped).
    meta = {
        "workflow": workflow,
        "recommit": recommit,
        "predicate_unavailable": sorted(predicate_unavailable),
    }

    salt_visible = role_can_verify_digests(role)
    return View(
        trace_id=trace.trace_id,
        method=method,
        role=role,
        fields=fields,
        chain_records=chain_records,
        salt_visible=salt_visible,
        salt=salt,
        meta=meta,
        step_integrity=step_integrity,
    )


def build_full_raw_view(trace: RawTrace, role: Role) -> View:
    """A View that keeps every non-skeleton leaf RAW (the ``full_logging`` plan).

    Equivalent to a plan mapping every leaf to ``KEEP_RAW``. Salt is derived
    deterministically from the trace id so digests/commitments are stable; with
    everything raw no commitments are attached.
    """
    salt = salted_digest(["full_raw_salt", trace.trace_id], trace.trace_id)
    leaves = walk_leaves(trace)
    plan: dict[str, TransformKind] = {
        path: TransformKind.KEEP_RAW for path, _ in leaves
    }
    return build_view(
        trace=trace,
        plan=plan,
        role=role,
        method="full_logging",
        salt=salt,
        recommit=False,
    )
