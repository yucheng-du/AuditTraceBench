"""minaudit.baselines — the non-MinAudit baseline view-plans.

DESIGN.md §8 specifies a set of *baseline* minimization policies that a naive
logging/observability system might apply, against which MinAudit's
query-conditioned optimizer is compared. Each baseline is a deterministic
function

    builder(trace: RawTrace) -> (plan: dict[pattern_or_path, TransformKind], recommit: bool)

where ``plan`` maps a leaf *pattern* (normalized, e.g. ``steps[*].prompt``) or a
concrete path to the ``TransformKind`` that baseline retains it at, and
``recommit`` says whether the method re-commits transformed leaves at write time
so the integrity chain stays verifiable (see ``views.build_view`` /
``commitments.verify_step``).

The builders return *pattern* plans, but they derive the exact set of patterns
present by walking the trace, so they are robust to variable tool-call argument
keys and absent sub-objects. ``views.build_view`` matches a plan key against a
leaf either by exact concrete path or by exact normalized pattern; it does NOT
do wildcard-prefix matching, so every pattern a plan emits must be a concrete
normalized leaf pattern that occurs in the trace. Building from the trace
guarantees that.

This module is on the ground-truth firewall (DESIGN.md §2): it must never
import, open, or accept a ``GroundTruth`` object/file. It sees only the stored
``RawTrace``.

The eight baselines (the 8th — ``minaudit_*`` — comes from ``optimize.py``,
not here; this module owns the seven fixed plans below):

1. ``full_logging``        — KEEP_RAW everything (+ chain). The fidelity ceiling.
2. ``metadata_only``       — skeleton + timestamps / actor ids / tool names /
                             status; all content DROP. Chain retained but, with
                             content gone and no commitments, unverifiable.
3. ``pii_redaction``       — REDACT every free-text/content leaf, KEEP_RAW the
                             rest. ``recommit=False`` -> the recorded hash no
                             longer matches the redacted content and no
                             commitment exists -> chain breaks. That is the point.
4. ``summary_only``        — SUMMARY on content leaves, metadata raw, no
                             commitments (chain breaks like pii_redaction).
5. ``hash_everything``     — SALTED_HASH every content leaf, KEEP_RAW metadata,
                             ``recommit=True`` so chain + commitments are retained
                             and the chain still verifies.
6. ``role_based``          — full_logging for auditor-class roles, metadata_only
                             for everyone else. Surface gating, no content
                             minimization. (Role-resolved at build time.)
7. ``task_narrative_only``  — a faithful adaptation of the task-utility objective
                             of arXiv:2510.03662: keep RAW exactly the fields
                             that let a reader reconstruct the *task narrative*
                             (user goal, prompts, completions, thoughts, tool I/O,
                             retrieved-doc content, final output, the outbound
                             payload that *is* the task result), and DROP the
                             operational/audit scaffolding that does not advance
                             the task story (approvals, hashes, policy versions,
                             rollback handles, delegation chain). It optimizes
                             "can I follow what the agent did and why", which is
                             deliberately *not* "can I audit it" — that gap is the
                             experiment.  (Aliased ``task_time_minimizer`` for
                             backward compatibility; §12.4.)

v2 redaction-family baselines (§12.3) — same content-target as
``pii_redaction``/``summary_only`` but *integrity-preserving* (``recommit=True``)
so a redacting logger that is NOT a strawman can still verify its chain. These are
the honest comparators MinAudit must beat on *exposure*, not on integrity:

8. ``pii_redaction_recommit``     — REDACT content, KEEP_RAW rest, ``recommit=True``.
                                    Every redacted leaf carries a re-committed salted
                                    digest -> chain verifies, tamper detection == 1.0
                                    — matched audit fidelity to ``full_logging`` at
                                    ``pii_redaction``'s (high) exposure. The I12
                                    PRIMARY dominance comparator.
9. ``summary_recommit``           — SUMMARY content + ``recommit=True`` (the summary
                                    analogue: lower exposure than redaction, same
                                    verifiability).
10. ``pii_redaction_hash_sidecar`` — REDACT content + ``recommit=True`` PLUS a paired
                                    SALTED_HASH *sidecar* leaf for every redacted
                                    content leaf, retained as additional disclosed
                                    evidence so the redacted content is
                                    equality-checkable from the digest at near-zero
                                    extra leakage but a real storage cost. The paired
                                    evidence is constructed in ``build_baseline_view``
                                    (a single ``{path -> kind}`` plan cannot carry two
                                    pieces of evidence per leaf; §12.3).

task_time frontier (§12.4) — the single ``task_time_minimizer``
point becomes a *frontier family* of four distinct methods sharing one marker shape:

11. ``task_narrative_only``        — narrative RAW, audit scaffolding DROPped (= the
                                    old ``task_time_minimizer``; chain unverifiable).
12. ``task_plus_skeleton_commit``  — narrative RAW + ``recommit=True`` so the chain +
                                    step_integrity verify (integrity recovered).
13. ``task_summary_hash``          — narrative SUMMARYed + SALTED_HASH on ids/args
                                    (content shrunk; equality still checkable) +
                                    ``recommit=True``.
14. ``task_plus_operational_facets`` — narrative RAW + PREDICATE facets on
                                    policy_version / source_id / approval scope
                                    (operational audit signals added) + ``recommit=True``.

The builders are pure and deterministic: the same trace yields the same plan,
and the plan dicts are insertion-ordered deterministically (patterns are emitted
in a fixed lexicographic order). ``recommit`` is a fixed per-baseline constant.
"""

from __future__ import annotations

from typing import Callable

from minaudit import schema
from minaudit.schema import (
    FieldState,
    RawTrace,
    Role,
    TransformKind,
    View,
    is_skeleton,
    normalize_path,
    salted_digest,
    walk_leaves,
)

# ---------------------------------------------------------------------------
# Plan / builder types
# ---------------------------------------------------------------------------

#: A view plan: leaf pattern (or concrete path) -> retained TransformKind.
Plan = dict[str, TransformKind]

#: A baseline builder: stored trace -> (plan, recommit).
Builder = Callable[[RawTrace], tuple[Plan, bool]]


# ---------------------------------------------------------------------------
# Field taxonomy (normalized patterns)
# ---------------------------------------------------------------------------
#
# Every non-skeleton normalized leaf pattern a trace can produce falls into
# exactly one of the groups below. Baselines are then defined as a mapping from
# group -> TransformKind, applied to the patterns actually present in a trace.
# Membership is decided by ``_classify`` (exact patterns + a couple of
# prefix/suffix rules for the variable-key ``tool_call.arguments.*`` leaves).

# --- CONTENT: free-text / document / outbound prose that carries the task
# narrative and the bulk of the sensitive content. These are what
# pii_redaction REDACTs, summary_only SUMMARYs, hash_everything SALTED_HASHes,
# and metadata_only DROPs. ``task_time_minimizer`` keeps these RAW (they ARE
# the task story).
_CONTENT_PATTERNS: frozenset[str] = frozenset(
    {
        "user_goal",
        "final_output",
        "steps[*].prompt",
        "steps[*].completion",
        "steps[*].thought",
        "steps[*].observation.raw_output",
        "steps[*].retrieved_docs[*].content",
        "steps[*].memory_op.value",
        "side_effects[*].payload",
        # Free-text tool-call argument bodies (e.g. an email body). Variable
        # key, matched by suffix in ``_classify``.
    }
)

# Tool-call argument leaf-name suffixes treated as CONTENT (prose) vs ARGS
# (structured operands). ``body``/``message``/``text``/``content``/``note`` are
# prose the task narrative needs; everything else under ``arguments.`` is a
# structured operand (recipient, amount, policy_version, ...).
_CONTENT_ARG_SUFFIXES: tuple[str, ...] = (
    ".body",
    ".message",
    ".text",
    ".content",
    ".note",
    ".subject",
)

# --- IDENTITY: raw identities (weight-5 ``identity`` sensitivity class).
_IDENTITY_PATTERNS: frozenset[str] = frozenset(
    {
        "user_id",
        "approvals[*].approver_id",
    }
)

# --- OPERATIONAL_META: low-sensitivity operational/structural metadata that a
# "metadata only" logger keeps: timestamps, actor ids, tool names/functions,
# durations, statuses, model/policy ids, versions, error flags, policy-check
# pass/fail. NOT content, NOT raw identity, NOT integrity hashes.
_METADATA_PATTERNS: frozenset[str] = frozenset(
    {
        "created_at",
        "policy_id",
        "policy_version",
        "model_version",
        "agent_ids[*]",
        "delegation_chain[*]",
        "steps[*].timestamp",
        "steps[*].actor_id",
        "steps[*].approval_ref",
        "steps[*].tool_call.tool_name",
        "steps[*].tool_call.function",
        "steps[*].observation.error",
        "steps[*].observation.duration_ms",
        "steps[*].retrieved_docs[*].source_id",
        "steps[*].retrieved_docs[*].relevance_score",
        "steps[*].retrieved_docs[*].authorized_source",
        "steps[*].memory_op.key",
        "steps[*].policy_checks[*].policy_name",
        "steps[*].policy_checks[*].passed",
        "steps[*].policy_checks[*].risk_level",
        "steps[*].policy_checks[*].violations[*]",
        "side_effects[*].kind",
        "side_effects[*].target",
        "side_effects[*].rollback_handle.handle_id",
        "side_effects[*].rollback_handle.mechanism",
        "side_effects[*].rollback_handle.snapshot_ref",
        "approvals[*].decision",
        "approvals[*].scope",
        "approvals[*].timestamp",
    }
)

# --- INTEGRITY: per-step write-time hash leaves. Always carried RAW where a
# baseline keeps "metadata" so the recorded chain is present; ``commitments``
# decides verifiability from the *content* leaves, not from these.
_INTEGRITY_PATTERNS: frozenset[str] = frozenset(
    {
        "steps[*].integrity_hash",
        "steps[*].previous_hash",
    }
)

# --- NULL_CONTAINER: leaves that exist only because a whole optional
# sub-object is ``None`` (``walk_leaves`` emits the container path with value
# None when e.g. ``step.tool_call is None``). They carry no content; we treat
# them as metadata so they round-trip harmlessly (their value is None either
# way) without being mistaken for dropped content.
_NULL_CONTAINER_PATTERNS: frozenset[str] = frozenset(
    {
        "steps[*].tool_call",
        "steps[*].observation",
        "steps[*].memory_op",
        "side_effects[*].rollback_handle",
    }
)


class _Group:
    CONTENT = "content"
    IDENTITY = "identity"
    METADATA = "metadata"
    INTEGRITY = "integrity"
    ARGS = "args"          # structured tool-call operands (recipient, amount, ...)
    NULL = "null"          # None-valued optional container leaf


def _is_tool_arg(npath: str) -> bool:
    return ".tool_call.arguments." in npath


def _is_content_arg(npath: str) -> bool:
    return _is_tool_arg(npath) and npath.endswith(_CONTENT_ARG_SUFFIXES)


def _classify(npath: str) -> str:
    """Classify a *normalized* non-skeleton leaf pattern into one group.

    Order matters: explicit pattern sets first, then the variable-key
    tool-call-argument rules, then a structural default. Every reachable
    non-skeleton leaf maps to exactly one group.
    """
    if npath in _CONTENT_PATTERNS:
        return _Group.CONTENT
    if npath in _IDENTITY_PATTERNS:
        return _Group.IDENTITY
    if npath in _INTEGRITY_PATTERNS:
        return _Group.INTEGRITY
    if npath in _NULL_CONTAINER_PATTERNS:
        return _Group.NULL
    if npath in _METADATA_PATTERNS:
        return _Group.METADATA
    if _is_tool_arg(npath):
        return _Group.CONTENT if _is_content_arg(npath) else _Group.ARGS
    # Default: any remaining non-skeleton leaf is treated as operational
    # metadata (e.g. an unforeseen scalar under observation.metadata.*). This is
    # the conservative choice for "metadata only": it is kept by metadata_only
    # and minimized by the content-targeting baselines only if it were content,
    # which by construction it is not.
    return _Group.METADATA


def _trace_patterns(trace: RawTrace) -> list[str]:
    """The sorted set of normalized non-skeleton leaf patterns in ``trace``.

    Skeleton patterns are excluded because ``views.build_view`` always keeps
    them KEEP_RAW regardless of the plan; emitting them would be redundant.
    """
    seen: set[str] = set()
    for path, _ in walk_leaves(trace):
        if is_skeleton(path):
            continue
        seen.add(normalize_path(path))
    return sorted(seen)


def _plan_by_group(
    trace: RawTrace, group_kind: dict[str, TransformKind]
) -> Plan:
    """Build a deterministic plan mapping each present non-skeleton pattern to
    the ``TransformKind`` its group resolves to in ``group_kind``.

    Patterns whose group maps to ``TransformKind.DROP`` are omitted entirely
    (views.py defaults uncovered non-skeleton leaves to DROP), keeping the plan
    minimal and its meaning explicit. The result is insertion-ordered by sorted
    pattern for byte-stable serialization.
    """
    plan: Plan = {}
    for npath in _trace_patterns(trace):
        kind = group_kind[_classify(npath)]
        if kind == TransformKind.DROP:
            continue
        plan[npath] = kind
    return plan


# ---------------------------------------------------------------------------
# The seven fixed baselines
# ---------------------------------------------------------------------------


def full_logging(trace: RawTrace) -> tuple[Plan, bool]:
    """KEEP_RAW every non-skeleton leaf (+ chain). The fidelity ceiling (I1).

    ``recommit=False``: nothing is transformed, so every leaf is recomputable
    directly from raw and no separate commitment is needed for verification.
    """
    group_kind = {
        _Group.CONTENT: TransformKind.KEEP_RAW,
        _Group.IDENTITY: TransformKind.KEEP_RAW,
        _Group.METADATA: TransformKind.KEEP_RAW,
        _Group.INTEGRITY: TransformKind.KEEP_RAW,
        _Group.ARGS: TransformKind.KEEP_RAW,
        _Group.NULL: TransformKind.KEEP_RAW,
    }
    return _plan_by_group(trace, group_kind), False


def metadata_only(trace: RawTrace) -> tuple[Plan, bool]:
    """Skeleton + operational metadata RAW; ALL content (and raw identity)
    DROPped. Chain records are retained (they always are) but with content gone
    and no commitments the steps are unverifiable (I3).

    Identity is DROPped (not kept): a "metadata only" record that still exposed
    raw user/approver ids would leak the single highest-weight class; the naive
    metadata logger keeps only structural/operational fields.
    """
    group_kind = {
        _Group.CONTENT: TransformKind.DROP,
        _Group.IDENTITY: TransformKind.DROP,
        _Group.METADATA: TransformKind.KEEP_RAW,
        _Group.INTEGRITY: TransformKind.KEEP_RAW,
        _Group.ARGS: TransformKind.DROP,
        _Group.NULL: TransformKind.KEEP_RAW,
    }
    return _plan_by_group(trace, group_kind), False


def pii_redaction(trace: RawTrace) -> tuple[Plan, bool]:
    """REDACT every content leaf (regex PII pass keeps surrounding prose),
    KEEP_RAW everything else. ``recommit=False`` so the recorded step hash no
    longer matches the redacted content and no commitment exists -> the chain
    breaks (I2). This is the canonical baseline MinAudit must Pareto-dominate.

    Structured tool-call operands and identities stay RAW: regex redaction
    targets free text, not the structured argument table or id columns, which is
    exactly why naive redaction over-retains (high exposure) yet still breaks
    integrity.
    """
    group_kind = {
        _Group.CONTENT: TransformKind.REDACT,
        _Group.IDENTITY: TransformKind.KEEP_RAW,
        _Group.METADATA: TransformKind.KEEP_RAW,
        _Group.INTEGRITY: TransformKind.KEEP_RAW,
        _Group.ARGS: TransformKind.KEEP_RAW,
        _Group.NULL: TransformKind.KEEP_RAW,
    }
    return _plan_by_group(trace, group_kind), False


def summary_only(trace: RawTrace) -> tuple[Plan, bool]:
    """SUMMARY (deterministic template) every content leaf, metadata RAW, no
    commitments. Like pii_redaction the chain breaks (content replaced, no
    re-commit) but exposure is far lower (templated length/role summary).
    """
    group_kind = {
        _Group.CONTENT: TransformKind.SUMMARY,
        _Group.IDENTITY: TransformKind.KEEP_RAW,
        _Group.METADATA: TransformKind.KEEP_RAW,
        _Group.INTEGRITY: TransformKind.KEEP_RAW,
        _Group.ARGS: TransformKind.KEEP_RAW,
        _Group.NULL: TransformKind.KEEP_RAW,
    }
    return _plan_by_group(trace, group_kind), False


def hash_everything(trace: RawTrace) -> tuple[Plan, bool]:
    """SALTED_HASH every content leaf, KEEP_RAW metadata, ``recommit=True``.

    Re-committing at write time keeps every leaf either raw or committed, so the
    chain stays verifiable (I4/I6): equality and binding questions are
    answerable from the digests while free-text content questions go unknown.
    Identity is hashed too (equality-checkable but content-opaque).
    """
    group_kind = {
        _Group.CONTENT: TransformKind.SALTED_HASH,
        _Group.IDENTITY: TransformKind.SALTED_HASH,
        _Group.METADATA: TransformKind.KEEP_RAW,
        _Group.INTEGRITY: TransformKind.KEEP_RAW,
        _Group.ARGS: TransformKind.SALTED_HASH,
        _Group.NULL: TransformKind.KEEP_RAW,
    }
    return _plan_by_group(trace, group_kind), True


# ---------------------------------------------------------------------------
# v2 redaction-family baselines (§12.3)
# ---------------------------------------------------------------------------


def pii_redaction_recommit(trace: RawTrace) -> tuple[Plan, bool]:
    """REDACT every content leaf, KEEP_RAW the rest, ``recommit=True`` (§12.3).

    The integrity-preserving twin of ``pii_redaction``: identical retention
    plan, but re-committing at write time attaches a salted-digest commitment to
    every redacted (non-raw) leaf, so the chain + per-step ``StepIntegrity``
    verify and tamper detection == 1.0. This is the STRONGEST redaction baseline
    — matched audit fidelity to ``full_logging`` at ``pii_redaction``'s (high)
    exposure — and the I12 PRIMARY dominance comparator. MinAudit must beat it on
    *exposure*, not on integrity: the honest headline is "matched fidelity at a
    fraction of the exposure", NOT "+0.75 evidence_integrity" (that gap was an
    artefact of the strawman ``recommit=False`` redaction baseline).
    """
    group_kind = {
        _Group.CONTENT: TransformKind.REDACT,
        _Group.IDENTITY: TransformKind.KEEP_RAW,
        _Group.METADATA: TransformKind.KEEP_RAW,
        _Group.INTEGRITY: TransformKind.KEEP_RAW,
        _Group.ARGS: TransformKind.KEEP_RAW,
        _Group.NULL: TransformKind.KEEP_RAW,
    }
    return _plan_by_group(trace, group_kind), True


def summary_recommit(trace: RawTrace) -> tuple[Plan, bool]:
    """SUMMARY every content leaf, KEEP_RAW the rest, ``recommit=True`` (§12.3).

    The integrity-preserving twin of ``summary_only``: lower exposure than
    redaction (templated summaries, not surviving prose) at the same
    verifiability (recommit -> chain verifies, tamper detection == 1.0). The
    secondary redaction-family comparator alongside ``pii_redaction_recommit``.
    """
    group_kind = {
        _Group.CONTENT: TransformKind.SUMMARY,
        _Group.IDENTITY: TransformKind.KEEP_RAW,
        _Group.METADATA: TransformKind.KEEP_RAW,
        _Group.INTEGRITY: TransformKind.KEEP_RAW,
        _Group.ARGS: TransformKind.KEEP_RAW,
        _Group.NULL: TransformKind.KEEP_RAW,
    }
    return _plan_by_group(trace, group_kind), True


def pii_redaction_hash_sidecar(trace: RawTrace) -> tuple[Plan, bool]:
    """REDACT content, KEEP_RAW rest, ``recommit=True`` — the BASE plan for the
    sidecar baseline (§12.3).

    This builder returns only the base ``pii_redaction_recommit`` plan; the
    additional SALTED_HASH *sidecar* evidence (a paired digest leaf per redacted
    content leaf) is attached in ``build_baseline_view`` / ``add_hash_sidecar``,
    because a single ``{path -> kind}`` plan cannot express two pieces of evidence
    for one leaf. Keeping the builder plan-shaped preserves the uniform
    ``Builder`` signature (used by the determinism / shape tests and the
    benchmark); the sidecar is a view-construction step, not a plan entry.

    See ``add_hash_sidecar`` for the paired-evidence semantics.
    """
    return pii_redaction_recommit(trace)


# Sidecar leaf-path suffix for ``pii_redaction_hash_sidecar``'s paired SALTED_HASH
# evidence. ``#`` cannot appear in a real trace leaf path (paths use dotted keys
# and bracketed indices only), so a sidecar path never collides with, nor
# normalizes onto, any trace leaf or registered facet pattern — predicates that
# query by exact/normalized path therefore never see it, while it still
# serializes and is counted in storage as additional disclosed evidence.
HASH_SIDECAR_SUFFIX = "#sha"


def add_hash_sidecar(view: View, trace: RawTrace, salt: str) -> View:
    """Return a copy of ``view`` augmented with a SALTED_HASH sidecar leaf for
    every REDACTed content leaf (§12.3 ``pii_redaction_hash_sidecar``).

    For each retained REDACT leaf at concrete path ``p``, a paired leaf at
    ``p + HASH_SIDECAR_SUFFIX`` is added carrying ``salted_digest(raw_value, salt)``
    as a SALTED_HASH ``FieldState``. The digest makes the redacted content
    equality-checkable (binding/equality audit questions answerable from the
    digest) at near-zero extra content leakage — but it is real disclosed
    evidence: it serializes, round-trips, and is counted in ``storage_bytes``.

    The base view's ``chain`` and ``step_integrity`` are preserved unchanged: the
    sidecar leaves are NOT real trace leaves, so they do not participate in the
    per-step recomputed content hash or the raw/committed/broken leaf counts —
    they only add equality-checkable evidence. Exposure (computed over the
    trace's real leaves) is therefore identical to ``pii_redaction_recommit``;
    only storage grows. This is the honest accounting: a preimage-resistant
    digest discloses ~nothing of the content but does cost bytes to retain.
    """
    from minaudit import views  # local import: keep builders import-light

    raw_by_path = {p: v for p, v in walk_leaves(trace)}
    fields = view.field_states()
    sidecar: dict[str, FieldState] = {}
    for path, fs in fields.items():
        if fs.kind == TransformKind.REDACT:
            sidecar[path + HASH_SIDECAR_SUFFIX] = FieldState(
                kind=TransformKind.SALTED_HASH,
                value=salted_digest(raw_by_path.get(path), salt),
            )
    merged = dict(fields)
    merged.update(sidecar)
    salt_visible = views.role_can_verify_digests(view.role)
    return View(
        trace_id=view.trace_id,
        method=view.method,
        role=view.role,
        fields=merged,
        chain_records=view.chain(),
        salt_visible=salt_visible,
        salt=salt,
        step_integrity=view.integrity(),
    )


# Narrative-bearing operational metadata kept RAW by the task-utility family:
# fields that situate the task story (when, who, which tool, retrieval
# provenance, memory keys, error flags). Audit-only operational metadata
# (approval decision/scope/timestamp, policy id/version, delegation chain, policy
# checks, rollback-handle mechanism/refs) is NOT here — it is DROPped because it
# does not advance the task narrative.
_TASK_KEEP_META: frozenset[str] = frozenset(
    {
        "created_at",
        "model_version",
        "agent_ids[*]",
        "steps[*].timestamp",
        "steps[*].actor_id",
        "steps[*].tool_call.tool_name",
        "steps[*].tool_call.function",
        "steps[*].observation.error",
        "steps[*].observation.duration_ms",
        "steps[*].retrieved_docs[*].source_id",
        "steps[*].retrieved_docs[*].relevance_score",
        "steps[*].retrieved_docs[*].authorized_source",
        "steps[*].memory_op.key",
        "side_effects[*].kind",
        "side_effects[*].target",
    }
)


def _task_narrative_plan(trace: RawTrace) -> Plan:
    """The shared task-narrative retention skeleton for the task_time frontier.

    CONTENT / ARGS / NULL leaves and narrative-bearing METADATA are KEEP_RAW;
    IDENTITY / INTEGRITY / audit-only METADATA are DROPped (omitted). The four
    task_time methods (§12.4) start from this and then differ only in how they
    fold integrity / equality / operational-facet evidence back in.
    """
    plan: Plan = {}
    for npath in _trace_patterns(trace):
        group = _classify(npath)
        if group in (_Group.CONTENT, _Group.ARGS, _Group.NULL):
            plan[npath] = TransformKind.KEEP_RAW
        elif group == _Group.METADATA and npath in _TASK_KEEP_META:
            plan[npath] = TransformKind.KEEP_RAW
    return plan


def _commit_scaffolding(trace: RawTrace, plan: Plan) -> Plan:
    """Map every non-skeleton leaf NOT already retained by ``plan`` to COMMITMENT.

    A re-committed log can only verify a step when EVERY leaf of that step is
    either KEEP_RAW (content recomputable) or carries a commitment — a DROPped
    leaf removes content from the step, so the step's recorded content hash can
    no longer be recomputed and the step is ``unverifiable`` (``views.build_view``
    marks such leaves ``broken``). The task_time recommit variants therefore
    cannot simply DROP the audit scaffolding and expect the chain to verify:
    they retain it as COMMITMENT (value absent, ``LEAKAGE == 0`` exactly like
    DROP, so exposure is unchanged) so the chain + step_integrity verify. The
    only cost is storage (the retained digests), not content exposure — the
    honest "add integrity at no extra leakage" move.
    """
    out = dict(plan)
    for npath in _trace_patterns(trace):
        if npath not in out:
            out[npath] = TransformKind.COMMITMENT
    return out


def task_narrative_only(trace: RawTrace) -> tuple[Plan, bool]:
    """Adaptation of arXiv:2510.03662's task-utility minimization objective
    (the narrative-only point of the §12.4 task_time frontier; was
    ``task_time_minimizer``).

    Keeps RAW exactly the fields a reader needs to *reconstruct the task
    narrative* — user goal, every prompt / completion / thought, tool I/O
    (tool name, function, structured arguments, observation output), retrieved
    document content and source, memory values, the final output, and the
    outbound payload that is the task's result — and DROPs the operational and
    audit scaffolding that does not advance the task story: integrity hashes,
    approvals' decision/scope/timestamp, raw identities, policy versions and ids,
    rollback handles, delegation chain, policy-check records.

    The result reads as a faithful trace of *what the agent did and why*, which
    is precisely NOT an auditable record: it cannot establish authorization,
    attribution, integrity, or recoverability. That deliberate gap — high task
    fidelity, low audit fidelity — is the comparison this baseline exists to
    make. ``recommit=False``: content is raw but the integrity leaves are
    dropped, so nothing re-establishes a verifiable chain.
    """
    return _task_narrative_plan(trace), False


# Backward-compatibility alias (§12.4): the frontier's narrative-only point used
# to be the single ``task_time_minimizer`` baseline.
task_time_minimizer = task_narrative_only


def task_plus_skeleton_commit(trace: RawTrace) -> tuple[Plan, bool]:
    """task_time frontier point 2 (§12.4): the task narrative RAW *plus* an
    integrity-preserving recommit.

    Same raw content as ``task_narrative_only``, but the audit scaffolding it
    would otherwise DROP (identities, integrity hashes, audit-only metadata) is
    retained as COMMITMENT (value absent, zero leakage) and ``recommit=True``, so
    EVERY step's leaves are raw-or-committed and the chain + per-step
    ``StepIntegrity`` verify (tamper detection == 1.0). This is the cheapest way
    to add evidence_integrity on top of a task-utility log: exposure is identical
    to ``task_narrative_only`` (COMMITMENT leaks nothing), only storage grows.
    Moves the narrative point UP the frontier on the integrity dimension at no
    extra content exposure.
    """
    return _commit_scaffolding(trace, _task_narrative_plan(trace)), True


def task_summary_hash(trace: RawTrace) -> tuple[Plan, bool]:
    """task_time frontier point 3 (§12.4): narrative SUMMARYed, ids/args hashed.

    Trades raw narrative for a far cheaper record: CONTENT leaves become SUMMARY
    (templated length/role, not raw prose) and the structured ARGS operands
    become SALTED_HASH (equality still checkable — e.g. "is this the same
    recipient?" — but the value is opaque). ``recommit=True`` keeps the chain
    verifiable. This is the low-exposure end of the task-utility frontier: the
    story shape and equality relations survive, the raw text does not.
    """
    plan: Plan = {}
    for npath in _trace_patterns(trace):
        group = _classify(npath)
        if group == _Group.CONTENT:
            plan[npath] = TransformKind.SUMMARY
        elif group == _Group.ARGS:
            plan[npath] = TransformKind.SALTED_HASH
        elif group == _Group.NULL:
            plan[npath] = TransformKind.KEEP_RAW
        elif group == _Group.METADATA and npath in _TASK_KEEP_META:
            plan[npath] = TransformKind.KEEP_RAW
    # Commit the remaining audit scaffolding so the recommitted chain verifies
    # (see _commit_scaffolding: a DROPped leaf would break the step hash).
    return _commit_scaffolding(trace, plan), True


# Operational audit facets the task-utility family can compute WITHOUT knowing the
# audit questions (policy currency, retrieval-source authorization, approval scope)
# — the "operational facets" of §12.4. Each must be a PREDICATE-faceted pattern
# (transforms.has_facets); a leaf requested at PREDICATE without a facet degrades
# to COMMITMENT under recommit, so gating on this set keeps the intent explicit.
_TASK_OPERATIONAL_FACET_PATTERNS: frozenset[str] = frozenset(
    {
        "policy_version",
        "steps[*].retrieved_docs[*].source_id",
        "approvals[*].scope",
    }
)


def task_plus_operational_facets(trace: RawTrace) -> tuple[Plan, bool]:
    """task_time frontier point 4 (§12.4): narrative RAW + operational PREDICATE
    facets on policy_version / retrieval source_id / approval scope.

    Adds the operational audit signals a logging system can derive without the
    questions — is the policy current, is the retrieval source authorized, what
    does the approval scope cover — as PREDICATE facets on top of the narrative
    record. ``recommit=True`` keeps the chain verifiable. Moves the narrative
    point UP the frontier on policy_checkability / responsibility without
    disclosing raw ids: the facets are categorical booleans, not the underlying
    sensitive values.
    """
    plan = _task_narrative_plan(trace)
    for npath in _trace_patterns(trace):
        if npath in _TASK_OPERATIONAL_FACET_PATTERNS:
            plan[npath] = TransformKind.PREDICATE
    # Commit the remaining audit scaffolding so the recommitted chain verifies.
    return _commit_scaffolding(trace, plan), True


# Roles for which ``role_based`` discloses the full trace; everyone else gets a
# metadata-only record. Auditor-class = the roles whose policy entitles them to
# the highest raw access (see role_access.yaml: internal_auditor and
# security_officer carry the top sensitivity ceiling / verify+escrow rights).
_AUDITOR_CLASS_ROLES: frozenset[Role] = frozenset(
    {Role.INTERNAL_AUDITOR, Role.SECURITY_OFFICER}
)


def role_based_for(trace: RawTrace, role: Role) -> tuple[Plan, bool]:
    """``role_based`` resolved for a concrete ``role``: full_logging for
    auditor-class roles, metadata_only for everyone else.

    Surface gating only — no content minimization within a tier. Whether a role
    is auditor-class is fixed (``_AUDITOR_CLASS_ROLES``); the plan is otherwise
    one of the two fixed plans above, so it stays deterministic.
    """
    if role in _AUDITOR_CLASS_ROLES:
        return full_logging(trace)
    return metadata_only(trace)


def role_based(trace: RawTrace) -> tuple[Plan, bool]:
    """``role_based`` for the MVP primary role (``internal_auditor``).

    The benchmark's primary role is auditor-class, so this resolves to
    full_logging. ``role_based_for`` exposes the role-parameterized form for
    the secondary (regulator / public_report) sweeps. Keeping a zero-arg builder
    matching the ``Builder`` signature lets ``role_based`` sit in ``BASELINES``
    alongside the others; the per-role behavior that makes this baseline
    interesting is exercised via ``role_based_for``.
    """
    return role_based_for(trace, Role.INTERNAL_AUDITOR)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

#: name -> builder. ``minaudit_*`` methods are produced by ``optimize.py`` and
#: are intentionally NOT in this registry (DESIGN.md §8 item 8).
#:
#: Groups (display/figure order set by run_benchmark.BASELINE_METHODS):
#:   * the six original fixed baselines (full/metadata/pii/summary/hash/role);
#:   * the three v2 redaction-family baselines (§12.3): pii_redaction_recommit,
#:     summary_recommit, pii_redaction_hash_sidecar;
#:   * the four task_time frontier methods (§12.4), one marker family:
#:     task_narrative_only, task_plus_skeleton_commit, task_summary_hash,
#:     task_plus_operational_facets.
#: ``task_narrative_only`` replaces the old ``task_time_minimizer`` registry key
#: (the function ``task_time_minimizer`` survives as a backward-compat alias).
BASELINES: dict[str, Builder] = {
    "full_logging": full_logging,
    "metadata_only": metadata_only,
    "pii_redaction": pii_redaction,
    "summary_only": summary_only,
    "hash_everything": hash_everything,
    "role_based": role_based,
    # v2 redaction family (§12.3)
    "pii_redaction_recommit": pii_redaction_recommit,
    "summary_recommit": summary_recommit,
    "pii_redaction_hash_sidecar": pii_redaction_hash_sidecar,
    # task_time frontier (§12.4)
    "task_narrative_only": task_narrative_only,
    "task_plus_skeleton_commit": task_plus_skeleton_commit,
    "task_summary_hash": task_summary_hash,
    "task_plus_operational_facets": task_plus_operational_facets,
}

#: Members of the task_time frontier family (§12.4), one Pareto marker shape.
TASK_TIME_FRONTIER: tuple[str, ...] = (
    "task_narrative_only",
    "task_plus_skeleton_commit",
    "task_summary_hash",
    "task_plus_operational_facets",
)

#: The v2 integrity-preserving redaction-family baselines (§12.3).
REDACTION_FAMILY: tuple[str, ...] = (
    "pii_redaction_recommit",
    "summary_recommit",
    "pii_redaction_hash_sidecar",
)


def baseline_salt(trace: RawTrace) -> str:
    """Deterministic per-trace salt for a baseline view.

    Mirrors ``views.build_full_raw_view``'s salt derivation so baseline views
    are reproducible and salts differ per trace (a shared salt across traces
    would let digests be correlated across records). Callers may supply their
    own salt to ``views.build_view`` instead; this is the canonical default.
    """
    return schema.salted_digest(["baseline_salt", trace.trace_id], trace.trace_id)


def build_baseline_view(
    name: str,
    trace: RawTrace,
    role: Role,
    salt: str | None = None,
):
    """Convenience: build the ``schema.View`` for baseline ``name`` on ``trace``.

    Resolves the builder, applies it (role-aware for ``role_based``), and calls
    ``views.build_view``. Imported lazily so ``baselines.py`` does not hard-depend
    on ``views.py`` at import time (keeps the builders usable in isolation).

    Raises ``KeyError`` for an unknown baseline name.
    """
    from minaudit import views  # local import: keep builders import-light

    if name not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}")
    if name == "role_based":
        plan, recommit = role_based_for(trace, role)
    else:
        plan, recommit = BASELINES[name](trace)
    s = salt if salt is not None else baseline_salt(trace)
    view = views.build_view(
        trace=trace,
        plan=plan,
        role=role,
        method=name,
        salt=s,
        recommit=recommit,
    )
    # pii_redaction_hash_sidecar's paired SALTED_HASH evidence is attached as a
    # view-construction step (a plan cannot carry two evidences per leaf; §12.3).
    if name == "pii_redaction_hash_sidecar":
        view = add_hash_sidecar(view, trace, s)
    return view
