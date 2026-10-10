"""minaudit.commitments — chain verification helpers.

Implements the integrity semantics of DESIGN.md §4 over a :class:`schema.View`:

* ``verify_step(view, step_id) -> "verified" | "tampered" | "unverifiable"``
* ``verify_chain(view) -> {step_id: status}``

A step is **verifiable** iff every one of its leaves is either ``KEEP_RAW``
(so the original content is recomputable) or carries a retained ``commitment``
produced by re-committing at write time (MinAudit / hash_everything do this;
naive redaction / summary do not — they leave non-raw leaves with no
commitment and therefore destroy verifiability).

For a verifiable step we compare the disclosed
``StepIntegrity.content_hash_at_disclosure`` (recomputed by the trusted view
builder over the *stored*, possibly post-hoc mutated step content) against the
recorded ``ChainRecord.integrity_hash`` (computed at write time over the
*original* content).  A generator that mutates a leaf without recomputing the
hash therefore yields a mismatch -> ``"tampered"``.  This is the real mechanism
by which committed methods detect tampering while raw redaction (no commitment)
cannot even attempt it.

This module reads ONLY the View's disclosed, serialized evidence surface —
``view.integrity()`` (per-step ``StepIntegrity``) and ``view.chain()`` (the
recorded ``ChainRecord``s) — and never ``view.meta`` and never raw leaf values
(amendment §12.1, invariants I10/I13).  Because the evidence it consumes
survives ``View.serialize()/deserialize()``, every verdict is identical on a
round-tripped view.
"""

from __future__ import annotations

from typing import Literal

from minaudit.schema import ChainRecord, StepIntegrity, View

VerifyStatus = Literal["verified", "tampered", "unverifiable"]


def _chain_index(view: View) -> dict[str, ChainRecord]:
    return {rec.step_id: rec for rec in view.chain()}


def _integrity_index(view: View) -> dict[str, StepIntegrity]:
    return {si.step_id: si for si in view.integrity()}


def verify_step(view: View, step_id: str) -> VerifyStatus:
    """Classify one step's integrity. See module docstring for semantics.

    Reads only ``view.chain()`` + ``view.integrity()`` (disclosed evidence).
    """
    rec = _chain_index(view).get(step_id)
    if rec is None:
        # No integrity evidence retained for this step -> cannot verify.
        return "unverifiable"

    si = _integrity_index(view).get(step_id)
    if si is None:
        # Chain record exists but no per-step disclosed integrity evidence -> the
        # view retained no recomputable content for this step.
        return "unverifiable"

    # Any non-raw leaf lacking a commitment breaks verifiability for the step.
    if si.broken_leaves:
        return "unverifiable"

    # A step with no retained recomputable leaves at all is unverifiable
    # (nothing to check against the recorded hash).
    if not (si.raw_leaves or si.committed_leaves):
        return "unverifiable"

    return "verified" if si.content_hash_at_disclosure == rec.integrity_hash else "tampered"


def verify_chain(view: View) -> dict[str, VerifyStatus]:
    """Verify every step in chain order; returns ``{step_id: status}``.

    Iterates in the recorded ``ChainRecord`` order so callers get a
    deterministic mapping; uses only disclosed evidence.
    """
    return {rec.step_id: verify_step(view, rec.step_id) for rec in view.chain()}


def previous_hash_links_intact(view: View) -> bool:
    """True iff each step's ``previous_hash`` matches the prior step's
    ``integrity_hash`` in recorded order (structural chain-linkage check).

    This validates the *recorded* linkage as-stored; combined with
    ``verify_chain`` it distinguishes a clean chain from one whose links were
    also rewritten. It reads only ChainRecords, never raw content and never
    ``view.meta``.
    """
    prev = ""
    for rec in view.chain():
        if rec.previous_hash != prev:
            return False
        prev = rec.integrity_hash
    return True
