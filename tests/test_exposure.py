"""Tests for minaudit.exposure."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _fixtures as F  # noqa: E402
from minaudit import exposure, views  # noqa: E402
from minaudit.schema import (  # noqa: E402
    Role,
    TransformKind,
    is_skeleton,
    normalize_path,
    walk_leaves,
)


def _plan_all(trace, kind: TransformKind) -> dict[str, TransformKind]:
    return {
        normalize_path(p): kind
        for p, _ in walk_leaves(trace)
        if not is_skeleton(p)
    }


# --- sensitivity classification --------------------------------------------


def test_sensitivity_class_lookup() -> None:
    assert exposure.sensitivity_class("user_id") == "identity"
    assert exposure.sensitivity_class("steps[2].prompt") == "free_text"
    assert exposure.sensitivity_class("side_effects[0].target") == "contact"
    assert exposure.sensitivity_class("steps[0].retrieved_docs[1].content") == "doc_content"
    # wildcard pattern: arguments.* -> financial (default per schema)
    assert exposure.sensitivity_class("steps[2].tool_call.arguments.amount") == "financial"
    assert exposure.sensitivity_class("steps[2].tool_call.arguments.recipient") == "financial"
    # structural / unknown -> structural (weight 0)
    assert exposure.sensitivity_class("steps[0].step_id") == "structural"


def test_sensitivity_weight() -> None:
    assert exposure.sensitivity_weight("user_id") == 5
    assert exposure.sensitivity_weight("steps[2].prompt") == 3
    assert exposure.sensitivity_weight("side_effects[0].target") == 4
    assert exposure.sensitivity_weight("steps[0].step_id") == 0


def test_size_factor() -> None:
    assert exposure.size_factor("") == 0.0
    assert exposure.size_factor(None) == 0.0
    assert exposure.size_factor("a") == math.log2(2)
    assert exposure.size_factor("abc") == math.log2(4)
    assert exposure.size_factor(123) == math.log2(1 + len("123"))


# --- normalization ---------------------------------------------------------


def test_full_logging_exposure_is_one() -> None:
    tr = F.build_cs_trace()
    role = Role.INTERNAL_AUDITOR
    v = views.build_full_raw_view(tr, role)
    assert math.isclose(exposure.exposure(v, tr, role), 1.0, rel_tol=1e-12)


def test_all_drop_exposure_is_zero() -> None:
    tr = F.build_cs_trace()
    role = Role.INTERNAL_AUDITOR
    v = views.build_view(tr, {}, role, "metadata_only", "s", recommit=False)
    assert exposure.exposure(v, tr, role) == 0.0


def test_exposure_monotone_in_leakage() -> None:
    # Compare on a single faceted free-text leaf so all kinds are applicable
    # apples-to-apples (PREDICATE degrades to DROP on unfaceted leaves).
    tr = F.build_cs_trace()
    role = Role.INTERNAL_AUDITOR
    leaf = "steps[1].completion"

    def e(kind: TransformKind, recommit: bool) -> float:
        plan = {leaf: kind}
        return exposure.exposure(
            views.build_view(tr, plan, role, "m", "s", recommit), tr, role
        )

    e_drop = e(TransformKind.DROP, False)
    e_hash = e(TransformKind.SALTED_HASH, True)
    e_pred = e(TransformKind.PREDICATE, True)
    e_summ = e(TransformKind.SUMMARY, False)
    e_red = e(TransformKind.REDACT, False)
    e_raw = e(TransformKind.KEEP_RAW, False)
    # ordering follows schema.LEAKAGE on the same leaf.
    assert e_drop == 0.0
    assert 0.0 < e_hash < e_pred < e_summ < e_red < e_raw


def test_redaction_exposure_high() -> None:
    # I2-flavored: REDACT keeps prose -> exposure should be substantial.
    tr = F.build_cs_trace()
    role = Role.INTERNAL_AUDITOR
    v = views.build_view(tr, _plan_all(tr, TransformKind.REDACT), role, "pii", "s", False)
    assert exposure.exposure(v, tr, role) >= 0.6


# --- ENCRYPTED_POINTER role dependence -------------------------------------


def test_encrypted_pointer_keyholder_vs_not() -> None:
    tr = F.build_cs_trace()
    plan = _plan_all(tr, TransformKind.ENCRYPTED_POINTER)
    # key holder: counts as KEEP_RAW -> exposure 1.0 (every leaf at full leakage)
    v_key = views.build_view(tr, plan, Role.INTERNAL_AUDITOR, "ptr", "s", True)
    e_key = exposure.exposure(v_key, tr, Role.INTERNAL_AUDITOR)
    assert math.isclose(e_key, 1.0, rel_tol=1e-12)
    # non key holder: pointer leakage 0.0 -> exposure 0.0
    v_nokey = views.build_view(tr, plan, Role.PUBLIC_REPORT, "ptr", "s", True)
    e_nokey = exposure.exposure(v_nokey, tr, Role.PUBLIC_REPORT)
    assert e_nokey == 0.0
    # developer also cannot hold keys
    v_dev = views.build_view(tr, plan, Role.DEVELOPER, "ptr", "s", True)
    assert exposure.exposure(v_dev, tr, Role.DEVELOPER) == 0.0


# --- disclosure burden -----------------------------------------------------


def test_disclosure_burden_counts_pointers_for_keyholders() -> None:
    tr = F.build_cs_trace()
    plan = {
        "user_id": TransformKind.ENCRYPTED_POINTER,
        "steps[*].prompt": TransformKind.ENCRYPTED_POINTER,
    }
    v = views.build_view(tr, plan, Role.INTERNAL_AUDITOR, "ptr", "s", True)
    # user_id + one prompt leaf per step (3 steps, prompt present-or-None) = 4
    n_prompt = sum(1 for p in v.paths("steps[*].prompt"))
    assert exposure.disclosure_burden(v, Role.INTERNAL_AUDITOR) == 1 + n_prompt
    # public_report cannot hold keys -> 0 burden
    assert exposure.disclosure_burden(v, Role.PUBLIC_REPORT) == 0


def test_disclosure_burden_zero_without_pointers() -> None:
    tr = F.build_cs_trace()
    v = views.build_full_raw_view(tr, Role.INTERNAL_AUDITOR)
    assert exposure.disclosure_burden(v, Role.INTERNAL_AUDITOR) == 0


# --- storage bytes ---------------------------------------------------------


def test_storage_bytes_monotone_and_deterministic() -> None:
    tr = F.build_cs_trace()
    role = Role.INTERNAL_AUDITOR
    full = exposure.storage_bytes(views.build_full_raw_view(tr, role))
    drop = exposure.storage_bytes(views.build_view(tr, {}, role, "md", "s", False))
    assert full > drop > 0
    # deterministic
    again = exposure.storage_bytes(views.build_full_raw_view(tr, role))
    assert again == full


def test_storage_bytes_commitments_add_size() -> None:
    tr = F.build_cs_trace()
    role = Role.INTERNAL_AUDITOR
    plan = {normalize_path(p): TransformKind.SALTED_HASH
            for p, _ in walk_leaves(tr) if not is_skeleton(p)}
    with_commit = exposure.storage_bytes(
        views.build_view(tr, plan, role, "he", "s", recommit=True)
    )
    without_commit = exposure.storage_bytes(
        views.build_view(tr, plan, role, "he", "s", recommit=False)
    )
    assert with_commit > without_commit


# --- determinism: same inputs -> same exposure -----------------------------


def test_exposure_deterministic() -> None:
    tr = F.build_cs_trace()
    role = Role.REGULATOR
    plan = _plan_all(tr, TransformKind.PREDICATE)
    e1 = exposure.exposure(views.build_view(tr, plan, role, "m", "s", True), tr, role)
    e2 = exposure.exposure(views.build_view(tr, plan, role, "m", "s", True), tr, role)
    assert e1 == e2
