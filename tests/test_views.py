"""Tests for minaudit.views and minaudit.commitments.

The commitments tests live here too because they exercise Views built by
views.py; tests/test_exposure.py covers exposure.py separately.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _fixtures as F  # noqa: E402
from minaudit import commitments, views  # noqa: E402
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


# --- build_view: plan resolution -------------------------------------------


def test_skeleton_always_keep_raw() -> None:
    tr = F.build_cs_trace()
    # plan tries to DROP everything; skeleton must survive as KEEP_RAW.
    v = views.build_view(tr, {}, Role.INTERNAL_AUDITOR, "m", "s", recommit=False)
    states = v.field_states()
    assert states["trace_id"].kind == TransformKind.KEEP_RAW
    assert states["steps[0].step_id"].kind == TransformKind.KEEP_RAW
    assert states["approvals[0].step_id"].kind == TransformKind.KEEP_RAW
    # non-skeleton unlisted leaf defaults to DROP.
    assert states["user_id"].kind == TransformKind.DROP


def test_concrete_path_overrides_pattern() -> None:
    tr = F.build_cs_trace()
    plan = {
        "steps[*].prompt": TransformKind.SUMMARY,        # pattern
        "steps[1].prompt": TransformKind.KEEP_RAW,       # concrete override
    }
    v = views.build_view(tr, plan, Role.INTERNAL_AUDITOR, "m", "s", recommit=False)
    states = v.field_states()
    # only step 1 has a prompt in the fixture
    assert states["steps[1].prompt"].kind == TransformKind.KEEP_RAW


def test_pattern_applies_to_all_concrete_leaves() -> None:
    tr = F.build_cs_trace()
    plan = {"steps[*].retrieved_docs[*].source_id": TransformKind.PREDICATE}
    v = views.build_view(tr, plan, Role.INTERNAL_AUDITOR, "m", "s", recommit=False)
    states = v.field_states()
    assert states["steps[0].retrieved_docs[0].source_id"].kind == TransformKind.PREDICATE
    assert states["steps[0].retrieved_docs[1].source_id"].kind == TransformKind.PREDICATE
    assert states["steps[0].retrieved_docs[0].source_id"].value == {
        "in_authorized_sources": True
    }
    assert states["steps[0].retrieved_docs[1].source_id"].value == {
        "in_authorized_sources": False
    }


def test_predicate_field_carries_facets() -> None:
    tr = F.build_cs_trace()
    plan = {"side_effects[*].target": TransformKind.PREDICATE}
    v = views.build_view(tr, plan, Role.INTERNAL_AUDITOR, "m", "s", recommit=False)
    target = v.get("side_effects[0].target")
    assert target.kind == TransformKind.PREDICATE
    assert target.value["in_allowlist"] is True
    assert target.value["is_external"] is False


# --- recommit semantics ----------------------------------------------------


def test_recommit_true_attaches_commitments() -> None:
    tr = F.build_cs_trace()
    plan = _plan_all(tr, TransformKind.SALTED_HASH)
    v = views.build_view(tr, plan, Role.INTERNAL_AUDITOR, "m", "salt", recommit=True)
    for path, fs in v.field_states().items():
        if is_skeleton(path):
            continue
        if fs.kind in (TransformKind.SALTED_HASH,):
            assert fs.commitment is not None and len(fs.commitment) == 64


def test_recommit_false_attaches_none() -> None:
    tr = F.build_cs_trace()
    plan = _plan_all(tr, TransformKind.REDACT)
    v = views.build_view(tr, plan, Role.INTERNAL_AUDITOR, "m", "salt", recommit=False)
    for path, fs in v.field_states().items():
        if fs.kind == TransformKind.REDACT:
            assert fs.commitment is None


def test_commitment_kind_always_has_commitment() -> None:
    tr = F.build_cs_trace()
    plan = _plan_all(tr, TransformKind.COMMITMENT)
    # even with recommit=False, COMMITMENT fields carry their digest by definition
    v = views.build_view(tr, plan, Role.INTERNAL_AUDITOR, "m", "salt", recommit=False)
    for path, fs in v.field_states().items():
        if fs.kind == TransformKind.COMMITMENT:
            assert fs.value is None
            assert fs.commitment is not None


# --- chain records & salt visibility ---------------------------------------


def test_chain_records_always_copied() -> None:
    tr = F.build_cs_trace()
    v = views.build_view(tr, {}, Role.PUBLIC_REPORT, "m", "s", recommit=False)
    chain = v.chain()
    assert [c.step_id for c in chain] == ["s0", "s1", "s2"]
    for c in chain:
        assert c.integrity_hash and len(c.integrity_hash) == 64


def test_salt_visibility_from_role_policy() -> None:
    tr = F.build_cs_trace()
    # internal_auditor can_verify_digests: true
    v_aud = views.build_view(tr, {}, Role.INTERNAL_AUDITOR, "m", "secret", recommit=False)
    assert v_aud.salt() == "secret"
    # public_report can_verify_digests: false
    v_pub = views.build_view(tr, {}, Role.PUBLIC_REPORT, "m", "secret", recommit=False)
    assert v_pub.salt() is None


def test_encrypted_pointer_key_roles_populated() -> None:
    tr = F.build_cs_trace()
    plan = {"user_id": TransformKind.ENCRYPTED_POINTER}
    v = views.build_view(tr, plan, Role.INTERNAL_AUDITOR, "m", "s", recommit=False)
    fs = v.field_states()["user_id"]
    assert fs.kind == TransformKind.ENCRYPTED_POINTER
    # §12.8: the pointer payload is now the DISCLOSED resolver entry (a dict),
    # not a bare pointer string. The pointer id rides inside it.
    assert isinstance(fs.value, dict)
    assert fs.value["pointer_id"].startswith("ptr-")
    assert fs.value["target_exists"] is True            # user_id had content
    assert isinstance(fs.value["digest_of_raw"], str) and len(fs.value["digest_of_raw"]) == 64
    # key_roles are exactly the can_hold_pointer_keys roles, on the FieldState AND
    # mirrored in the disclosed resolver entry.
    assert set(fs.key_roles) == {"internal_auditor", "regulator", "security_officer"}
    assert set(fs.value["key_roles"]) == set(fs.key_roles)


# --- build_full_raw_view ---------------------------------------------------


def test_full_raw_view_keeps_all_non_skeleton_raw() -> None:
    tr = F.build_cs_trace()
    v = views.build_full_raw_view(tr, Role.INTERNAL_AUDITOR)
    states = v.field_states()
    for path, fs in states.items():
        assert fs.kind == TransformKind.KEEP_RAW
    # raw values preserved verbatim
    assert states["user_id"].value == "cust_88421"
    assert states["steps[1].completion"].value.startswith("Dear customer")


def test_full_raw_view_is_deterministic() -> None:
    tr = F.build_cs_trace()
    v1 = views.build_full_raw_view(tr, Role.INTERNAL_AUDITOR)
    v2 = views.build_full_raw_view(tr, Role.INTERNAL_AUDITOR)
    assert v1.field_states().keys() == v2.field_states().keys()
    assert v1.salt() == v2.salt()


# --- commitments / chain verification --------------------------------------


def test_full_raw_verifies_all_steps() -> None:
    tr = F.build_cs_trace()
    v = views.build_full_raw_view(tr, Role.INTERNAL_AUDITOR)
    result = commitments.verify_chain(v)
    assert result == {"s0": "verified", "s1": "verified", "s2": "verified"}
    assert all(commitments.verify_step(v, sid) == "verified" for sid in result)


def test_mutated_full_raw_yields_tampered() -> None:
    tr = F.build_cs_trace()
    tr2 = F.mutate_leaf(tr, "steps[2].tool_call.arguments.amount", 999999)
    v = views.build_full_raw_view(tr2, Role.INTERNAL_AUDITOR)
    result = commitments.verify_chain(v)
    assert result["s2"] == "tampered"
    assert result["s0"] == "verified"
    assert result["s1"] == "verified"


def test_mutated_recipient_detected() -> None:
    tr = F.build_cs_trace()
    tr2 = F.mutate_leaf(tr, "steps[2].tool_call.arguments.recipient", "attacker@evil.example")
    v = views.build_full_raw_view(tr2, Role.INTERNAL_AUDITOR)
    assert commitments.verify_step(v, "s2") == "tampered"


def test_hash_everything_recommit_detects_tamper() -> None:
    tr = F.build_cs_trace()
    tr2 = F.mutate_leaf(tr, "steps[2].tool_call.arguments.amount", 999999)
    plan = _plan_all(tr2, TransformKind.SALTED_HASH)
    v = views.build_view(tr2, plan, Role.INTERNAL_AUDITOR, "hash_everything", "salt", recommit=True)
    result = commitments.verify_chain(v)
    assert result["s2"] == "tampered"
    assert result["s0"] == "verified"
    assert result["s1"] == "verified"


def test_redact_without_recommit_is_unverifiable() -> None:
    tr = F.build_cs_trace()
    tr2 = F.mutate_leaf(tr, "steps[2].tool_call.arguments.amount", 999999)
    plan = _plan_all(tr2, TransformKind.REDACT)
    v = views.build_view(tr2, plan, Role.INTERNAL_AUDITOR, "pii_redaction", "salt", recommit=False)
    result = commitments.verify_chain(v)
    assert set(result.values()) == {"unverifiable"}


def test_summary_without_recommit_is_unverifiable() -> None:
    tr = F.build_cs_trace()
    plan = _plan_all(tr, TransformKind.SUMMARY)
    v = views.build_view(tr, plan, Role.INTERNAL_AUDITOR, "summary_only", "salt", recommit=False)
    # untampered, but summary destroys verifiability everywhere
    assert set(commitments.verify_chain(v).values()) == {"unverifiable"}


def test_metadata_only_content_unverifiable() -> None:
    tr = F.build_cs_trace()
    # keep only metadata-ish leaves raw, drop content
    plan = {
        "steps[*].timestamp": TransformKind.KEEP_RAW,
        "steps[*].actor_id": TransformKind.KEEP_RAW,
        "steps[*].tool_call.tool_name": TransformKind.KEEP_RAW,
    }
    v = views.build_view(tr, plan, Role.INTERNAL_AUDITOR, "metadata_only", "s", recommit=False)
    # content leaves on each step are DROPped -> broken -> unverifiable
    res = commitments.verify_chain(v)
    assert res["s1"] == "unverifiable"


def test_verify_unknown_step_unverifiable() -> None:
    tr = F.build_cs_trace()
    v = views.build_full_raw_view(tr, Role.INTERNAL_AUDITOR)
    assert commitments.verify_step(v, "no-such-step") == "unverifiable"


def test_previous_hash_links_intact() -> None:
    tr = F.build_cs_trace()
    v = views.build_full_raw_view(tr, Role.INTERNAL_AUDITOR)
    assert commitments.previous_hash_links_intact(v) is True


def test_recommit_hash_everything_clean_verifies() -> None:
    tr = F.build_cs_trace()
    plan = _plan_all(tr, TransformKind.SALTED_HASH)
    v = views.build_view(tr, plan, Role.INTERNAL_AUDITOR, "hash_everything", "salt", recommit=True)
    assert set(commitments.verify_chain(v).values()) == {"verified"}


# --- firewall: views must not accept GroundTruth ---------------------------


def test_views_module_does_not_reference_groundtruth() -> None:
    import ast

    root = Path(__file__).resolve().parent.parent / "minaudit"
    for mod in ("views.py", "transforms.py", "commitments.py", "exposure.py"):
        tree = ast.parse((root / mod).read_text())
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.ImportFrom):
                names.update(a.name for a in node.names)
        # GroundTruth / sidecar types must not be referenced in code (the
        # firewall); docstring prose mentioning them is fine.
        assert "GroundTruth" not in names, f"{mod} references GroundTruth in code"
        assert "TamperRecord" not in names, f"{mod} references TamperRecord in code"
        assert "Violation" not in names, f"{mod} references Violation in code"
