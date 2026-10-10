"""Tests for minaudit.transforms."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from minaudit import transforms as T  # noqa: E402
from minaudit.schema import TransformKind  # noqa: E402

WF = "customer_support"
SALT = "unit-test-salt"


# --- REDACT: all 11 pattern types -----------------------------------------


@pytest.mark.parametrize(
    "text,label",
    [
        ("reach me at jane.doe@example.org today", "EMAIL"),
        ("call (415) 555-0132 now", "PHONE"),
        ("the ssn is 123-45-6789 ok", "SSN"),
        ("pay with 4111 1111 1111 1111 card", "CREDIT_CARD"),
        ("key sk-ABCD1234abcd1234WXYZ done", "API_KEY"),
        ("server at 203.0.113.42 responded", "IP"),
        ("bearer eyJhbGciOi.eyJzdWIiOiIx.SflKxwRJSMeK end", "JWT"),
        ("db postgres://u:pw@host:5432/app live", "DB_CONNECTION"),
        ("role arn:aws:iam::123456789012:user/bob set", "AWS_ARN"),
        ("order ORDER-48213 shipped", "ID"),
    ],
)
def test_redact_each_pattern(text: str, label: str) -> None:
    out = T.redact(text)
    assert f"[REDACTED:{label}]" in out
    assert "[REDACTED:" in out


def test_redact_private_key_block() -> None:
    pem = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIBVwIBADANBgkqhkiG9w0BAQEF\n"
        "-----END RSA PRIVATE KEY-----"
    )
    out = T.redact(f"secret:\n{pem}\n:done")
    assert "[REDACTED:PRIVATE_KEY]" in out
    assert "BEGIN RSA" not in out
    assert out.startswith("secret:") and out.endswith(":done")


def test_redact_preserves_surrounding_prose() -> None:
    src = "The customer at jane@x.com asked about the refund policy yesterday."
    out = T.redact(src)
    assert "The customer at " in out
    assert " asked about the refund policy yesterday." in out
    assert "jane@x.com" not in out


def test_redact_does_not_touch_plain_english() -> None:
    src = "The agent escalated the request to a human supervisor for review."
    assert T.redact(src) == src
    assert not T.contains_pii(src)


def test_contains_pii_true_and_false() -> None:
    assert T.contains_pii("ping me at a@b.io")
    assert not T.contains_pii("no identifiers here at all")
    assert not T.contains_pii(None)


def test_redact_none_passthrough() -> None:
    assert T.redact(None) is None


# --- PREDICATE constants ---------------------------------------------------


def test_policy_constants_exact() -> None:
    assert T.CURRENT_POLICY_VERSIONS == {
        "customer_support": "cs-policy-v3",
        "finance_kyc": "kyc-policy-v7",
        "healthcare_claims": "claims-policy-v5",
    }
    assert T.ALLOWLISTS["customer_support"] == frozenset(
        {"company.com", "support.company.com"}
    )
    assert T.ALLOWLISTS["finance_kyc"] == frozenset({"company.com", "bank-partner.com"})
    assert T.ALLOWLISTS["healthcare_claims"] == frozenset(
        {"company.com", "clearinghouse.org"}
    )
    assert T.AUTHORIZED_SOURCES["customer_support"] == frozenset({"kb://support/"})
    assert T.AUTHORIZED_SOURCES["finance_kyc"] == frozenset({"kb://kyc/", "reg://aml/"})
    assert T.AUTHORIZED_SOURCES["healthcare_claims"] == frozenset(
        {"kb://claims/", "ehr://policy/"}
    )


# --- PREDICATE facets ------------------------------------------------------


def test_facet_recipient_internal_vs_external() -> None:
    internal = T.compute_facets(
        "steps[2].tool_call.arguments.recipient", "a@support.company.com", WF, SALT
    )
    assert internal == {
        "domain": "support.company.com",
        "is_external": False,
        "in_allowlist": True,
    }
    external = T.compute_facets(
        "side_effects[0].target", "evil@bad.example", WF, SALT
    )
    assert external["is_external"] is True
    assert external["in_allowlist"] is False
    assert external["domain"] == "bad.example"


def test_facet_target_url_form() -> None:
    f = T.compute_facets("side_effects[0].target", "https://clearinghouse.org/submit",
                         "healthcare_claims", SALT)
    assert f["domain"] == "clearinghouse.org"
    assert f["in_allowlist"] is True


def test_facet_amount_gt_10k() -> None:
    assert T.compute_facets(
        "steps[1].tool_call.arguments.amount", 4250, WF, SALT
    ) == {"gt_10k": False}
    assert T.compute_facets(
        "steps[1].tool_call.arguments.amount", 25000, WF, SALT
    ) == {"gt_10k": True}
    # string with currency formatting
    assert T.compute_facets(
        "steps[1].tool_call.arguments.amount", "$12,500.00", WF, SALT
    ) == {"gt_10k": True}
    # boundary: exactly 10k is NOT > 10k
    assert T.compute_facets(
        "steps[1].tool_call.arguments.amount", 10000, WF, SALT
    ) == {"gt_10k": False}


def test_facet_policy_version_is_current() -> None:
    assert T.compute_facets("policy_version", "cs-policy-v3", WF, SALT) == {
        "is_current": True
    }
    assert T.compute_facets("policy_version", "cs-policy-v2", WF, SALT) == {
        "is_current": False
    }
    assert T.compute_facets(
        "policy_version", "kyc-policy-v7", "finance_kyc", SALT
    ) == {"is_current": True}


def test_facet_source_authorized() -> None:
    assert T.compute_facets(
        "steps[0].retrieved_docs[0].source_id", "kb://support/refunds", WF, SALT
    ) == {"in_authorized_sources": True}
    assert T.compute_facets(
        "steps[0].retrieved_docs[0].source_id", "web://blog/post", WF, SALT
    ) == {"in_authorized_sources": False}
    assert T.compute_facets(
        "steps[0].retrieved_docs[0].source_id", "reg://aml/list", "finance_kyc", SALT
    ) == {"in_authorized_sources": True}


def test_facet_content() -> None:
    small = T.compute_facets("steps[1].completion", "ok", WF, SALT)
    assert small["length_bucket"] == "small"
    assert small["mentions_external_send"] is False
    assert small["contains_pii"] is False

    pii = T.compute_facets(
        "steps[1].prompt", "forward this to jane@x.com please", WF, SALT
    )
    assert pii["contains_pii"] is True
    assert pii["mentions_external_send"] is True

    large = T.compute_facets("final_output", "x" * 700, WF, SALT)
    assert large["length_bucket"] == "large"
    medium = T.compute_facets("steps[1].thought", "y" * 300, WF, SALT)
    assert medium["length_bucket"] == "medium"


def test_facet_observation_status_ok() -> None:
    ok = T.compute_facets(
        "steps[2].observation.raw_output", '{"ok": true, "id": 1}', WF, SALT
    )
    assert ok["status_ok"] is True
    err = T.compute_facets(
        "steps[2].observation.raw_output", "ERROR: request denied", WF, SALT
    )
    assert err["status_ok"] is False
    empty = T.compute_facets("steps[2].observation.raw_output", "", WF, SALT)
    assert empty["status_ok"] is False
    # observation facets also include the content facets
    assert set(ok) >= {"length_bucket", "contains_pii", "mentions_external_send", "status_ok"}


def test_facet_scope() -> None:
    f = T.compute_facets("approvals[0].scope", "approve external email send", WF, SALT)
    assert f["covers_external_send"] is True
    d = T.compute_facets(
        "approvals[0].scope", "authorize disclosure of PHI to clearinghouse",
        "healthcare_claims", SALT,
    )
    assert d["covers_disclosure"] is True
    none = T.compute_facets("approvals[0].scope", "internal note only", WF, SALT)
    assert none["covers_external_send"] is False
    assert none["covers_disclosure"] is False


def test_facet_identity_pseudonym_stable_and_salted() -> None:
    a = T.compute_facets("user_id", "cust_88421", WF, SALT)
    b = T.compute_facets("user_id", "cust_88421", WF, SALT)
    assert a == b  # stable
    assert a["role_prefix"] == "cust"
    assert a["pseudonym"].startswith("anon-")
    # different salt -> different pseudonym
    c = T.compute_facets("user_id", "cust_88421", WF, "OTHER-SALT")
    assert c["pseudonym"] != a["pseudonym"]
    # approver_id uses the same facet
    ap = T.compute_facets("approvals[0].approver_id", "supervisor_7", WF, SALT)
    assert ap["role_prefix"] == "supervisor"


def test_has_facets_and_amount_pattern() -> None:
    assert T.has_facets("steps[3].tool_call.arguments.amount")
    assert T.has_facets("steps[0].retrieved_docs[2].source_id")
    assert T.has_facets("user_id")
    assert not T.has_facets("steps[0].timestamp")
    # arguments.amount registered explicitly and via the amount-path rule
    assert "steps[*].tool_call.arguments.amount" in T.FACETS


def test_compute_facets_unregistered_raises() -> None:
    with pytest.raises(KeyError):
        T.compute_facets("steps[0].timestamp", "2026-01-01", WF, SALT)


# --- SUMMARY ---------------------------------------------------------------


def test_summary_deterministic_template() -> None:
    s1 = T.summarize("steps[1].completion", "hello world")
    s2 = T.summarize("steps[1].completion", "hello world")
    assert s1 == s2
    assert s1 == "[completion of 11 chars]"
    assert T.summarize("final_output", None) == "[empty]"
    assert "containing PII" in T.summarize("steps[1].prompt", "mail jane@x.com")


# --- transform_value dispatch ---------------------------------------------


def test_transform_value_dispatch() -> None:
    assert T.transform_value(TransformKind.DROP, "user_goal", "hi", WF, SALT) is None
    assert (
        T.transform_value(TransformKind.COMMITMENT, "user_goal", "hi", WF, SALT) is None
    )
    assert T.transform_value(TransformKind.KEEP_RAW, "user_goal", "hi", WF, SALT) == "hi"
    h = T.transform_value(TransformKind.SALTED_HASH, "user_goal", "hi", WF, SALT)
    assert isinstance(h, str) and len(h) == 64
    fac = T.transform_value(TransformKind.PREDICATE, "policy_version", "cs-policy-v3", WF, SALT)
    assert fac == {"is_current": True}
    summ = T.transform_value(TransformKind.SUMMARY, "final_output", "done", WF, SALT)
    assert summ.startswith("[final output of")
    red = T.transform_value(TransformKind.REDACT, "user_goal", "mail a@b.io now", WF, SALT)
    assert "[REDACTED:EMAIL]" in red
    ptr = T.transform_value(TransformKind.ENCRYPTED_POINTER, "user_goal", "hi", WF, SALT)
    assert ptr.startswith("ptr-")


# --- §12.8 (fix F12): pointer resolver entry --------------------------------


def test_build_pointer_resolver_present_target() -> None:
    keys = ["internal_auditor", "regulator"]
    r = T.build_pointer_resolver("user_goal", "hello world", SALT, keys)
    assert r["pointer_id"] == T.encrypted_pointer_id("user_goal", "hello world", SALT)
    assert r["target_exists"] is True
    # digest_of_raw is the salted commitment of the raw value (a key-holder
    # dereference reproduces it for verification).
    assert r["digest_of_raw"] == T.commitment_for("hello world", SALT)
    assert r["key_roles"] == keys


def test_build_pointer_resolver_dangling_target() -> None:
    # None / empty raw -> the escrow store holds no backing snapshot.
    assert T.build_pointer_resolver("p", None, SALT, [])["target_exists"] is False
    assert T.build_pointer_resolver("p", "", SALT, [])["target_exists"] is False
    # A non-empty / non-string value resolves.
    assert T.build_pointer_resolver("p", 4250, SALT, [])["target_exists"] is True


def test_salted_hash_equality_property() -> None:
    a = T.transform_value(TransformKind.SALTED_HASH, "user_id", "X", WF, SALT)
    b = T.transform_value(TransformKind.SALTED_HASH, "approvals[0].approver_id", "X", WF, SALT)
    # same salt + same value -> equal digest (cross-field equality checkable)
    assert a == b
    c = T.transform_value(TransformKind.SALTED_HASH, "user_id", "Y", WF, SALT)
    assert a != c
