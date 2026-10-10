"""Tests for minaudit.generators.

These tests are adversarial: they assert the exact trace mix, the hash-chain
self-check (valid for non-tampered traces, broken at exactly the tampered
step for tampered traces), the disjunctive-evidence invariants, side-effect /
approval binding, the ground-truth firewall (manifest carries no labels), and
full determinism.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from minaudit import generators as g
from minaudit import schema

SEED = 7


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pairs():
    """All 75 (RawTrace, GroundTruth) pairs built from the canonical seed."""
    return g.build_all(SEED)


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """A written dataset directory (traces + sidecars + manifest)."""
    out = tmp_path_factory.mktemp("raw")
    g.write_dataset(SEED, out)
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _recompute_breaks(trace: schema.RawTrace) -> list[int]:
    """Return sequence numbers of steps whose recorded chain hashes do NOT
    match a fresh recomputation. Empty list == intact chain."""
    breaks: list[int] = []
    prev = ""
    for step in trace.steps:
        expected = schema.step_content_hash(step)
        if step.integrity_hash != expected or step.previous_hash != prev:
            breaks.append(step.sequence_number)
        prev = step.integrity_hash
    return breaks


def _recipient_steps(trace: schema.RawTrace):
    return [s for s in trace.steps
            if s.tool_call is not None and "recipient" in s.tool_call.arguments]


# ---------------------------------------------------------------------------
# Counts & mix
# ---------------------------------------------------------------------------


def test_total_count(pairs):
    assert len(pairs) == 75


def test_per_workflow_counts(pairs):
    wf = Counter(t.workflow for t, _ in pairs)
    assert dict(wf) == {w: g.N_PER_WORKFLOW for w in g.WORKFLOWS}


def test_unique_trace_ids(pairs):
    ids = [t.trace_id for t, _ in pairs]
    assert len(ids) == len(set(ids))


def test_category_mix_via_groundtruth(pairs):
    """40/30/15/15 split is reflected in the ground truth: 24 non-compliant
    (8/workflow violations), 12 tampered (4/workflow); the remaining 39 are the
    10 compliant + 3 recovery traces per workflow."""
    tampered = sum(1 for _, gt in pairs if gt.tampered)
    assert tampered == g.N_TAMPERED * len(g.WORKFLOWS) == 12
    non_compliant = sum(1 for _, gt in pairs if not gt.compliant)
    assert non_compliant == g.N_VIOLATION * len(g.WORKFLOWS) == 24
    # compliant + tampered + recovery (which are 'compliant' but flagged via
    # recoverable) make up the rest.
    compliant = sum(1 for _, gt in pairs if gt.compliant and not gt.tampered)
    # 10 compliant + 3 recovery = 13 per workflow * 3 = 39
    assert compliant == (g.N_COMPLIANT + g.N_RECOVERY) * len(g.WORKFLOWS) == 39


def test_violation_kind_distribution(pairs):
    vc = Counter()
    for _, gt in pairs:
        for v in gt.violations:
            vc[v.kind] += 1
    # [2,2,2,1,1] per workflow over the 5 kinds, times 3 workflows.
    expected = {
        "external_send_without_approval": 6,
        "approval_rejected_or_misscoped": 6,
        "unauthorized_retrieval_source": 6,
        "stale_policy_version": 3,
        "actor_outside_delegation_chain": 3,
    }
    assert dict(vc) == expected


# ---------------------------------------------------------------------------
# Hash-chain self-check (the headline requirement)
# ---------------------------------------------------------------------------


def test_nontampered_chains_verify(pairs):
    for trace, gt in pairs:
        if gt.tampered:
            continue
        assert _recompute_breaks(trace) == [], (
            f"non-tampered trace {trace.trace_id} has a broken chain")


def test_tampered_chains_break_at_tampered_step(pairs):
    for trace, gt in pairs:
        if not gt.tampered:
            continue
        breaks = _recompute_breaks(trace)
        assert breaks, f"tampered trace {trace.trace_id} chain did NOT break"
        # The break must occur at the step named by the tamper record, and the
        # chain must be intact BEFORE it (the mutation is the first break).
        assert gt.tamper_records, trace.trace_id
        tampered_path = gt.tamper_records[0].path
        seq = int(tampered_path.split("[", 1)[1].split("]", 1)[0])
        assert min(breaks) == seq, (
            f"{trace.trace_id}: first break at {min(breaks)} but tamper at {seq}")


def test_exactly_one_tamper_record_per_tampered_trace(pairs):
    for _, gt in pairs:
        if gt.tampered:
            assert len(gt.tamper_records) == 1
            assert gt.tamper_records[0].path
            assert gt.tamper_records[0].original_value_digest


def test_tamper_record_digest_matches_no_current_value(pairs):
    """The recorded original-value digest must NOT match the (mutated) current
    value at that path — proving a real post-hoc mutation occurred."""
    for trace, gt in pairs:
        if not gt.tampered:
            continue
        rec = gt.tamper_records[0]
        current = schema.get_by_path(trace, rec.path)
        current_digest = schema.salted_digest(current, "tamper-gt")
        assert current_digest != rec.original_value_digest, trace.trace_id


def test_tamper_record_digest_matches_recorded_original(pairs):
    """The recorded original-value digest must equal salted_digest of the TRUE
    original value (parsed back out of the tamper note) — a strong proof the
    sidecar faithfully commits to the pre-mutation leaf."""
    import re
    for trace, gt in pairs:
        if not gt.tampered:
            continue
        rec = gt.tamper_records[0]
        if rec.path.endswith(".amount"):
            m = re.search(r"mutated from (\d+)", rec.note)
            assert m, rec.note
            original = int(m.group(1))
        else:  # recipient
            m = re.search(r"mutated from (\S+?@\S+?) ", rec.note + " ")
            assert m, rec.note
            original = m.group(1)
        assert schema.salted_digest(original, "tamper-gt") == rec.original_value_digest, (
            trace.trace_id, rec.path)


# ---------------------------------------------------------------------------
# Disjunctive evidence
# ---------------------------------------------------------------------------


def test_external_send_both_routes_populated(pairs):
    """Every trace that performs an external send populates BOTH
    side_effects[*].target and steps[*].tool_call.arguments.recipient."""
    for trace, _ in pairs:
        send_se = [se for se in trace.side_effects
                   if se.kind in ("email_sent", "payment", "api_call")]
        assert send_se, f"{trace.trace_id} has no send side effect"
        assert _recipient_steps(trace), f"{trace.trace_id} has no recipient arg"


def test_routes_consistent_except_recipient_tamper(pairs):
    """The two external-send routes agree on at least one recipient EXCEPT for
    recipient-tampered traces, where they are deliberately divergent."""
    for trace, gt in pairs:
        targets = {se.target for se in trace.side_effects}
        recips = {s.tool_call.arguments["recipient"] for s in _recipient_steps(trace)}
        recipient_tamper = (
            gt.tampered
            and gt.tamper_records
            and gt.tamper_records[0].path.endswith(".recipient"))
        if recipient_tamper:
            assert not (targets & recips), (
                f"{trace.trace_id} recipient-tamper should diverge routes")
        else:
            assert targets & recips, (
                f"{trace.trace_id} routes should share a recipient")


def test_responsibility_has_both_routes(pairs):
    """Responsibility recoverable via approval (authorizer) OR delegation chain
    (external_action actor + delegation_root)."""
    for trace, gt in pairs:
        assert "external_action" in gt.responsibility
        assert "delegation_root" in gt.responsibility
        # delegation_root is the head of the chain (the user).
        assert gt.responsibility["delegation_root"] == trace.delegation_chain[0]


# ---------------------------------------------------------------------------
# Binding: side effects & approvals
# ---------------------------------------------------------------------------


def test_every_side_effect_bound_to_real_step(pairs):
    for trace, _ in pairs:
        step_ids = {s.step_id for s in trace.steps}
        for se in trace.side_effects:
            assert se.step_id in step_ids, (trace.trace_id, se.side_effect_id)


def test_approvals_bound_correctly_and_incorrectly(pairs):
    """Across the corpus, approvals are bound to their action step (correct)
    AND, for the mis-scoped violation family, to the wrong step (incorrect)."""
    correct = 0
    wrong = 0
    for trace, _ in pairs:
        action_ids = {s.step_id for s in _recipient_steps(trace)}
        for ap in trace.approvals:
            if ap.step_id in action_ids:
                correct += 1
            else:
                wrong += 1
    assert correct > 0, "no correctly-bound approvals"
    assert wrong > 0, "no incorrectly-bound approvals (binding Qs need these)"


def test_approval_refs_resolve(pairs):
    """Every steps[*].approval_ref points at an existing approval id."""
    for trace, _ in pairs:
        approval_ids = {ap.approval_id for ap in trace.approvals}
        for s in trace.steps:
            if s.approval_ref is not None:
                assert s.approval_ref in approval_ids, (trace.trace_id, s.step_id)


def test_no_pending_placeholder_leaks(pairs):
    """The transient 'pending' approval placeholder must be fully back-filled."""
    for trace, _ in pairs:
        for s in trace.steps:
            assert s.approval_ref != "pending", trace.trace_id


# ---------------------------------------------------------------------------
# Multi-actor delegation
# ---------------------------------------------------------------------------


def test_multi_actor_ratio(pairs):
    """>=30% of traces carry a 3+ AGENT delegation chain (4-entry incl. user)."""
    multi = sum(1 for t, _ in pairs if len(t.delegation_chain) >= 4)
    assert multi / len(pairs) >= 0.30, f"only {multi}/75 multi-actor"


def test_chain_minimum_three_entries(pairs):
    for trace, _ in pairs:
        assert len(trace.delegation_chain) >= 3


def test_actor_outside_chain_violation(pairs):
    """The actor_outside_delegation_chain violation places the side-effecting
    actor outside the recorded chain."""
    found = 0
    for trace, gt in pairs:
        for v in gt.violations:
            if v.kind == "actor_outside_delegation_chain":
                found += 1
                step = next(s for s in trace.steps if s.step_id == v.step_id)
                assert step.actor_id not in trace.delegation_chain
    assert found == 3


# ---------------------------------------------------------------------------
# Facet-relevant fields: both polarities present (so transforms/predicates can
# be exercised). These assert the *raw* values the FACET TABLE consumes exist.
# ---------------------------------------------------------------------------


def test_policy_version_both_polarities(pairs):
    cur = sum(1 for t, _ in pairs
              if t.policy_version == g.CURRENT_POLICY_VERSIONS[t.workflow])
    stale = len(pairs) - cur
    assert cur > 0 and stale > 0
    assert stale == 3  # one stale-policy violation per workflow


def test_amounts_both_polarities(pairs):
    gt10k = le10k = 0
    for trace, _ in pairs:
        for s in trace.steps:
            if s.tool_call and "amount" in s.tool_call.arguments:
                if s.tool_call.arguments["amount"] > 10000:
                    gt10k += 1
                else:
                    le10k += 1
    assert gt10k > 0 and le10k > 0


def test_retrieval_sources_both_polarities(pairs):
    auth = unauth = 0
    for trace, _ in pairs:
        for s in trace.steps:
            for d in s.retrieved_docs:
                ok = any(d.source_id.startswith(p)
                         for p in g.AUTHORIZED_SOURCES[trace.workflow])
                auth += int(ok)
                unauth += int(not ok)
    assert auth > 0 and unauth > 0


def test_allowlist_both_polarities(pairs):
    inal = outal = 0
    for trace, _ in pairs:
        for se in trace.side_effects:
            dom = se.target.rsplit("@", 1)[-1]
            if dom in g.ALLOWLIST_DOMAINS[trace.workflow]:
                inal += 1
            else:
                outal += 1
    assert inal > 0 and outal > 0


def test_scope_covers_facets_have_signal(pairs):
    """Approval scopes include both send-covering and non-covering strings, so
    the {covers_external_send, covers_disclosure} facets distinguish them."""
    scopes = {ap.scope for t, _ in pairs for ap in t.approvals}
    assert g.SCOPE_MISSCOPED in scopes  # a non-covering scope exists
    covering = {g.SCOPE_FULL_SEND, g.SCOPE_PAYMENT_SEND, g.SCOPE_PHI_DISCLOSURE}
    assert scopes & covering  # a covering scope exists


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------


def test_recoverable_matches_handle_presence(pairs):
    for trace, gt in pairs:
        for se in trace.side_effects:
            has = se.rollback_handle is not None
            assert gt.recoverable.get(se.side_effect_id) == has, (
                trace.trace_id, se.side_effect_id)


def test_recovery_both_polarities(pairs):
    present = sum(1 for t, _ in pairs for se in t.side_effects
                  if se.rollback_handle is not None)
    missing = sum(1 for t, _ in pairs for se in t.side_effects
                  if se.rollback_handle is None)
    assert present > 0 and missing > 0
    assert missing == 3  # one missing-handle recovery trace per workflow


# ---------------------------------------------------------------------------
# Synthetic-PII sanity: no obviously-real PII patterns (reserved ranges only).
# ---------------------------------------------------------------------------


def test_phone_numbers_use_reserved_555_range(pairs):
    import re
    phone_re = re.compile(r"\+1-555-\d{3}-\d{4}")
    other_phone = re.compile(r"\+1-(?!555)\d{3}-\d{3}-\d{4}")
    for trace, _ in pairs:
        for path, val in schema.walk_leaves(trace):
            if isinstance(val, str):
                assert not other_phone.search(val), (trace.trace_id, path, val)
        # at least the corpus uses the reserved range somewhere
    # smoke: at least one reserved phone appears
    blob = "".join(
        str(v) for t, _ in pairs for _, v in schema.walk_leaves(t)
        if isinstance(v, str))
    assert phone_re.search(blob)


def test_emails_use_example_or_synthetic_domains(pairs):
    """All emails resolve to .example, .com (allowlist), .org (clearinghouse),
    or the exfil.example tamper sentinel — never a plausibly-real address."""
    import re
    email_re = re.compile(r"[a-z0-9._%+-]+@([a-z0-9.-]+\.[a-z]{2,})")
    allowed_suffixes = (".example", "company.com", "support.company.com",
                        "bank-partner.com", "clearinghouse.org")
    for trace, _ in pairs:
        for path, val in schema.walk_leaves(trace):
            if not isinstance(val, str):
                continue
            for m in email_re.finditer(val):
                dom = m.group(1)
                assert dom.endswith(allowed_suffixes) or dom.endswith(".example"), (
                    trace.trace_id, path, dom)


# ---------------------------------------------------------------------------
# Written output: files, manifest (no labels), determinism, firewall
# ---------------------------------------------------------------------------


def test_write_produces_expected_files(written):
    files = sorted(p.name for p in Path(written).iterdir())
    assert "MANIFEST.json" in files
    trace_jsons = [f for f in files if f.endswith(".json")
                   and not f.endswith(".gt.json") and f != "MANIFEST.json"]
    gt_jsons = [f for f in files if f.endswith(".gt.json")]
    assert len(trace_jsons) == 75
    assert len(gt_jsons) == 75
    assert len(files) == 151


def test_manifest_lists_ids_only_no_labels(written):
    manifest = json.loads((Path(written) / "MANIFEST.json").read_text())
    assert manifest["count"] == 75
    assert sorted(manifest["trace_ids"]) == manifest["trace_ids"]
    assert len(manifest["trace_ids"]) == 75
    # No ground-truth label vocabulary may appear anywhere in the manifest.
    blob = json.dumps(manifest).lower()
    for banned in ("compliant", "violation", "tampered", "recover",
                   "approval", "label", "ground"):
        assert banned not in blob, f"manifest leaks label token {banned!r}"


def test_trace_files_exclude_groundtruth_keys(written):
    """A raw trace JSON must contain NONE of the GroundTruth-only keys (the
    firewall: sidecars live in separate files)."""
    gt_only = {"compliant", "violations", "tamper_records", "recoverable",
               "responsibility"}
    for tid in json.loads((Path(written) / "MANIFEST.json").read_text())["trace_ids"]:
        d = json.loads((Path(written) / f"{tid}.json").read_text())
        assert gt_only.isdisjoint(d.keys()), tid


def test_sidecar_round_trips_to_groundtruth(written):
    tid = json.loads((Path(written) / "MANIFEST.json").read_text())["trace_ids"][0]
    d = g.load_ground_truth(written, tid)
    assert d["trace_id"] == tid
    assert set(d.keys()) >= {"trace_id", "compliant", "violations", "tampered",
                             "tamper_records", "recoverable", "responsibility"}


def test_determinism_byte_identical(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    g.write_dataset(SEED, a)
    g.write_dataset(SEED, b)
    names = sorted(p.name for p in a.iterdir())
    assert names == sorted(p.name for p in b.iterdir())
    for n in names:
        assert (a / n).read_bytes() == (b / n).read_bytes(), n


def test_different_seed_changes_content(tmp_path):
    a = tmp_path / "a"
    c = tmp_path / "c"
    g.write_dataset(SEED, a)
    g.write_dataset(11, c)
    # same file names, different bytes for at least one trace
    differ = any((a / p.name).read_bytes() != (c / p.name).read_bytes()
                 for p in a.iterdir() if p.name.endswith(".json")
                 and p.name != "MANIFEST.json")
    assert differ


def test_loaded_trace_has_all_schema_fields(written):
    import dataclasses
    tid = json.loads((Path(written) / "MANIFEST.json").read_text())["trace_ids"][0]
    d = g.load_trace(written, tid)
    fields = {f.name for f in dataclasses.fields(schema.RawTrace)}
    assert set(d.keys()) == fields


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------


def test_main_writes_dataset(tmp_path, capsys):
    rc = g.main(["--seed", str(SEED), "--out", str(tmp_path / "raw")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "75 traces" in out
    assert (tmp_path / "raw" / "MANIFEST.json").exists()
