"""Hand-catalog quarantine for non-airline reference/read-only actions.

This classification supports a call-level canary. It is not authoritative
evidence about effects in an executable environment.
"""
from __future__ import annotations

from typing import Any, Mapping

from .catalogs import (
    CATALOG_BASIS,
    CATALOG_HASH,
    CATALOG_LIMITATION,
    CATALOG_VERSION,
    true_write_tools,
)
from .errors import ValidationError
from .schemas import QuarantineRecord, QuarantineReport

QUARANTINE_BASIS = CATALOG_BASIS
QUARANTINE_LIMITATION = CATALOG_LIMITATION


def classify_non_airline_claims(cases_document: Mapping[str, Any]) -> QuarantineReport:
    cases = cases_document.get("cases")
    if not isinstance(cases, list):
        raise ValidationError("scenario_cases document must contain a cases list")
    eligible: list[str] = []
    quarantined: list[QuarantineRecord] = []
    for case in cases:
        task_context = case.get("task_context") or {}
        domain = task_context.get("domain")
        if domain not in {"retail", "telecom", "telecom-workflow"}:
            continue
        source_unit_id = f"tau:{domain}:{task_context.get('task_id')}"
        for claim in case.get("claims") or []:
            if claim.get("claim_type") != "state_changing_action_linkage":
                continue
            claim_id = str(claim.get("claim_id"))
            target_tool = str((claim.get("public_target") or {}).get("target_tool") or "")
            if target_tool in true_write_tools(str(domain)):
                eligible.append(claim_id)
                continue
            read_only = target_tool.startswith(("find_", "get_"))
            reason = (
                "quarantined_taxonomy:read_only_reference_action"
                if read_only
                else "quarantined_taxonomy:target_not_in_static_true_write_catalog"
            )
            quarantined.append(
                QuarantineRecord(
                    case_id=str(case.get("case_id")),
                    claim_id=claim_id,
                    source_unit_id=source_unit_id,
                    domain=str(domain),
                    target_tool=target_tool,
                    reason=reason,
                )
            )
    return QuarantineReport(
        eligible_claim_ids=tuple(eligible),
        quarantined=tuple(quarantined),
        catalog_version=CATALOG_VERSION,
        catalog_hash=CATALOG_HASH,
    )
