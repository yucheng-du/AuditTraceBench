"""Freeze semantic claims and natural source state before any mutation."""
from __future__ import annotations

import copy
import re
from typing import Any, Mapping

from .canonical import digest_json
from .errors import ValidationError
from .schemas import NaturalLock


def _normalize_text(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"semantic claim {field} must be a non-empty string")
    return re.sub(r"\s+", " ", value).strip()


def semantic_claim_payload(
    claim: Mapping[str, Any],
    *,
    scope: Mapping[str, Any],
) -> dict[str, Any]:
    target = claim.get("public_target")
    if not isinstance(target, Mapping):
        raise ValidationError("semantic claim public_target must be an object")
    requirements = claim.get("evidence_requirements", claim.get("required_roles"))
    if not isinstance(requirements, (list, tuple)) or not requirements:
        raise ValidationError("semantic claim must declare evidence requirements")
    normalized_requirements = sorted({_normalize_text(item, field="evidence requirement") for item in requirements})
    return {
        "claim_type": _normalize_text(claim.get("claim_type"), field="claim_type"),
        "question": _normalize_text(claim.get("question"), field="question"),
        "public_target": copy.deepcopy(dict(target)),
        "scope": copy.deepcopy(dict(scope)),
        "evidence_requirements": normalized_requirements,
    }


def semantic_claim_hash(payload: Mapping[str, Any]) -> str:
    return digest_json(dict(payload))


def lock_natural_claim(
    *,
    source_unit_id: str,
    natural_case_pointer: str,
    claim: Mapping[str, Any],
    graph: Mapping[str, Any],
    scope: Mapping[str, Any],
    natural_source: Any | None = None,
) -> NaturalLock:
    if not source_unit_id or not natural_case_pointer:
        raise ValidationError("source_unit_id and natural_case_pointer are required")
    claim_id = claim.get("claim_id")
    if not isinstance(claim_id, str) or not claim_id:
        raise ValidationError("a focal claim_id is required")
    graph_copy = copy.deepcopy(dict(graph))
    payload = semantic_claim_payload(claim, scope=scope)
    source_value = natural_source if natural_source is not None else graph_copy
    return NaturalLock(
        source_unit_id=source_unit_id,
        natural_case_pointer=natural_case_pointer,
        claim_id=claim_id,
        semantic_claim=payload,
        semantic_claim_hash=semantic_claim_hash(payload),
        natural_source_hash=digest_json(source_value),
        natural_graph_hash=digest_json(graph_copy),
        graph=graph_copy,
    )


_NATURAL_SOURCE_NOT_PROVIDED = object()


def assert_lock_intact(
    lock: NaturalLock,
    *,
    natural_source: Any = _NATURAL_SOURCE_NOT_PROVIDED,
) -> None:
    if semantic_claim_hash(lock.semantic_claim) != lock.semantic_claim_hash:
        raise ValidationError("semantic claim changed after its hash was locked")
    if digest_json(lock.graph) != lock.natural_graph_hash:
        raise ValidationError("natural graph changed after it was locked")
    if (
        natural_source is not _NATURAL_SOURCE_NOT_PROVIDED
        and digest_json(natural_source) != lock.natural_source_hash
    ):
        raise ValidationError("natural source changed after its hash was locked")
