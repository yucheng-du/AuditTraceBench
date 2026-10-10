"""Private schemas for locked natural claims and paired interventions."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, Mapping


class Truth(str, Enum):
    SATISFIED = "satisfied"
    VIOLATED = "violated"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class NaturalLock:
    source_unit_id: str
    natural_case_pointer: str
    claim_id: str
    semantic_claim: dict[str, Any]
    semantic_claim_hash: str
    natural_source_hash: str
    natural_graph_hash: str
    graph: dict[str, Any]


@dataclass(frozen=True)
class PatchOperation:
    op: Literal["add", "remove", "replace"]
    path: str
    before: Any = None
    after: Any = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"op": self.op, "path": self.path}
        if self.op in {"remove", "replace"}:
            result["before"] = self.before
        if self.op in {"add", "replace"}:
            result["after"] = self.after
        return result


@dataclass(frozen=True)
class DeclarativePatch:
    operator_id: int
    operator_version: str
    allowed_paths: tuple[str, ...]
    operations: tuple[PatchOperation, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator_id": self.operator_id,
            "operator_version": self.operator_version,
            "allowed_paths": list(self.allowed_paths),
            "operations": [operation.to_dict() for operation in self.operations],
        }


@dataclass(frozen=True)
class MutationResult:
    operator_id: int
    operator_version: str
    strategy: str
    natural_graph_hash: str
    mutated_graph: dict[str, Any]
    patch: DeclarativePatch
    inverse_patch: DeclarativePatch


@dataclass(frozen=True)
class WitnessRecord:
    template_id: int
    truth: Truth
    predicate: str
    matched_node_ids: tuple[str, ...]
    observed_write_node_ids: tuple[str, ...]
    catalog_version: str
    catalog_hash: str


@dataclass(frozen=True)
class AnswerabilityBits:
    natural: bool
    intervention: bool

    @property
    def pair(self) -> bool:
        return self.natural and self.intervention


@dataclass(frozen=True)
class PairRecord:
    pair_id: str
    source_unit_id: str
    natural_case_pointer: str
    template_id: int
    semantic_claim_hash: str
    natural_source_hash: str
    operator_id: int
    operator_version: str
    patch: DeclarativePatch
    allowed_paths: tuple[str, ...]
    inverse_patch: DeclarativePatch
    natural_truth: Truth
    intervention_truth: Truth
    answerability_by_view: Mapping[str, AnswerabilityBits]


@dataclass(frozen=True)
class PairMember:
    source_unit_id: str
    claim_id: str
    semantic_claim: dict[str, Any]
    semantic_claim_hash: str
    graph: dict[str, Any]


@dataclass(frozen=True)
class ValidatedPair:
    record: PairRecord
    natural_member: PairMember
    intervention_member: PairMember
    natural_witness: WitnessRecord
    intervention_witness: WitnessRecord


@dataclass(frozen=True)
class CallSpec:
    tool_name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class QuarantineRecord:
    case_id: str
    claim_id: str
    source_unit_id: str
    domain: str
    target_tool: str
    reason: str
    disposition: str = "reference_action_linkage"


@dataclass(frozen=True)
class QuarantineReport:
    eligible_claim_ids: tuple[str, ...]
    quarantined: tuple[QuarantineRecord, ...]
    catalog_version: str
    catalog_hash: str


@dataclass(frozen=True)
class ScoreRecord:
    predicted: Truth
    expected: Truth
    answerable: bool
    correct: bool
