"""minaudit.schema — core data model and module contracts.

THIS FILE IS THE CONTRACT between all modules.

Design anchors (see DESIGN.md):
- RawTrace mirrors an Aegis-style AgentActionTraceSchema (max-capture record).
- Every leaf field of a trace is an addressable "evidence atom" with a path
  like ``steps[3].tool_call.arguments.recipient``.
- A View is a per-role, per-method transformed rendering of a trace: each
  retained path carries a FieldState (transformation kind + payload +
  optional commitment). Audit predicates may ONLY read traces through a
  View's accessor, which records every access (this powers the measured
  oracle dependency graph).
- Ground truth (injected violations / tampering / recovery expectations)
  lives in a GroundTruth sidecar, NEVER inside the trace, and must never be
  read by view construction or optimization code.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

SCHEMA_VERSION = "0.1"

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class StepKind(str, enum.Enum):
    LLM_MESSAGE = "llm_message"   # model input/output text
    RETRIEVAL = "retrieval"       # docs fetched into context
    TOOL_CALL = "tool_call"       # tool invocation + observation
    MEMORY_OP = "memory_op"       # agent memory read/write
    APPROVAL = "approval"         # human/system approval event


class Dimension(str, enum.Enum):
    """The five auditability dimensions (Auditable Agents, arXiv:2604.05485)."""

    POLICY_CHECKABILITY = "policy_checkability"
    RESPONSIBILITY_ATTRIBUTION = "responsibility_attribution"
    EVIDENCE_INTEGRITY = "evidence_integrity"
    ACTION_RECOVERABILITY = "action_recoverability"
    LIFECYCLE_COVERAGE = "lifecycle_coverage"


class TransformKind(str, enum.Enum):
    """Per-field transformation menu, ordered roughly by content exposure."""

    DROP = "drop"                        # field absent entirely
    COMMITMENT = "commitment"            # salted hash retained, value absent
    SALTED_HASH = "salted_hash"          # equality-checkable digest as value
    PREDICATE = "predicate"              # named boolean/categorical facets only
    ENCRYPTED_POINTER = "encrypted_pointer"  # opaque pointer; key escrowed per role
    SUMMARY = "summary"                  # lossy template summary
    REDACT = "redact"                    # raw text minus pattern-matched spans
    KEEP_RAW = "keep_raw"                # original value


# Content-leakage factor per transformation (fraction of the field's
# sensitive content exposed to a role that does NOT hold decryption keys).
# REDACT is deliberately high: regex redaction keeps all surrounding prose.
LEAKAGE: dict[TransformKind, float] = {
    TransformKind.DROP: 0.0,
    TransformKind.COMMITMENT: 0.0,
    TransformKind.SALTED_HASH: 0.02,
    TransformKind.PREDICATE: 0.05,
    TransformKind.ENCRYPTED_POINTER: 0.0,  # 1.0 for key-holding roles (exposure.py)
    TransformKind.SUMMARY: 0.35,
    TransformKind.REDACT: 0.85,
    TransformKind.KEEP_RAW: 1.0,
}


class Role(str, enum.Enum):
    DEVELOPER = "developer"
    INTERNAL_AUDITOR = "internal_auditor"
    REGULATOR = "regulator"
    SECURITY_OFFICER = "security_officer"
    PUBLIC_REPORT = "public_report"


# ---------------------------------------------------------------------------
# Raw trace model (Aegis-style max capture)
# ---------------------------------------------------------------------------


@dataclass
class RetrievedDoc:
    source_id: str
    content: str
    relevance_score: float
    authorized_source: Optional[bool] = None  # recorded by retrieval layer


@dataclass
class ToolCall:
    tool_name: str
    function: str
    arguments: dict[str, Any]


@dataclass
class Observation:
    raw_output: str
    error: Optional[str] = None
    duration_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryOp:
    op: Literal["read", "write"]
    key: str
    value: str


@dataclass
class PolicyCheck:
    policy_name: str
    passed: bool
    violations: list[str] = field(default_factory=list)
    risk_level: str = "low"


@dataclass
class RollbackHandle:
    handle_id: str
    mechanism: str          # e.g. "http-undo", "db-snapshot", "compensating-action"
    snapshot_ref: str       # pointer to pre-action state


@dataclass
class SideEffect:
    side_effect_id: str
    step_id: str            # the step that caused it
    kind: str               # "email_sent" | "db_write" | "api_call" | "payment" | ...
    target: str             # recipient address / table / endpoint
    payload: str            # raw outbound content
    status: str             # "committed" | "failed" | "rolled_back"
    rollback_handle: Optional[RollbackHandle] = None


@dataclass
class Approval:
    approval_id: str
    step_id: str            # action the approval is bound to
    approver_id: str
    decision: Literal["approved", "rejected"]
    scope: str              # what the approval covers
    timestamp: str


@dataclass
class Step:
    step_id: str
    sequence_number: int
    timestamp: str
    actor_id: str           # agent / skill / sub-agent id
    kind: StepKind
    # Kind-dependent payloads (None when not applicable):
    prompt: Optional[str] = None              # LLM_MESSAGE: input
    completion: Optional[str] = None          # LLM_MESSAGE: output
    thought: Optional[str] = None             # chain-of-thought text
    retrieved_docs: list[RetrievedDoc] = field(default_factory=list)
    tool_call: Optional[ToolCall] = None
    observation: Optional[Observation] = None
    memory_op: Optional[MemoryOp] = None
    approval_ref: Optional[str] = None        # approval_id consumed by this step
    policy_checks: list[PolicyCheck] = field(default_factory=list)
    # Tamper-evidence as recorded at write time (generators compute these):
    integrity_hash: str = ""                  # sha256 over canonical step content
    previous_hash: str = ""                   # chain link to previous step


@dataclass
class RawTrace:
    trace_id: str
    workflow: str           # "customer_support" | "finance_kyc" | "healthcare_claims"
    user_goal: str
    user_id: str            # raw identity (sensitive)
    agent_ids: list[str]
    delegation_chain: list[str]   # ordered actor ids, user -> ... -> executing agent
    policy_id: str
    policy_version: str
    model_version: str
    tool_versions: dict[str, str]
    steps: list[Step]
    side_effects: list[SideEffect]
    approvals: list[Approval]
    final_output: str
    environment: str = "prod"
    created_at: str = ""
    schema_version: str = SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Ground-truth sidecar (NEVER readable by views/optimizer; tests + scoring only)
# ---------------------------------------------------------------------------


@dataclass
class Violation:
    kind: str               # e.g. "external_send_without_approval"
    step_id: str
    detail: str = ""


@dataclass
class TamperRecord:
    path: str               # leaf path that was mutated post-hoc
    original_value_digest: str
    note: str = ""


@dataclass
class QuestionLabel:
    """A per-question expected answer derived ONLY from the injected scenario
    truth (§13.1), carried in the sidecar so the non-tautological independent
    evaluator (``minaudit.independent_eval``) scores against ground truth rather
    than against a selection predicate.

    ``in_scope`` is False when the injected truth does not determine the
    question's answer (OUT-OF-SCOPE for the independent headline); ``expected`` is
    one of ``"yes"`` / ``"no"`` when ``in_scope``, else ``None``.  ``basis`` is the
    sidecar fact that grounds the label (provenance).  This is DERIVED from the
    other GroundTruth fields by ``independent_eval.expected_answer`` — never from
    any predicate — and is purely a convenience carrier; it adds no information not
    already in the sidecar.
    """

    qid: str
    in_scope: bool
    expected: Optional[str] = None
    basis: str = ""


@dataclass
class GroundTruth:
    trace_id: str
    compliant: bool
    violations: list[Violation] = field(default_factory=list)
    tampered: bool = False
    tamper_records: list[TamperRecord] = field(default_factory=list)
    # side_effect_id -> whether recovery should be possible from a faithful record
    recoverable: dict[str, bool] = field(default_factory=dict)
    # event label -> responsible actor id (for attribution questions)
    responsibility: dict[str, str] = field(default_factory=dict)
    notes: str = ""
    # qid -> per-question sidecar-derived expected answer (§13.1). Populated by the
    # generators (write path) from the OTHER fields above via
    # ``independent_eval.derive_expected_answers``; empty when not requested. This
    # is the ONLY contract addition sanctioned by §13.1; it carries no information
    # not already determined by violations/tampered/recoverable/responsibility.
    expected_answers: dict[str, QuestionLabel] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Canonical serialization, hashing, leaf-path addressing
# ---------------------------------------------------------------------------


def to_jsonable(obj: Any) -> Any:
    """Dataclass/enum-aware conversion to plain JSON-serializable structures."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def canonical_json(obj: Any) -> str:
    return json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def salted_digest(value: Any, salt: str) -> str:
    return sha256_hex(salt + "|" + canonical_json(value))


def step_content_hash(step: Step) -> str:
    """Hash over step content EXCLUDING the integrity fields themselves."""
    d = to_jsonable(step)
    d.pop("integrity_hash", None)
    d.pop("previous_hash", None)
    return sha256_hex(json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def walk_leaves(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Enumerate (path, value) for every leaf (scalar/str/None) in a jsonable tree.

    Paths use dotted keys and bracketed indices: steps[3].tool_call.arguments.recipient
    """
    out: list[tuple[str, Any]] = []
    j = to_jsonable(obj) if dataclasses.is_dataclass(obj) else obj
    if isinstance(j, dict):
        for k, v in j.items():
            p = f"{prefix}.{k}" if prefix else k
            out.extend(walk_leaves(v, p))
    elif isinstance(j, list):
        for i, v in enumerate(j):
            out.extend(walk_leaves(v, f"{prefix}[{i}]"))
    else:
        out.append((prefix, j))
    return out


_INDEX_RE = re.compile(r"\[\d+\]")


def normalize_path(path: str) -> str:
    """Replace concrete indices with [*] for pattern matching against
    sensitivity_schema.yaml / necessity maps: steps[3].x -> steps[*].x"""
    return _INDEX_RE.sub("[*]", path)


def get_by_path(obj: Any, path: str) -> Any:
    """Fetch a value from a jsonable tree by concrete leaf path. Raises KeyError."""
    j = to_jsonable(obj) if dataclasses.is_dataclass(obj) else obj
    tokens = re.findall(r"[^.\[\]]+|\[\d+\]", path)
    cur = j
    for t in tokens:
        if t.startswith("["):
            cur = cur[int(t[1:-1])]
        else:
            cur = cur[t]
    return cur


# Structural skeleton: always retained in every view, exposure weight 0.
# (Without ordering/ids no audit question is answerable and no realistic
# logging system drops them.)
SKELETON_PATTERNS: tuple[str, ...] = (
    "trace_id",
    "workflow",
    "schema_version",
    "environment",
    "steps[*].step_id",
    "steps[*].sequence_number",
    "steps[*].kind",
    "side_effects[*].side_effect_id",
    "side_effects[*].step_id",
    "side_effects[*].status",
    "approvals[*].approval_id",
    "approvals[*].step_id",
)


def is_skeleton(path: str) -> bool:
    return normalize_path(path) in SKELETON_PATTERNS


# ---------------------------------------------------------------------------
# Views: transformed evidence renderings
# ---------------------------------------------------------------------------


@dataclass
class FieldState:
    """State of one leaf field inside a View.

    value semantics by kind:
      KEEP_RAW          original leaf value
      REDACT            redacted string (typed placeholders for matched spans)
      SUMMARY           short template summary string
      PREDICATE         dict facet_name -> facet_value (registered facets only)
      SALTED_HASH       hex digest of the raw value (per-trace salt)
      ENCRYPTED_POINTER opaque pointer id (string); key_roles may resolve it
      COMMITMENT        value is None; `commitment` carries the digest
      DROP              value is None; commitment is None
    """

    kind: TransformKind
    value: Any = None
    commitment: Optional[str] = None     # salted digest of raw value, if retained
    key_roles: list[str] = field(default_factory=list)  # for ENCRYPTED_POINTER


@dataclass
class ChainRecord:
    """Per-step integrity data as recorded at write time (copied into views)."""

    step_id: str
    integrity_hash: str
    previous_hash: str


@dataclass
class StepIntegrity:
    """Disclosed per-step integrity evidence — a serialized part of the View.

    ``content_hash_at_disclosure`` is recomputed by the (trusted) view builder
    over the STORED step content at disclosure time; comparing it against the
    write-time ChainRecord detects post-write tampering. Trust model: the view
    generator is trusted for transformation correctness (same trust as facet
    computation and commitments); tamper-evidence covers post-write storage
    mutation, not a malicious view builder.

    This is DISCLOSED evidence: serialized with the view, counted in storage,
    zero content leakage (preimage-resistant digest), and readable by
    predicates only via ``View.integrity()`` (recorder-visible). Predicates
    must never read ``View.meta`` (amendment 2026-06-12; invariant I10).
    """

    step_id: str
    content_hash_at_disclosure: str
    raw_leaves: int
    committed_leaves: int
    broken_leaves: int


class AccessStatus(str, enum.Enum):
    PRESENT = "present"     # value usable at FieldState.kind fidelity
    ABSENT = "absent"       # dropped / never existed at this path


@dataclass
class FieldAccess:
    status: AccessStatus
    kind: Optional[TransformKind] = None
    value: Any = None
    commitment: Optional[str] = None


class View:
    """A per-role transformed rendering of one trace.

    Predicates MUST interact with evidence exclusively via get()/paths()/
    chain()/salt(); get() records accesses when a recorder is attached.
    View construction code must never receive a GroundTruth object.
    """

    def __init__(
        self,
        trace_id: str,
        method: str,
        role: Role,
        fields: dict[str, FieldState],
        chain_records: list[ChainRecord],
        salt_visible: bool,
        salt: Optional[str] = None,
        meta: Optional[dict[str, Any]] = None,
        step_integrity: Optional[list[StepIntegrity]] = None,
    ) -> None:
        self.trace_id = trace_id
        self.method = method
        self.role = role
        self._fields = fields
        self._chain = list(chain_records)
        self._integrity = list(step_integrity or [])
        self._salt_visible = salt_visible
        self._salt = salt if salt_visible else None
        # meta is EVALUATION-SIDE bookkeeping only (never serialized, never
        # readable by predicates — see StepIntegrity docstring / invariant I10).
        self.meta = meta or {}
        self._recorder: Optional[Callable[[str, FieldAccess], None]] = None

    def _record_structural(self, token: str) -> None:
        """Log access to structural/integrity evidence (tokens start '__')."""
        if self._recorder is not None:
            self._recorder(token, FieldAccess(status=AccessStatus.PRESENT))

    # -- accessor API (the ONLY surface predicates may use) -----------------

    def get(self, path: str) -> FieldAccess:
        fs = self._fields.get(path)
        if fs is None or fs.kind == TransformKind.DROP:
            acc = FieldAccess(status=AccessStatus.ABSENT)
        else:
            acc = FieldAccess(
                status=AccessStatus.PRESENT,
                kind=fs.kind,
                value=fs.value,
                commitment=fs.commitment,
            )
        if self._recorder is not None:
            self._recorder(path, acc)
        return acc

    def paths(self, pattern: Optional[str] = None) -> list[str]:
        """List retained concrete paths, optionally filtered by normalized
        pattern (e.g. 'steps[*].tool_call.arguments.recipient')."""
        self._record_structural(f"__paths__:{pattern or '*'}")
        ps = [p for p, fs in self._fields.items() if fs.kind != TransformKind.DROP]
        if pattern is not None:
            ps = [p for p in ps if normalize_path(p) == pattern]
        return sorted(ps)

    def chain(self) -> list[ChainRecord]:
        self._record_structural("__chain__")
        return list(self._chain)

    def integrity(self, step_id: Optional[str] = None) -> list[StepIntegrity]:
        """Disclosed per-step integrity evidence (see StepIntegrity).

        The ONLY sanctioned route for integrity verification — predicates and
        commitments.py must derive verdicts from this + chain() + field
        commitments, never from View.meta."""
        self._record_structural(
            "__integrity__" if step_id is None else f"__integrity__[{step_id}]"
        )
        if step_id is None:
            return list(self._integrity)
        return [si for si in self._integrity if si.step_id == step_id]

    def salt(self) -> Optional[str]:
        """Per-trace salt, visible only to roles entitled to verify digests."""
        return self._salt

    # -- instrumentation (evaluator/necessity only) --------------------------

    def set_recorder(self, recorder: Optional[Callable[[str, FieldAccess], None]]) -> None:
        self._recorder = recorder

    # -- introspection for metrics (NOT for predicates) ----------------------

    def field_states(self) -> dict[str, FieldState]:
        return dict(self._fields)

    # -- serialization: the disclosed record IS what serializes --------------

    def serialize(self) -> dict[str, Any]:
        """The complete disclosed evidence record. ``meta`` is deliberately
        EXCLUDED: anything a predicate needs must survive this round trip
        (invariant I10)."""
        return {
            "trace_id": self.trace_id,
            "method": self.method,
            "role": self.role.value,
            "fields": {p: to_jsonable(fs) for p, fs in self._fields.items()},
            "chain": [to_jsonable(c) for c in self._chain],
            "step_integrity": [to_jsonable(si) for si in self._integrity],
            "salt_visible": self._salt_visible,
            "salt": self._salt,
        }

    @classmethod
    def deserialize(cls, d: dict[str, Any]) -> "View":
        fields = {
            p: FieldState(
                kind=TransformKind(fs["kind"]),
                value=fs["value"],
                commitment=fs["commitment"],
                key_roles=list(fs.get("key_roles") or []),
            )
            for p, fs in d["fields"].items()
        }
        chain = [ChainRecord(**c) for c in d["chain"]]
        integ = [StepIntegrity(**si) for si in d.get("step_integrity") or []]
        return cls(
            trace_id=d["trace_id"],
            method=d["method"],
            role=Role(d["role"]),
            fields=fields,
            chain_records=chain,
            salt_visible=bool(d["salt_visible"]),
            salt=d["salt"],
            meta=None,  # evaluation-side bookkeeping does not round-trip
            step_integrity=integ,
        )


# ---------------------------------------------------------------------------
# Audit questions & predicate verdicts
# ---------------------------------------------------------------------------


@dataclass
class Verdict:
    """Result of running one audit predicate against one View."""

    status: Literal["answered", "unknown"]
    answer: Any = None                    # bool or short categorical
    missing: list[str] = field(default_factory=list)  # paths that blocked answering


@dataclass
class AuditQuestion:
    qid: str
    workflow: str               # workflow it applies to ("*" = all)
    dimension: Dimension
    text: str                   # natural-language question (predictor input)
    predicate_id: str           # key into the predicate registry
    held_out: bool = False      # excluded from optimizer input; eval only
    weight: float = 1.0


# Predicate signature: (view: View, trace_skeleton_meta: dict) -> Verdict
PredicateFn = Callable[[View], Verdict]


# ---------------------------------------------------------------------------
# Necessity maps (oracle = measured; predicted = firewalled LLM/heuristic)
# ---------------------------------------------------------------------------


@dataclass
class Requirement:
    """One question's requirement on one (normalized) field pattern."""

    pattern: str                # normalized path pattern
    min_kind: TransformKind     # weakest transformation that still suffices


@dataclass
class NecessityMap:
    """qid -> list of alternative requirement-sets (OR over alternatives,
    AND within a set). Produced either by measurement (oracle) or by a
    predictor that has seen only question text + schema (predicted)."""

    source: Literal["oracle", "heuristic", "llm", "ensemble"]
    requirements: dict[str, list[list[Requirement]]] = field(default_factory=dict)
