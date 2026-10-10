"""minaudit.exposure — privacy-exposure & disclosure-burden metrics.

DESIGN.md §4::

    exposure(view, role) = Σ over non-skeleton leaves of
        weight(sensitivity_class) × size_factor × LEAKAGE[kind]
    normalized so full_logging = 1.0 per trace.
    size_factor = log2(1 + len(str(raw_value)))
    ENCRYPTED_POINTER counts as KEEP_RAW leakage for key-holding roles.

This module sees the stored ``RawTrace`` (to read the raw leaf values that set
``size_factor`` and the per-trace ``full_logging`` normalizer) and the
transformed ``View`` (to read the retained ``TransformKind`` per leaf). It
never imports or accepts ``GroundTruth`` (firewall).

Also provides ``disclosure_burden`` (escrow-key cost of pointer leaves a role
must be granted) and ``storage_bytes`` (serialized view size).

Sensitivity sweeps (§12.6): the REDACT leakage, the skeleton weight, and the encrypted-pointer
accounting mode are INJECTABLE via an optional ``ExposureParams`` argument
WITHOUT editing ``schema.py`` (whose ``LEAKAGE`` constants and
``SKELETON_PATTERNS`` are part of the contract). The defaults reproduce the
contract's exact behaviour, so every other caller is unaffected; only
``experiments/run_sweeps.py`` passes non-default params.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any, Literal

import yaml

from minaudit.schema import (
    LEAKAGE,
    RawTrace,
    Role,
    TransformKind,
    View,
    canonical_json,
    is_skeleton,
    normalize_path,
    walk_leaves,
)
from minaudit.views import role_can_hold_pointer_keys

_SENSITIVITY_PATH = Path(__file__).resolve().parent.parent / "policies" / "sensitivity_schema.yaml"


# ---------------------------------------------------------------------------
# Injectable exposure parameters (§12.6 sensitivity sweeps; defaults == contract)
# ---------------------------------------------------------------------------

# Encrypted-pointer accounting mode for key-holding roles. The non-keyholder
# leakage is always 0 (an opaque pointer with no key reveals nothing); the mode
# only changes what a pointer leaks to a role that CAN hold escrow keys.
#   "zero"                — a pointer never leaks content, even to key holders
#                           (the most charitable-to-pointers accounting).
#   "raw_for_keyholders"  — CONTRACT DEFAULT (DESIGN.md §4): a key holder can
#                           dereference, so the pointer is full KEEP_RAW leakage.
#   "escrow_risk"         — escrow access is gated/audited, so a key holder's
#                           realized exposure is a fraction (0.25) of raw.
PointerMode = Literal["zero", "raw_for_keyholders", "escrow_risk"]

# Realized-exposure fraction of KEEP_RAW for a key holder under "escrow_risk".
ESCROW_RISK_FRACTION: float = 0.25

# Contract defaults (so an empty ExposureParams == today's behaviour exactly).
DEFAULT_REDACT_LEAKAGE: float = LEAKAGE[TransformKind.REDACT]   # 0.85
DEFAULT_SKELETON_WEIGHT: float = 0.0                            # skeleton leaks 0
DEFAULT_POINTER_MODE: PointerMode = "raw_for_keyholders"


@dataclasses.dataclass(frozen=True)
class ExposureParams:
    """Injectable knobs for the exposure computation (§12.6).

    Defaults reproduce the DESIGN.md §4 contract behaviour byte-for-byte, so
    ``exposure(view, trace, role)`` and ``exposure(view, trace, role,
    ExposureParams())`` are identical. Only the sensitivity-sweep harness
    overrides them.

    Fields:
      redact_leakage   — content-leakage factor for ``REDACT`` leaves
                         (replaces ``LEAKAGE[REDACT]``; contract 0.85).
      skeleton_weight  — sensitivity weight assigned to STRUCTURAL skeleton
                         leaves (``is_skeleton``). Contract is 0 (skeleton is
                         free); a positive value charges the skeleton in BOTH
                         the numerator and the full_logging normalizer, so
                         full_logging stays exactly 1.0.
      pointer_mode     — encrypted-pointer accounting (see ``PointerMode``).
    """

    redact_leakage: float = DEFAULT_REDACT_LEAKAGE
    skeleton_weight: float = DEFAULT_SKELETON_WEIGHT
    pointer_mode: PointerMode = DEFAULT_POINTER_MODE


# A module-level singleton for the default so callers that pass nothing share
# one immutable instance (and ``is`` checks stay cheap/deterministic).
_DEFAULT_PARAMS = ExposureParams()


def _load_sensitivity() -> tuple[dict[str, int], dict[str, str]]:
    with _SENSITIVITY_PATH.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    class_weights = {name: int(spec["weight"]) for name, spec in data["classes"].items()}
    pattern_class = {pat: cls for pat, cls in data["patterns"].items()}
    return class_weights, pattern_class


_CLASS_WEIGHTS, _PATTERN_CLASS = _load_sensitivity()

# Patterns ending in ``.*`` act as wildcard prefixes (e.g.
# ``steps[*].tool_call.arguments.*``). Precompute the prefix form.
_WILDCARD_PATTERNS: list[tuple[str, str]] = sorted(
    ((pat[:-1], cls) for pat, cls in _PATTERN_CLASS.items() if pat.endswith(".*")),
    key=lambda kv: len(kv[0]),
    reverse=True,  # longest (most specific) prefix wins
)


def sensitivity_class(path: str) -> str:
    """Sensitivity class name for a concrete leaf ``path``.

    Exact normalized-pattern match wins; otherwise the longest matching
    ``...*`` wildcard prefix; otherwise ``structural`` (weight 0).
    """
    npath = normalize_path(path)
    cls = _PATTERN_CLASS.get(npath)
    if cls is not None:
        return cls
    for prefix, wcls in _WILDCARD_PATTERNS:
        if npath.startswith(prefix):
            return wcls
    return "structural"


def sensitivity_weight(path: str) -> int:
    """Weight of a leaf's sensitivity class (0 for structural / unknown)."""
    return _CLASS_WEIGHTS.get(sensitivity_class(path), 0)


def _leaf_weight(path: str, params: ExposureParams) -> float:
    """Effective sensitivity weight of a leaf under ``params``.

    Skeleton leaves are charged ``params.skeleton_weight`` (contract 0 → free);
    all other leaves use their schema sensitivity class weight unchanged. The
    same function is used by both the numerator and the normalizer so a positive
    skeleton weight cancels and full_logging stays exactly 1.0.
    """
    if is_skeleton(path):
        return params.skeleton_weight
    return float(sensitivity_weight(path))


def size_factor(raw_value: Any) -> float:
    """``log2(1 + len(str(raw_value)))`` (0 contribution for empty/None)."""
    text = "" if raw_value is None else str(raw_value)
    return math.log2(1 + len(text))


def _kind_leakage(kind: TransformKind, params: ExposureParams) -> float:
    """Base (role-independent) leakage for ``kind`` under ``params``.

    Identical to ``LEAKAGE[kind]`` except REDACT, which is overridable for the
    sensitivity sweep. ENCRYPTED_POINTER's role-dependence is handled by the
    caller (``_effective_leakage``); its base entry here (0.0) is the
    non-keyholder value.
    """
    if kind == TransformKind.REDACT:
        return params.redact_leakage
    return LEAKAGE[kind]


def _pointer_keyholder_leakage(params: ExposureParams) -> float:
    """Leakage an ENCRYPTED_POINTER realizes for a key-holding role (§12.6)."""
    mode = params.pointer_mode
    if mode == "zero":
        return 0.0
    if mode == "escrow_risk":
        return ESCROW_RISK_FRACTION * LEAKAGE[TransformKind.KEEP_RAW]
    # "raw_for_keyholders" (contract default): key holder dereferences -> raw.
    return LEAKAGE[TransformKind.KEEP_RAW]


def _effective_leakage(kind: TransformKind, role: Role, params: ExposureParams) -> float:
    """Per-(kind, role) leakage, applying the pointer accounting mode.

    For ENCRYPTED_POINTER: non-keyholder roles always leak 0 (opaque pointer);
    key-holding roles leak per ``params.pointer_mode``. All other kinds use the
    base leakage from ``_kind_leakage`` (role-independent)."""
    if kind == TransformKind.ENCRYPTED_POINTER:
        if role_can_hold_pointer_keys(role):
            return _pointer_keyholder_leakage(params)
        return LEAKAGE[TransformKind.ENCRYPTED_POINTER]  # 0.0 for non-keyholders
    return _kind_leakage(kind, params)


def _raw_exposure(view: View, trace: RawTrace, role: Role, params: ExposureParams) -> float:
    """Unnormalized exposure sum over leaves of the View under ``params``.

    With the default ``skeleton_weight == 0`` skeleton leaves contribute 0 and
    the result equals the contract's "Σ over non-skeleton leaves"; a positive
    skeleton weight charges retained skeleton leaves at their retained ``kind``.
    """
    states = view.field_states()
    total = 0.0
    for path, raw_value in walk_leaves(trace):
        w = _leaf_weight(path, params)
        if w == 0.0:
            continue
        fs = states.get(path)
        kind = fs.kind if fs is not None else TransformKind.DROP
        leak = _effective_leakage(kind, role, params)
        if leak == 0.0:
            continue
        total += w * size_factor(raw_value) * leak
    return total


def _full_logging_exposure(trace: RawTrace, params: ExposureParams) -> float:
    """The normalizer: exposure of the all-KEEP_RAW view of this trace.

    Computed directly from the trace (every leaf at KEEP_RAW leakage) so it does
    not depend on a constructed full-logging View. Role is irrelevant: KEEP_RAW
    leakage is role-independent. The same ``_leaf_weight`` is used as in the
    numerator, so a positive ``skeleton_weight`` raises numerator and normalizer
    together and full_logging stays exactly 1.0.
    """
    keep_raw = LEAKAGE[TransformKind.KEEP_RAW]
    total = 0.0
    for path, raw_value in walk_leaves(trace):
        w = _leaf_weight(path, params)
        if w == 0.0:
            continue
        total += w * size_factor(raw_value) * keep_raw
    return total


def exposure(
    view: View,
    trace: RawTrace,
    role: Role,
    params: ExposureParams = _DEFAULT_PARAMS,
) -> float:
    """Normalized privacy exposure of ``view`` for ``role`` (full_logging = 1.0).

    ``params`` (default == contract behaviour, §12.6) injects the REDACT
    leakage, skeleton weight, and pointer accounting mode for the sensitivity
    sweep. Returns 0.0 when the trace has no charged content (degenerate
    normalizer), which only occurs for traces whose every charged leaf is empty.
    """
    norm = _full_logging_exposure(trace, params)
    if norm <= 0.0:
        return 0.0
    return _raw_exposure(view, trace, role, params) / norm


def make_exposure_fn(params: ExposureParams):
    """Return an ``exposure``-shaped callable bound to ``params``.

    Convenience for callers (e.g. ``metrics.build_rows(..., exposure_fn=...)``
    and ``optimize.minimize``) that want a 3-arg ``(view, trace, role)`` function
    carrying fixed sweep parameters.
    """

    def _exposure(view: View, trace: RawTrace, role: Role) -> float:
        return exposure(view, trace, role, params)

    return _exposure


def disclosure_burden(view: View, role: Role) -> int:
    """Number of ENCRYPTED_POINTER leaves whose escrow key ``role`` must be
    granted to read the underlying content.

    Captures the regulatory cost the role_access policy attaches to escrowed
    pointers (``regulator`` holds keys 'via escrow, counted in disclosure
    burden'). Zero for roles that cannot hold pointer keys.
    """
    if not role_can_hold_pointer_keys(role):
        return 0
    return sum(
        1
        for fs in view.field_states().values()
        if fs.kind == TransformKind.ENCRYPTED_POINTER
    )


def _serializable_view(view: View) -> dict[str, Any]:
    """The disclosed evidence record whose size storage counts (§12.1).

    Uses ``View.serialize()`` — the authoritative disclosed record — and drops
    only the absent (DROP) leaves, which carry no bytes in a real store. This
    honestly counts the serialized per-step integrity evidence
    (``step_integrity``) and field commitments alongside the retained content
    and chain. ``meta`` is excluded by ``serialize()`` itself (it never
    round-trips and is not disclosed evidence — invariant I10).
    """
    record = view.serialize()
    record["fields"] = {
        path: fs
        for path, fs in record["fields"].items()
        if fs.get("kind") != TransformKind.DROP.value
    }
    return record


def storage_bytes(view: View) -> int:
    """Serialized size (UTF-8 bytes) of the View's disclosed evidence record.

    Counts the canonical JSON of ``View.serialize()`` — retained (non-DROP)
    fields + their commitments, the chain, and the disclosed per-step
    ``step_integrity`` evidence (§12.1) — so digest-only integrity evidence is
    honestly counted (its content leakage is 0, its storage is not). Canonical
    encoding keeps the count deterministic across runs with the same inputs.
    """
    return len(canonical_json(_serializable_view(view)).encode("utf-8"))
