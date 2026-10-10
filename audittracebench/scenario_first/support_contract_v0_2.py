"""Strict claim-level support/overclaim normalization for metric contract v0.2.

This module intentionally does not modify the legacy scenario-first metric or
source-scorer contracts.  Frozen scorer outputs expose three fields:

* ``answered``: whether the auditor returned a decisive verdict;
* ``outcome_credit``: source-native correctness-and-grounding credit; and
* ``legacy_unsupported``: the legacy scorer's narrower unsupported-evidence bit.

For the v0.2 paper-facing contract, decisive answers partition exactly into
fully credited supported answers and overclaims.  The legacy bit is retained
only as a diagnostic and must be a subset of v0.2 overclaims.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final


SCHEMA_VERSION: Final = "scenario_first_support_contract_v0.2"
UTILITY_ALPHA: Final = 0.5


class SupportContractError(ValueError):
    """Raised when a claim item violates the v0.2 support contract."""


@dataclass(frozen=True)
class SupportOutcome:
    """Normalized all-claims contributions for one scored claim."""

    response_rate: float
    supported_answer_rate: float
    selective_utility: float
    overclaim_rate_all: float
    legacy_unsupported_evidence_rate_all: float
    reclassified_noncredit_answer_rate_all: float

    def as_dict(self) -> dict[str, float]:
        """Return the stable metric-key representation used by analyzers."""
        return {
            "response_rate": self.response_rate,
            "supported_answer_rate": self.supported_answer_rate,
            "selective_utility": self.selective_utility,
            "overclaim_rate_all": self.overclaim_rate_all,
            "legacy_unsupported_evidence_rate_all": (
                self.legacy_unsupported_evidence_rate_all
            ),
            "reclassified_noncredit_answer_rate_all": (
                self.reclassified_noncredit_answer_rate_all
            ),
        }


def _strict_bool(value: Any, *, field: str) -> bool:
    if type(value) is not bool:
        raise SupportContractError(f"{field} must be a bool")
    return value


def _binary_credit(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SupportContractError("outcome_credit must be numeric 0 or 1")
    credit = float(value)
    if not math.isfinite(credit) or credit not in (0.0, 1.0):
        raise SupportContractError("outcome_credit must be exactly 0 or 1")
    return credit


def normalize_support_outcome(
    *,
    answered: bool,
    outcome_credit: float,
    legacy_unsupported: bool,
    utility_alpha: float = UTILITY_ALPHA,
) -> SupportOutcome:
    """Normalize one source-scored claim under the strict v0.2 truth table.

    The canonical rows are:

    * abstention: response/support/overclaim = 0/0/0;
    * fully credited answer: 1/1/0; and
    * zero-credit answer: 1/0/1.

    Correct abstentions retain their source-native credit and receive
    ``utility_alpha`` weight.  ``legacy_unsupported`` is diagnostic only, but a
    true value must describe an answered, zero-credit claim.
    """
    answered = _strict_bool(answered, field="answered")
    legacy_unsupported = _strict_bool(
        legacy_unsupported,
        field="legacy_unsupported",
    )
    credit = _binary_credit(outcome_credit)
    if (
        isinstance(utility_alpha, bool)
        or not isinstance(utility_alpha, int | float)
        or not math.isfinite(float(utility_alpha))
        or not 0.0 <= float(utility_alpha) <= 1.0
    ):
        raise SupportContractError("utility_alpha must be finite and in [0, 1]")
    if legacy_unsupported and (not answered or credit != 0.0):
        raise SupportContractError(
            "legacy_unsupported must be an answered, zero-credit outcome"
        )

    response = float(answered)
    supported = float(answered and credit == 1.0)
    overclaim = float(answered and credit == 0.0)
    if response != supported + overclaim:
        raise SupportContractError(
            "v0.2 response must partition into supported answer and overclaim"
        )
    legacy = float(legacy_unsupported)
    return SupportOutcome(
        response_rate=response,
        supported_answer_rate=supported,
        selective_utility=credit if answered else float(utility_alpha) * credit,
        overclaim_rate_all=overclaim,
        legacy_unsupported_evidence_rate_all=legacy,
        reclassified_noncredit_answer_rate_all=overclaim - legacy,
    )


def metric_values(item: Mapping[str, Any]) -> dict[str, float]:
    """Normalize a frozen analyzer item without accepting missing fields."""
    required = {"answered", "outcome_credit", "unsupported"}
    missing = sorted(required - set(item))
    if missing:
        raise SupportContractError(
            f"claim item is missing required field(s): {', '.join(missing)}"
        )
    return normalize_support_outcome(
        answered=item["answered"],
        outcome_credit=item["outcome_credit"],
        legacy_unsupported=item["unsupported"],
    ).as_dict()
