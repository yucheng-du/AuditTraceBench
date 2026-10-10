"""Shared paper-facing metrics for scenario-first adapters.

Adapters normalize each scored claim to :class:`ClaimMetric` before aggregation.
``accuracy_credit`` is the unweighted correctness/grounding credit in ``[0, 1]``:
correct abstentions therefore use ``1.0`` here even though they contribute only
``utility_alpha`` to ``selective_utility``.

Canonical metrics use these denominators:

* ``response_rate``: answered claims / all claims.
* ``supported_answer_rate``: answered, non-overclaim claims / all claims.
* ``selective_accuracy``: mean accuracy credit among answered claims.
* ``abstention_accuracy``: mean accuracy credit among abstained claims.
* ``overclaim_rate_answered``: overclaims / answered claims.
* ``overclaim_rate_all``: overclaims / all claims.
* ``selective_utility``: mean answered credit plus ``utility_alpha`` times
  abstention credit.

Every metric with an empty denominator is ``None``. ``utility_alpha`` is a
parameter, not a ratio, so it remains populated for an empty claim set.

The legacy names remain in every summary for artifact compatibility. Their
semantics are explicit and uniform: ``coverage`` aliases ``response_rate``
(not supported-answer coverage), ``proper_score`` aliases
``selective_utility`` (it is not a formal proper scoring rule), and
``unsupported_rate`` aliases ``overclaim_rate_all``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Iterable


LEGACY_METRIC_ALIASES: Final[dict[str, str]] = {
    "coverage": "response_rate",
    "proper_score": "selective_utility",
    "unsupported_rate": "overclaim_rate_all",
}

METRIC_SEMANTICS: Final[dict[str, str]] = {
    "response_rate": "answered claims divided by all claims",
    "supported_answer_rate": "answered non-overclaims divided by all claims",
    "selective_accuracy": "mean accuracy credit among answered claims",
    "abstention_accuracy": "mean accuracy credit among abstained claims",
    "overclaim_rate_answered": "overclaims divided by answered claims",
    "overclaim_rate_all": "overclaims divided by all claims",
    "selective_utility": (
        "mean per-claim accuracy credit, with abstention credit weighted by utility_alpha"
    ),
    "utility_alpha": "utility weight applied to correct abstentions",
    "coverage": "legacy alias of response_rate; it does not mean supported-answer coverage",
    "proper_score": "legacy alias of selective_utility; it is not a formal proper scoring rule",
    "unsupported_rate": "legacy alias of overclaim_rate_all",
}


@dataclass(frozen=True)
class ClaimMetric:
    """Adapter-neutral metric inputs for one scored claim."""

    answered: bool
    accuracy_credit: float
    overclaim: bool = False


def _ratio(numerator: float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def aggregate_claim_metrics(
    claims: Iterable[ClaimMetric],
    *,
    utility_alpha: float,
) -> dict[str, float | None]:
    """Aggregate normalized claim rows under the shared metric schema."""
    if not 0.0 <= utility_alpha <= 1.0:
        raise ValueError("utility_alpha must be between 0 and 1")

    rows = list(claims)
    answered = [claim for claim in rows if claim.answered]
    abstained = [claim for claim in rows if not claim.answered]
    overclaims = [claim for claim in answered if claim.overclaim]
    supported_answers = [claim for claim in answered if not claim.overclaim]

    summary: dict[str, float | None] = {
        "response_rate": _ratio(len(answered), len(rows)),
        "supported_answer_rate": _ratio(len(supported_answers), len(rows)),
        "selective_accuracy": _ratio(
            sum(claim.accuracy_credit for claim in answered),
            len(answered),
        ),
        "abstention_accuracy": _ratio(
            sum(claim.accuracy_credit for claim in abstained),
            len(abstained),
        ),
        "overclaim_rate_answered": _ratio(len(overclaims), len(answered)),
        "overclaim_rate_all": _ratio(len(overclaims), len(rows)),
        "selective_utility": _ratio(
            sum(
                claim.accuracy_credit
                if claim.answered
                else utility_alpha * claim.accuracy_credit
                for claim in rows
            ),
            len(rows),
        ),
        "utility_alpha": utility_alpha,
    }
    summary.update(
        {
            legacy_name: summary[canonical_name]
            for legacy_name, canonical_name in LEGACY_METRIC_ALIASES.items()
        }
    )
    return summary
