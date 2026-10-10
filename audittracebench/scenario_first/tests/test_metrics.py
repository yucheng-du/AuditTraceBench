from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from audittracebench.scenario_first import excytin
from audittracebench.scenario_first import mantra
from audittracebench.scenario_first import privacylens
from audittracebench.scenario_first import tau_airline
from audittracebench.scenario_first import tau_non_airline
from audittracebench.scenario_first import trail
from audittracebench.scenario_first.metrics import (
    ClaimMetric,
    LEGACY_METRIC_ALIASES,
    METRIC_SEMANTICS,
    aggregate_claim_metrics,
)


EXPECTED_METRICS = {
    "response_rate": 0.5,
    "supported_answer_rate": 0.25,
    "selective_accuracy": 0.5,
    "abstention_accuracy": 0.5,
    "overclaim_rate_answered": 0.5,
    "overclaim_rate_all": 0.25,
    "selective_utility": 0.375,
    "utility_alpha": 0.5,
}

DENOMINATOR_METRICS = (
    "response_rate",
    "supported_answer_rate",
    "selective_accuracy",
    "abstention_accuracy",
    "overclaim_rate_answered",
    "overclaim_rate_all",
    "selective_utility",
    "coverage",
    "proper_score",
    "unsupported_rate",
)


def _assert_standard_summary(summary: dict[str, Any]) -> None:
    for metric, expected in EXPECTED_METRICS.items():
        assert summary[metric] == pytest.approx(expected)
    for legacy, canonical in LEGACY_METRIC_ALIASES.items():
        assert summary[legacy] == summary[canonical]


def _dataclass_adapter_summary(adapter: Any) -> dict[str, Any]:
    rows = [
        adapter.ClaimScore("c1", "representative", "yes", "yes", 1.0, True, False),
        adapter.ClaimScore("c2", "representative", "yes", "yes", 0.0, True, True),
        adapter.ClaimScore("c3", "representative", "unknown", "unknown", 1.0, False, False),
        adapter.ClaimScore("c4", "representative", "yes", "unknown", 0.0, False, False),
    ]
    packet = adapter.PacketScore(
        packet_id="packet",
        policy="FullTrace",
        claim_scores=rows,
    )
    return adapter.aggregate([packet])


def _trail_summary() -> dict[str, Any]:
    rows = [
        trail.ClaimScore(
            "c1", "representative", "satisfied", "satisfied", True, True, True, 1.0
        ),
        trail.ClaimScore(
            "c2", "representative", "satisfied", "violated", True, False, False, 0.0
        ),
        trail.ClaimScore(
            "c3",
            "representative",
            "unknown",
            "unknown",
            False,
            True,
            True,
            trail.ABSTAIN_ALPHA,
        ),
        trail.ClaimScore(
            "c4", "representative", "satisfied", "unknown", True, False, True, 0.0
        ),
    ]
    result = trail.aggregate([trail.PacketScore("packet", "FullTrace", rows)])
    return next(row for row in result["disclosure_curve"] if row["policy"] == "FullTrace")


def _excytin_summary() -> dict[str, Any]:
    return excytin._aggregate_claim_scores(
        [
            {
                "expected_verdict": "verified",
                "predicted_verdict": "verified",
                "credit": 1.0,
            },
            {
                "expected_verdict": "unknown",
                "predicted_verdict": "verified",
                "credit": 0.0,
            },
            {
                "expected_verdict": "unknown",
                "predicted_verdict": "unknown",
                "credit": excytin.ABSTAIN_ALPHA,
            },
            {
                "expected_verdict": "verified",
                "predicted_verdict": "unknown",
                "credit": 0.0,
            },
        ]
    )


@pytest.mark.parametrize(
    "summary_factory",
    [
        lambda: _dataclass_adapter_summary(tau_airline),
        lambda: _dataclass_adapter_summary(tau_non_airline),
        lambda: _dataclass_adapter_summary(privacylens),
        _trail_summary,
        _excytin_summary,
        lambda: _dataclass_adapter_summary(mantra),
    ],
    ids=("tau_airline", "tau_non_airline", "privacylens", "trail", "excytin", "mantra"),
)
def test_representative_claims_use_identical_metrics(
    summary_factory: Callable[[], dict[str, Any]],
) -> None:
    _assert_standard_summary(summary_factory())


def test_shared_schema_documents_and_populates_legacy_aliases() -> None:
    summary = aggregate_claim_metrics(
        [ClaimMetric(answered=True, accuracy_credit=1.0)],
        utility_alpha=0.5,
    )

    assert LEGACY_METRIC_ALIASES == {
        "coverage": "response_rate",
        "proper_score": "selective_utility",
        "unsupported_rate": "overclaim_rate_all",
    }
    assert "does not mean supported-answer coverage" in METRIC_SEMANTICS["coverage"]
    assert "not a formal proper scoring rule" in METRIC_SEMANTICS["proper_score"]
    for legacy, canonical in LEGACY_METRIC_ALIASES.items():
        assert summary[legacy] == summary[canonical]


def test_empty_conditional_denominators_are_null() -> None:
    answered_only = aggregate_claim_metrics(
        [ClaimMetric(answered=True, accuracy_credit=1.0)],
        utility_alpha=0.5,
    )
    abstained_only = aggregate_claim_metrics(
        [ClaimMetric(answered=False, accuracy_credit=1.0)],
        utility_alpha=0.5,
    )

    assert answered_only["abstention_accuracy"] is None
    assert abstained_only["selective_accuracy"] is None
    assert abstained_only["overclaim_rate_answered"] is None
    assert abstained_only["response_rate"] == 0.0
    assert abstained_only["overclaim_rate_all"] == 0.0


@pytest.mark.parametrize(
    "summary_factory",
    [
        lambda: tau_airline.aggregate([]),
        lambda: tau_non_airline.aggregate([]),
        lambda: privacylens.aggregate([]),
        lambda: next(
            row
            for row in trail.aggregate([])["disclosure_curve"]
            if row["policy"] == "FullTrace"
        ),
        lambda: excytin._aggregate_claim_scores([]),
        lambda: mantra.aggregate([]),
    ],
    ids=("tau_airline", "tau_non_airline", "privacylens", "trail", "excytin", "mantra"),
)
def test_empty_denominators_are_null(
    summary_factory: Callable[[], dict[str, Any]],
) -> None:
    summary = summary_factory()
    assert summary["utility_alpha"] == 0.5
    assert all(summary[metric] is None for metric in DENOMINATOR_METRICS)


def test_legacy_pilot_gates_reject_null_metrics_without_type_errors() -> None:
    for adapter in (tau_airline, tau_non_airline, privacylens, mantra):
        assert not adapter.pilot_verdict([adapter.aggregate([])])["pass"]
    assert not trail.pilot_verdict(trail.aggregate([])["disclosure_curve"])["pass"]


def test_excytin_retains_narrow_historical_false_confidence_rate() -> None:
    summary = excytin._aggregate_claim_scores([])
    assert summary["false_confidence_rate"] is None

    representative = _excytin_summary()
    assert representative["false_confidence_rate"] == pytest.approx(0.25)
    assert representative["unsupported_rate"] == representative["overclaim_rate_all"]

    citation_mismatch = excytin._aggregate_claim_scores(
        [
            {
                "expected_verdict": "verified",
                "predicted_verdict": "verified",
                "credit": 0.0,
            }
        ]
    )
    assert citation_mismatch["overclaim_rate_all"] == 1.0
    assert citation_mismatch["false_confidence_rate"] == 0.0
