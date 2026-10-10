from __future__ import annotations

import math

import pytest

from audittracebench.scenario_first import support_contract_v0_2 as contract


@pytest.mark.parametrize(
    (
        "answered",
        "credit",
        "legacy_unsupported",
        "response",
        "supported",
        "overclaim",
        "utility",
        "legacy",
        "reclassified",
    ),
    [
        (False, 0.0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (False, 1.0, False, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0),
        (True, 1.0, False, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0),
        (True, 0.0, False, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0),
        (True, 0.0, True, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0),
    ],
)
def test_strict_truth_table(
    answered: bool,
    credit: float,
    legacy_unsupported: bool,
    response: float,
    supported: float,
    overclaim: float,
    utility: float,
    legacy: float,
    reclassified: float,
) -> None:
    row = contract.normalize_support_outcome(
        answered=answered,
        outcome_credit=credit,
        legacy_unsupported=legacy_unsupported,
    )

    assert row.response_rate == response
    assert row.supported_answer_rate == supported
    assert row.overclaim_rate_all == overclaim
    assert row.selective_utility == utility
    assert row.legacy_unsupported_evidence_rate_all == legacy
    assert row.reclassified_noncredit_answer_rate_all == reclassified
    assert row.response_rate == (
        row.supported_answer_rate + row.overclaim_rate_all
    )


@pytest.mark.parametrize("credit", [-1, 0.5, 2, math.inf, math.nan, True, "1"])
def test_credit_must_be_exactly_binary(credit: object) -> None:
    with pytest.raises(contract.SupportContractError, match="outcome_credit"):
        contract.normalize_support_outcome(
            answered=True,
            outcome_credit=credit,  # type: ignore[arg-type]
            legacy_unsupported=False,
        )


@pytest.mark.parametrize(
    ("answered", "credit"),
    [
        (False, 0.0),
        (False, 1.0),
        (True, 1.0),
    ],
)
def test_legacy_unsupported_must_be_zero_credit_answer(
    answered: bool,
    credit: float,
) -> None:
    with pytest.raises(
        contract.SupportContractError,
        match="answered, zero-credit",
    ):
        contract.normalize_support_outcome(
            answered=answered,
            outcome_credit=credit,
            legacy_unsupported=True,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("answered", 1),
        ("legacy_unsupported", 0),
    ],
)
def test_boolean_fields_are_strict(field: str, value: object) -> None:
    kwargs = {
        "answered": True,
        "outcome_credit": 1.0,
        "legacy_unsupported": False,
    }
    kwargs[field] = value
    with pytest.raises(contract.SupportContractError, match=field):
        contract.normalize_support_outcome(**kwargs)  # type: ignore[arg-type]


def test_metric_values_keeps_legacy_diagnostic_separate() -> None:
    row = contract.metric_values(
        {
            "answered": True,
            "outcome_credit": 0.0,
            "unsupported": False,
        }
    )

    assert row == {
        "response_rate": 1.0,
        "supported_answer_rate": 0.0,
        "selective_utility": 0.0,
        "overclaim_rate_all": 1.0,
        "legacy_unsupported_evidence_rate_all": 0.0,
        "reclassified_noncredit_answer_rate_all": 1.0,
    }


def test_metric_values_fails_closed_on_missing_input() -> None:
    with pytest.raises(contract.SupportContractError, match="unsupported"):
        contract.metric_values(
            {
                "answered": True,
                "outcome_credit": 1.0,
            }
        )
