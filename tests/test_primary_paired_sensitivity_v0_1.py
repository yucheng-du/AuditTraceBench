"""Synthetic statistical and input-contract checks for the post-hoc sensitivity.

These fixtures contain no retained-local outputs or private scoring contexts.
They distinguish shared cluster draws from independent condition replicates
using populations whose expected behavior follows directly from the design.
"""
from collections.abc import Callable
from dataclasses import replace

import pytest

from experiments import analyze_primary_paired_sensitivity_v0_1 as sensitivity
from experiments import analyze_real_auditor_replicates_v0_2 as primary


def _rows(
    score: Callable[[str, int, str, int], float] | None = None,
) -> list[primary.ClusterMetricRow]:
    if score is None:
        score = lambda method, replicate, source, cluster: 0.5
    rows = []
    for model_id, effort in sensitivity.MODEL_EFFORTS.items():
        for method in sensitivity.METHODS:
            for replicate, replicate_id in enumerate(sensitivity.REPLICATES):
                condition_id = (
                    f"aep-{replicate_id}" if method == "QueryAwareAEP" else replicate_id
                )
                for source, count in primary.SOURCE_CLUSTERS.items():
                    for cluster in range(count):
                        value = score(method, replicate, source, cluster)
                        rows.append(primary.ClusterMetricRow(
                            model_id=model_id,
                            effort=effort,
                            replicate_id=condition_id,
                            source=source,
                            cluster=f"{source}-{cluster:02d}",
                            method=method,
                            response_rate=value,
                            supported_answer_rate=value,
                            selective_utility=value,
                            overclaim_rate_all=0.0,
                        ))
    return rows


def _one_model(rows: list[primary.ClusterMetricRow]) -> list[primary.ClusterMetricRow]:
    return [row for row in rows if row.model_id == "gpt-5.6-sol"]


def _paired(rows: list[primary.ClusterMetricRow], **kwargs) -> dict:
    return sensitivity.paired_interval(
        _one_model(rows), metric="supported_answer_rate",
        n_resamples=2048, label="synthetic-paired-design", **kwargs,
    )


def test_identical_heterogeneous_conditions_cancel_only_with_cluster_pairing() -> None:
    # Both replicates are fixed copies; all variation is between natural clusters.
    rows = _rows(lambda method, replicate, source, cluster: float(cluster % 2))
    paired = _paired(rows)
    independent = primary._independent_condition_difference_interval(
        _one_model(rows), metric="supported_answer_rate",
        target_method="QueryAwareAEP", reference_method="MetadataOnly",
        n_resamples=2048, confidence=0.95, seed=20260712,
        label="synthetic-independent-design",
    )
    assert paired["estimate"] == paired["lower"] == paired["upper"] == 0.0
    assert independent["estimate"] == 0.0
    assert independent["lower"] < 0 < independent["upper"]


def test_same_suffix_does_not_pair_condition_replicates() -> None:
    # No cluster variation: each condition's first replicate is all 0, second all 1.
    # Pairing replicate suffixes would spuriously make every delta exactly zero.
    result = _paired(_rows(lambda method, replicate, source, cluster: float(replicate)))
    assert result["target_estimate"] == result["reference_estimate"] == 0.5
    assert result["estimate"] == 0.0
    assert result["lower"] == -1.0
    assert result["upper"] == 1.0


def test_source_stratification_and_equal_source_weights_with_12_9_9_clusters() -> None:
    rows = _rows(lambda method, replicate, source, cluster: float(
        method == "QueryAwareAEP" and source == "tau_airline"
    ))
    result = _paired(rows)
    # tau contributes one of three sources, not 12 of the 30 pooled clusters.
    assert result["target_estimate"] == pytest.approx(1 / 3)
    assert result["target_estimate"] != pytest.approx(12 / 30)
    assert result["reference_estimate"] == 0.0
    # A within-source draw cannot change these source-constant outcomes.
    assert result["lower"] == result["upper"] == result["estimate"]


def test_clusters_have_equal_weight_within_each_source() -> None:
    rows = _rows(lambda method, replicate, source, cluster: float(
        method == "QueryAwareAEP" and source == "tau_airline" and cluster == 0
    ))
    result = _paired(rows)
    assert result["estimate"] == pytest.approx(1 / 12 / 3)
    assert result["estimate"] != pytest.approx(1 / 30)


def test_bootstrap_is_deterministic_and_invariant_to_row_order() -> None:
    rows = _rows(lambda method, replicate, source, cluster: (
        (cluster % 3) / 4 + replicate / 8 + (method == "QueryAwareAEP") / 8
    ))
    first = _paired(rows, seed=17)
    assert _paired(rows, seed=17) == first
    assert _paired(list(reversed(rows)), seed=17) == first
    other_seed = _paired(rows, seed=18)
    assert other_seed["estimate"] == first["estimate"]
    assert other_seed["effective_stream_seeds"] != first["effective_stream_seeds"]


def test_validate_rows_accepts_complete_current_projection() -> None:
    rows = _rows()
    assert len(rows) == 240
    sensitivity.validate_rows(rows)


@pytest.mark.parametrize("removed", [1, 30])
def test_validate_rows_rejects_missing_cells_or_whole_replicate(removed: int) -> None:
    with pytest.raises(ValueError, match="incomplete"):
        sensitivity.validate_rows(_rows()[removed:])


def test_validate_rows_rejects_duplicate_before_aggregation_hides_missing_cell() -> None:
    rows = _rows()
    rows[-1] = rows[0]  # Preserve 240 rows while duplicating one key and losing another.
    with pytest.raises(ValueError, match="duplicate"):
        sensitivity.validate_rows(rows)


@pytest.mark.parametrize("changed_axis", ["condition", "model", "replicate"])
def test_validate_rows_rejects_different_natural_cluster_universes(changed_axis: str) -> None:
    rows = _rows()

    def affected(row: primary.ClusterMetricRow) -> bool:
        if row.source != "tau_airline" or row.cluster != "tau_airline-00":
            return False
        if changed_axis == "condition":
            return row.method == "MetadataOnly"
        if changed_axis == "model":
            return row.model_id == "claude-opus-5"
        return row.replicate_id == "aep-w2r01"

    changed = [
        replace(row, cluster="tau_airline-replacement") if affected(row) else row
        for row in rows
    ]
    # Cardinalities are unchanged, so this must check cluster identity, not count.
    with pytest.raises(ValueError, match="cluster.*(sets|universes).*differ"):
        sensitivity.validate_rows(changed)


@pytest.mark.parametrize("changes", [
    {"model_id": "claude-opus-4-8"},
    {"model_id": "unregistered-model"},
    {"effort": "ultra"},
])
def test_validate_rows_rejects_retired_model_generation_or_wrong_effort(changes: dict) -> None:
    rows = _rows()
    rows[0] = replace(rows[0], **changes)
    with pytest.raises(ValueError, match="unexpected model or effort"):
        sensitivity.validate_rows(rows)


@pytest.mark.parametrize("replicate_id", [
    "20260712", "aep-20260712", "aep-w2r01-seed-20260712", "aep-w2r03",
])
def test_validate_rows_rejects_selector_seeds_or_extra_replicates(replicate_id: str) -> None:
    rows = _rows()
    rows[0] = replace(rows[0], replicate_id=replicate_id)
    with pytest.raises(ValueError, match="selector seeds are not replicates"):
        sensitivity.validate_rows(rows)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.01, 1.01])
def test_validate_rows_rejects_invalid_metric_values(value: float) -> None:
    rows = _rows()
    rows[0] = replace(rows[0], selective_utility=value)
    with pytest.raises(ValueError, match="invalid cluster value"):
        sensitivity.validate_rows(rows)


def test_validate_rows_preserves_strict_response_partition() -> None:
    rows = _rows()
    rows[0] = replace(rows[0], overclaim_rate_all=0.25)
    with pytest.raises(ValueError, match="strict S/O response partition"):
        sensitivity.validate_rows(rows)


@pytest.mark.parametrize("kwargs", [
    {"n_resamples": 0}, {"confidence": 0.0}, {"confidence": 1.0},
])
def test_paired_interval_rejects_invalid_bootstrap_configuration(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="invalid bootstrap"):
        sensitivity.paired_interval(
            _one_model(_rows()), metric="supported_answer_rate", label="invalid", **kwargs,
        )
