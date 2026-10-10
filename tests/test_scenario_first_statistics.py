import pytest

from audittracebench.scenario_first.statistics import (
    clustered_mean_interval,
    paired_cluster_difference_interval,
    stratified_clustered_mean_interval,
    stratified_paired_cluster_difference_interval,
)


def _heterogeneous_stratified_paired_rows() -> list[dict[str, object]]:
    values = {
        "alpha": [("a0", 0.2, 0.1), ("a1", 0.8, 0.1)],
        "beta": [("b0", 0.2, 0.4), ("b1", 0.5, 0.2), ("b2", 0.9, 0.0)],
    }
    return [
        {"source": source, "trace": trace, "method": method, "score": value}
        for source, clusters in values.items()
        for trace, target, reference in clusters
        for method, value in (("aep", target), ("fixed", reference))
    ]


def _heterogeneous_stratified_paired_interval():
    return stratified_paired_cluster_difference_interval(
        _heterogeneous_stratified_paired_rows(),
        source_key="source",
        cluster_key="trace",
        method_key="method",
        value_key="score",
        target_method="aep",
        reference_method="fixed",
        n_resamples=2_000,
        seed=20260712,
    )


def test_cluster_macro_does_not_overweight_claim_dense_trace() -> None:
    rows = [
        {"trace": "dense", "score": 1.0},
        {"trace": "dense", "score": 1.0},
        {"trace": "dense", "score": 1.0},
        {"trace": "sparse", "score": 0.0},
    ]
    macro = clustered_mean_interval(
        rows,
        cluster_key="trace",
        value_key="score",
        n_resamples=200,
        seed=3,
    )
    micro = clustered_mean_interval(
        rows,
        cluster_key="trace",
        value_key="score",
        estimand="row_micro",
        n_resamples=200,
        seed=3,
    )
    assert macro.estimate == pytest.approx(0.5)
    assert micro.estimate == pytest.approx(0.75)
    assert macro.n_clusters == 2
    assert macro.n_rows == 4


def test_paired_difference_averages_views_inside_cluster() -> None:
    rows = [
        {"trace": "a", "method": "aep", "score": 1.0},
        {"trace": "a", "method": "aep", "score": 0.8},
        {"trace": "a", "method": "fixed", "score": 0.4},
        {"trace": "b", "method": "aep", "score": 0.6},
        {"trace": "b", "method": "fixed", "score": 0.2},
    ]
    result = paired_cluster_difference_interval(
        rows,
        cluster_key="trace",
        method_key="method",
        value_key="score",
        target_method="aep",
        reference_method="fixed",
        n_resamples=200,
        seed=11,
    )
    assert result.estimate == pytest.approx(0.45)
    assert result.n_clusters == 2
    assert result.n_rows == 5


def test_paired_difference_rejects_unmatched_clusters() -> None:
    rows = [
        {"trace": "a", "method": "aep", "score": 1.0},
        {"trace": "a", "method": "fixed", "score": 0.5},
        {"trace": "b", "method": "aep", "score": 0.8},
    ]
    with pytest.raises(ValueError, match="missing a method"):
        paired_cluster_difference_interval(
            rows,
            cluster_key="trace",
            method_key="method",
            value_key="score",
            target_method="aep",
            reference_method="fixed",
            n_resamples=10,
        )


def test_intervals_are_seed_deterministic() -> None:
    rows = [{"trace": str(index), "score": index / 10} for index in range(8)]
    first = clustered_mean_interval(
        rows, cluster_key="trace", value_key="score", n_resamples=100, seed=19
    )
    second = clustered_mean_interval(
        rows, cluster_key="trace", value_key="score", n_resamples=100, seed=19
    )
    assert first == second


def test_stratified_interval_gives_sources_equal_weight() -> None:
    rows = [
        {"source": "large", "trace": f"l{index}", "score": 1.0}
        for index in range(20)
    ] + [{"source": "small", "trace": "s0", "score": 0.0}]
    result = stratified_clustered_mean_interval(
        rows,
        source_key="source",
        cluster_key="trace",
        value_key="score",
        n_resamples=100,
        seed=5,
    )
    assert result.estimate == pytest.approx(0.5)
    assert result.n_sources == 2
    assert result.clusters_by_source == {"large": 20, "small": 1}


def test_stratified_paired_difference_is_equal_source_macro() -> None:
    rows = []
    for index in range(10):
        rows.extend(
            [
                {"source": "many", "trace": f"m{index}", "method": "aep", "score": 1.0},
                {"source": "many", "trace": f"m{index}", "method": "fixed", "score": 0.0},
            ]
        )
    rows.extend(
        [
            {"source": "one", "trace": "o0", "method": "aep", "score": 0.0},
            {"source": "one", "trace": "o0", "method": "fixed", "score": 1.0},
        ]
    )
    result = stratified_paired_cluster_difference_interval(
        rows,
        source_key="source",
        cluster_key="trace",
        method_key="method",
        value_key="score",
        target_method="aep",
        reference_method="fixed",
        n_resamples=100,
        seed=9,
    )
    assert result.estimate == pytest.approx(0.0)
    assert result.n_sources == 2


def test_stratified_paired_difference_handles_heterogeneous_cluster_differences() -> None:
    result = _heterogeneous_stratified_paired_interval()
    repeated = _heterogeneous_stratified_paired_interval()

    assert result == repeated
    assert result.estimate == pytest.approx((0.4 + (1.0 / 3.0)) / 2.0)
    assert result.clusters_by_source == {"alpha": 2, "beta": 3}
    assert result.lower < result.estimate < result.upper


def test_stratified_paired_difference_ci_resamples_whole_cluster_pairs() -> None:
    result = _heterogeneous_stratified_paired_interval()

    # Fixed-seed oracle for paired differences alpha=[0.1, 0.7] and
    # beta=[-0.2, 0.3, 0.9]. Independent method resampling gives [1/12, 2/3].
    assert (result.lower, result.upper) == pytest.approx(
        (1.0 / 30.0, 7.0 / 10.0), abs=1e-15
    )


def test_stratified_paired_difference_rejects_unmatched_source_cluster() -> None:
    rows = [
        {"source": "a", "trace": "a0", "method": "aep", "score": 1.0},
        {"source": "a", "trace": "a0", "method": "fixed", "score": 0.5},
        {"source": "b", "trace": "b0", "method": "aep", "score": 0.8},
    ]
    with pytest.raises(ValueError, match="missing a method"):
        stratified_paired_cluster_difference_interval(
            rows,
            source_key="source",
            cluster_key="trace",
            method_key="method",
            value_key="score",
            target_method="aep",
            reference_method="fixed",
            n_resamples=10,
        )
