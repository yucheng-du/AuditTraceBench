"""Cluster-aware uncertainty helpers for scenario-first paper results.

Claim rows and disclosure views from one source trace are repeated observations,
not independent samples.  These helpers resample the declared cluster unit and
make the estimand (cluster macro versus row micro) explicit.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Hashable, Iterable, Literal, Mapping, Sequence


Estimand = Literal["cluster_macro", "row_micro"]


@dataclass(frozen=True)
class BootstrapInterval:
    estimate: float
    lower: float
    upper: float
    confidence: float
    n_clusters: int
    n_rows: int
    n_resamples: int
    seed: int
    estimand: Estimand

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StratifiedBootstrapInterval:
    """Equal-source estimate with whole clusters resampled inside each source."""

    estimate: float
    lower: float
    upper: float
    confidence: float
    n_sources: int
    clusters_by_source: dict[str, int]
    n_rows: int
    n_resamples: int
    seed: int
    estimand: Literal["equal_source_cluster_macro"] = "equal_source_cluster_macro"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _finite_float(value: Any) -> float:
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"metric value must be finite, got {value!r}")
    return out


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot take percentile of an empty sample")
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be in [0, 1], got {probability}")
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _validate_bootstrap(n_resamples: int, confidence: float) -> None:
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")


def _group_values(
    rows: Iterable[Mapping[str, Any]],
    *,
    cluster_key: str,
    value_key: str,
) -> dict[Hashable, list[float]]:
    grouped: dict[Hashable, list[float]] = defaultdict(list)
    for row in rows:
        if cluster_key not in row:
            raise KeyError(f"row is missing cluster key {cluster_key!r}")
        if value_key not in row:
            raise KeyError(f"row is missing value key {value_key!r}")
        cluster = row[cluster_key]
        try:
            hash(cluster)
        except TypeError as exc:
            raise TypeError(f"cluster value must be hashable, got {cluster!r}") from exc
        grouped[cluster].append(_finite_float(row[value_key]))
    if not grouped:
        raise ValueError("at least one metric row is required")
    return dict(grouped)


def _estimate(groups: Sequence[Sequence[float]], estimand: Estimand) -> float:
    if estimand == "cluster_macro":
        return sum(sum(values) / len(values) for values in groups) / len(groups)
    if estimand == "row_micro":
        flattened = [value for values in groups for value in values]
        return sum(flattened) / len(flattened)
    raise ValueError(f"unknown estimand {estimand!r}")


def clustered_mean_interval(
    rows: Iterable[Mapping[str, Any]],
    *,
    cluster_key: str,
    value_key: str,
    estimand: Estimand = "cluster_macro",
    n_resamples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 7,
) -> BootstrapInterval:
    """Return a percentile interval after resampling whole clusters.

    ``cluster_macro`` gives every source task/trace equal weight. ``row_micro``
    preserves claim-row weighting but still resamples the trace cluster, which
    avoids pretending repeated claims or views are independent.
    """
    _validate_bootstrap(n_resamples, confidence)
    grouped = _group_values(rows, cluster_key=cluster_key, value_key=value_key)
    clusters = sorted(grouped, key=repr)
    groups = [grouped[cluster] for cluster in clusters]
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        sampled = [groups[rng.randrange(len(groups))] for _ in groups]
        draws.append(_estimate(sampled, estimand))
    draws.sort()
    tail = (1.0 - confidence) / 2.0
    return BootstrapInterval(
        estimate=_estimate(groups, estimand),
        lower=_percentile(draws, tail),
        upper=_percentile(draws, 1.0 - tail),
        confidence=confidence,
        n_clusters=len(groups),
        n_rows=sum(len(values) for values in groups),
        n_resamples=n_resamples,
        seed=seed,
        estimand=estimand,
    )


def paired_cluster_difference_interval(
    rows: Iterable[Mapping[str, Any]],
    *,
    cluster_key: str,
    method_key: str,
    value_key: str,
    target_method: str,
    reference_method: str,
    n_resamples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 7,
) -> BootstrapInterval:
    """Bootstrap a paired target-minus-reference difference by cluster.

    Multiple rows for one method inside a cluster are averaged first. Clusters
    missing either method fail loudly instead of turning a paired comparison into
    two unmatched samples.
    """
    _validate_bootstrap(n_resamples, confidence)
    grouped: dict[Hashable, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    n_rows = 0
    for row in rows:
        for key in (cluster_key, method_key, value_key):
            if key not in row:
                raise KeyError(f"row is missing key {key!r}")
        method = str(row[method_key])
        if method not in {target_method, reference_method}:
            continue
        cluster = row[cluster_key]
        try:
            hash(cluster)
        except TypeError as exc:
            raise TypeError(f"cluster value must be hashable, got {cluster!r}") from exc
        grouped[cluster][method].append(_finite_float(row[value_key]))
        n_rows += 1
    if not grouped:
        raise ValueError("no rows matched the requested methods")

    differences: list[float] = []
    missing: list[Hashable] = []
    for cluster in sorted(grouped, key=repr):
        methods = grouped[cluster]
        if target_method not in methods or reference_method not in methods:
            missing.append(cluster)
            continue
        target = sum(methods[target_method]) / len(methods[target_method])
        reference = sum(methods[reference_method]) / len(methods[reference_method])
        differences.append(target - reference)
    if missing:
        preview = ", ".join(repr(cluster) for cluster in missing[:5])
        raise ValueError(f"paired comparison is missing a method in clusters: {preview}")

    rng = random.Random(seed)
    draws = [
        sum(differences[rng.randrange(len(differences))] for _ in differences) / len(differences)
        for _ in range(n_resamples)
    ]
    draws.sort()
    tail = (1.0 - confidence) / 2.0
    return BootstrapInterval(
        estimate=sum(differences) / len(differences),
        lower=_percentile(draws, tail),
        upper=_percentile(draws, 1.0 - tail),
        confidence=confidence,
        n_clusters=len(differences),
        n_rows=n_rows,
        n_resamples=n_resamples,
        seed=seed,
        estimand="cluster_macro",
    )


def _group_stratified_values(
    rows: Iterable[Mapping[str, Any]],
    *,
    source_key: str,
    cluster_key: str,
    value_key: str,
) -> dict[Hashable, dict[Hashable, list[float]]]:
    grouped: dict[Hashable, dict[Hashable, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        for key in (source_key, cluster_key, value_key):
            if key not in row:
                raise KeyError(f"row is missing key {key!r}")
        source = row[source_key]
        cluster = row[cluster_key]
        for name, value in (("source", source), ("cluster", cluster)):
            try:
                hash(value)
            except TypeError as exc:
                raise TypeError(f"{name} value must be hashable, got {value!r}") from exc
        grouped[source][cluster].append(_finite_float(row[value_key]))
    if not grouped:
        raise ValueError("at least one metric row is required")
    return {
        source: dict(clusters)
        for source, clusters in grouped.items()
    }


def _equal_source_cluster_macro(
    source_groups: Sequence[Sequence[Sequence[float]]],
) -> float:
    source_estimates = [_estimate(groups, "cluster_macro") for groups in source_groups]
    return sum(source_estimates) / len(source_estimates)


def stratified_clustered_mean_interval(
    rows: Iterable[Mapping[str, Any]],
    *,
    source_key: str,
    cluster_key: str,
    value_key: str,
    n_resamples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 7,
) -> StratifiedBootstrapInterval:
    """Estimate an equal-source mean and resample clusters within each source.

    This is the paper-facing cross-source estimand. It prevents a source with
    many claims per trace, or simply more released rows, from dominating the
    aggregate while preserving all repeated rows when a cluster is sampled.
    """
    _validate_bootstrap(n_resamples, confidence)
    grouped = _group_stratified_values(
        rows,
        source_key=source_key,
        cluster_key=cluster_key,
        value_key=value_key,
    )
    sources = sorted(grouped, key=repr)
    source_groups = [
        [grouped[source][cluster] for cluster in sorted(grouped[source], key=repr)]
        for source in sources
    ]
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        sampled_sources = [
            [groups[rng.randrange(len(groups))] for _ in groups]
            for groups in source_groups
        ]
        draws.append(_equal_source_cluster_macro(sampled_sources))
    draws.sort()
    tail = (1.0 - confidence) / 2.0
    return StratifiedBootstrapInterval(
        estimate=_equal_source_cluster_macro(source_groups),
        lower=_percentile(draws, tail),
        upper=_percentile(draws, 1.0 - tail),
        confidence=confidence,
        n_sources=len(sources),
        clusters_by_source={str(source): len(grouped[source]) for source in sources},
        n_rows=sum(
            len(values)
            for clusters in grouped.values()
            for values in clusters.values()
        ),
        n_resamples=n_resamples,
        seed=seed,
    )


def stratified_paired_cluster_difference_interval(
    rows: Iterable[Mapping[str, Any]],
    *,
    source_key: str,
    cluster_key: str,
    method_key: str,
    value_key: str,
    target_method: str,
    reference_method: str,
    n_resamples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 7,
) -> StratifiedBootstrapInterval:
    """Equal-source paired difference with cluster resampling inside source."""
    _validate_bootstrap(n_resamples, confidence)
    grouped: dict[
        Hashable, dict[Hashable, dict[str, list[float]]]
    ] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    n_rows = 0
    for row in rows:
        for key in (source_key, cluster_key, method_key, value_key):
            if key not in row:
                raise KeyError(f"row is missing key {key!r}")
        method = str(row[method_key])
        if method not in {target_method, reference_method}:
            continue
        source = row[source_key]
        cluster = row[cluster_key]
        try:
            hash(source)
            hash(cluster)
        except TypeError as exc:
            raise TypeError("source and cluster values must be hashable") from exc
        grouped[source][cluster][method].append(_finite_float(row[value_key]))
        n_rows += 1
    if not grouped:
        raise ValueError("no rows matched the requested methods")

    missing: list[tuple[Hashable, Hashable]] = []
    differences: dict[Hashable, list[float]] = {}
    for source in sorted(grouped, key=repr):
        source_differences: list[float] = []
        for cluster in sorted(grouped[source], key=repr):
            methods = grouped[source][cluster]
            if target_method not in methods or reference_method not in methods:
                missing.append((source, cluster))
                continue
            target = sum(methods[target_method]) / len(methods[target_method])
            reference = sum(methods[reference_method]) / len(methods[reference_method])
            source_differences.append(target - reference)
        differences[source] = source_differences
    if missing:
        preview = ", ".join(repr(pair) for pair in missing[:5])
        raise ValueError(f"paired comparison is missing a method in source clusters: {preview}")

    sources = sorted(differences, key=repr)

    def equal_source_mean(groups: Sequence[Sequence[float]]) -> float:
        return sum(sum(group) / len(group) for group in groups) / len(groups)

    source_differences = [differences[source] for source in sources]
    rng = random.Random(seed)
    draws = []
    for _ in range(n_resamples):
        sampled = [
            [group[rng.randrange(len(group))] for _ in group]
            for group in source_differences
        ]
        draws.append(equal_source_mean(sampled))
    draws.sort()
    tail = (1.0 - confidence) / 2.0
    return StratifiedBootstrapInterval(
        estimate=equal_source_mean(source_differences),
        lower=_percentile(draws, tail),
        upper=_percentile(draws, 1.0 - tail),
        confidence=confidence,
        n_sources=len(sources),
        clusters_by_source={str(source): len(differences[source]) for source in sources},
        n_rows=n_rows,
        n_resamples=n_resamples,
        seed=seed,
    )
