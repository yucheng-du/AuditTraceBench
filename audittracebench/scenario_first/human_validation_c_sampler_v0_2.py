"""Deterministic nested reservoir sampler for human-validation Checkpoint C.

This module has a deliberately narrow information boundary.  Selection reads
only the immutable item identifier, the four frozen sampling axes, the
underlying-cluster identifier, and the *complete* annotation-equivalence class.
Scorer results, binder flags, parent-link flags, response types, and response
contents are neither required nor consulted.

The sampler chooses the largest feasible reservoir from the protocol's
40/60/80/100/120 prefix ladder (never more than 120).  It then assigns that
fixed set to its available prefixes.  Consequently, a longer prefix can only
append items; it can never replace an item from a shorter prefix.  An
unavailable larger prefix is recorded rather than silently weakening complete
annotation-equivalence de-duplication.
"""

from __future__ import annotations

import hashlib
import heapq
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SAMPLER_VERSION = "C-v0.2"
SAMPLER_SCHEMA_VERSION = "minaudit.human_validation_c_sampler.v0.2"
PUBLIC_SEED = 20260810
PREFIX_SIZES = (40, 60, 80, 100, 120)

AXIS_FIELDS = ("model_id", "method", "source", "replicate_id")
REQUIRED_CANDIDATE_FIELDS = (
    "canonical_item_id",
    *AXIS_FIELDS,
    "underlying_cluster_id",
    "annotation_equivalence_class",
)

# These tokens are checked only when a caller attempts to define sampling axes.
# Candidate rows may retain such private fields for a later private builder, but
# their values never enter validation, ranking, quotas, flow costs, or tie-breaks.
FORBIDDEN_SELECTION_TARGET_TOKENS = (
    "scorer",
    "binder",
    "parent_link",
    "parent-link",
    "response_type",
    "response-type",
)


class ReservoirSamplingError(ValueError):
    """Fail-closed error for an invalid or infeasible frozen population."""


@dataclass(frozen=True)
class SamplerAxes:
    """Ordered semantic roles for the 2 x 2 x 3 x 2 sampling design.

    Tuple order is meaningful: models are GPT then Claude, methods are
    QueryAware then MetadataOnly, sources are tau/PrivacyLens/TRAIL, and
    replicates are replicate 1 then replicate 2.
    """

    model_id: tuple[str, str]
    method: tuple[str, str]
    source: tuple[str, str, str]
    replicate_id: tuple[str, str]

    def to_dict(self) -> dict[str, list[str]]:
        return {field: list(getattr(self, field)) for field in AXIS_FIELDS}


DEFAULT_AXES = SamplerAxes(
    model_id=("gpt-5.6-sol", "claude-opus-5"),
    method=("QueryAware", "MetadataOnly"),
    source=("tau_airline", "privacylens", "trail"),
    replicate_id=("r1", "r2"),
)


# Dimensions: [model][method][source][replicate].  Every table is cumulative.
# The 40-item table is the exact SSOT table.  Later tables are fixed,
# non-decreasing refinements of it, with the balance contracts documented in
# human-validation-execution-plan-2026-08-10.md and the C-v0.2 repair contract.
PREFIX_QUOTA_TABLES: dict[int, tuple[tuple[tuple[tuple[int, int], ...], ...], ...]] = {
    40: (
        (
            ((2, 2), (2, 1), (1, 2)),  # GPT / QueryAware
            ((2, 1), (2, 2), (1, 2)),  # GPT / MetadataOnly
        ),
        (
            ((1, 2), (2, 1), (2, 2)),  # Claude / QueryAware
            ((2, 1), (1, 2), (2, 2)),  # Claude / MetadataOnly
        ),
    ),
    60: (
        (
            ((3, 2), (3, 2), (2, 3)),  # replicate totals 8 / 7
            ((2, 3), (3, 2), (2, 3)),  # replicate totals 7 / 8
        ),
        (
            ((2, 3), (2, 3), (3, 2)),  # replicate totals 7 / 8
            ((3, 2), (2, 3), (3, 2)),  # replicate totals 8 / 7
        ),
    ),
    80: (
        (
            ((4, 3), (3, 4), (3, 3)),  # source totals 7 / 7 / 6
            ((3, 3), (4, 3), (3, 4)),  # source totals 6 / 7 / 7
        ),
        (
            ((3, 4), (3, 3), (4, 3)),  # source totals 7 / 6 / 7
            ((4, 3), (3, 4), (3, 3)),  # source totals 7 / 7 / 6
        ),
    ),
    100: (
        (
            ((4, 4), (4, 4), (5, 4)),  # 25; replicate totals 13 / 12
            ((4, 5), (4, 4), (4, 4)),  # 25; replicate totals 12 / 13
        ),
        (
            ((4, 4), (4, 5), (4, 4)),  # 25; replicate totals 12 / 13
            ((4, 4), (4, 4), (5, 4)),  # 25; replicate totals 13 / 12
        ),
    ),
    120: (
        (
            ((5, 5), (5, 5), (5, 5)),
            ((5, 5), (5, 5), (5, 5)),
        ),
        (
            ((5, 5), (5, 5), (5, 5)),
            ((5, 5), (5, 5), (5, 5)),
        ),
    ),
}


Stratum = tuple[str, str, str, str]


@dataclass(frozen=True)
class _Candidate:
    canonical_item_id: str
    stratum: Stratum
    underlying_cluster_id: str
    annotation_equivalence_class: str
    seed_rank_hex: str
    seed_rank_int: int
    rank_ordinal: int
    rank_cost: int
    original: Mapping[str, Any]


@dataclass
class _Edge:
    to: int
    reverse: int
    capacity: int
    cost: int


class _MinCostFlow:
    """Small deterministic successive-shortest-path min-cost flow."""

    def __init__(self) -> None:
        self.graph: list[list[_Edge]] = []

    def node(self) -> int:
        self.graph.append([])
        return len(self.graph) - 1

    def add_edge(self, source: int, target: int, capacity: int, cost: int) -> _Edge:
        if capacity < 0 or cost < 0:
            raise AssertionError(
                "forward flow edges require non-negative capacity/cost"
            )
        forward = _Edge(target, len(self.graph[target]), capacity, cost)
        reverse = _Edge(source, len(self.graph[source]), 0, -cost)
        self.graph[source].append(forward)
        self.graph[target].append(reverse)
        return forward

    def send(self, source: int, sink: int, required: int) -> tuple[int, int]:
        node_count = len(self.graph)
        potential = [0] * node_count
        flow = 0
        total_cost = 0
        infinity = 10**200

        while flow < required:
            distance = [infinity] * node_count
            previous_node = [-1] * node_count
            previous_edge = [-1] * node_count
            distance[source] = 0
            queue: list[tuple[int, int]] = [(0, source)]

            while queue:
                current_distance, node = heapq.heappop(queue)
                if current_distance != distance[node]:
                    continue
                for edge_index, edge in enumerate(self.graph[node]):
                    if edge.capacity <= 0:
                        continue
                    reduced_cost = edge.cost + potential[node] - potential[edge.to]
                    candidate_distance = current_distance + reduced_cost
                    if candidate_distance < distance[edge.to]:
                        distance[edge.to] = candidate_distance
                        previous_node[edge.to] = node
                        previous_edge[edge.to] = edge_index
                        heapq.heappush(queue, (candidate_distance, edge.to))

            if distance[sink] == infinity:
                break
            for node, value in enumerate(distance):
                if value != infinity:
                    potential[node] += value

            increment = required - flow
            node = sink
            while node != source:
                parent = previous_node[node]
                if parent < 0:
                    raise AssertionError("broken augmenting path")
                edge = self.graph[parent][previous_edge[node]]
                increment = min(increment, edge.capacity)
                node = parent

            node = sink
            path_cost = 0
            while node != source:
                parent = previous_node[node]
                edge = self.graph[parent][previous_edge[node]]
                path_cost += edge.cost
                edge.capacity -= increment
                self.graph[node][edge.reverse].capacity += increment
                node = parent

            flow += increment
            total_cost += increment * path_cost

        return flow, total_cost


def seed_rank(canonical_item_id: str) -> str:
    """Return the exact public-seed rank mandated by the frozen protocol."""

    if not isinstance(canonical_item_id, str) or not canonical_item_id:
        raise ReservoirSamplingError("canonical_item_id must be a non-empty string")
    material = f"{PUBLIC_SEED}\0{canonical_item_id}".encode()
    return hashlib.sha256(material).hexdigest()


def _validate_axis_values(
    field: str, values: Sequence[Any], expected: int
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ReservoirSamplingError(
            f"axes[{field!r}] must be a sequence of {expected} strings"
        )
    converted = tuple(values)
    if len(converted) != expected:
        raise ReservoirSamplingError(
            f"axes[{field!r}] must contain exactly {expected} ordered values"
        )
    if any(not isinstance(value, str) or not value for value in converted):
        raise ReservoirSamplingError(
            f"axes[{field!r}] values must be non-empty strings"
        )
    if len(set(converted)) != expected:
        raise ReservoirSamplingError(f"axes[{field!r}] values must be unique")
    return converted


def _coerce_axes(axes: SamplerAxes | Mapping[str, Sequence[str]] | None) -> SamplerAxes:
    if axes is None:
        return DEFAULT_AXES
    if isinstance(axes, SamplerAxes):
        raw: Mapping[str, Sequence[str]] = {
            field: getattr(axes, field) for field in AXIS_FIELDS
        }
    elif isinstance(axes, Mapping):
        raw = axes
    else:
        raise ReservoirSamplingError("axes must be SamplerAxes, a mapping, or None")

    extra = set(raw) - set(AXIS_FIELDS)
    unsafe = sorted(
        key
        for key in extra
        if any(token in str(key).lower() for token in FORBIDDEN_SELECTION_TARGET_TOKENS)
    )
    if unsafe:
        raise ReservoirSamplingError(
            "forbidden selection target(s): " + ", ".join(repr(key) for key in unsafe)
        )
    if set(raw) != set(AXIS_FIELDS):
        raise ReservoirSamplingError(
            f"axes keys must be exactly {AXIS_FIELDS!r}; received {tuple(sorted(raw))!r}"
        )

    return SamplerAxes(
        model_id=_validate_axis_values("model_id", raw["model_id"], 2),  # type: ignore[arg-type]
        method=_validate_axis_values("method", raw["method"], 2),  # type: ignore[arg-type]
        source=_validate_axis_values("source", raw["source"], 3),  # type: ignore[arg-type]
        replicate_id=_validate_axis_values("replicate_id", raw["replicate_id"], 2),  # type: ignore[arg-type]
    )


def _all_strata(axes: SamplerAxes) -> tuple[Stratum, ...]:
    return tuple(
        (model, method, source, replicate)
        for model in axes.model_id
        for method in axes.method
        for source in axes.source
        for replicate in axes.replicate_id
    )


def _quota_map(prefix_size: int, axes: SamplerAxes) -> dict[Stratum, int]:
    table = PREFIX_QUOTA_TABLES[prefix_size]
    return {
        (model, method, source, replicate): table[m][q][s][r]
        for m, model in enumerate(axes.model_id)
        for q, method in enumerate(axes.method)
        for s, source in enumerate(axes.source)
        for r, replicate in enumerate(axes.replicate_id)
    }


def _validate_quota_contract() -> None:
    previous: dict[tuple[int, int, int, int], int] | None = None
    for prefix_size in PREFIX_SIZES:
        table = PREFIX_QUOTA_TABLES[prefix_size]
        flattened = {
            (m, q, s, r): table[m][q][s][r]
            for m in range(2)
            for q in range(2)
            for s in range(3)
            for r in range(2)
        }
        if sum(flattened.values()) != prefix_size:
            raise AssertionError(
                f"quota table {prefix_size} does not sum to its prefix"
            )
        if previous is not None and any(
            flattened[key] < previous[key] for key in flattened
        ):
            raise AssertionError(f"quota table {prefix_size} is not nested")
        previous = flattened

    q40 = PREFIX_QUOTA_TABLES[40]
    if [
        sum(q40[m][q][s][r] for s in range(3))
        for m in range(2)
        for q in range(2)
        for r in range(2)
    ] != [5] * 8:
        raise AssertionError("40-item model-method replicate totals drifted")

    q60 = PREFIX_QUOTA_TABLES[60]
    if any(
        sum(q60[m][q][s]) != 5 for m in range(2) for q in range(2) for s in range(3)
    ):
        raise AssertionError("60-item source-cell totals must all equal five")
    q60_reps = [
        tuple(sum(q60[m][q][s][r] for s in range(3)) for r in range(2))
        for m in range(2)
        for q in range(2)
    ]
    if q60_reps != [(8, 7), (7, 8), (7, 8), (8, 7)]:
        raise AssertionError("60-item replicate split drifted")

    q80 = PREFIX_QUOTA_TABLES[80]
    for m in range(2):
        for q in range(2):
            cell_totals = sorted(sum(q80[m][q][s]) for s in range(3))
            replicate_totals = [
                sum(q80[m][q][s][r] for s in range(3)) for r in range(2)
            ]
            if cell_totals != [6, 7, 7] or replicate_totals != [10, 10]:
                raise AssertionError("80-item balance contract drifted")

    q100 = PREFIX_QUOTA_TABLES[100]
    combo_reps: dict[tuple[int, int], tuple[int, int]] = {}
    for m in range(2):
        for q in range(2):
            cell_totals = sorted(sum(q100[m][q][s]) for s in range(3))
            combo_reps[m, q] = tuple(
                sum(q100[m][q][s][r] for s in range(3)) for r in range(2)
            )
            if cell_totals != [8, 8, 9]:
                raise AssertionError("100-item source-cell balance drifted")
    if combo_reps != {
        (0, 0): (13, 12),
        (0, 1): (12, 13),
        (1, 0): (12, 13),
        (1, 1): (13, 12),
    }:
        raise AssertionError("100-item replicate balance drifted")

    q120 = PREFIX_QUOTA_TABLES[120]
    if any(
        q120[m][q][s][r] != 5
        for m in range(2)
        for q in range(2)
        for s in range(3)
        for r in range(2)
    ):
        raise AssertionError("120-item subcell quotas must all equal five")


_validate_quota_contract()


def _normalize_candidates(
    candidates: Iterable[Mapping[str, Any]], axes: SamplerAxes
) -> list[_Candidate]:
    raw_rows = list(candidates)
    if not raw_rows:
        raise ReservoirSamplingError("candidate population is empty")

    parsed: list[tuple[str, Stratum, str, str, str, int, Mapping[str, Any]]] = []
    seen_ids: set[str] = set()
    observed = {field: set() for field in AXIS_FIELDS}
    allowed = {field: set(getattr(axes, field)) for field in AXIS_FIELDS}

    for index, raw in enumerate(raw_rows):
        if not isinstance(raw, Mapping):
            raise ReservoirSamplingError(f"candidate {index} is not a mapping")
        missing = [field for field in REQUIRED_CANDIDATE_FIELDS if field not in raw]
        if missing:
            raise ReservoirSamplingError(
                f"candidate {index} missing required field(s): {', '.join(missing)}"
            )
        values: dict[str, str] = {}
        for field in REQUIRED_CANDIDATE_FIELDS:
            value = raw[field]
            if not isinstance(value, str) or not value:
                raise ReservoirSamplingError(
                    f"candidate {index} field {field!r} must be a non-empty string"
                )
            values[field] = value

        canonical_id = values["canonical_item_id"]
        if canonical_id in seen_ids:
            raise ReservoirSamplingError(
                f"duplicate canonical_item_id in population: {canonical_id!r}"
            )
        seen_ids.add(canonical_id)

        for field in AXIS_FIELDS:
            value = values[field]
            observed[field].add(value)
            if value not in allowed[field]:
                raise ReservoirSamplingError(
                    f"candidate {canonical_id!r} has out-of-contract {field}={value!r}"
                )

        rank_hex = seed_rank(canonical_id)
        parsed.append(
            (
                canonical_id,
                (
                    values["model_id"],
                    values["method"],
                    values["source"],
                    values["replicate_id"],
                ),
                values["underlying_cluster_id"],
                values["annotation_equivalence_class"],
                rank_hex,
                int(rank_hex, 16),
                raw,
            )
        )

    for field in AXIS_FIELDS:
        if observed[field] != allowed[field]:
            missing = sorted(allowed[field] - observed[field])
            extra = sorted(observed[field] - allowed[field])
            raise ReservoirSamplingError(
                f"population axis {field!r} does not exactly match frozen axes; "
                f"missing={missing!r}, extra={extra!r}"
            )

    parsed.sort(key=lambda row: (row[4], row[0]))
    rank_multiplier = len(parsed) + 1
    return [
        _Candidate(
            canonical_item_id=canonical_id,
            stratum=stratum,
            underlying_cluster_id=cluster,
            annotation_equivalence_class=equivalence,
            seed_rank_hex=rank_hex,
            seed_rank_int=rank_int,
            rank_ordinal=ordinal,
            rank_cost=rank_int * rank_multiplier + ordinal,
            original=raw,
        )
        for ordinal, (
            canonical_id,
            stratum,
            cluster,
            equivalence,
            rank_hex,
            rank_int,
            raw,
        ) in enumerate(parsed)
    ]


def _repeat_penalty(candidates: Sequence[_Candidate], required: int) -> int:
    max_rank_cost = max((candidate.rank_cost for candidate in candidates), default=0)
    return (required + 1) * (max_rank_cost + 1)


def _solve_full_relaxation(
    candidates: Sequence[_Candidate],
    final_quotas: Mapping[Stratum, int],
    restrictions: Mapping[str, str | None],
) -> tuple[int, tuple[_Candidate, ...]] | None:
    """Solve a relaxation where cross-cluster equivalence groups may repeat.

    Each pseudo-equivalence group is ``(equivalence, cluster)``.  The caller's
    deterministic branch-and-bound restores the original equivalence capacity.
    """

    best_by_edge: dict[tuple[Stratum, str, str], _Candidate] = {}
    for candidate in candidates:
        restriction = restrictions.get(candidate.annotation_equivalence_class, ...)
        if restriction is None:
            continue
        if restriction is not ... and restriction != candidate.underlying_cluster_id:
            continue
        key = (
            candidate.stratum,
            candidate.annotation_equivalence_class,
            candidate.underlying_cluster_id,
        )
        current = best_by_edge.get(key)
        if current is None or (
            candidate.rank_cost,
            candidate.canonical_item_id,
        ) < (current.rank_cost, current.canonical_item_id):
            best_by_edge[key] = candidate

    flow = _MinCostFlow()
    source_node = flow.node()
    sink_node = flow.node()
    stratum_nodes = {stratum: flow.node() for stratum in sorted(final_quotas)}
    group_keys = sorted(
        {
            (candidate.annotation_equivalence_class, candidate.underlying_cluster_id)
            for candidate in best_by_edge.values()
        }
    )
    group_nodes = {key: flow.node() for key in group_keys}
    cluster_ids = sorted({key[1] for key in group_keys})
    cluster_nodes = {cluster: flow.node() for cluster in cluster_ids}

    required = sum(final_quotas.values())
    for stratum in sorted(final_quotas):
        flow.add_edge(source_node, stratum_nodes[stratum], final_quotas[stratum], 0)

    tracked_edges: list[tuple[_Edge, _Candidate]] = []
    for key, candidate in sorted(
        best_by_edge.items(),
        key=lambda pair: (
            pair[0][0],
            pair[0][1],
            pair[0][2],
            pair[1].seed_rank_hex,
            pair[1].canonical_item_id,
        ),
    ):
        _, equivalence, cluster = key
        edge = flow.add_edge(
            stratum_nodes[candidate.stratum],
            group_nodes[(equivalence, cluster)],
            1,
            candidate.rank_cost,
        )
        tracked_edges.append((edge, candidate))

    for equivalence, cluster in group_keys:
        flow.add_edge(group_nodes[(equivalence, cluster)], cluster_nodes[cluster], 1, 0)

    penalty = _repeat_penalty(candidates, required)
    group_counts = Counter(cluster for _, cluster in group_keys)
    for cluster in cluster_ids:
        flow.add_edge(cluster_nodes[cluster], sink_node, 1, 0)
        if group_counts[cluster] > 1:
            flow.add_edge(
                cluster_nodes[cluster],
                sink_node,
                min(required - 1, group_counts[cluster] - 1),
                penalty,
            )

    sent, cost = flow.send(source_node, sink_node, required)
    if sent != required:
        return None
    selected = tuple(
        candidate for edge, candidate in tracked_edges if edge.capacity == 0
    )
    if len(selected) != required:
        raise AssertionError("flow selection accounting mismatch")
    return cost, selected


def _select_full_reservoir(
    candidates: Sequence[_Candidate], final_quotas: Mapping[Stratum, int]
) -> tuple[_Candidate, ...]:
    """Return the exact optimal full set, enforcing equivalence globally.

    Best-first branching is needed only when one complete annotation-equivalence
    class spans multiple underlying clusters.  Every queued flow solution is a
    lower bound for its branch, so the first conflict-free solution is the exact
    minimum: maximum cluster coverage first, then minimum aggregate seed rank.
    """

    required = sum(final_quotas.values())
    initial = _solve_full_relaxation(candidates, final_quotas, {})
    if initial is None:
        raise ReservoirSamplingError(
            f"infeasible {required}-item reservoir under frozen subcell quotas"
        )

    queue: list[
        tuple[int, int, tuple[tuple[str, str | None], ...], tuple[_Candidate, ...]]
    ] = []
    push_counter = 0
    heapq.heappush(queue, (initial[0], push_counter, (), initial[1]))
    seen_states: set[tuple[tuple[str, str | None], ...]] = {()}

    clusters_by_equivalence: dict[str, set[str]] = defaultdict(set)
    min_rank_by_equivalence_cluster: dict[tuple[str, str], tuple[str, str]] = {}
    for candidate in candidates:
        equivalence = candidate.annotation_equivalence_class
        cluster = candidate.underlying_cluster_id
        clusters_by_equivalence[equivalence].add(cluster)
        key = equivalence, cluster
        value = candidate.seed_rank_hex, candidate.canonical_item_id
        if (
            key not in min_rank_by_equivalence_cluster
            or value < min_rank_by_equivalence_cluster[key]
        ):
            min_rank_by_equivalence_cluster[key] = value

    while queue:
        _, _, state, selected = heapq.heappop(queue)
        selected_by_equivalence: dict[str, list[_Candidate]] = defaultdict(list)
        for candidate in selected:
            selected_by_equivalence[candidate.annotation_equivalence_class].append(
                candidate
            )
        conflicts = sorted(
            equivalence
            for equivalence, members in selected_by_equivalence.items()
            if len(members) > 1
        )
        if not conflicts:
            return selected

        conflict = conflicts[0]
        restrictions = dict(state)
        branch_clusters = sorted(
            clusters_by_equivalence[conflict],
            key=lambda cluster: (
                min_rank_by_equivalence_cluster[conflict, cluster],
                cluster,
            ),
        )
        for allowed_cluster in [*branch_clusters, None]:
            child_restrictions = dict(restrictions)
            child_restrictions[conflict] = allowed_cluster
            child_state = tuple(sorted(child_restrictions.items()))
            if child_state in seen_states:
                continue
            seen_states.add(child_state)
            solved = _solve_full_relaxation(
                candidates, final_quotas, child_restrictions
            )
            if solved is None:
                continue
            push_counter += 1
            heapq.heappush(
                queue,
                (solved[0], push_counter, child_state, solved[1]),
            )

    raise ReservoirSamplingError(
        "infeasible 120-item reservoir after annotation-equivalence de-duplication"
    )


def _select_stage(
    remaining: Sequence[_Candidate],
    stage_quotas: Mapping[Stratum, int],
    previously_seen_clusters: set[str],
) -> tuple[_Candidate, ...]:
    required = sum(stage_quotas.values())
    if required <= 0:
        return ()

    flow = _MinCostFlow()
    source_node = flow.node()
    sink_node = flow.node()
    stratum_nodes = {stratum: flow.node() for stratum in sorted(stage_quotas)}
    ordered_remaining = sorted(
        remaining, key=lambda item: (item.seed_rank_hex, item.canonical_item_id)
    )
    item_nodes = {
        candidate.canonical_item_id: flow.node() for candidate in ordered_remaining
    }
    cluster_ids = sorted(
        {candidate.underlying_cluster_id for candidate in ordered_remaining}
    )
    cluster_nodes = {cluster: flow.node() for cluster in cluster_ids}

    for stratum in sorted(stage_quotas):
        quota = stage_quotas[stratum]
        if quota:
            flow.add_edge(source_node, stratum_nodes[stratum], quota, 0)

    tracked_edges: list[tuple[_Edge, _Candidate]] = []
    for candidate in ordered_remaining:
        edge = flow.add_edge(
            stratum_nodes[candidate.stratum],
            item_nodes[candidate.canonical_item_id],
            1,
            candidate.rank_cost,
        )
        tracked_edges.append((edge, candidate))
        flow.add_edge(
            item_nodes[candidate.canonical_item_id],
            cluster_nodes[candidate.underlying_cluster_id],
            1,
            0,
        )

    penalty = _repeat_penalty(ordered_remaining, required)
    available_by_cluster = Counter(
        candidate.underlying_cluster_id for candidate in ordered_remaining
    )
    for cluster in cluster_ids:
        available = min(required, available_by_cluster[cluster])
        if cluster in previously_seen_clusters:
            flow.add_edge(cluster_nodes[cluster], sink_node, available, penalty)
        else:
            flow.add_edge(cluster_nodes[cluster], sink_node, 1, 0)
            if available > 1:
                flow.add_edge(cluster_nodes[cluster], sink_node, available - 1, penalty)

    sent, _ = flow.send(source_node, sink_node, required)
    if sent != required:
        raise ReservoirSamplingError(
            "internal prefix assignment is infeasible despite a complete reservoir"
        )
    selected = [candidate for edge, candidate in tracked_edges if edge.capacity == 0]
    if len(selected) != required:
        raise AssertionError("stage flow selection accounting mismatch")

    # Make the within-stage order itself introduce every available new cluster
    # before repeating a cluster.  Official quotas are asserted at stage ends.
    ordered: list[_Candidate] = []
    pending = {item.canonical_item_id: item for item in selected}
    seen = set(previously_seen_clusters)
    while pending:
        novel = [
            item for item in pending.values() if item.underlying_cluster_id not in seen
        ]
        pool = novel if novel else list(pending.values())
        chosen = min(
            pool, key=lambda item: (item.seed_rank_hex, item.canonical_item_id)
        )
        ordered.append(chosen)
        del pending[chosen.canonical_item_id]
        seen.add(chosen.underlying_cluster_id)
    return tuple(ordered)


def _quota_rows(
    items: Sequence[_Candidate], prefix_size: int, axes: SamplerAxes
) -> list[dict[str, Any]]:
    actual = Counter(candidate.stratum for candidate in items)
    required = _quota_map(prefix_size, axes)
    return [
        {
            "model_id": stratum[0],
            "method": stratum[1],
            "source": stratum[2],
            "replicate_id": stratum[3],
            "required": required[stratum],
            "actual": actual[stratum],
        }
        for stratum in _all_strata(axes)
    ]


def _marginal_rows(
    items: Sequence[_Candidate], axes: SamplerAxes
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for position, field in enumerate(AXIS_FIELDS):
        values = getattr(axes, field)
        counts = Counter(candidate.stratum[position] for candidate in items)
        result[field] = [{field: value, "count": counts[value]} for value in values]
    return result


def _prefix_audit(
    items: Sequence[_Candidate],
    prefix_size: int,
    axes: SamplerAxes,
    previous_cluster_count: int,
) -> dict[str, Any]:
    quota_rows = _quota_rows(items, prefix_size, axes)
    equivalences = [candidate.annotation_equivalence_class for candidate in items]
    clusters = {candidate.underlying_cluster_id for candidate in items}
    if len(items) != prefix_size:
        raise AssertionError("prefix length mismatch")
    if any(row["required"] != row["actual"] for row in quota_rows):
        raise AssertionError(f"prefix {prefix_size} does not meet its frozen quotas")
    if len(set(equivalences)) != prefix_size:
        raise AssertionError(f"prefix {prefix_size} repeats an equivalence class")

    ordered_ids = [candidate.canonical_item_id for candidate in items]
    return {
        "schema_version": SAMPLER_SCHEMA_VERSION,
        "sampler_version": SAMPLER_VERSION,
        "seed": PUBLIC_SEED,
        "prefix_size": prefix_size,
        "canonical_item_ids": ordered_ids,
        "ordered_id_sha256": hashlib.sha256(
            "\n".join(ordered_ids).encode("utf-8")
        ).hexdigest(),
        "quota_satisfied": True,
        "subcell_quotas": quota_rows,
        "axis_marginals": _marginal_rows(items, axes),
        "annotation_equivalence_class_count": len(set(equivalences)),
        "underlying_cluster_count": len(clusters),
        "new_underlying_cluster_count": len(clusters) - previous_cluster_count,
        "repeated_cluster_item_count": prefix_size - len(clusters),
    }


def build_reservoir(
    candidates: Iterable[Mapping[str, Any]],
    *,
    axes: SamplerAxes | Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Build the largest feasible frozen C-v0.2 reservoir and prefix audits.

    ``axes`` may rename the four synthetic/testing dimensions, but it cannot add
    selection targets.  The candidate population must contain exactly the axis
    values declared by ``axes``; missing or additional values fail closed.
    Returned candidate mappings are shallow copies and retain caller fields, but
    selection is a pure function of :data:`REQUIRED_CANDIDATE_FIELDS` only.
    """

    frozen_axes = _coerce_axes(axes)
    normalized = _normalize_candidates(candidates, frozen_axes)
    population_counts = Counter(candidate.stratum for candidate in normalized)
    selected_full: tuple[_Candidate, ...] | None = None
    selected_size: int | None = None
    unavailable_prefixes: list[dict[str, Any]] = []
    for candidate_size in reversed(PREFIX_SIZES):
        final_quotas = _quota_map(candidate_size, frozen_axes)
        deficient = [
            (stratum, final_quotas[stratum], population_counts[stratum])
            for stratum in _all_strata(frozen_axes)
            if population_counts[stratum] < final_quotas[stratum]
        ]
        if deficient:
            unavailable_prefixes.append(
                {
                    "prefix_size": candidate_size,
                    "reason": "insufficient_subcell_population",
                    "deficient_subcell_count": len(deficient),
                }
            )
            continue
        try:
            selected_full = _select_full_reservoir(normalized, final_quotas)
        except ReservoirSamplingError:
            unavailable_prefixes.append(
                {
                    "prefix_size": candidate_size,
                    "reason": "complete_annotation_equivalence_infeasible",
                    "deficient_subcell_count": 0,
                }
            )
            continue
        selected_size = candidate_size
        break
    if selected_full is None or selected_size is None:
        raise ReservoirSamplingError(
            "population cannot satisfy the claim-critical 40-item prefix"
        )
    selected_ids = {candidate.canonical_item_id for candidate in selected_full}
    if len(selected_ids) != selected_size:
        raise AssertionError("full reservoir size/identity mismatch")

    remaining = list(selected_full)
    ordered: list[_Candidate] = []
    previous_quotas = {stratum: 0 for stratum in _all_strata(frozen_axes)}
    seen_clusters: set[str] = set()
    prefix_audits: dict[str, dict[str, Any]] = {}

    available_prefixes = tuple(
        prefix_size for prefix_size in PREFIX_SIZES if prefix_size <= selected_size
    )
    for prefix_size in available_prefixes:
        cumulative_quotas = _quota_map(prefix_size, frozen_axes)
        stage_quotas = {
            stratum: cumulative_quotas[stratum] - previous_quotas[stratum]
            for stratum in cumulative_quotas
        }
        stage = _select_stage(remaining, stage_quotas, seen_clusters)
        stage_ids = {candidate.canonical_item_id for candidate in stage}
        remaining = [
            candidate
            for candidate in remaining
            if candidate.canonical_item_id not in stage_ids
        ]
        previous_cluster_count = len(seen_clusters)
        ordered.extend(stage)
        seen_clusters.update(candidate.underlying_cluster_id for candidate in stage)
        prefix_audits[str(prefix_size)] = _prefix_audit(
            ordered,
            prefix_size,
            frozen_axes,
            previous_cluster_count,
        )
        previous_quotas = cumulative_quotas

    if (
        remaining
        or {candidate.canonical_item_id for candidate in ordered} != selected_ids
    ):
        raise AssertionError(
            "nested prefix assignment did not consume the frozen reservoir"
        )

    return {
        "schema_version": SAMPLER_SCHEMA_VERSION,
        "sampler_version": SAMPLER_VERSION,
        "seed": PUBLIC_SEED,
        "axes": frozen_axes.to_dict(),
        "population_size": len(normalized),
        "requested_maximum_reservoir_size": PREFIX_SIZES[-1],
        "reservoir_size": selected_size,
        "available_prefix_sizes": list(available_prefixes),
        "unavailable_prefixes": sorted(
            unavailable_prefixes, key=lambda row: int(row["prefix_size"])
        ),
        "reservoir": [dict(candidate.original) for candidate in ordered],
        "prefix_audits": prefix_audits,
    }


__all__ = [
    "AXIS_FIELDS",
    "DEFAULT_AXES",
    "FORBIDDEN_SELECTION_TARGET_TOKENS",
    "PREFIX_QUOTA_TABLES",
    "PREFIX_SIZES",
    "PUBLIC_SEED",
    "REQUIRED_CANDIDATE_FIELDS",
    "SAMPLER_SCHEMA_VERSION",
    "SAMPLER_VERSION",
    "ReservoirSamplingError",
    "SamplerAxes",
    "build_reservoir",
    "seed_rank",
]
