# Scenario-First AEP Matched-Selector Frontier

Date: 2026-07-17

Status: complete offline extension over the exact frozen n30 public units.

Each budget starts at the unavoidable sparse graph skeleton and adds 0%, 25%, 50%, 75%, or 100% of the unit's MetadataOnly-minus-skeleton capacity independently for canonical view bytes and disclosed evidence leaves. Controls are then capped by the realized QueryAware cost on that same unit.

| Budget | Selector | Public reference answerable | Private-oracle supported | Private-oracle utility | View bytes (30-unit sum) | Leaves (30-unit sum) | Whole packet bytes (30-unit sum) |
|---|---|---:|---:|---:|---:|---:|---:|
| skeleton | QueryAwareAEP | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 35,385 | 0 | 146,253 |
| skeleton | QueryAgnosticRosterFirst | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 35,385 | 0 | 146,253 |
| skeleton | SeededRandom | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 35,385 | 0 | 146,253 |
| optional_capacity_025pct | QueryAwareAEP | 0.744 [0.673, 0.797] | 0.744 [0.673, 0.797] | 0.872 [0.836, 0.898] | 44,714 | 263 | 155,582 |
| optional_capacity_025pct | QueryAgnosticRosterFirst | 0.375 [0.278, 0.458] | 0.375 [0.278, 0.458] | 0.688 [0.639, 0.729] | 43,385 | 263 | 154,253 |
| optional_capacity_025pct | SeededRandom | 0.000 [0.000, 0.000] | 0.009 [0.000, 0.028] | 0.505 [0.500, 0.514] | 43,963.3 | 232 | 154,831.3 |
| optional_capacity_050pct | QueryAwareAEP | 0.833 [0.833, 0.833] | 0.833 [0.833, 0.833] | 0.917 [0.917, 0.917] | 71,925 | 786 | 182,793 |
| optional_capacity_050pct | QueryAgnosticRosterFirst | 0.375 [0.278, 0.458] | 0.375 [0.278, 0.458] | 0.688 [0.639, 0.729] | 67,148 | 786 | 178,016 |
| optional_capacity_050pct | SeededRandom | 0.009 [0.002, 0.020] | 0.019 [0.003, 0.042] | 0.506 [0.500, 0.517] | 62,140 | 687.3 | 173,008 |
| optional_capacity_075pct | QueryAwareAEP | 0.833 [0.833, 0.833] | 0.833 [0.833, 0.833] | 0.917 [0.917, 0.917] | 71,925 | 786 | 182,793 |
| optional_capacity_075pct | QueryAgnosticRosterFirst | 0.375 [0.278, 0.458] | 0.375 [0.278, 0.458] | 0.688 [0.639, 0.729] | 67,148 | 786 | 178,016 |
| optional_capacity_075pct | SeededRandom | 0.009 [0.002, 0.020] | 0.019 [0.003, 0.042] | 0.506 [0.500, 0.517] | 62,140 | 687.3 | 173,008 |
| metadata_cap | QueryAwareAEP | 0.852 [0.833, 0.889] | 0.852 [0.833, 0.889] | 0.926 [0.917, 0.944] | 72,611 | 796 | 183,479 |
| metadata_cap | QueryAgnosticRosterFirst | 0.375 [0.278, 0.458] | 0.375 [0.278, 0.458] | 0.688 [0.639, 0.729] | 67,695 | 796 | 178,563 |
| metadata_cap | SeededRandom | 0.009 [0.002, 0.020] | 0.019 [0.003, 0.042] | 0.506 [0.500, 0.517] | 62,647 | 697.3 | 173,515 |

## Full-Cap Paired Differences

QueryAwareAEP minus the cost-matched reference; intervals resample whole clusters within source and give the three sources equal weight.

| Reference | Public answerable delta | Supported delta | Utility delta | Overclaim delta |
|---|---:|---:|---:|---:|
| QueryAgnosticRosterFirst | 0.477 [0.389, 0.574] | 0.477 [0.389, 0.574] | 0.238 [0.194, 0.287] | 0.000 [0.000, 0.000] |
| SeededRandom | 0.842 [0.816, 0.883] | 0.833 [0.798, 0.877] | 0.420 [0.402, 0.442] | -0.006 [-0.012, 0.000] |

## Interpretation Lock

- `QueryAwareAEP` is the existing hand-written, same-source bounded reference, not a learned planner.
- `QueryAgnosticRosterFirst` and `SeededRandom` never receive claims or private contexts.
- The controls use coarser atoms than QueryAwareAEP and may leave byte or leaf capacity unused; this frontier does not isolate conditioning from granularity or realized spend.
- Random seeds are deterministic sensitivity repeats and are averaged within cluster; they are not extra n.
- The scorer-private rule-oracle evaluation is non-deployable, is never used for selection, and publishes no private row or witness.
- Whole-packet bytes include the query prior, task context, instructions/schema, and protocol residual; batch and provider envelopes remain excluded.
- At the 100% budget, all 30 QueryAware views reproduce the frozen MetadataOnly-cap AEP handoff exactly.
