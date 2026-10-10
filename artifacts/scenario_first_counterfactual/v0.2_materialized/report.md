# Scenario-First Counterfactual Materialized Split

Artifact: `v0.2_materialized`

## Census

| Stratum | Instances | Satisfied | Violated | Unknown |
|---|---:|---:|---:|---:|
| Pair-natural | 465 | 441 | 24 | 0 |
| Intervention | 465 | 24 | 441 | 0 |
| Paired members | 930 | 465 | 465 | 0 |

## Release Boundary

The public release contains 930 opaque, focal-claim FullTrace packets in 59 auditor contexts. Pair linkage, variants, patches, witnesses, truth, and scoring strata are private.

Truth is checker-compiled through the existing source predicates. The repeated compiler call is a cross-check, not independent ground truth.
