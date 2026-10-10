# Scenario-First Claim-Conditioned Lexical Selector Frontier

Date: 2026-07-20

A deterministic lexical-retrieval selector reads each frozen n30 packet only through the public firewall, ranks public evidence at the same evidence-atom granularity as the claim-blind controls, and fills the same realized QueryAware cost cap. No external model is called.

Primary lexical config: `ngram_cosine.n3.tw1`.

## Full-cap supported-answer macro (private rule oracle)

| Selector | Supported | Selective utility | Public answerable | View bytes | Leaves |
|---|---:|---:|---:|---:|---:|
| QueryAwareAEP | 0.852 [0.833, 0.889] | 0.926 [0.917, 0.944] | 0.852 [0.833, 0.889] | 2422.750 | 27.194 |
| LexicalRetrieval | 0.262 [0.174, 0.359] | 0.578 [0.534, 0.628] | 0.146 [0.124, 0.185] | 1956.565 | 27.194 |
| QueryAgnosticRosterFirst | 0.375 [0.278, 0.458] | 0.688 [0.639, 0.729] | 0.375 [0.278, 0.458] | 2257.954 | 27.194 |
| SeededRandom | 0.019 [0.003, 0.042] | 0.506 [0.500, 0.517] | 0.009 [0.002, 0.020] | 2055.747 | 24.451 |

## Fraction of QueryAware advantage recovered (full cap, supported)

| Reference control | QueryAware advantage | Lexical advantage | Fraction recovered |
|---|---:|---:|---:|
| SeededRandom | 0.833 | 0.243 [0.161, 0.336] | 29.2% |
| QueryAgnosticRosterFirst | 0.477 | -0.113 [-0.235, 0.016] | -23.7% |

## Per-source supported (full cap) — where conditioning helps vs hurts

| Source | QueryAware | Lexical | QueryAgnostic | SeededRandom |
|---|---:|---:|---:|---:|
| privacylens | 0.556 | 0.111 | 0.500 | 0.000 |
| tau_airline | 1.000 | 0.292 | 0.625 | 0.028 |
| trail | 1.000 | 0.383 | 0.000 | 0.028 |

## Interpretation

- `Lexical - SeededRandom` shares the per-atom greedy mechanism and isolates claim conditioning: it is the clean recovery anchor.
- `Lexical - QueryAgnosticRosterFirst` is the roadmap-named contrast but is confounded by mechanism. The structural roster prior beats naive lexical on completeness/absence claims (tau_airline no-write, PrivacyLens membership), while lexical wins decisively on anchor claims (TRAIL span ids).
- The lexical selector is an automated baseline, not a learned method; it recovers part of the hand-written QueryAware advantage at coarse granularity, and the residual is the fine-grained, completeness-aware planning the compiler adds.
- The scorer-private rule-oracle evaluation is non-deployable and is never used for selection.
