# General public-input selector: bounded October comparison

Thirty frozen natural clusters, 125 claims, two external byte/leaf caps. All methods share the per-unit cap; realized costs can differ. LLM selection and auditing use the same requested model in separate fresh processes. The selector sees the complete public candidate graph; exposure measures the later auditor view, not all data seen by the selection service. This does not test unseen-cluster, unseen-template, cross-model, or counterfactual sparse-view generalization.

S is strict correctness-and-grounding credit per all claims; O is decisive answers without full contract credit per all claims. Intervals are paired/source-stratified cluster bootstrap where a contrast is reported, and source-stratified cluster bootstrap for individual means (95%, 10,000 draws). Reported costs below are ordinary per-packet means over the 30 sampled units.

| Auditor | Capacity | Method | S [95% CI] | O | Response | Utility | Mean view bytes | Mean leaves |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| gpt-6-astra/ultra | 0.5 | GeneralPublicLLM | 0.793 [0.713, 0.868] | 0.058 | 0.852 | 0.868 | 3480.5 | 60.4 |
| gpt-6-astra/ultra | 0.5 | LexicalNgram | 0.377 [0.292, 0.474] | 0.066 | 0.442 | 0.656 | 3396.9 | 47.2 |
| gpt-6-astra/ultra | 0.5 | RosterFirst | 0.417 [0.333, 0.500] | 0.000 | 0.417 | 0.681 | 3108.9 | 62.3 |
| gpt-6-astra/ultra | 1.0 | GeneralPublicLLM | 0.926 [0.870, 0.981] | 0.000 | 0.926 | 0.963 | 5894.0 | 103.6 |
| gpt-6-astra/ultra | 1.0 | LexicalNgram | 0.434 [0.347, 0.530] | 0.168 | 0.602 | 0.633 | 5816.4 | 85.3 |
| gpt-6-astra/ultra | 1.0 | RosterFirst | 0.792 [0.779, 0.804] | 0.000 | 0.792 | 0.896 | 5787.0 | 130.4 |
| rule | 0.5 | GeneralPublicLLM | 0.820 [0.769, 0.872] | 0.029 | 0.849 | 0.895 | 3480.5 | 60.4 |
| rule | 0.5 | LexicalNgram | 0.327 [0.231, 0.431] | 0.105 | 0.432 | 0.611 | 3396.9 | 47.2 |
| rule | 0.5 | NativeQueryAware | 0.833 [0.833, 0.833] | 0.000 | 0.833 | 0.917 | 2397.5 | 26.2 |
| rule | 0.5 | RosterFirst | 0.472 [0.417, 0.500] | 0.000 | 0.472 | 0.736 | 3108.9 | 62.3 |
| rule | 0.5 | SeededRandom | 0.077 [0.048, 0.111] | 0.021 | 0.098 | 0.528 | 3548.7 | 52.5 |
| rule | 1.0 | GeneralPublicLLM | 0.926 [0.870, 0.981] | 0.000 | 0.926 | 0.963 | 5894.0 | 103.6 |
| rule | 1.0 | LexicalNgram | 0.384 [0.282, 0.495] | 0.105 | 0.489 | 0.639 | 5816.4 | 85.3 |
| rule | 1.0 | NativeQueryAware | 0.852 [0.833, 0.889] | 0.000 | 0.852 | 0.926 | 2420.4 | 26.5 |
| rule | 1.0 | RosterFirst | 0.792 [0.779, 0.804] | 0.000 | 0.792 | 0.896 | 5787.0 | 130.4 |
| rule | 1.0 | SeededRandom | 0.200 [0.147, 0.253] | 0.029 | 0.229 | 0.586 | 5946.8 | 96.6 |

| Auditor | Capacity | Contrast | Δ S [95% paired CI] |
|---|---:|---|---:|
| gpt-6-astra/ultra | 0.5 | GeneralPublicLLM − LexicalNgram | 0.417 [0.310, 0.512] |
| gpt-6-astra/ultra | 0.5 | GeneralPublicLLM − RosterFirst | 0.377 [0.328, 0.448] |
| gpt-6-astra/ultra | 1.0 | GeneralPublicLLM − LexicalNgram | 0.492 [0.396, 0.581] |
| gpt-6-astra/ultra | 1.0 | GeneralPublicLLM − RosterFirst | 0.133 [0.078, 0.188] |
| rule | 0.5 | GeneralPublicLLM − LexicalNgram | 0.493 [0.381, 0.592] |
| rule | 0.5 | GeneralPublicLLM − RosterFirst | 0.348 [0.282, 0.426] |
| rule | 1.0 | GeneralPublicLLM − LexicalNgram | 0.542 [0.431, 0.646] |
| rule | 1.0 | GeneralPublicLLM − RosterFirst | 0.133 [0.078, 0.188] |

NativeQueryAware is a rule-only descriptive reference with a narrower nested-path action space. SeededRandom averages three fixed seeds within each cluster. The ranking is reused across capacities; greedy projections need not be nested. This is one generation per selector unit and one auditor response per selected packet, so intervals describe sample-cluster uncertainty, not repeated-generation uncertainty. Exact selected-view overlap is recorded in view_overlap.json. Full per-source/per-unit rows and all four metric intervals are retained in scored_rows.json and analysis.json.
