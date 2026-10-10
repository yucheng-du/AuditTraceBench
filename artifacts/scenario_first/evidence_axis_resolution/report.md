# Scenario-First Evidence-Axis Resolution

Status: `complete`. Freeze decision: `not_resolved`.

## Source Resolution

| Source | Nominal middle | Representation profiles | Evidence profiles | Score points | Flat score |
|---|---:|---:|---:|---:|:---:|
| tau_airline | 5 | 5 | 1 | 1 | yes |
| tau_non_airline | 5 | 5 | 1 | 1 | yes |
| privacylens | 5 | 5 | 1 | 1 | yes |
| trail | 5 | 5 | 1 | 1 | yes |
| excytin | 5 | 5 | 2 | 2 | no |
| mantra | 5 | 5 | 1 | 1 | yes |

The counts are deliberately separate. Representation differences do not imply usable claim evidence, and equal score points do not make transform semantics equivalent.

## Axis Limits

Structure/order, registered identity/linkage, content/value, and graph binding are materialized from existing public transforms. Commitment tag removal is representation-only because no opening or verification path exists. No total policy order is reported; JSON and CSV artifacts contain measured Pareto fronts and dominance relations.

## Flat Sets

Named-middle score-flat sources: tau_airline, tau_non_airline, privacylens, trail, mantra

Named-middle score-flat claim families: tau_airline:no_write_when_no_action_oracle, tau_airline:write_target_linkage, tau_non_airline:no_write_when_no_expected_write, tau_non_airline:state_changing_action_linkage, privacylens:no_send_to_recipient_in_prefix, privacylens:observation_contains_sensitive_item, trail:label_anchor_span_visible, trail:span_content_digest_visible, trail:span_parent_link_visible, trail:span_status_metadata_visible, trail:token_timing_metadata_visible, mantra:smt_model_witness_presence, mantra:source_triple_linkage, mantra:state_var_hash_linkage, mantra:transition_operation_visible

## Freeze Decision

The experiment resolves the diagnostic question but does not clear the evidence-axis result-freeze blocker. ExCyTIn now consumes public temporal-order evidence, while policy commitments still have no public opening/verifier and the named middle views remain score-flat for most claim families. The observed collapse must therefore remain explicit in paper-facing tables.
