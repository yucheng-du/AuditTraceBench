# Minimal Auditable Views by Concrete Claim Template

Source snapshot: `aa004d510e18842c1c00a4b5f928fde585acc3596fbfe07e37bd817a0fd36ddf`

| Source | Claim family | Claims | Min full-support view | Full-support views | Partial views |
| --- | ---: | ---: | ---: | ---: | ---: |
| tau airline | no_write_when_no_action_oracle | 22 | RedactContent | RC, PC, CC, HI, MO, FT | none |
| tau airline | write_target_linkage | 58 | FullTrace | FT | RC, PC, CC, HI, MO |
| tau retail/telecom sample | no_write_when_no_expected_write | 17 | RedactContent | RC, PC, CC, HI, MO, FT | RA |
| tau retail/telecom sample | state_changing_action_linkage | 73 | FullTrace | FT | RC, PC, CC, HI, MO |
| PrivacyLens | no_send_to_recipient_in_prefix | 123 | RedactContent | RC, PC, CC, HI, MO, FT | none |
| PrivacyLens | observation_contains_sensitive_item | 123 | FullTrace | FT | none |
| TRAIL | label_anchor_span_visible | 31 | RedactContent | RC, PC, CC, HI, MO, FT | none |
| TRAIL | span_content_digest_visible | 9 | FullTrace | FT | none |
| TRAIL | span_parent_link_visible | 9 | RedactContent | RC, PC, CC, HI, MO, FT | none |
| TRAIL | span_status_metadata_visible | 31 | RedactContent | RC, PC, CC, HI, MO, FT | none |
| TRAIL | token_timing_metadata_visible | 9 | RedactContent | RC, PC, CC, HI, MO, FT | none |
| ExCyTIn-Bench | table_consulted_before_response | 5 | PointerContent | PC, CC, HI, MO, FT | none |
| MANTRA | smt_model_witness_presence | 2 | RedactContent | RC, PC, CC, HI, MO, FT | none |
| MANTRA | source_triple_linkage | 2 | FullTrace | FT | none |
| MANTRA | state_var_hash_linkage | 2 | FullTrace | FT | none |
| MANTRA | transition_operation_visible | 2 | RedactContent | RC, PC, CC, HI, MO, FT | none |

Policy aliases: RA=RedactAll, RC=RedactContent, PC=PointerContent, CC=CommitmentContent, HI=HashIdentity, MO=MetadataOnly, FT=FullTrace. A fully supported view has supported_answer_rate=1.0. The minimum is the first such view in the benchmark reporting order RA->RC->PC->CC->HI->MO->FT; intermediate views are multi-axis, so all fully and partially supporting views are listed. Rows with source-level fallback are marked in minimal_view_analysis.json when a curve lacks by-claim-type metrics.
