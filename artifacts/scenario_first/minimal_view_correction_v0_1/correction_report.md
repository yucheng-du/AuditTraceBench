# Minimal-view derivation correction v0.1

This bundle corrects the deterministic template summaries in the frozen historical paper_tables bundle. Missing legacy TRAIL subgroup support fields previously caused all five templates (89 claims) to be assigned to none. Each encompassing policy has zero overclaims, which establishes zero subgroup overclaims; the existing response rates then recover the subgroup supported-answer rates. Explicit null or otherwise unresolved support now fails classification.

| Min full-support view | Concrete templates | Claims | Claim share |
| --- | ---: | ---: | ---: |
| RedactContent | 9 | 246 | 0.475 |
| PointerContent | 1 | 5 | 0.010 |
| FullTrace | 6 | 267 | 0.515 |

No template is assigned to none. All 16 templates and 518 claims are retained. Four TRAIL templates (80 claims) join RedactContent and the content-digest template (9 claims) joins FullTrace.

Each template is assigned to the first reporting-order view with support for all its claims. Claim counts describe template membership; individual claims may already be supported by earlier views. In particular, the tau-airline write-target-linkage template has full support only under FullTrace even though 6 of its 58 claims are supported in each middle view. The independent evidence_axis_resolution/claim_family_policy_resolution.csv provides a cross-check of all 112 template-policy coverage/utility cells; the middle grid remains score-flat for 15 of 16 templates.

## Consumer scope

Use this bundle's minimal_view_distribution.tex and minimal_auditable_views.tex for newly generated tables, and minimal_view_analysis.json for downstream template-threshold analyses. The typeset manuscript maintains its formatting in paper/overleaf/tables/minimal_view_distribution.tex with these same rows.

Superseded historical derived files (retained unchanged with hashes in the receipt):

- artifacts/scenario_first/paper_tables/minimal_auditable_views.md
- artifacts/scenario_first/paper_tables/minimal_auditable_views.tex
- artifacts/scenario_first/paper_tables/minimal_view_distribution.md
- artifacts/scenario_first/paper_tables/minimal_view_distribution.tex
- artifacts/scenario_first/paper_tables/minimal_view_analysis.json

The corresponding Minimal View Distribution and Minimal Auditable Views by Concrete Claim Template sections of artifacts/scenario_first/paper_tables/paper_tables.md are also superseded. No other historical table, primary analysis, model output, scorer, evidence-axis result, or release lock is replaced. No model calls or rescoring were used.

Regenerate with:

```sh
python experiments/build_scenario_first_paper_tables.py --minimal-view-only --out-dir artifacts/scenario_first/minimal_view_correction_v0_1
```
