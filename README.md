# AuditTraceBench

Repository for the paper *AuditTraceBench: What Evidence Does an Auditor Need
from an Agent Trace?*

It contains the code, data and model outputs behind the paper's results, plus
scripts to regenerate the figures and evaluate new auditors.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/pip install --no-deps -e .
```

## Repository map

| Path | Contents |
|---|---|
| `audittracebench/` | Benchmark code: source adapters, disclosure views, scorers, selectors, local evaluation CLI |
| `minaudit/` | Controlled mechanism diagnostic (Appendix F); the package name comes from an earlier version of the project |
| `experiments/` | Scripts that built the packets, ran the auditors and computed the results |
| `paper/` | Scripts that render the paper's figures and generated tables, with their outputs in `figures/` and `tables/` |
| `artifacts/scenario_first/<source>/ai_auditor_public/` | Public packets for each of the six sources |
| `artifacts/scenario_first/llm_auditor_sample_scaled/seed_20260712_n30/` | The 125-claim primary sample |
| `artifacts/scenario_first/arr_october_scoring_v1/` | Scored results for the main tables |
| `artifacts/scenario_first/scorer_format_normalization_v0_1/` | LLM-auditor scores before and after the quotation-format correction |
| `artifacts/scenario_first_counterfactual/` | Original/edited trace pairs and the GPT run on them |

## Where each result comes from

Paths are under `artifacts/scenario_first/`.

| Paper item | Data |
|---|---|
| Table 1 | `benchmark_summary.json`, `independence_cluster_inventory.json` |
| Table 2 | `evidence_dependencies_october_v1/` |
| Tables 3, 8, 12 | `arr_october_scoring_v1/`, `scorer_format_normalization_v0_1/` |
| Table 5 | `llm_auditor_sample_scaled/`, `aep_bridge_scaled/`, `real_auditor_replicates_v0_2/` |
| Tables 6, 7 | `minimal_view_correction_v0_1/` |
| Table 9 | `arr_october_scoring_v1/query_signal/` |
| Table 10, Figure 2 | `general_selector_arr_october_v0_1/` |
| Table 11, Figure 3 | `evidence_axis_resolution/`, `figures/disclosure_curve_points.json` |
| Table 13, Figure 4 | `arr_october_scoring_v1/counterfactual_score.json`, `../scenario_first_counterfactual/` |
| Author spot-checks | `human_validation_c_v0_2/`, `targeted_author_check_v0_1/`, `scorer_format_followup_review_v0_1/` |
| Appendix F | `controlled_mechanism_diagnostic/` |

- Claude Opus 5 run receipts are in `opus_arr_october_v0_1/`.
- Opus 5 scores in `arr_october_scoring_v1/` predate the TRAIL quotation-format
  correction. `scorer_format_normalization_v0_1/format_normalization.json` lists
  them (`strict`) next to the corrected scores reported in the paper
  (`normalized`). The shipped `trail.py` includes the correction, so `trail.py`
  hashes in earlier receipts refer to the previous version.
- `arr_october_scoring_v1/models/primary.json` and `core.json` also hold an
  earlier Claude Opus 4.8 condition that the paper does not report.
- Rescoring stored model outputs requires the scorer-private witnesses, which
  are not released.

## Regenerating figures and tables

These scripts read only the committed results. The first writes the corrected
LLM-auditor cells of Tables 3, 8 and 12 into `paper/tables/`; the table layouts
were finished by hand.

```bash
.venv/bin/python paper/update_format_normalized_tables.py
```

The figures need Matplotlib 3.10.8 and `rsvg-convert`, and are written to
`paper/figures/`:

```bash
python3.12 -m venv .venv-paper
.venv-paper/bin/pip install -r paper/requirements-lock.txt
SOURCE_DATE_EPOCH=946684800 .venv-paper/bin/python paper/generate_all_figures.py
```

## Evaluating a new auditor or selector

See [EVALUATING.md](EVALUATING.md).

## Notes and licenses

[REDACTIONS.md](REDACTIONS.md) lists files whose machine-specific paths or
comments were edited for this release. Data derived from upstream sources keeps
the upstream terms listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md);
license texts are in `LICENSES/`.
