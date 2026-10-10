# Citation format normalization v0.1

This correction accepts only an unambiguous exact string dictionary entry at the citation’s existing node and field: `key=value`, `key: value`, or one JSON member fragment. It retains the source scorer’s verdict, answerability, target, role, relation, and citation-count rules. Inputs are never rewritten.

`format_normalization.json` contains the original (`strict`) and corrected (`normalized`) scores, utility, original-bootstrap confidence intervals, replicate ranges, and QueryAwareAEP−MetadataOnly contrasts for both current-paper auditors and all seven methods. `population_summary.json` binds the frozen scientific source, raw outputs, and correction code. The independent format-only runner has no dependency on the broader semantic diagnostic.

From the repository root:

```sh
.venv/bin/python experiments/run_scorer_format_normalization_v0_1.py --mode all
.venv/bin/python -m pytest -q tests/test_scorer_format_normalization_v0_1.py
```

Raw responses and record-level replay stay in the private root. The public report contains aggregate statistics and provenance hashes. The frozen October source is not modified. Current local TRAIL `score_packet` directly accepts the same format correction through `_evidence_supported`; the versioned wrapper applies that correction while replaying the frozen source.

The correction restores 27 Opus claim records (18 QueryAwareAEP and 9 FullTrace), without decreasing any score. All GPT results and the other five methods are unchanged. The 19 regression tests include all 27 real recovered cases through the actual current production scoring entry point, and rejection of wrong node, field, key, value, hidden values, and ambiguous representations. These are mechanical format checks, not independent human semantic validation.
