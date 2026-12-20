# October corrected scoring artifacts

This version rescored the unchanged frozen packets, selectors, public query
inputs and retained outputs after repairing the confirmed October scoring
issues. It does not overwrite any historical result or raw response.

The authoritative revision is `arr_october_2026_10_08_v1`, identified by each
result's code hashes and the root manifest. Dates retained in the inherited
frontier Markdown reports identify the original design; the JSON `run_date`
is the correction date and `original_design_date` preserves that history.

- `fixed.json`, `aep_frontier/`, `selector_baseline/`: corrected deterministic
  strict S/O, curves, paired differences, recovery and held-out results.
- `query_signal/`: both public rankers, all 20 seeds and all five budgets,
  including identical-cost checks. S requires full source credit. A is the
  unchanged completeness-based reference predicate, not an exhaustive
  characterization of answerability under the corrected existential semantics.
- `models/{primary,core}.json`: retained GPT-5.6 Sol and historical Opus 4.8
  rescoring, each under its actual model ID. These are not Opus 5 results.
- `models/opus5_new_*.json`: the separate October Opus 5 execution;
  never reconstructed historical responses. Main-table consumers use only these
  Opus 5 results.
- `counterfactual_score.json`: complete historical run validation against the
  exact execution scorer snapshot, followed by corrected scoring. The old
  30-pair results remain unchanged. The catalog regression is constructed-answer
  validation on the 123 no-send conflicts, not new model evaluation.
- `core_results_table.json` and `paper_data.json`: corrected table and plotting
  inputs, including all completed new Opus 5 cells. The paired-primary CSV
  combines new Opus results with retained GPT response evidence; it preserves
  both independent-condition and paired-cluster intervals.

For the LLM results reported in the paper, use the `normalized` scores in the
[scoring report](../scorer_format_normalization_v0_1/format_normalization.json).
