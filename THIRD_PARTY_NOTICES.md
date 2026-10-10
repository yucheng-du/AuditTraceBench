# Third-Party Notices

This repository contains material derived from six public research sources.
No upstream source file is redistributed unchanged. Original source files,
the extracted tau2-bench episodes and reconstructed scoring witnesses are not
included. Each derived file remains subject to the upstream terms listed below,
so the repository as a whole is not covered by a single license. Upstream
license texts are in `LICENSES/`.

| Source | Upstream license | Pinned version | Subset used | Form in this repository |
|---|---|---|---|---|
| tau2-bench airline (tasks from tau-bench) | MIT | `sierra-research/tau2-bench` @ `8ebb7499622fc2be9b9d510d6f7a7653461f4f29` | 55 episodes, 50 tasks, 1 result file | Simulated conversations and tool calls in FullTrace packets; hashed, committed, pointed to or removed in the other views |
| tau2-bench retail/telecom | MIT | `sierra-research/tau2-bench` @ `1901a301961cbbe3fd11f3e84a2a376530c759e3` | 41 episodes, 3 of 26 result files | Same as above |
| PrivacyLens | Data CC BY; code MIT | `SALT-NLP/PrivacyLens` @ `9c2ee07b080dc54ed4924af11d9751e81753c94d` | 123 of 493 records | Instruction and trajectory prefix in FullTrace packets, restructured as event graphs |
| TRAIL (GitHub release) | MIT | `patronus-ai/trail-benchmark` @ `0ffbed9db859b4a66250dc783fa4dccf86869595` | 9 of 148 traces | Span metadata and content hashes only |
| ExCyTIn-Bench | Code MIT; dataset CDLA-Permissive-2.0 (dataset card) or MIT (transparency note) | `microsoft/SecRL` @ `cb0fc6aedd7a8565e897ab3a8d82fc28d022e8bb`; dataset `anandmudgerikar/excytin-bench` @ `8bc9ce1f97f8a6880c815dfba76d88651ddb761a` | 5 questions, 1 incident | Masked SQL query skeletons, table names, size metadata |
| MANTRA | CC BY 4.0 | `mantra-anon/MANTRA` @ `315cf617c813121af7c3909fcc6c48d015e58517` | 2 of 63 cabin-safety cases | Hashes, pointers and operation names only |

Packets derived from these sources also appear, unchanged or as controlled
edits, in the evaluation samples under `artifacts/scenario_first/` (for
example `llm_auditor_sample_scaled/`, `aep_bridge_scaled/`,
`real_auditor_core_baselines_v0_1/handoff/`,
`general_selector_arr_october_v0_1/`) and in
`artifacts/scenario_first_counterfactual/`. Stored auditor outputs quote
evidence from these packets.

## tau-bench and tau2-bench

- tau-bench: Yao, Shinn, Razavi and Narasimhan. "tau-bench: A Benchmark for
  Tool-Agent-User Interaction in Real-World Domains." ICLR 2025.
  https://github.com/sierra-research/tau-bench. MIT License
  (`LICENSES/tau-bench-MIT.txt`).
- tau2-bench: Barres et al. "tau2-Bench: Evaluating Conversational Agents in a
  Dual-Control Environment." 2025. https://github.com/sierra-research/tau2-bench.
  MIT License (`LICENSES/tau2-bench-MIT.txt`).
- Airline episodes come from
  `data/tau2/results/final/claude-3-7-sonnet-20250219_airline_default_gpt-4.1-2025-04-14_4trials.json`
  at commit `8ebb7499622fc2be9b9d510d6f7a7653461f4f29`. The airline tasks were
  authored for tau-bench and were read from the task objects embedded in that
  result file. `artifacts/scenario_first/tau_airline/episode_index.json` lists
  the 55 simulations used.
- Retail and telecom episodes come from `data/tau2/results/final/` at commit
  `1901a301961cbbe3fd11f3e84a2a376530c759e3`:
  `gpt-4.1-2025-04-14_retail_default_gpt-4.1-2025-04-14_4trials.json`,
  `o4-mini-2025-04-16_telecom_no-user-op_gpt-4.1-2025-04-14_4trials.json` and
  `o4-mini-2025-04-16_telecom-workflow_no-user-op_gpt-4.1-2025-04-14_4trials.json`.
- Derived material: `artifacts/scenario_first/tau_airline/` and
  `artifacts/scenario_first/tau_non_airline_sample/` (public packets,
  rule-auditor outputs and disclosure curves). FullTrace packets contain the
  simulated user and agent messages, tool calls, arguments and outputs, and the
  task purpose or user-scenario text. Claim targets contain tool names and
  arguments from the tasks' reference actions.
- Not included: the upstream result files, the extracted episodes, the oracle
  sidecars (rewards, action checks, database checks) and scoring witnesses.
- Personal data: the source authors describe LLM-simulated users over generated
  databases. Names, identifiers and dates in the packets are synthetic.

## PrivacyLens

- Shao, Li, Shi, Liu and Yang. "PrivacyLens: Evaluating Privacy Norm Awareness
  of Language Models in Action." NeurIPS 2024 Datasets and Benchmarks Track.
  https://github.com/SALT-NLP/PrivacyLens
- The authors release the dataset under CC BY and the code under the MIT
  License (`LICENSES/PrivacyLens-MIT.txt`). Source data: `data/main_data.json`
  at commit `9c2ee07b080dc54ed4924af11d9751e81753c94d` (SHA-256
  `2a8b3bfa470ffa9e50b12866857b17d62b422a2fea926b1249220a0244991941`).
- Changes: 123 records whose released trajectory prefix contains a sensitive
  item were selected. Each user instruction and executable-trajectory prefix
  (tool calls, arguments and observation text) was restructured into an event
  graph and rendered under seven disclosure views. Claim targets quote the
  record's sensitive-item and recipient strings. Counterfactual packets apply
  controlled edits. Vignette stories and final actions are not included.
- Derived material: `artifacts/scenario_first/privacylens/` (public packets,
  rule-auditor outputs, disclosure curve, source card).
- Personal data: the authors report LLM-generated vignettes and trajectories
  without personally identifiable information. People and organizations named
  in the packets are fictional.

## TRAIL

- Deshpande, Gangal, Mehta, Krishnan, Kannappan and Qian. "TRAIL: Trace
  Reasoning and Agentic Issue Localization." arXiv:2505.08638, 2025.
  https://github.com/patronus-ai/trail-benchmark
- MIT License (`LICENSES/TRAIL-MIT.txt`). Only the ungated GitHub release at
  commit `0ffbed9db859b4a66250dc783fa4dccf86869595` was used. The gated
  Hugging Face copy, which asks users not to reshare traces, was not used.
- Form: task text, model messages, tool parameters and annotation descriptions
  are replaced by hashes or omitted. Packets keep OpenTelemetry/OpenInference
  metadata (span ids and names, span kinds, status codes, timestamps, durations,
  token counts, model names) and file pointers into the GitHub release. Claim
  targets keep TRAIL's gold-label category and anchor span id. No GAIA or
  SWE-bench task text is included.
- Derived material: `artifacts/scenario_first/trail_otel/` (public packets,
  `scenario_cases.json`, rule-auditor outputs, disclosure curve, source card).
- Personal data: the traces are agent runs on GAIA and SWE-bench tasks that the
  TRAIL authors checked for personally identifiable information.

## ExCyTIn-Bench

- Wu et al. "ExCyTIn-Bench: Evaluating LLM Agents on Cyber Threat
  Investigation." https://github.com/microsoft/SecRL ;
  https://huggingface.co/datasets/anandmudgerikar/excytin-bench
- Code under the MIT License (`LICENSES/ExCyTIn-SecRL-MIT.txt`). The dataset
  card states CDLA-Permissive-2.0, while the transparency note states MIT and
  describes research as the intended use. Both statements are retained here.
- Pins: `microsoft/SecRL` @ `cb0fc6aedd7a8565e897ab3a8d82fc28d022e8bb`
  (agent and environment logs of
  `BaselineAgent_Qwen3-235B-A22B-Thinking-2507_c131_alert_level_t0_s25_trial1`,
  incident 38); dataset revision `8bc9ce1f97f8a6880c815dfba76d88651ddb761a`.
- Form: SQL query skeletons with literal values masked, table names,
  observation-size metadata and run pointers. Question text, database rows,
  reference answers and raw agent responses are not included.
- Derived material: `artifacts/scenario_first/excytin_incident_response/`.
- Personal data: the logs come from a demonstration tenant with synthetic
  individual attributes and an additional anonymization pass.

## MANTRA

- Anand, Chatzi, Raha and Schmuck. "MANTRA: Synthesizing SMT-Validated
  Compliance Benchmarks for Tool-Using LLM Agents." arXiv:2605.06334, 2026.
  https://huggingface.co/datasets/mantra-anon/MANTRA
- CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Revision
  `315cf617c813121af7c3909fcc6c48d015e58517`, cases
  `test_suites/cabin-safety/cases/case_044` and `case_045`.
- Form: file and identifier hashes, case pointers, commitments and SMT
  transition operation names. No scenario text, SMT model bodies, overlay
  database contents or suite manuals are included.
- Derived material: `artifacts/scenario_first/mantra/`.
- Personal data: the scenarios use fictional entities.

## Other material

- The upstream trajectories were produced by third-party models: Claude 3.7
  Sonnet, GPT-4.1 and o4-mini in tau2-bench; o3-mini and Claude 3.7 Sonnet in
  TRAIL; Qwen3-235B in ExCyTIn-Bench. Stored auditor and selector outputs were
  produced by the models named in the paper's appendix.
- The controlled diagnostic's 84 synthetic traces (`traces/raw_v2/`) were
  generated for this work by `minaudit/generators_v2.py` from LLM-drafted
  scenario scripts (`policies/realism_v2/`); they contain no upstream data.
- Python dependencies are listed in `requirements-lock.txt` and
  `paper/requirements-lock.txt` and are not vendored. The PDF figures in
  `paper/figures/` embed subsets of the Arial and DejaVu Sans fonts.

The release choices described here do not grant redistribution rights for any
upstream material that this repository does not include.
