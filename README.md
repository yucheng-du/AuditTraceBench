# AuditTraceBench

**AuditTraceBench: What Evidence Does an Auditor Need from an Agent Trace?**

Yucheng Du, Yi Nian, Tiankai Yang, Xiyang Hu, and Yue Zhao

**[Benchmark data](artifacts/scenario_first/) · [Results](artifacts/scenario_first/scorer_format_normalization_v0_1/format_normalization.json) · [Figures](paper/figures/v1/build_figures.py) · [Data sources and licenses](THIRD_PARTY_NOTICES.md)**

AuditTraceBench tests how much of an agent trace an auditor needs to verify a claim.
It covers 518 claims from six sources. The main study evaluates two LLM auditors on
[125 claims](artifacts/scenario_first/llm_auditor_sample_scaled/seed_20260712_n30/ai_auditor_public/).

## Quick start

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python -m audittracebench.scenario_first.local_evaluation --help
```

Follow the [evaluation guide](EVALUATING.md) to test a new auditor or evidence
selector on your own copy of the source data. The release includes audit packets,
selected model outputs, and scores. The reference records used for scoring remain private.
