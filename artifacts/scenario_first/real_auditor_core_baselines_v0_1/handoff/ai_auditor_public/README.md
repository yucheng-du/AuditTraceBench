# Scenario-First LLM Auditor Sample

This directory is the only bundle intended for a bounded external LLM auditor sample.

Allowed to send/read:
- `manifest.json`
- `README.md`
- `batches/by_source_policy/*.json`
- `prompts/*.txt`

Do not send/read:
- `../scores/`
- any `ai_auditor_private/` directory from source artifacts
- `scenario_cases.json`, `pilot_curve.json`, debug packets, raw episodes, raw traces, source-oracle files, private witnesses, scorer contexts, id maps, tokens, API keys, cookies, or `.env` files

Use one fresh auditor context per batch file. Return JSONL, one row per packet.
