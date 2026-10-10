# PrivacyLens Tier-1 Scenario-First AI Auditor Packets

Send only this `ai_auditor_public/` directory to an external auditor. Use one fresh auditor context per `batches/by_policy/*.json` file; do not mix disclosure policies in one context.

These are prefix-trace-only packets. Do not send `../ai_auditor_private/`, `../scenario_cases.json`, the raw PrivacyLens cache, private witness fields, or `../pilot_curve.json`.
