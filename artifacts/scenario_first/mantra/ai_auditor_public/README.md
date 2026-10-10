# MANTRA Scenario-First AI Auditor Packets

Send only this `ai_auditor_public/` directory to an external auditor. Use one fresh auditor context per `batches/by_policy/*.json` file; do not mix disclosure policies in one context.

These packets expose derived metadata, hashes, pointers, commitments, and operation names only. Do not send `../ai_auditor_private/`, the raw MANTRA cache, raw scenario/test-case/SMT files, raw overlay DB files, id maps, or `../pilot_curve.json`.
