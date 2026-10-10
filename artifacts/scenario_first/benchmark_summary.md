# Scenario-First Disclosure Curve Summary

Generated: `2026-07-15T13:03:38+00:00`

Total: **518 claims / 1645 packets** across 6 source/scenario rows.

| Scenario family | Source | Scale | Claims | Packets | FullTrace | Reduced views | RedactAll | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Transactional support | tau airline | 55 episodes | 80 | 385 | 1 / 1 | 0.35 / 0.675 | 0 / 0.5 | MVP main curve |
| Transactional support | tau retail/telecom sample | 41 episodes | 90 | 287 | 1 / 1 | 0.233 / 0.617 | 0.0111 / 0.506 | expanded cached sample |
| Privacy flow | PrivacyLens | 123 records | 246 | 861 | 1 / 1 | 0.5 / 0.75 | 0 / 0.5 | full Tier-1 exact-match subset |
| Telemetry reliability | TRAIL | 9 records / 102 OTel spans | 89 | 63 | 1 / 1 | 0.899 / 0.949 | 0 / 0.5 | expanded OTel anchor |
| Incident response | ExCyTIn-Bench | 5 cases | 5 | 35 | 1 / 1 | mixed 0-1 / 0.5-1 | 0 / 0.5 | expanded offline spike |
| State-model witness | MANTRA | 2 cases | 8 | 14 | 1 / 1 | 0.5 / 0.75 | 0 / 0.5 | bounded cached spike |

Metric cells are `coverage / proper_score`.
