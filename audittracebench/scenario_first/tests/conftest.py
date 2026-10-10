from __future__ import annotations

import importlib
import tempfile
from pathlib import Path

import pytest


_ISOLATED_MODULES = {
    "test_tau_airline.py": "audittracebench.scenario_first.tau_airline",
    "test_privacylens.py": "audittracebench.scenario_first.privacylens",
    "test_trail.py": "audittracebench.scenario_first.trail",
    "test_mantra.py": "audittracebench.scenario_first.mantra",
}


@pytest.fixture(autouse=True)
def isolate_generated_source_artifacts(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
):
    """Keep source-adapter tests from rematerializing frozen release packets."""
    module_name = _ISOLATED_MODULES.get(request.path.name)
    if module_name is None:
        yield
        return

    source = importlib.import_module(module_name)
    original_private = source.PRIVATE
    original_private.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".pytest-", dir=original_private) as temp_dir:
        out = Path(temp_dir) / source.OUT.name
        private = out / "ai_auditor_private"
        public = out / "ai_auditor_public"
        paths = {
            "OUT": out,
            "PRIVATE": private,
            "PUBLIC": public,
            "PUBLIC_BATCHES": public / "batches/by_policy",
            "DEBUG": out / "debug_packets",
            "GT_PATH": out / "scenario_cases.json",
            "CONTEXTS": private / "scoring_contexts.jsonl",
            "RULE_OUTPUTS": out / "rule_auditor_outputs.jsonl",
            "PILOT_CURVE": out / "pilot_curve.json",
        }
        if hasattr(source, "SOURCE_CARD"):
            paths["SOURCE_CARD"] = out / "source_card.json"
        if hasattr(source, "DOC_SOURCE_CARD"):
            paths["DOC_SOURCE_CARD"] = out / "docs" / source.DOC_SOURCE_CARD.name
        if request.path.name == "test_tau_airline.py":
            paths.update(
                {
                    "AI_AUDITOR_OUTPUT_REPORT": out / "ai_auditor_output_report.json",
                    "AI_AUDITOR_REPAIRED_PREVIEW": out / "ai_auditor_outputs.repaired_preview.jsonl",
                    "AI_AUDITOR_REPAIR_REPORT": out / "ai_auditor_output_repair_preview.json",
                }
            )

        for name, path in paths.items():
            monkeypatch.setattr(source, name, path)
        yield
