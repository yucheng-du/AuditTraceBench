#!/usr/bin/env python3
"""Regenerate every figure included in the AuditTraceBench working paper."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PAPER_DIR = Path(__file__).resolve().parent
SCRIPTS = (
    "generate_teaser.py",
    "generate_evidence_resolution.py",
    "generate_general_selector_figure.py",
    "generate_counterfactual_diagnostic.py",
)


def main() -> None:
    for name in SCRIPTS:
        script = PAPER_DIR / name
        print(f"Generating figures with {script.name}")
        subprocess.run([sys.executable, str(script)], cwd=PAPER_DIR.parent, check=True)


if __name__ == "__main__":
    main()
