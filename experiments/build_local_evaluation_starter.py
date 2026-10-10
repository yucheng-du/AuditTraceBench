"""Build the deterministic, code-only local evaluation starter archive."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import stat
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "EVALUATING.md",
    "audittracebench/__init__.py",
    "audittracebench/view.py",
    "audittracebench/scenario_first/__init__.py",
    "audittracebench/scenario_first/local_evaluation.py",
    "audittracebench/scenario_first/metrics.py",
    "audittracebench/scenario_first/packet_accounting.py",
    "audittracebench/scenario_first/support_contract_v0_2.py",
    "audittracebench/scenario_first/tau_airline.py",
    "audittracebench/scenario_first/privacylens.py",
    "audittracebench/scenario_first/trail.py",
    "experiments/build_local_evaluation_starter.py",
    "tests/test_local_evaluation.py",
)


def build() -> tuple[bytes, dict]:
    members = {}
    for relative in sorted(FILES):
        path = ROOT / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"expected a regular source file: {relative}")
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"source escapes repository: {relative}")
        members[relative] = path.read_bytes()
    manifest = {
        "schema_version": "audittracebench_evaluation_starter_v0.1",
        "scope": "code-only local review supplement; source data acquired separately",
        "entry_point": "python -m audittracebench.scenario_first.local_evaluation",
        "runtime": "Python >=3.12 standard library; pytest optional for tests",
        "files": [
            {"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in members.items()
        ],
    }
    members["MANIFEST.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(members.items()):
            info = zipfile.ZipInfo(name, (2000, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, data, compresslevel=9)
    payload = buffer.getvalue()
    receipt = {
        **manifest,
        "archive": {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "members": sorted(members),
        },
    }
    return payload, receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload, receipt = build()
    receipt_bytes = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    if args.check:
        if args.output.read_bytes() != payload or args.receipt.read_bytes() != receipt_bytes:
            parser.error("starter archive or receipt is stale")
        print("Evaluation starter archive and receipt match source bytes.")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(payload)
        args.receipt.write_bytes(receipt_bytes)
        print(json.dumps(receipt["archive"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
