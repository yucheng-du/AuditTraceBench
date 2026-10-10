#!/usr/bin/env python3
"""Check whether frozen wave-1 scorer-private inputs are locally available.

The report is aggregate-only: it records paths, byte counts, and hashes, never
the scorer contexts themselves. A non-exact result fails closed for strict
analysis recomputation while leaving historical public artifacts untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_MANIFEST = (
    ROOT / "artifacts/scenario_first/real_auditor_replicates/input_manifest.json"
)
DEFAULT_ALIGNMENT_REPORT = (
    ROOT / "artifacts/scenario_first/private_context_alignment/report.json"
)
DEFAULT_STAGE2_MANIFEST = (
    ROOT / "artifacts/scenario_first/real_auditor_expansion/aggregate_manifest.json"
)
DEFAULT_REPORT = (
    ROOT
    / "artifacts/scenario_first/real_auditor_replicates/private_context_availability.json"
)
SCHEMA_VERSION = "scenario_first_real_auditor_private_context_availability_v0.1"
AUDIT_DATE = "2026-07-15"
PUBLIC_ONLY_SCHEMA_VERSION = (
    "scenario_first_real_auditor_private_context_availability_v0.2"
)
PUBLIC_ONLY_AUDIT_DATE = "2026-07-26"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _private_entries(document: dict[str, Any]) -> list[dict[str, Any]]:
    locks = document.get("locks")
    locks = locks if isinstance(locks, dict) else {}
    provenance = locks.get("provenance")
    provenance = provenance if isinstance(provenance, dict) else {}
    files = provenance.get("files")
    if not isinstance(files, list):
        raise ValueError("input manifest has no provenance file list")
    entries = [
        row
        for row in files
        if isinstance(row, dict) and row.get("role") == "private_scoring_context"
    ]
    if len(entries) != 3:
        raise ValueError(f"expected 3 private scoring contexts, found {len(entries)}")
    return sorted(entries, key=lambda row: str(row.get("path")))


def build_report(
    *,
    context_root: Path = ROOT,
    input_manifest: Path = DEFAULT_INPUT_MANIFEST,
    alignment_report: Path = DEFAULT_ALIGNMENT_REPORT,
    stage2_manifest: Path | None = DEFAULT_STAGE2_MANIFEST,
    inspect_private: bool = True,
) -> dict[str, Any]:
    """Build an availability report or a deterministic public-only projection.

    ``inspect_private=False`` records that private paths were not inspected and
    must never probe, stat, resolve, or hash those paths.
    """
    context_root = context_root.resolve()
    input_manifest = input_manifest.resolve()
    document = json.loads(input_manifest.read_text())

    rows: list[dict[str, Any]] = []
    for expected in _private_entries(document):
        relative = str(expected["path"])
        path = context_root / relative
        exists = path.is_file() if inspect_private else None
        observed_bytes = path.stat().st_size if exists is True else None
        observed_sha = _sha256(path) if exists is True else None
        expected_bytes = expected.get("bytes")
        expected_sha = expected.get("sha256")
        exact = bool(
            exists
            and observed_bytes == expected_bytes
            and observed_sha == expected_sha
        )
        parts = Path(relative).parts
        source = parts[2] if len(parts) > 2 else "unknown"
        observed = {
            "exists": exists,
            "bytes": observed_bytes,
            "sha256": observed_sha,
        }
        if not inspect_private:
            observed["inspection_performed"] = False
        rows.append(
            {
                "source": source,
                "path": relative,
                "expected": {
                    "bytes": expected_bytes,
                    "sha256": expected_sha,
                },
                "observed": observed,
                "exact": exact,
            }
        )

    missing = sum(row["observed"]["exists"] is False for row in rows)
    drifted = sum(
        row["observed"]["exists"] is True and not row["exact"] for row in rows
    )
    not_inspected = sum(row["observed"]["exists"] is None for row in rows)
    exact = sum(row["exact"] for row in rows)
    strict_ready = exact == len(rows)

    alignment: dict[str, Any] = {
        "path": _display(alignment_report, context_root),
        "exists": alignment_report.is_file(),
    }
    if alignment_report.is_file():
        alignment_document = json.loads(alignment_report.read_text())
        alignment.update(
            {
                "sha256": _sha256(alignment_report),
                "status": alignment_document.get("status"),
                "schema_version": alignment_document.get("schema_version"),
                "public_batches_byte_identical": alignment_document.get(
                    "public_batches_byte_identical"
                ),
            }
        )

    status = (
        "exact"
        if strict_ready
        else "not_inspected" if not_inspected else "missing" if missing else "drift"
    )
    stage2: dict[str, Any] | None = None
    if stage2_manifest is not None:
        stage2_manifest = stage2_manifest.resolve()
        stage2_document = json.loads(stage2_manifest.read_text())
        commitments = stage2_document.get("private_scorer_commitments")
        if not isinstance(commitments, dict) or not commitments:
            raise ValueError("stage-2 manifest has no private scorer commitments")
        stage2_rows: list[dict[str, Any]] = []
        for source, commitment in sorted(commitments.items()):
            if not isinstance(commitment, dict):
                raise ValueError(f"invalid stage-2 private commitment: {source}")
            relative = str(commitment.get("private_context_path"))
            path = context_root / relative
            exists = path.is_file() if inspect_private else None
            observed_bytes = path.stat().st_size if exists is True else None
            observed_sha = _sha256(path) if exists is True else None
            expected_sha = commitment.get("private_context_sha256")
            observed = {
                "exists": exists,
                "bytes": observed_bytes,
                "sha256": observed_sha,
            }
            if not inspect_private:
                observed["inspection_performed"] = False
            stage2_rows.append(
                {
                    "source": source,
                    "path": relative,
                    "expected_sha256": expected_sha,
                    "observed": observed,
                    "exact": bool(exists and observed_sha == expected_sha),
                }
            )
        stage2_exact = sum(row["exact"] for row in stage2_rows)
        stage2_missing = sum(
            row["observed"]["exists"] is False for row in stage2_rows
        )
        stage2_drifted = sum(
            row["observed"]["exists"] is True and not row["exact"]
            for row in stage2_rows
        )
        stage2_not_inspected = sum(
            row["observed"]["exists"] is None for row in stage2_rows
        )
        stage2_counts = {
            "expected": len(stage2_rows),
            "exact": stage2_exact,
            "missing": stage2_missing,
            "drifted": stage2_drifted,
        }
        if not inspect_private:
            stage2_counts["not_inspected"] = stage2_not_inspected
        stage2 = {
            "manifest": {
                "path": _display(stage2_manifest, context_root),
                "bytes": stage2_manifest.stat().st_size,
                "sha256": _sha256(stage2_manifest),
            },
            "status": (
                "exact"
                if stage2_exact == len(stage2_rows)
                else (
                    "not_inspected"
                    if stage2_not_inspected
                    else "missing" if stage2_missing else "drift"
                )
            ),
            "strict_recompute_ready": stage2_exact == len(stage2_rows),
            "counts": stage2_counts,
            "contexts": stage2_rows,
        }
    counts = {
        "expected": len(rows),
        "exact": exact,
        "missing": missing,
        "drifted": drifted,
    }
    if not inspect_private:
        counts["not_inspected"] = not_inspected
    report = {
        "schema_version": (
            SCHEMA_VERSION if inspect_private else PUBLIC_ONLY_SCHEMA_VERSION
        ),
        "audit_date": AUDIT_DATE if inspect_private else PUBLIC_ONLY_AUDIT_DATE,
        "status": status,
        "strict_recompute_ready": strict_ready,
        "input_manifest": {
            "path": _display(input_manifest, context_root),
            "bytes": input_manifest.stat().st_size,
            "sha256": _sha256(input_manifest),
        },
        "counts": counts,
        "contexts": rows,
        "base_release_alignment": alignment,
        "dependent_contracts": {"stage2_expansion": stage2},
        "interpretation": {
            "historical_artifacts_modified": False,
            "runtime_rebind_is_primary_recomputation": False,
            "required_resolution": (
                "none"
                if strict_ready
                else (
                    "run the dedicated private-context checker in an authorized "
                    "private checkout before strict recomputation"
                    if not inspect_private
                    else "recover the exact frozen bytes or run a new versioned model evaluation"
                )
            ),
        },
    }
    if not inspect_private:
        report["inspection_scope"] = "public_only_private_paths_not_accessed"
        report["interpretation"]["private_paths_inspected"] = False
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-root", type=Path, default=ROOT)
    parser.add_argument("--input-manifest", type=Path, default=DEFAULT_INPUT_MANIFEST)
    parser.add_argument("--alignment-report", type=Path, default=DEFAULT_ALIGNMENT_REPORT)
    parser.add_argument("--stage2-manifest", type=Path, default=DEFAULT_STAGE2_MANIFEST)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)

    report = build_report(
        context_root=args.context_root,
        input_manifest=args.input_manifest,
        alignment_report=args.alignment_report,
        stage2_manifest=args.stage2_manifest,
    )
    if not args.no_write:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
        )
    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if report["strict_recompute_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
