#!/usr/bin/env python3
"""Fresh October Opus primary/control run; never a recovery of historical raw.

Reuses the 30-cluster public handoffs and exact research prompts. The six
cells contain 54 batches / 540 packet responses. Raw stays in a private root;
public manifests contain only identities, hashes and execution accounting.
Only completed output-contract failures get one same-prompt retry. Transport
failures and unresolved reservations stop the run. Scoring is a separate step.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import opus5_latest_harness_v0_1 as runtime
from experiments import run_opus5_primary_core_dispatch_v0_2 as legacy

VERSION = "arr_october_opus_rerun_v0.1"
PUBLIC = ROOT / "artifacts/scenario_first/opus_arr_october_v0_1"
PRIVATE = Path("<private-root>/arr-october-2026-10-08/opus-rerun-v1")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(path: Path, value) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode()
    save_bytes(path, payload)


def save_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != payload:
            raise ValueError(f"append-only output differs: {path}")
        return
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def read(path: Path):
    return json.loads(path.read_text())


def schedule():
    return tuple(replace(c, execution_id=f"opus5-arr-october-{c.execution_id}")
                 for c in legacy.schedule() if c.family != "historical_primary_r1")


def cell_key(cell) -> str:
    return cell.execution_id


def prepare(public: Path, private: Path, claude: str) -> dict:
    identity = runtime.resolve_cli_identity(claude)
    cells = schedule()
    # Historical coverage is not in the corrected main table and is not rerun.
    cells = tuple(c for c in cells if c.condition in {
        "primary-v02-fixed-three", "primary-v02-query-aware-aep", "core-five-controls"})
    if len(cells) != 6 or sum(c.expected_batches for c in cells) != 54:
        raise ValueError("unexpected main-table-only schedule")
    records = []
    for cell in cells:
        handoff = legacy._load_handoff(cell)
        batches = legacy._selected_batches(cell, handoff)
        contract = legacy._validated_prompt_contract(cell)
        summary = legacy._manifest_summary(handoff, batches)
        batch_records = []
        for batch, lock in zip(batches, contract["rows"], strict=True):
            key = f"{batch['source']}__{batch['policy']}"
            base = private / "inputs" / cell_key(cell) / key
            prompt = legacy._batch_prompt(handoff, batch, summary)
            document = read(Path(handoff["public_root"]) / batch["path"])
            save_bytes(base / "prompt.txt", prompt.encode())
            save(base / "packets.json", document["packets"])
            save(base / "batch.json", dict(batch))
            batch_records.append({"key": key, **lock})
        records.append({"execution_id": cell_key(cell), "condition": cell.condition,
                        "replicate_id": cell.replicate_id, "family": cell.family,
                        "expected_rows": cell.expected_rows,
                        "handoff_fingerprint": cell.handoff_fingerprint,
                        "prompt_contract_sha256": contract["sha256"], "batches": batch_records})
    protocol = {"schema_version": VERSION, "requested_model": runtime.MODEL_ID,
                "effort": runtime.EFFORT, "cli_identity": identity,
                "runtime_contract": runtime.runtime_contract(identity),
                "cells": records, "batch_count": 54, "packet_response_count": 540,
                "clusters": 30, "replicates_per_condition": 2,
                "historical_raw_restored": False,
                "new_execution_identity": True,
                "source_paper_commit": "734be23732a801e5a649e94a8f24fd42caa8392c",
                "output_acceptance": "exact packet and claim sets; legal verdict and citation containers; no score access",
                "completed_output_contract_retries": 1,
                "transport_failure_retry": False, "unresolved_reservation_retry": False,
                "performance_based_retry": False,
                "scorer_private_inputs_in_prompts": False,
                "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in (
                    "experiments/run_opus_arr_october.py",
                    "experiments/opus5_latest_harness_v0_1.py",
                    "experiments/run_opus5_primary_core_dispatch_v0_2.py")}}
    save(public / "protocol.json", protocol)
    return protocol


def validate_answers(text: str, batch: dict, packets: list[dict]) -> str:
    extracted = legacy._parse_research_jsonl(text, batch)
    expected = {p["packet_id"]: {c["claim_id"] for c in p["audit_claims"]} for p in packets}
    for row in map(json.loads, extracted.splitlines()):
        out = row.get("output", row)
        claims = out.get("claims")
        if not isinstance(claims, list):
            raise ValueError("missing claims")
        ids = [c.get("claim_id") for c in claims]
        if len(ids) != len(set(ids)) or set(ids) != expected[row["packet_id"]]:
            raise ValueError("claim set differs")
        for claim in claims:
            if claim.get("verdict") not in {"satisfied", "violated", "unknown"}:
                raise ValueError("invalid verdict")
            if not isinstance(claim.get("cited_evidence"), list):
                raise ValueError("invalid citation container")
            if not all(isinstance(c, dict) for c in claim["cited_evidence"]):
                raise ValueError("invalid citation item")
    return extracted


def invoke_saved(prompt: str, base: Path, claude: str, identity: dict) -> dict:
    if base.exists():
        raise ValueError(f"unresolved or previous attempt cannot be duplicated: {base}")
    base.mkdir(parents=True)
    save(base / "reservation.json", {"started_utc": now(), "pid": os.getpid(),
                                    "prompt_sha256": digest(prompt.encode())})
    try:
        result = runtime.invoke(prompt, claude_bin=claude, cli_identity=identity)
    except runtime.InvocationFailure as exc:
        for name, value in (("stdout.json", exc.stdout), ("stderr.txt", exc.stderr)):
            save_bytes(base / name, value if isinstance(value, bytes) else value.encode())
        save(base / "failure.json", {"kind": "transport_failure", "message": str(exc), "returncode": exc.returncode})
        raise
    save_bytes(base / "stdout.json", result["stdout"].encode())
    save_bytes(base / "stderr.txt", result["stderr"].encode())
    save_bytes(base / "result.txt", result["result_text"].encode())
    return result


def preflight(public: Path, private: Path, claude: str, protocol: dict) -> None:
    receipt = public / "preflight.json"
    if receipt.exists():
        if read(receipt)["protocol_sha256"] != digest((public / "protocol.json").read_bytes()):
            raise ValueError("preflight identity drift")
        return
    result = invoke_saved(runtime.PREFLIGHT_PROMPT, private / "preflight", claude, protocol["cli_identity"])
    if result["result_text"].strip() != runtime.PREFLIGHT_EXPECTED_RESULT:
        raise ValueError("synthetic preflight output differs")
    if not any(x.startswith("claude-opus-5") for x in result["observed_model_usage_ids"]):
        raise ValueError("preflight did not observe requested Opus 5 identity")
    save(receipt, {"pass": True, "protocol_sha256": digest((public / "protocol.json").read_bytes()),
                   "raw_sha256": digest(result["stdout"].encode()),
                   "observed_model_usage_ids": result["observed_model_usage_ids"],
                   "tools_used": result["tools_used"], "cli_identity": result["cli_identity"]})


def run_batch(public: Path, private: Path, claude: str, protocol: dict, cell: dict, batch: dict):
    key = Path(cell["execution_id"]) / batch["key"]
    receipt = public / "batches" / key / "receipt.json"
    accepted = private / "accepted" / key / "auditor_outputs.jsonl"
    if receipt.exists():
        old = read(receipt)
        if digest(accepted.read_bytes()) != old["output_sha256"]:
            raise ValueError("accepted output hash drift")
        return old
    inputs = private / "inputs" / key
    prompt = (inputs / "prompt.txt").read_text()
    if digest(prompt.encode()) != batch["prompt_sha256"]:
        raise ValueError("prompt drift")
    for attempt in (1, 2):
        base = private / "raw" / key / f"attempt_{attempt:02}"
        if (base / "rejected.json").exists():
            continue
        result = invoke_saved(prompt, base, claude, protocol["cli_identity"])
        try:
            extracted = validate_answers(result["result_text"], read(inputs / "batch.json"), read(inputs / "packets.json"))
        except (ValueError, TypeError, KeyError) as exc:
            save(base / "rejected.json", {"kind": "output_contract_failure", "message": str(exc)})
            continue
        save_bytes(accepted, extracted.encode())
        row = {"execution_id": cell["execution_id"], "batch": batch["key"], "accepted_attempt": attempt,
               "prompt_sha256": batch["prompt_sha256"], "output_sha256": digest(extracted.encode()),
               "raw_sha256": digest(result["stdout"].encode()), "observed_model_usage_ids": result["observed_model_usage_ids"],
               "tools_used": result["tools_used"], "accepted_utc": now(), "n_packets": len(batch["packet_ids"])}
        save(receipt, row)
        print(json.dumps({"accepted": str(key), "attempt": attempt}), flush=True)
        return row
    raise ValueError(f"two completed output-contract failures: {key}")


def execute(public: Path, private: Path, claude: str, protocol: dict, workers: int) -> None:
    preflight(public, private, claude, protocol)
    stopped = threading.Event()
    def run_cell(cell):
        rows = []
        for batch in cell["batches"]:
            if stopped.is_set():
                raise ValueError("dispatch stopped after another batch failed; preserve completed cells")
            try:
                rows.append(run_batch(public, private, claude, protocol, cell, batch))
            except Exception:
                stopped.set()
                raise
        payload = b"".join((private / "accepted" / cell["execution_id"] / b["key"] / "auditor_outputs.jsonl").read_bytes().rstrip() + b"\n" for b in cell["batches"])
        if len(payload.splitlines()) != cell["expected_rows"]:
            raise ValueError("merged cell row count differs")
        save_bytes(private / "runs" / cell["execution_id"] / "auditor_outputs.jsonl", payload)
        save(public / "cells" / cell["execution_id"] / "receipt.json", {
            "status": "complete", "cell": cell, "output_sha256": digest(payload),
            "batches": rows, "calls": sum(row["accepted_attempt"] for row in rows)})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_cell, protocol["cells"]))
    save(public / "completion.json", {"status": "complete", "cells": len(protocol["cells"]),
        "protocol_sha256": digest((public / "protocol.json").read_bytes()), "new_execution_identity": True})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public-root", type=Path, default=PUBLIC)
    ap.add_argument("--private-root", type=Path, default=PRIVATE)
    ap.add_argument("--claude-bin", default="claude")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    args.private_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.private_root, 0o700)
    with (args.private_root / ".runner.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare(args.public_root, args.private_root, args.claude_bin)
        if args.execute:
            execute(args.public_root, args.private_root, args.claude_bin, protocol, args.workers)
        elif args.preflight_only:
            preflight(args.public_root, args.private_root, args.claude_bin, protocol)
        print(json.dumps({"prepared_cells": len(protocol["cells"]), "batches": protocol["batch_count"]}))


if __name__ == "__main__":
    main()
