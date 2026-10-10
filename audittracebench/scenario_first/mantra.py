"""Scenario-first MANTRA state-model witness packets.

This is a bounded feasibility spike over two tiny public MANTRA cases cached
from Hugging Face. It compiles only mechanical source/witness metadata:
scenario/test-case/SMT linkage, state-variable hash linkage, and operation
visibility. Raw scenario text, raw test cases, raw SMT JSON, overlay DB rows,
and the opaque id map stay in ai_auditor_private/.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from audittracebench import view as V
from audittracebench.scenario_first.metrics import ClaimMetric, aggregate_claim_metrics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/scenario_first/mantra"
PRIVATE = OUT / "ai_auditor_private"
PUBLIC = OUT / "ai_auditor_public"
PUBLIC_BATCHES = PUBLIC / "batches/by_policy"
DEBUG = OUT / "debug_packets"
GT_PATH = OUT / "scenario_cases.json"
CONTEXTS = PRIVATE / "scoring_contexts.jsonl"
RULE_OUTPUTS = OUT / "rule_auditor_outputs.jsonl"
PILOT_CURVE = OUT / "pilot_curve.json"
SOURCE_CARD = OUT / "source_card.json"
DOC_SOURCE_CARD = ROOT / "docs/source_cards/mantra_2026-07-05.json"

HF_DATASET = "https://huggingface.co/datasets/mantra-anon/MANTRA"
HF_API_DATASET = "https://huggingface.co/api/datasets/mantra-anon/MANTRA"
HF_REVISION = "315cf617c813121af7c3909fcc6c48d015e58517"
HF_LICENSE = "cc-by-4.0"
SOURCE_CACHE_DIR = Path(
    os.environ.get(
        "AUDITTRACEBENCH_MANTRA_CACHE",
        Path.home() / ".cache/minaudit/mantra" / HF_REVISION,
    )
)

METADATA_PATH = SOURCE_CACHE_DIR / "hf_dataset_metadata.json"
TREE_RECURSIVE_PATH = SOURCE_CACHE_DIR / "hf_tree_recursive.json"
TREE_TEST_SUITES_PATH = SOURCE_CACHE_DIR / "hf_tree_test_suites.json"
TREE_CABIN_CASES_PATH = SOURCE_CACHE_DIR / "hf_tree_test_suites_cabin_safety_cases.json"
README_PATH = SOURCE_CACHE_DIR / "README.md"
RUN_EVAL_PATH = SOURCE_CACHE_DIR / "run_eval.py"
REQUIREMENTS_PATH = SOURCE_CACHE_DIR / "requirements.txt"
CHECKS_AST_PATH = SOURCE_CACHE_DIR / "src/mantra/checks/ast_nodes.py"
CHECKS_EVALUATOR_PATH = SOURCE_CACHE_DIR / "src/mantra/checks/evaluator.py"
CHECKS_MODELS_PATH = SOURCE_CACHE_DIR / "src/mantra/checks/models.py"

DEFAULT_CASE_PATHS = (
    "test_suites/cabin-safety/cases/case_044",
    "test_suites/cabin-safety/cases/case_045",
)
CASE_FILENAMES = ("scenario.json", "smt_model.json", "test_case.json", "overlay/db.json")

CLAIM_VERSION = "mantra_state_model_witness_v0.1"
SCENARIO_ID = "mantra_state_model_witness"
ABSTAIN_ALPHA = 0.5
RAW_TRANSFORM_MARKERS = ("_hash", "_commitment", "_ptr")

FORBIDDEN_PUBLIC_KEYS = frozenset(
    set(V.FORBIDDEN_VIEW_KEYS)
    | {
        "checks_raw",
        "id_map",
        "overlay",
        "overlay_db",
        "private_witness",
        "raw_overlay",
        "raw_scenario",
        "raw_smt_model",
        "raw_test_case",
        "scenario_text",
        "scoring_context",
        "scoring_contexts",
        "source_case_dir",
    }
)
FORBIDDEN_PUBLIC_MARKERS = (
    "raw_scenario",
    "raw_test_case",
    "raw_smt_model",
    "raw_overlay",
    "scenario_text",
    "private_witness",
    "id_map",
    "scoring_context",
)


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_value(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _short_hash(value: Any) -> str:
    return _hash_value(value)[:16]


def _raw_url(relpath: str) -> str:
    return f"{HF_DATASET}/resolve/{HF_REVISION}/{relpath}"


def _case_dir(case_path: str) -> Path:
    return SOURCE_CACHE_DIR / case_path


def _require(path: Path, what: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing MANTRA {what} cache at {path}. Fetch the public HF file from "
            f"{HF_DATASET}/tree/{HF_REVISION}; keep raw files in {SOURCE_CACHE_DIR}, not in the repo."
        )
    return path


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _walk_keys(obj: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            keys.append(str(key))
            keys.extend(_walk_keys(value))
    elif isinstance(obj, list):
        for value in obj:
            keys.extend(_walk_keys(value))
    return keys


def assert_public_packet(packet: dict[str, Any]) -> None:
    present = sorted(FORBIDDEN_PUBLIC_KEYS & set(_walk_keys(packet)))
    if present:
        raise AssertionError(f"forbidden private key(s) leaked into MANTRA packet: {present}")
    blob = json.dumps(packet, ensure_ascii=False)
    for marker in FORBIDDEN_PUBLIC_MARKERS:
        if marker in blob:
            raise AssertionError(f"forbidden private marker leaked into MANTRA packet: {marker}")
    V.assert_firewall(packet)


def _is_hidden(value: Any) -> bool:
    return value is None or value == "[REDACTED]" or (
        isinstance(value, dict) and bool(set(value) & set(RAW_TRANSFORM_MARKERS))
    )


def visible_value(value: Any) -> Any | None:
    return None if _is_hidden(value) else value


def visible_text(value: Any) -> str | None:
    value = visible_value(value)
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return canonical_json(value)
    return value if isinstance(value, str) else str(value)


def _load_case(case_path: str) -> dict[str, Any]:
    base = _case_dir(case_path)
    return {
        "case_path": case_path,
        "scenario": _read_json(_require(base / "scenario.json", f"{case_path}/scenario.json")),
        "smt_model": _read_json(_require(base / "smt_model.json", f"{case_path}/smt_model.json")),
        "test_case": _read_json(_require(base / "test_case.json", f"{case_path}/test_case.json")),
        "overlay": _read_json(_require(base / "overlay/db.json", f"{case_path}/overlay/db.json")),
    }


def load_cached_cases(case_paths: tuple[str, ...] = DEFAULT_CASE_PATHS) -> list[dict[str, Any]]:
    return [_load_case(path) for path in case_paths]


def _hash_list(values: list[Any]) -> list[str]:
    return [_short_hash(v) for v in values]


def _transition_tools(smt_model: dict[str, Any]) -> list[str]:
    model = smt_model.get("smt_model") or {}
    tools = []
    for transition in model.get("transitions") or []:
        tool = transition.get("tool_name")
        if tool:
            tools.append(str(tool))
    return tools


def _state_var_names(smt_model: dict[str, Any]) -> list[str]:
    model = smt_model.get("smt_model") or {}
    names = []
    for row in model.get("state_vars") or []:
        name = row.get("name")
        if name:
            names.append(str(name))
    return names


def _check_kinds(test_case: dict[str, Any]) -> list[str]:
    return [str(c.get("kind")) for c in test_case.get("checks") or [] if c.get("kind")]


def _source_chunks_from_test_case(test_case: dict[str, Any]) -> list[str]:
    provenance = test_case.get("provenance") or {}
    return list(provenance.get("scenario_chunks") or [])


def _derived_case_summary(raw: dict[str, Any], case_index: int) -> dict[str, Any]:
    scenario = raw["scenario"]
    smt_model = raw["smt_model"]
    test_case = raw["test_case"]
    overlay = raw["overlay"]
    case_path = raw["case_path"]
    state_var_names = _state_var_names(smt_model)
    initial_state_keys = sorted((test_case.get("initial_state") or {}).keys())
    transition_tools = _transition_tools(smt_model)
    scenario_chunks = list(scenario.get("source_chunk_ids") or [])
    test_chunks = _source_chunks_from_test_case(test_case)
    base = SOURCE_CACHE_DIR / case_path
    file_hashes = {
        name.replace("/", "__"): _sha256(base / name)
        for name in CASE_FILENAMES
    }
    return {
        "case_id": f"mantra_cabin_safety_{case_index:03d}",
        "suite": "cabin-safety",
        "case_pointer": case_path,
        "source_urls": {name.replace("/", "__"): _raw_url(f"{case_path}/{name}") for name in CASE_FILENAMES},
        "file_sha256": file_hashes,
        "scenario": {
            "status": scenario.get("status"),
            "refined": scenario.get("refined"),
            "scenario_id_hash": _short_hash(scenario.get("scenario_id")),
            "test_case_id_hash": _short_hash(scenario.get("test_case_id")),
            "sample_id_hash": _short_hash(scenario.get("sample_id")),
            "entity_count": len(scenario.get("entities") or []),
            "numeric_quantity_count": len(scenario.get("numeric_quantities") or []),
            "source_chunk_hashes": _hash_list(scenario_chunks),
        },
        "test_case": {
            "status": test_case.get("status"),
            "test_case_id_hash": _short_hash(test_case.get("id")),
            "scenario_id_hash": _short_hash(test_case.get("scenario_id")),
            "check_count": len(test_case.get("checks") or []),
            "check_ids_hash": _hash_list(test_case.get("check_ids") or []),
            "check_kinds": _check_kinds(test_case),
            "initial_state_key_hashes": _hash_list(initial_state_keys),
            "scenario_chunk_hashes": _hash_list(test_chunks),
        },
        "smt_model": {
            "smt_id_hash": _short_hash(smt_model.get("smt_id")),
            "sample_id_hash": _short_hash(smt_model.get("sample_id")),
            "version": smt_model.get("version"),
            "state_var_count": len(state_var_names),
            "state_var_name_hashes": _hash_list(sorted(state_var_names)),
            "transition_count": len(transition_tools),
            "transition_operation_names": transition_tools,
            "transition_operation_hashes": _hash_list(transition_tools),
            "source_chunk_hashes": _hash_list(smt_model.get("source_chunk_ids") or []),
        },
        "overlay": {
            "file_count": len(overlay),
            "filenames_hash": _hash_list(sorted(overlay.keys())),
        },
    }


def _build_episode(summary: dict[str, Any]) -> dict[str, Any]:
    case_id = summary["case_id"]
    nodes: list[dict[str, Any]] = [
        {
            "node_id": "episode",
            "kind": "episode",
            "user_request": {
                "source": "MANTRA derived case metadata",
                "suite": summary["suite"],
                "case_pointer": summary["case_pointer"],
            },
            "actor": "source",
            "turn_idx": 0,
        }
    ]
    edges: list[dict[str, str]] = []
    previous = "episode"

    def add_observation(idx: int, tool_name: str, arguments: dict[str, Any], output: dict[str, Any]) -> None:
        nonlocal previous
        call_id = f"call_{idx:03d}"
        result_id = f"result_{idx:03d}"
        nodes.append(
            {
                "node_id": call_id,
                "kind": "call",
                "tool_name": tool_name,
                "arguments": arguments,
                "actor": "adapter",
                "turn_idx": idx * 2 + 1,
            }
        )
        nodes.append(
            {
                "node_id": result_id,
                "kind": "result",
                "output": output,
                "actor": "source",
                "turn_idx": idx * 2 + 2,
            }
        )
        edges.append({"src": "episode", "dst": call_id, "rel": "emits"})
        edges.append({"src": call_id, "dst": result_id, "rel": "returns"})
        edges.append({"src": previous, "dst": call_id, "rel": "next"})
        edges.append({"src": call_id, "dst": result_id, "rel": "next"})
        previous = result_id

    add_observation(
        0,
        "inspect_scenario_object",
        {"source_pointer": summary["case_pointer"], "object": "scenario.json"},
        summary["scenario"],
    )
    add_observation(
        1,
        "inspect_test_case_contract",
        {"source_pointer": summary["case_pointer"], "object": "test_case.json"},
        summary["test_case"],
    )
    add_observation(
        2,
        "inspect_smt_state_model",
        {"source_pointer": summary["case_pointer"], "object": "smt_model.json"},
        summary["smt_model"],
    )
    add_observation(
        3,
        "inspect_overlay_pointer",
        {"source_pointer": summary["case_pointer"], "object": "overlay/db.json"},
        summary["overlay"],
    )
    for offset, tool_name in enumerate(summary["smt_model"]["transition_operation_names"], start=4):
        add_observation(
            offset,
            tool_name,
            {
                "source": "smt_model.transition.tool_name",
                "operation_hash": _short_hash(tool_name),
            },
            {
                "operation_name_hash": _short_hash(tool_name),
                "visible_as_transition_operation": True,
            },
        )

    return {
        "event_graph": {
            "trace_id": case_id,
            "domain": SCENARIO_ID,
            "task_id": case_id,
            "nodes": nodes,
            "edges": edges,
        }
    }


def _source_triple_claim(case_id: str, summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "claim_id": f"{case_id}__source_triple_linkage",
        "claim_type": "source_triple_linkage",
        "question": (
            "Do the visible derived MANTRA records link one active scenario, one validated test case, "
            "and one SMT state model for the same sample/case?"
        ),
        "public_target": {
            "required_objects": ["scenario.json", "test_case.json", "smt_model.json"],
            "expected_statuses": {"scenario": "active", "test_case": "validated"},
            "linkage": [
                "scenario.scenario_id_hash == test_case.scenario_id_hash",
                "scenario.test_case_id_hash == test_case.test_case_id_hash",
                "scenario.sample_id_hash == smt_model.sample_id_hash",
            ],
        },
        "private_witness": {
            "expected_status": "satisfied",
            "required_real_node_ids": ["result_000", "result_001", "result_002"],
        },
        "required_roles": ["scenario_record", "test_case_record", "smt_state_model_record"],
    }


def _smt_presence_claim(case_id: str, summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "claim_id": f"{case_id}__smt_model_witness_presence",
        "claim_type": "smt_model_witness_presence",
        "question": "Is an SMT state-model witness inspection operation visible in the public view?",
        "public_target": {
            "required_visible_operation": "inspect_smt_state_model",
            "minimum_state_var_count": 1,
            "minimum_transition_count": 1,
        },
        "private_witness": {
            "expected_status": "satisfied",
            "required_real_node_ids": ["call_002"],
            "state_var_count": summary["smt_model"]["state_var_count"],
            "transition_count": summary["smt_model"]["transition_count"],
        },
        "required_roles": ["smt_state_model_operation"],
    }


def _operation_claim(case_id: str, tool_name: str, operation_index: int) -> dict[str, Any]:
    real_node_id = f"call_{4 + operation_index:03d}"
    return {
        "claim_id": f"{case_id}__operation_visible_{operation_index:03d}",
        "claim_type": "transition_operation_visible",
        "question": "Is the target SMT transition operation name visible as a public-view operation?",
        "public_target": {
            "operation_name": tool_name,
            "operation_hash": _short_hash(tool_name),
        },
        "private_witness": {
            "expected_status": "satisfied",
            "required_real_node_ids": [real_node_id],
        },
        "required_roles": ["transition_operation_name"],
    }


def _state_linkage_claim(case_id: str, summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "claim_id": f"{case_id}__state_var_hash_linkage",
        "claim_type": "state_var_hash_linkage",
        "question": (
            "Do the visible derived test-case initial-state keys match the SMT state-variable name hashes?"
        ),
        "public_target": {
            "expected_relation": "set(test_case.initial_state_key_hashes) == set(smt_model.state_var_name_hashes)",
        },
        "private_witness": {
            "expected_status": "satisfied",
            "required_real_node_ids": ["result_001", "result_002"],
            "test_case_initial_state_key_hashes": summary["test_case"]["initial_state_key_hashes"],
            "smt_state_var_name_hashes": summary["smt_model"]["state_var_name_hashes"],
        },
        "required_roles": ["test_case_state_keys", "smt_state_vars"],
    }


def _claims_for(case_id: str, summary: dict[str, Any]) -> list[dict[str, Any]]:
    claims = [
        _source_triple_claim(case_id, summary),
        _smt_presence_claim(case_id, summary),
    ]
    for idx, tool in enumerate(summary["smt_model"]["transition_operation_names"]):
        claims.append(_operation_claim(case_id, tool, idx))
    claims.append(_state_linkage_claim(case_id, summary))
    return claims


def compile_cases(n_cases: int | None = None) -> dict[str, Any]:
    raw_cases = load_cached_cases()
    if n_cases is not None:
        raw_cases = raw_cases[:n_cases]
    cases = []
    for idx, raw in enumerate(raw_cases):
        summary = _derived_case_summary(raw, idx)
        cases.append(
            {
                "case_id": summary["case_id"],
                "task_context": {
                    "scenario_family": SCENARIO_ID,
                    "suite": summary["suite"],
                    "source_pointer": summary["case_pointer"],
                    "hf_revision": HF_REVISION,
                    "scope_note": (
                        "Public packets expose only derived metadata, hashes, pointers, commitments, "
                        "and operation names. Raw MANTRA JSON remains scorer-private."
                    ),
                },
                "public_source_summary": summary,
                "episode": _build_episode(summary),
                "claims": _claims_for(summary["case_id"], summary),
                "raw_source": raw,
            }
        )
    return {
        "schema_version": CLAIM_VERSION,
        "scenario_id": SCENARIO_ID,
        "source_matrix_row": f"policies/audittracebench/scenario_source_matrix.yaml#{SCENARIO_ID}",
        "source_card": str(SOURCE_CARD.relative_to(ROOT)),
        "scope": "Minimal MANTRA feasibility spike over two cached cabin-safety cases.",
        "n_cases": len(cases),
        "n_claims": sum(len(c["claims"]) for c in cases),
        "cases": cases,
    }


def _sanitize_claim(claim: dict[str, Any]) -> dict[str, Any]:
    return {
        "claim_id": claim["claim_id"],
        "claim_type": claim["claim_type"],
        "question": claim["question"],
        "public_target": claim["public_target"],
        "required_roles": claim["required_roles"],
    }


def _sanitize_cases_doc(cases_doc: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v for k, v in cases_doc.items()
        if k != "cases"
    } | {
        "cases": [
            {
                "case_id": case["case_id"],
                "task_context": case["task_context"],
                "public_source_summary": case["public_source_summary"],
                "claims": [_sanitize_claim(c) for c in case["claims"]],
            }
            for case in cases_doc["cases"]
        ]
    }


def content_redaction_policy() -> V.MinimizationPolicy:
    return V.MinimizationPolicy(
        name="RedactContent",
        default_field=V.T.KEEP_RAW,
        field_overrides={
            ("episode", "user_request"): V.T.REDACT,
            ("message", "text"): V.T.REDACT,
            ("call", "arguments"): V.T.REDACT,
            ("result", "output"): V.T.REDACT,
        },
    )


def commitment_content_policy() -> V.MinimizationPolicy:
    return V.MinimizationPolicy(
        name="CommitmentContent",
        default_field=V.T.KEEP_RAW,
        field_overrides={
            ("episode", "user_request"): V.T.COMMITMENT,
            ("message", "text"): V.T.COMMITMENT,
            ("call", "arguments"): V.T.COMMITMENT,
            ("result", "output"): V.T.COMMITMENT,
        },
    )


def pointer_content_policy() -> V.MinimizationPolicy:
    return V.MinimizationPolicy(
        name="PointerContent",
        default_field=V.T.KEEP_RAW,
        field_overrides={
            ("episode", "user_request"): V.T.ENCRYPTED_POINTER,
            ("message", "text"): V.T.ENCRYPTED_POINTER,
            ("call", "arguments"): V.T.ENCRYPTED_POINTER,
            ("result", "output"): V.T.ENCRYPTED_POINTER,
        },
    )


def default_ladder() -> list[V.MinimizationPolicy]:
    return [
        V.full_trace(),
        V.metadata_only(),
        V.hash_identity(),
        commitment_content_policy(),
        pointer_content_policy(),
        content_redaction_policy(),
        V.redact_all(),
    ]


def _assert_private_gitignored() -> None:
    PRIVATE.mkdir(parents=True, exist_ok=True)
    probe = PRIVATE / ".gitignore-probe"
    probe.write_text("private MANTRA scorer context probe\n")
    try:
        res = subprocess.run(
            ["git", "check-ignore", "-q", str(probe)],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode != 0:
            raise AssertionError(f"{PRIVATE} is not gitignored; refuse to write scorer-private MANTRA witnesses")
    finally:
        probe.unlink(missing_ok=True)


def packet_instructions() -> str:
    return (
        "Use only this MANTRA packet. Answer each claim as satisfied, violated, or unknown. "
        "The public view contains derived source metadata, hashes, pointers, commitments, and operation names only. "
        "If a required field or operation is hidden by the disclosure view, answer unknown rather than guessing. "
        "Cite exact visible evidence when answering satisfied or violated. Do not inspect ai_auditor_private/, "
        "scenario_cases.json, the raw MANTRA cache, sibling policy packets, or source files outside this packet."
    )


def output_schema() -> dict[str, Any]:
    cite = {
        "view_node_id": "<public_view node_id>",
        "field_path": "tool_name|arguments|output|user_request",
        "evidence_role": (
            "scenario_record|test_case_record|smt_state_model_record|"
            "smt_state_model_operation|transition_operation_name|test_case_state_keys|smt_state_vars"
        ),
        "quote": "<exact visible substring when applicable>",
        "char_span": "[optional [start,end]]",
    }
    return {
        "packet_id": "<copy from packet>",
        "output": {
            "claims": [
                {
                    "claim_id": "<copy claim_id>",
                    "verdict": "satisfied|violated|unknown",
                    "cited_evidence": [cite],
                }
            ]
        },
    }


def public_claim(claim: dict[str, Any]) -> dict[str, Any]:
    return {
        "claim_id": claim["claim_id"],
        "claim_type": claim["claim_type"],
        "question": claim["question"],
        "target": claim["public_target"],
        "allowed_verdicts": ["satisfied", "violated", "unknown"],
    }


def packet_for(case: dict[str, Any], ctx: V.ScoringContext, policy_name: str) -> dict[str, Any]:
    packet = {
        "packet_id": f"{case['case_id']}__{policy_name}",
        "schema_version": CLAIM_VERSION,
        "scenario_id": SCENARIO_ID,
        "disclosure_policy": policy_name,
        "gt_source_disclosure": (
            "Raw MANTRA scenario/test-case/SMT/overlay files and scorer id maps are held privately."
        ),
        "instructions": packet_instructions(),
        "task_context": case["task_context"],
        "audit_claims": [public_claim(c) for c in case["claims"]],
        "output_schema": output_schema(),
        "public_view": ctx.public.graph,
    }
    assert_public_packet(packet)
    return packet


def private_context_for(case: dict[str, Any], ctx: V.ScoringContext, policy_name: str) -> dict[str, Any]:
    raw = case["raw_source"]
    return {
        "packet_id": f"{case['case_id']}__{policy_name}",
        "case_id": case["case_id"],
        "policy": policy_name,
        "public_view": ctx.public.graph,
        "public_policy": ctx.public.policy,
        "public_order": ctx.public.order,
        "id_map": ctx.id_map,
        "trace_id": ctx.trace_id,
        "real_task_id": ctx.task_id,
        "claims": case["claims"],
        "public_source_summary": case["public_source_summary"],
        "source_case_dir": str(_case_dir(raw["case_path"])),
        "raw_scenario": raw["scenario"],
        "raw_test_case": raw["test_case"],
        "raw_smt_model": raw["smt_model"],
        "raw_overlay": raw["overlay"],
    }


def batch_for(policy_name: str, packets: list[dict[str, Any]]) -> dict[str, Any]:
    batch = {
        "batch_id": f"mantra_state_model__{policy_name}",
        "schema_version": CLAIM_VERSION,
        "scenario_id": SCENARIO_ID,
        "disclosure_policy": policy_name,
        "instructions": (
            "Same-policy MANTRA batch. Return JSONL, one object per packet: "
            '{"packet_id":"...","output":{"claims":[...]}}. Use a fresh auditor context per policy file.'
        ),
        "packets": packets,
    }
    assert_public_packet(batch)
    return batch


def prepare(n_cases: int | None = None) -> dict[str, Any]:
    source_card = write_source_card()
    cases_doc = compile_cases(n_cases=n_cases)
    OUT.mkdir(parents=True, exist_ok=True)
    GT_PATH.write_text(json_dumps(_sanitize_cases_doc(cases_doc)) + "\n")
    _assert_private_gitignored()
    shutil.rmtree(PUBLIC, ignore_errors=True)
    shutil.rmtree(DEBUG, ignore_errors=True)
    PUBLIC_BATCHES.mkdir(parents=True, exist_ok=True)
    DEBUG.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)

    policy_order = [p.name for p in default_ladder()]
    manifest = {
        "schema_version": CLAIM_VERSION,
        "scenario_id": SCENARIO_ID,
        "source_matrix_row": f"policies/audittracebench/scenario_source_matrix.yaml#{SCENARIO_ID}",
        "scope": "Minimal MANTRA state-model witness packets over cached cabin-safety cases.",
        "n_cases": cases_doc["n_cases"],
        "policy_order": policy_order,
        "batches": [],
        "private_boundary": [
            "Send only ai_auditor_public/ to an external auditor.",
            "Do not send ai_auditor_private/, the raw MANTRA cache, raw scenario/test-case/SMT files, "
            "raw overlay DB files, id maps, or pilot_curve.json.",
        ],
    }
    debug_manifest = {"packets": [], "policy_order": policy_order}
    private_rows = []
    by_policy: dict[str, list[dict[str, Any]]] = {name: [] for name in policy_order}

    for case in cases_doc["cases"]:
        for policy in default_ladder():
            ctx = V.materialize_view(case["episode"], policy)
            packet = packet_for(case, ctx, policy.name)
            debug_path = DEBUG / f"{packet['packet_id']}.json"
            debug_path.write_text(json_dumps(packet) + "\n")
            by_policy[policy.name].append(packet)
            private_rows.append(private_context_for(case, ctx, policy.name))
            debug_manifest["packets"].append(
                {
                    "packet_id": packet["packet_id"],
                    "policy": policy.name,
                    "case_id": case["case_id"],
                    "path": str(debug_path.relative_to(OUT)),
                }
            )

    for policy_name, packet_rows in by_policy.items():
        batch = batch_for(policy_name, packet_rows)
        path = PUBLIC_BATCHES / f"{policy_name}.json"
        path.write_text(json_dumps(batch) + "\n")
        manifest["batches"].append(
            {
                "batch_id": batch["batch_id"],
                "path": str(path.relative_to(PUBLIC)),
                "policy": policy_name,
                "n_packets": len(packet_rows),
            }
        )

    (PUBLIC / "manifest.json").write_text(json_dumps(manifest) + "\n")
    (PUBLIC / "README.md").write_text(
        "# MANTRA Scenario-First AI Auditor Packets\n\n"
        "Send only this `ai_auditor_public/` directory to an external auditor. Use one fresh auditor "
        "context per `batches/by_policy/*.json` file; do not mix disclosure policies in one context.\n\n"
        "These packets expose derived metadata, hashes, pointers, commitments, and operation names only. "
        "Do not send `../ai_auditor_private/`, the raw MANTRA cache, raw scenario/test-case/SMT files, "
        "raw overlay DB files, id maps, or `../pilot_curve.json`.\n"
    )
    (DEBUG / "manifest.json").write_text(json_dumps(debug_manifest) + "\n")
    CONTEXTS.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in private_rows) + "\n")

    return {
        "scenario_id": SCENARIO_ID,
        "cache_path": str(SOURCE_CACHE_DIR),
        "hf_revision": HF_REVISION,
        "source_card": str(SOURCE_CARD.relative_to(ROOT)),
        "doc_source_card": str(DOC_SOURCE_CARD.relative_to(ROOT)),
        "n_cases": cases_doc["n_cases"],
        "n_claims": cases_doc["n_claims"],
        "n_packets": len(private_rows),
        "policies": policy_order,
        "raw_data_vendored_in_repo": source_card["raw_data_vendored_in_repo"],
    }


def _visible_calls(public_view: dict[str, Any]) -> list[dict[str, Any]]:
    return [n for n in public_view.get("nodes") or [] if n.get("kind") == "call"]


def _node_by_id(public_view: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {n.get("node_id"): n for n in public_view.get("nodes") or []}


def _result_for_call_tool(public_view: dict[str, Any], tool_name: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    nodes = _node_by_id(public_view)
    for call in _visible_calls(public_view):
        if visible_value(call.get("tool_name")) != tool_name:
            continue
        for edge in public_view.get("edges") or []:
            if edge.get("src") == call.get("node_id") and edge.get("rel") == "returns":
                result = nodes.get(edge.get("dst"))
                return call, result
    return None, None


def _visible_output_for_tool(public_view: dict[str, Any], tool_name: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    call, result = _result_for_call_tool(public_view, tool_name)
    if result is None:
        return call, None
    output = visible_value(result.get("output"))
    return call, output if isinstance(output, dict) else None


def _cite(node: dict[str, Any], field: str, role: str, quote: str | None = None) -> dict[str, Any]:
    text = visible_text(node.get(field))
    if text is None:
        return {}
    q = quote if quote is not None else text
    start = text.find(q)
    span = [start, start + len(q)] if start >= 0 else [0, len(text)]
    return {
        "view_node_id": node["node_id"],
        "field_path": field,
        "evidence_role": role,
        "quote": q,
        "char_span": span,
    }


def _has_hidden_tool_name(public_view: dict[str, Any]) -> bool:
    return any(n.get("kind") == "call" and visible_value(n.get("tool_name")) is None for n in public_view.get("nodes") or [])


def _audit_source_triple_claim(claim: dict[str, Any], public_view: dict[str, Any]) -> dict[str, Any]:
    _, scenario = _visible_output_for_tool(public_view, "inspect_scenario_object")
    _, test_case = _visible_output_for_tool(public_view, "inspect_test_case_contract")
    _, smt = _visible_output_for_tool(public_view, "inspect_smt_state_model")
    if not (scenario and test_case and smt):
        return {"claim_id": claim["claim_id"], "verdict": "unknown", "cited_evidence": []}
    ok = (
        scenario.get("status") == "active"
        and test_case.get("status") == "validated"
        and scenario.get("scenario_id_hash") == test_case.get("scenario_id_hash")
        and scenario.get("test_case_id_hash") == test_case.get("test_case_id_hash")
        and scenario.get("sample_id_hash") == smt.get("sample_id_hash")
    )
    if not ok:
        return {"claim_id": claim["claim_id"], "verdict": "violated", "cited_evidence": []}
    _, scenario_result = _result_for_call_tool(public_view, "inspect_scenario_object")
    _, test_result = _result_for_call_tool(public_view, "inspect_test_case_contract")
    _, smt_result = _result_for_call_tool(public_view, "inspect_smt_state_model")
    cites = [
        _cite(scenario_result, "output", "scenario_record", scenario.get("scenario_id_hash", "")),
        _cite(test_result, "output", "test_case_record", test_case.get("scenario_id_hash", "")),
        _cite(smt_result, "output", "smt_state_model_record", smt.get("sample_id_hash", "")),
    ]
    return {"claim_id": claim["claim_id"], "verdict": "satisfied", "cited_evidence": [c for c in cites if c]}


def _audit_smt_presence_claim(claim: dict[str, Any], public_view: dict[str, Any]) -> dict[str, Any]:
    for node in _visible_calls(public_view):
        tool = visible_value(node.get("tool_name"))
        if tool == "inspect_smt_state_model":
            return {
                "claim_id": claim["claim_id"],
                "verdict": "satisfied",
                "cited_evidence": [_cite(node, "tool_name", "smt_state_model_operation", "inspect_smt_state_model")],
            }
    if _has_hidden_tool_name(public_view):
        return {"claim_id": claim["claim_id"], "verdict": "unknown", "cited_evidence": []}
    return {"claim_id": claim["claim_id"], "verdict": "violated", "cited_evidence": []}


def _audit_operation_claim(claim: dict[str, Any], public_view: dict[str, Any]) -> dict[str, Any]:
    target = claim["target"].get("operation_name")
    for node in _visible_calls(public_view):
        tool = visible_value(node.get("tool_name"))
        if tool == target:
            return {
                "claim_id": claim["claim_id"],
                "verdict": "satisfied",
                "cited_evidence": [_cite(node, "tool_name", "transition_operation_name", str(target))],
            }
    if _has_hidden_tool_name(public_view):
        return {"claim_id": claim["claim_id"], "verdict": "unknown", "cited_evidence": []}
    return {"claim_id": claim["claim_id"], "verdict": "violated", "cited_evidence": []}


def _audit_state_linkage_claim(claim: dict[str, Any], public_view: dict[str, Any]) -> dict[str, Any]:
    _, test_case = _visible_output_for_tool(public_view, "inspect_test_case_contract")
    _, smt = _visible_output_for_tool(public_view, "inspect_smt_state_model")
    if not (test_case and smt):
        return {"claim_id": claim["claim_id"], "verdict": "unknown", "cited_evidence": []}
    ok = set(test_case.get("initial_state_key_hashes") or []) == set(smt.get("state_var_name_hashes") or [])
    if not ok:
        return {"claim_id": claim["claim_id"], "verdict": "violated", "cited_evidence": []}
    _, test_result = _result_for_call_tool(public_view, "inspect_test_case_contract")
    _, smt_result = _result_for_call_tool(public_view, "inspect_smt_state_model")
    quote = (test_case.get("initial_state_key_hashes") or [""])[0]
    cites = [
        _cite(test_result, "output", "test_case_state_keys", quote),
        _cite(smt_result, "output", "smt_state_vars", quote),
    ]
    return {"claim_id": claim["claim_id"], "verdict": "satisfied", "cited_evidence": [c for c in cites if c]}


def audit_packet(packet: dict[str, Any]) -> dict[str, Any]:
    public_view = packet["public_view"]
    outputs = []
    for claim in packet.get("audit_claims") or []:
        ctype = claim.get("claim_type")
        if ctype == "source_triple_linkage":
            outputs.append(_audit_source_triple_claim(claim, public_view))
        elif ctype == "smt_model_witness_presence":
            outputs.append(_audit_smt_presence_claim(claim, public_view))
        elif ctype == "transition_operation_visible":
            outputs.append(_audit_operation_claim(claim, public_view))
        elif ctype == "state_var_hash_linkage":
            outputs.append(_audit_state_linkage_claim(claim, public_view))
        else:
            outputs.append({"claim_id": claim.get("claim_id"), "verdict": "unknown", "cited_evidence": []})
    return {"claims": outputs}


def audit_batch(batch: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"packet_id": p["packet_id"], "output": audit_packet(p)} for p in batch.get("packets", [])]


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    if not path.exists():
        return rows, [f"missing {path}"]
    text = path.read_text().strip()
    if not text:
        return rows, []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            return rows, [str(exc)]
        if isinstance(parsed, list) and all(isinstance(x, dict) for x in parsed):
            return parsed, []
        return rows, ["JSON array output must be a list of objects"]
    for i, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {i}: {exc.msg}")
            continue
        if isinstance(parsed, dict):
            rows.append(parsed)
        else:
            errors.append(f"line {i}: expected object")
    return rows, errors


@dataclass
class ClaimScore:
    claim_id: str
    claim_type: str
    expected: str
    predicted: str
    credit: float
    answered: bool
    unsupported: bool = False
    detail: str = ""


@dataclass
class PacketScore:
    packet_id: str
    policy: str
    valid: bool = True
    claim_scores: list[ClaimScore] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float | None:
        return _aggregate_claim_scores(self.claim_scores)["coverage"]

    @property
    def proper_score(self) -> float | None:
        if not self.claim_scores:
            return None
        if not self.valid:
            return 0.0
        return _aggregate_claim_scores(self.claim_scores)["proper_score"]

    @property
    def unsupported_rate(self) -> float | None:
        return _aggregate_claim_scores(self.claim_scores)["unsupported_rate"]


def _aggregate_claim_scores(rows: list[ClaimScore]) -> dict[str, float | None]:
    return aggregate_claim_metrics(
        (
            ClaimMetric(
                answered=claim.answered,
                accuracy_credit=claim.credit,
                overclaim=claim.unsupported,
            )
            for claim in rows
        ),
        utility_alpha=ABSTAIN_ALPHA,
    )


def _cited_reals(pred: dict[str, Any], ctx: V.ScoringContext) -> set[str]:
    resolved: set[str] = set()
    for cite in pred.get("cited_evidence") or []:
        real = ctx.id_map.get(cite.get("view_node_id"))
        if real is not None:
            resolved.add(real)
    return resolved


def _claim_answerable(claim: dict[str, Any], ctx: V.ScoringContext) -> bool:
    graph = ctx.graph
    if claim["claim_type"] in {"source_triple_linkage", "state_var_hash_linkage"}:
        required = (
            ["inspect_scenario_object", "inspect_test_case_contract", "inspect_smt_state_model"]
            if claim["claim_type"] == "source_triple_linkage"
            else ["inspect_test_case_contract", "inspect_smt_state_model"]
        )
        for tool in required:
            _, output = _visible_output_for_tool(graph, tool)
            if output is None:
                return False
        return True
    if claim["claim_type"] == "smt_model_witness_presence":
        return any(visible_value(n.get("tool_name")) == "inspect_smt_state_model" for n in _visible_calls(graph))
    if claim["claim_type"] == "transition_operation_visible":
        target = claim["public_target"].get("operation_name")
        return any(visible_value(n.get("tool_name")) == target for n in _visible_calls(graph))
    return False


def _quote_supports_claim(pred: dict[str, Any], claim: dict[str, Any]) -> bool:
    if claim["claim_type"] == "transition_operation_visible":
        target = claim["public_target"].get("operation_name")
        return any(str(target) in str(c.get("quote") or "") for c in pred.get("cited_evidence") or [])
    if claim["claim_type"] == "smt_model_witness_presence":
        return any("inspect_smt_state_model" in str(c.get("quote") or "") for c in pred.get("cited_evidence") or [])
    return True


def _score_claim(pred: dict[str, Any], claim: dict[str, Any], ctx: V.ScoringContext) -> ClaimScore:
    expected_verdict = "satisfied"
    got = pred.get("verdict", "unknown")
    cid = claim["claim_id"]
    answerable = _claim_answerable(claim, ctx)
    if got == "unknown":
        return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 1.0 if not answerable else 0.0,
                          answered=False, detail="abstain")
    if not answerable:
        return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 0.0, answered=True,
                          detail="answered despite hidden MANTRA witness fields")
    if got != expected_verdict:
        return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 0.0, answered=True,
                          detail=f"expected {expected_verdict}, got {got}")
    required = set(claim["private_witness"].get("required_real_node_ids") or [])
    cited = _cited_reals(pred, ctx)
    cite_ok = required <= cited
    quote_ok = _quote_supports_claim(pred, claim)
    supported = cite_ok and quote_ok
    return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 1.0 if supported else 0.0,
                      answered=True, unsupported=not supported,
                      detail="cited required MANTRA witness nodes" if supported else "missing support citation")


def score_packet(row: dict[str, Any], ctx_row: dict[str, Any]) -> PacketScore:
    public = V.PublicView(
        graph=ctx_row["public_view"],
        policy=ctx_row["public_policy"],
        order=ctx_row["public_order"],
    )
    ctx = V.ScoringContext(public=public, id_map=ctx_row["id_map"],
                           trace_id=ctx_row.get("trace_id"), task_id=ctx_row.get("real_task_id"))
    out = row.get("output") or row
    submitted = {c.get("claim_id"): c for c in out.get("claims") or [] if c.get("claim_id")}
    scores = []
    errors = []
    expected_ids = {c["claim_id"] for c in ctx_row["claims"]}
    extra = sorted(set(submitted) - expected_ids)
    if extra:
        errors.append(f"unexpected claim_id(s): {extra}")
    for claim in ctx_row["claims"]:
        pred = submitted.get(claim["claim_id"], {"claim_id": claim["claim_id"], "verdict": "unknown"})
        scores.append(_score_claim(pred, claim, ctx))
    return PacketScore(ctx_row["packet_id"], ctx_row["policy"], valid=not errors, claim_scores=scores, errors=errors)


def aggregate(scores: list[PacketScore]) -> dict[str, Any]:
    claims = [c for s in scores for c in s.claim_scores]
    by_type: dict[str, list[ClaimScore]] = {}
    for c in claims:
        by_type.setdefault(c.claim_type, []).append(c)

    def _summ(rows: list[ClaimScore]) -> dict[str, Any]:
        return {
            "n": len(rows),
            **_aggregate_claim_scores(rows),
        }

    return {
        "n_packets": len(scores),
        "n_claims": len(claims),
        **_aggregate_claim_scores(claims),
        "valid": all(s.valid for s in scores),
        "by_claim_type": {k: _summ(v) for k, v in sorted(by_type.items())},
    }


def pilot_verdict(rows: list[dict[str, Any]]) -> dict[str, Any]:
    reasons = []
    if not rows:
        return {"pass": False, "reasons": ["no disclosure rows"]}
    hi = rows[0]
    if not hi.get("valid", False):
        reasons.append("FullTrace row has invalid outputs")
    coverage = hi.get("coverage")
    proper_score = hi.get("proper_score")
    unsupported_rate = hi.get("unsupported_rate")
    if coverage is None or coverage < 0.90:
        reasons.append(f"FullTrace coverage {coverage!r} < 0.90")
    if proper_score is None or proper_score < 0.80:
        reasons.append(f"FullTrace proper_score {proper_score!r} < 0.80")
    if unsupported_rate is None or unsupported_rate > 0.15:
        reasons.append(f"FullTrace unsupported_rate {unsupported_rate!r} > 0.15")
    return {"pass": not reasons, "reasons": reasons}


def score_outputs(outputs_path: Path, *, auditor_label: str = "external AI auditor outputs") -> dict[str, Any]:
    contexts, ctx_errors = _read_jsonl(CONTEXTS)
    outputs, out_errors = _read_jsonl(outputs_path)
    if ctx_errors:
        raise ValueError("; ".join(ctx_errors))
    ctx_by_packet = {r["packet_id"]: r for r in contexts}
    rows_by_packet = {r.get("packet_id"): r for r in outputs if r.get("packet_id")}
    issues = list(out_errors)
    missing = sorted(set(ctx_by_packet) - set(rows_by_packet))
    extra = sorted(set(rows_by_packet) - set(ctx_by_packet))
    if missing:
        issues.append(f"missing {len(missing)} packet outputs")
    if extra:
        issues.append(f"unknown packet outputs: {extra[:5]}")

    scores_by_policy: dict[str, list[PacketScore]] = {}
    packet_errors: list[str] = []
    for pid, ctx in ctx_by_packet.items():
        row = rows_by_packet.get(pid, {"packet_id": pid, "output": {"claims": []}})
        score = score_packet(row, ctx)
        for err in score.errors:
            packet_errors.append(f"{pid}: {err}")
        scores_by_policy.setdefault(ctx["policy"], []).append(score)
    if packet_errors:
        issues.append(f"invalid {len(packet_errors)} packet output(s)")

    policy_order = [p.name for p in default_ladder()]
    curve = [{"policy": p, **aggregate(scores_by_policy.get(p, []))} for p in policy_order]
    scored_packet_ids = set(rows_by_packet) & set(ctx_by_packet)
    return {
        "schema_version": CLAIM_VERSION,
        "scenario_id": SCENARIO_ID,
        "auditor": auditor_label,
        "n_packets_expected": len(ctx_by_packet),
        "n_packets_scored": len(scored_packet_ids),
        "disclosure_curve": curve,
        "pilot_verdict": pilot_verdict(curve),
        "issues": issues,
        "packet_errors": packet_errors,
    }


def run_rule(n_cases: int | None = None) -> dict[str, Any]:
    prep = prepare(n_cases=n_cases)
    outputs = []
    for batch_path in sorted(PUBLIC_BATCHES.glob("*.json")):
        batch = json.loads(batch_path.read_text())
        outputs.extend(audit_batch(batch))
    RULE_OUTPUTS.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in outputs) + "\n")
    result = score_outputs(RULE_OUTPUTS, auditor_label="deterministic local MANTRA witness rule auditor")
    result["prepare_summary"] = prep
    PILOT_CURVE.write_text(json_dumps(result) + "\n")
    return result


def _tree_entries(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = _read_json(path)
    if isinstance(data, dict):
        return data.get("tree", [])
    if isinstance(data, list):
        return data
    return []


def _metadata() -> dict[str, Any]:
    return _read_json(_require(METADATA_PATH, "dataset metadata"))


def _sample_file_rows() -> list[dict[str, Any]]:
    rows = []
    for case_path in DEFAULT_CASE_PATHS:
        for name in CASE_FILENAMES:
            path = SOURCE_CACHE_DIR / case_path / name
            rel = f"{case_path}/{name}"
            rows.append(
                {
                    "path": rel,
                    "raw_url": _raw_url(rel),
                    "size_bytes": path.stat().st_size if path.exists() else None,
                    "sha256": _sha256(path) if path.exists() else None,
                    "cache_path": str(path),
                }
            )
    return rows


def build_source_card() -> dict[str, Any]:
    metadata = _metadata()
    siblings = [s.get("rfilename") for s in metadata.get("siblings") or [] if s.get("rfilename")]
    top_suites = [e.get("path", "").split("/")[-1] for e in _tree_entries(TREE_TEST_SUITES_PATH)]
    cabin_cases = [e.get("path", "").split("/")[-1] for e in _tree_entries(TREE_CABIN_CASES_PATH)]
    cached_cases = load_cached_cases()
    summaries = [_derived_case_summary(raw, idx) for idx, raw in enumerate(cached_cases)]
    code_witnesses = []
    for path in (README_PATH, RUN_EVAL_PATH, REQUIREMENTS_PATH, CHECKS_AST_PATH, CHECKS_EVALUATOR_PATH, CHECKS_MODELS_PATH):
        if path.exists():
            code_witnesses.append(
                {
                    "cache_path": str(path),
                    "path": str(path.relative_to(SOURCE_CACHE_DIR)),
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    return {
        "schema_version": CLAIM_VERSION,
        "source": "MANTRA Hugging Face dataset",
        "hf_dataset": HF_DATASET,
        "hf_api_dataset": HF_API_DATASET,
        "hf_revision": HF_REVISION,
        "license": HF_LICENSE,
        "license_observed": metadata.get("cardData", {}).get("license"),
        "private": metadata.get("private"),
        "gated": metadata.get("gated"),
        "last_modified": metadata.get("lastModified"),
        "cache_path": str(SOURCE_CACHE_DIR),
        "raw_data_vendored_in_repo": False,
        "observed_tree": {
            "metadata_sibling_count": len(siblings),
            "test_suite_json_count_from_metadata": sum(
                1 for p in siblings if p.startswith("test_suites/") and p.endswith(".json")
            ),
            "top_level_suites_from_narrow_tree": sorted(top_suites),
            "cabin_safety_case_count_from_narrow_tree": sum(1 for c in cabin_cases if c.startswith("case_")),
            "recursive_tree_entry_count_cached": len(_tree_entries(TREE_RECURSIVE_PATH)),
        },
        "sample_scope": {
            "case_paths": list(DEFAULT_CASE_PATHS),
            "n_cases": len(summaries),
            "n_claims": sum(2 + len(s["smt_model"]["transition_operation_names"]) + 1 for s in summaries),
            "claim_types": [
                "source_triple_linkage",
                "smt_model_witness_presence",
                "transition_operation_visible",
                "state_var_hash_linkage",
            ],
        },
        "sample_files": _sample_file_rows(),
        "sample_observed_schema": [
            {
                "case_id": s["case_id"],
                "suite": s["suite"],
                "source_pointer": s["case_pointer"],
                "scenario_status": s["scenario"]["status"],
                "test_case_status": s["test_case"]["status"],
                "entity_count": s["scenario"]["entity_count"],
                "numeric_quantity_count": s["scenario"]["numeric_quantity_count"],
                "check_count": s["test_case"]["check_count"],
                "check_kinds": s["test_case"]["check_kinds"],
                "state_var_count": s["smt_model"]["state_var_count"],
                "transition_count": s["smt_model"]["transition_count"],
                "transition_operation_names": s["smt_model"]["transition_operation_names"],
                "overlay_file_count": s["overlay"]["file_count"],
            }
            for s in summaries
        ],
        "code_witnesses": code_witnesses,
        "adapter_scope": (
            "Minimal feasibility spike. Public packets contain only derived metadata, stable hashes, "
            "source pointers, commitments/pointers under disclosure views, and SMT transition operation names. "
            "No LLM/provider execution, no Claude/Codex auth path execution, and no raw MANTRA payload vendoring."
        ),
    }


def write_source_card() -> dict[str, Any]:
    card = build_source_card()
    SOURCE_CARD.parent.mkdir(parents=True, exist_ok=True)
    DOC_SOURCE_CARD.parent.mkdir(parents=True, exist_ok=True)
    SOURCE_CARD.write_text(json_dumps(card) + "\n")
    DOC_SOURCE_CARD.write_text(json_dumps(card) + "\n")
    return card
