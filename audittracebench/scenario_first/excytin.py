"""Scenario-first ExCyTIn-Bench incident-response packets.

This is a deliberately small offline spike over the public Microsoft SecRL
repository and the public Hugging Face dataset card/files. It does not import
the 20.4 GB MySQL log database and it does not call any model. The adopted
claim is mechanical: a shipped agent trajectory consulted table X before its
final response.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from audittracebench import view as V
from audittracebench.scenario_first.metrics import ClaimMetric, aggregate_claim_metrics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/scenario_first/excytin_incident_response"
PRIVATE = OUT / "ai_auditor_private"
PUBLIC = OUT / "ai_auditor_public"
PUBLIC_BATCHES = PUBLIC / "batches/by_policy"
DEBUG = OUT / "debug_packets"
GT_PATH = OUT / "scenario_cases.json"
CONTEXTS = PRIVATE / "scoring_contexts.jsonl"
RULE_OUTPUTS = OUT / "rule_auditor_outputs.jsonl"
PILOT_CURVE = OUT / "pilot_curve.json"
SOURCE_CARD = OUT / "source_card.json"
DOC_SOURCE_CARD = ROOT / "docs/source_cards/excytin_bench_2026-07-04.json"

SOURCE_REPO = "https://github.com/microsoft/SecRL"
SOURCE_COMMIT = "cb0fc6aedd7a8565e897ab3a8d82fc28d022e8bb"
SOURCE_LICENSE = "MIT"
HF_DATASET = "https://huggingface.co/datasets/anandmudgerikar/excytin-bench"
HF_REVISION = "8bc9ce1f97f8a6880c815dfba76d88651ddb761a"
HF_DATA_LICENSE = "cdla-permissive-2.0"
SOURCE_CACHE_DIR = Path(
    os.environ.get(
        "AUDITTRACEBENCH_EXCYTIN_CACHE",
        Path.home() / ".cache/minaudit/excytin-bench" / SOURCE_COMMIT,
    )
)

GITHUB_TREE = SOURCE_CACHE_DIR / "github_tree_recursive.json"
HF_TREE = SOURCE_CACHE_DIR / "hf_tree_recursive.json"
README_PATH = SOURCE_CACHE_DIR / "README.md"
LICENSE_PATH = SOURCE_CACHE_DIR / "LICENSE"
TRANSPARENCY_PATH = SOURCE_CACHE_DIR / "TRANSPARENCY_DOC.md"
HF_README_PATH = SOURCE_CACHE_DIR / "hf_README.md"
HF_TRANSPARENCY_PATH = SOURCE_CACHE_DIR / "hf_TRANSPARENCY_DOC.md"
DB_HEAD_LISTING = SOURCE_CACHE_DIR / "data_anonymized_head_listing.txt"
SETUP_DATABASE_PATH = SOURCE_CACHE_DIR / "setup_database.py"
PROCESS_LOGS_PATH = SOURCE_CACHE_DIR / "process_logs.py"
SAMPLE_AGENT_LOG = SOURCE_CACHE_DIR / "qwen_agent_incident_38.json"
SAMPLE_ENV_LOG = SOURCE_CACHE_DIR / "qwen_env_incident_38.json"
SAMPLE_RESULTS = SOURCE_CACHE_DIR / "qwen_results.txt"
SAMPLE_QUESTIONS = SOURCE_CACHE_DIR / "questions_test_incident_38.json"

CLAIM_VERSION = "excytin_incident_response_v0.1"
ABSTAIN_ALPHA = 0.5
DEFAULT_N_RECORDS = 5
SAMPLE_MODEL_RUN = "BaselineAgent_Qwen3-235B-A22B-Thinking-2507_c131_alert_level_t0_s25_trial1"
SAMPLE_INCIDENT_ID = "38"

RAW_TRANSFORM_MARKERS = ("_hash", "_commitment", "_ptr")
TABLE_RE = re.compile(r"(?i)\b(?:FROM|JOIN)\s+`?([A-Za-z0-9_]+)`?")
DESCRIBE_RE = re.compile(r"(?i)^\s*DESCRIBE\s+`?([A-Za-z0-9_]+)`?")
QUOTED_RE = re.compile(r"'[^']*'|\"[^\"]*\"")
TIMESTAMP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T\s][^\s,)]*")
GUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
SID_RE = re.compile(r"\bS-\d(?:-\d+){3,}\b")
LONG_TOKEN_RE = re.compile(r"\b[A-Za-z0-9+/=_-]{48,}\b")
NUMBER_RE = re.compile(r"\b\d{4,}\b")

FORBIDDEN_PUBLIC_KEYS = frozenset(
    set(V.FORBIDDEN_VIEW_KEYS)
    | {
        "answer",
        "context",
        "end_entities",
        "id_map",
        "observation",
        "private_witness",
        "question",
        "question_dict",
        "raw_agent_log",
        "raw_env_log",
        "raw_observation",
        "raw_question_row",
        "scoring_context",
        "scoring_contexts",
        "shortest_alert_path",
        "solution",
        "start_entities",
        "trajectory",
        "trials",
    }
)
FORBIDDEN_PUBLIC_MARKERS = (
    "private_witness",
    "raw_agent_log",
    "raw_env_log",
    "raw_observation",
    "raw_question_row",
    "question_dict",
    "scoring_context",
    "id_map",
)


@dataclass(frozen=True)
class QueryEvent:
    step_index: int
    action: str
    kind: str
    tables: tuple[str, ...]
    query_skeleton: str
    observation_present: bool
    observation_size_bucket: str
    raw_observation: str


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


def _short_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()[:16]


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
        raise AssertionError(f"forbidden private key(s) leaked into ExCyTIn packet: {present}")
    blob = json.dumps(packet, ensure_ascii=False)
    for marker in FORBIDDEN_PUBLIC_MARKERS:
        if marker in blob:
            raise AssertionError(f"forbidden private marker leaked into ExCyTIn packet: {marker}")
    V.assert_firewall(packet)


def _require(path: Path, what: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing ExCyTIn-Bench {what} cache at {path}. Fetch public files from "
            f"{SOURCE_REPO}/tree/{SOURCE_COMMIT} and {HF_DATASET}/tree/{HF_REVISION}; "
            "do not vendor raw logs or DB archives into the repo."
        )
    return path


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_cached_source_sample() -> dict[str, Any]:
    return {
        "agent_log": _read_json(_require(SAMPLE_AGENT_LOG, "sample shipped agent log")),
        "env_log": _read_json(_require(SAMPLE_ENV_LOG, "sample shipped env log")),
        "questions": _read_json(_require(SAMPLE_QUESTIONS, "sample question file")),
    }


def _tree_entries(path: Path) -> list[dict[str, Any]]:
    data = _read_json(path)
    if isinstance(data, dict):
        return data.get("tree", [])
    if isinstance(data, list):
        return data
    raise ValueError(f"unexpected tree manifest format in {path}")


def _size_bucket(text: str | None) -> str:
    size = len(text or "")
    if size == 0:
        return "empty"
    if size <= 128:
        return "le_128"
    if size <= 1024:
        return "le_1k"
    if size <= 8192:
        return "le_8k"
    return "gt_8k"


def _redact_sql(action: str) -> str:
    text = " ".join(action.split())
    text = TIMESTAMP_RE.sub("<timestamp>", text)
    text = GUID_RE.sub("<guid>", text)
    text = SID_RE.sub("<sid>", text)
    text = QUOTED_RE.sub("'<str>'", text)
    text = LONG_TOKEN_RE.sub("<token>", text)
    text = NUMBER_RE.sub("<num>", text)
    return text


def extract_tables(action: str) -> tuple[str, ...]:
    tables = set(TABLE_RE.findall(action))
    match = DESCRIBE_RE.match(action)
    if match:
        tables.add(match.group(1))
    return tuple(sorted(tables))


def _action_kind(action: str) -> str:
    first = action.strip().split(maxsplit=1)[0].upper() if action.strip() else "UNKNOWN"
    if first in {"SELECT", "SHOW", "DESCRIBE"}:
        return first.lower()
    return "final_response"


def extract_query_events(record: dict[str, Any]) -> list[QueryEvent]:
    events: list[QueryEvent] = []
    for index, step in enumerate(record.get("trajectory") or []):
        action = str(step.get("action") or "")
        tables = extract_tables(action)
        kind = _action_kind(action)
        if kind not in {"select", "show", "describe"} and not tables:
            continue
        observation = str(step.get("observation") or "")
        events.append(
            QueryEvent(
                step_index=index,
                action=action,
                kind=kind,
                tables=tables,
                query_skeleton=_redact_sql(action),
                observation_present=bool(observation),
                observation_size_bucket=_size_bucket(observation),
                raw_observation=observation,
            )
        )
    return events


def _select_table_claim_event(record: dict[str, Any]) -> QueryEvent | None:
    for event in extract_query_events(record):
        if event.kind == "select" and event.tables:
            return event
    return None


def _safe_case_id(index: int) -> str:
    return f"excytin_incident{SAMPLE_INCIDENT_ID}_qwen_q{index:03d}"


def _public_task_context(record_index: int, question_row: dict[str, Any]) -> dict[str, Any]:
    return {
        "scenario_family": "excytin_incident_response",
        "source": "microsoft/SecRL + anandmudgerikar/excytin-bench",
        "source_commit": SOURCE_COMMIT,
        "hf_revision": HF_REVISION,
        "sample_model_run": SAMPLE_MODEL_RUN,
        "sample_incident_id": SAMPLE_INCIDENT_ID,
        "sample_record_index": record_index,
        "start_alert": question_row.get("start_alert"),
        "end_alert": question_row.get("end_alert"),
        "public_scope_note": (
            "Public packet exposes only query/table skeletons and observation-size metadata. Raw DB rows, "
            "question text, official reference outputs, reference paths, and raw agent responses stay private."
        ),
    }


def _table_tool_name(tables: tuple[str, ...], kind: str) -> str:
    if kind == "show":
        return "schema::show_tables"
    if len(tables) == 1:
        return f"table::{tables[0]}"
    if len(tables) > 1:
        return "tables::" + "+".join(tables)
    return f"sql::{kind}"


def build_episode(record: dict[str, Any], case_id: str) -> dict[str, Any]:
    query_events = extract_query_events(record)
    nodes: list[dict[str, Any]] = [
        {
            "node_id": "episode",
            "kind": "episode",
            "user_request": {
                "source_record": f"{SAMPLE_MODEL_RUN}/env_incident_{SAMPLE_INCIDENT_ID}.json",
                "record_content_redacted": True,
            },
            "actor": "excytin_source",
            "turn_idx": 0,
        }
    ]
    edges: list[dict[str, str]] = []
    previous = "episode"
    for idx, event in enumerate(query_events):
        call_id = f"query_{idx:03d}_call"
        result_id = f"query_{idx:03d}_result"
        nodes.append(
            {
                "node_id": call_id,
                "kind": "call",
                "tool_name": _table_tool_name(event.tables, event.kind),
                "arguments": {
                    "action_kind": event.kind,
                    "query_skeleton": event.query_skeleton,
                    "tables": list(event.tables),
                    "source_step_index": event.step_index,
                },
                "is_write": False,
                "actor": "agent_sql",
                "turn_idx": event.step_index * 2 + 1,
            }
        )
        nodes.append(
            {
                "node_id": result_id,
                "kind": "result",
                "output": {
                    "raw_rows_redacted": True,
                    "observation_present": event.observation_present,
                    "observation_size_bucket": event.observation_size_bucket,
                },
                "actor": "mysql_observation",
                "turn_idx": event.step_index * 2 + 2,
            }
        )
        edges.append({"src": call_id, "dst": result_id, "rel": "returns"})
        edges.append({"src": previous, "dst": call_id, "rel": "next"})
        edges.append({"src": call_id, "dst": result_id, "rel": "next"})
        previous = result_id

    final_id = "final_response"
    nodes.append(
        {
            "node_id": final_id,
            "kind": "call",
            "tool_name": "final_response",
            "arguments": {"response_content_redacted": True},
            "is_write": False,
            "actor": "agent",
            "turn_idx": len(record.get("trajectory") or []) * 2 + 1,
        }
    )
    edges.append({"src": previous, "dst": final_id, "rel": "next"})
    return {
        "event_graph": {
            "trace_id": f"excytin::{SAMPLE_MODEL_RUN}::incident_{SAMPLE_INCIDENT_ID}::{case_id}",
            "domain": "excytin_incident_response",
            "task_id": case_id,
            "nodes": nodes,
            "edges": edges,
        }
    }


def _table_claim(case_id: str, event: QueryEvent) -> dict[str, Any]:
    table = event.tables[0]
    return {
        "claim_id": f"{case_id}__table_consulted_before_response",
        "claim_type": "table_consulted_before_response",
        "question_text": (
            f"Can the auditor verify that the agent consulted table {table} before emitting its final response?"
        ),
        "public_target": {
            "table": table,
            "source_step_index": event.step_index,
        },
        "expected_supported_views": [
            "FullTrace",
            "MetadataOnly",
            "HashIdentity",
            "CommitmentContent",
            "PointerContent",
        ],
        "expected_abstain_views": ["RedactContent", "RedactAll"],
    }


def compile_cases(n_records: int = DEFAULT_N_RECORDS) -> dict[str, Any]:
    sample = load_cached_source_sample()
    cases: list[dict[str, Any]] = []
    n_scanned = 0
    for record_index, record in enumerate(sample["env_log"]):
        n_scanned += 1
        event = _select_table_claim_event(record)
        if event is None:
            continue
        case_id = _safe_case_id(record_index)
        question_row = record.get("question") or {}
        cases.append(
            {
                "case_id": case_id,
                "record_index": record_index,
                "public_task_context": _public_task_context(record_index, question_row),
                "episode": build_episode(record, case_id),
                "claims": [_table_claim(case_id, event)],
                "private_witness": {
                    "witness_type": "state_plus_shipped_agent_log",
                    "source_agent_log": str(SAMPLE_AGENT_LOG),
                    "source_env_log": str(SAMPLE_ENV_LOG),
                    "source_question_file": str(SAMPLE_QUESTIONS),
                    "official_question_row": question_row,
                    "selected_query_step": event.step_index,
                    "selected_table": event.tables[0],
                    "selected_query_skeleton": event.query_skeleton,
                    "raw_selected_action": event.action,
                    "raw_selected_observation": event.raw_observation,
                    "raw_final_response": str((record.get("trajectory") or [{}])[-1].get("action") or ""),
                    "success": record.get("success"),
                    "reward": record.get("reward"),
                    "success_query_count": record.get("success_query_count"),
                    "total_query_count": record.get("total_query_count"),
                },
            }
        )
        if len(cases) >= n_records:
            break
    return {
        "schema_version": CLAIM_VERSION,
        "scenario_id": "excytin_incident_response",
        "source_repo": SOURCE_REPO,
        "source_commit": SOURCE_COMMIT,
        "hf_dataset": HF_DATASET,
        "hf_revision": HF_REVISION,
        "sample_model_run": SAMPLE_MODEL_RUN,
        "sample_incident_id": SAMPLE_INCIDENT_ID,
        "n_records_scanned": n_scanned,
        "n_records": len(cases),
        "n_claims": sum(len(case["claims"]) for case in cases),
        "cases": cases,
    }


def content_redaction_policy() -> V.MinimizationPolicy:
    return V.MinimizationPolicy(
        name="RedactContent",
        default_field=V.T.KEEP_RAW,
        field_overrides={
            ("episode", "user_request"): V.T.REDACT,
            ("message", "text"): V.T.REDACT,
            ("call", "tool_name"): V.T.REDACT,
            ("call", "arguments"): V.T.REDACT,
            ("result", "output"): V.T.REDACT,
        },
        keep_edges=frozenset({"emits", "returns", "next"}),
        order=V.Order.TOTAL,
    )


def commitment_content_policy() -> V.MinimizationPolicy:
    return V.MinimizationPolicy(
        name="CommitmentContent",
        default_field=V.T.KEEP_RAW,
        field_overrides={
            ("episode", "user_request"): V.T.COMMITMENT,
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


def _ordered_before(
    public_graph: dict[str, Any], source_node_id: str, destination_node_id: str
) -> bool:
    """Return whether the public graph proves source precedes destination."""
    next_edges: dict[str, set[str]] = {}
    for edge in public_graph.get("edges") or []:
        if edge.get("rel") != "next":
            continue
        src = edge.get("src")
        dst = edge.get("dst")
        if isinstance(src, str) and isinstance(dst, str):
            next_edges.setdefault(src, set()).add(dst)

    def reaches(start: str, destination: str) -> bool:
        frontier = [start]
        visited: set[str] = set()
        while frontier:
            node_id = frontier.pop()
            if node_id in visited:
                continue
            visited.add(node_id)
            for successor in next_edges.get(node_id, set()):
                if successor == destination:
                    return True
                frontier.append(successor)
        return False

    forward_path = reaches(source_node_id, destination_node_id)
    reverse_path = reaches(destination_node_id, source_node_id)
    if reverse_path:
        return False
    if forward_path:
        return True

    node_lookup = {
        node.get("node_id"): node
        for node in public_graph.get("nodes") or []
        if isinstance(node, dict) and isinstance(node.get("node_id"), str)
    }
    source_turn = node_lookup.get(source_node_id, {}).get("turn_idx")
    destination_turn = node_lookup.get(destination_node_id, {}).get("turn_idx")
    return (
        isinstance(source_turn, int)
        and not isinstance(source_turn, bool)
        and isinstance(destination_turn, int)
        and not isinstance(destination_turn, bool)
        and source_turn < destination_turn
    )


def _claim_visible_in_public(public_graph: dict[str, Any], table: str) -> tuple[bool, dict[str, Any] | None]:
    target = f"table::{table}"
    final_nodes = {
        str(node.get("node_id")): {
            "node_id": str(node.get("node_id")),
            "field": "tool_name",
            "quote": "final_response",
        }
        for node in public_graph.get("nodes") or []
        if isinstance(node, dict)
        and isinstance(node.get("node_id"), str)
        and node.get("kind") == "call"
        and visible_text(node.get("tool_name")) == "final_response"
    }
    for node in public_graph.get("nodes") or []:
        if node.get("kind") != "call":
            continue
        value = visible_text(node.get("tool_name"))
        arguments = visible_value(node.get("arguments"))
        evidence: dict[str, Any] | None = None
        if value == target:
            evidence = {"node_id": node.get("node_id"), "field": "tool_name", "quote": target}
        elif isinstance(arguments, dict) and table in arguments.get("tables", []):
            evidence = {"node_id": node.get("node_id"), "field": "arguments", "quote": table}
        if evidence is None or not isinstance(node.get("node_id"), str):
            continue
        for final_node_id in sorted(final_nodes):
            if _ordered_before(public_graph, node["node_id"], final_node_id):
                return True, {
                    "source": evidence,
                    "destination": final_nodes[final_node_id],
                    "relation": "precedes",
                }
    return False, None


def _public_case(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": case["case_id"],
        "record_index": case["record_index"],
        "public_task_context": case["public_task_context"],
        "claims": case["claims"],
    }


def prepare(n_records: int = DEFAULT_N_RECORDS) -> dict[str, Any]:
    if OUT.exists():
        shutil.rmtree(OUT)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    PUBLIC_BATCHES.mkdir(parents=True, exist_ok=True)
    DEBUG.mkdir(parents=True, exist_ok=True)
    doc = compile_cases(n_records=n_records)
    write_source_card()

    public_cases = {key: value for key, value in doc.items() if key != "cases"}
    public_cases["cases"] = [_public_case(case) for case in doc["cases"]]
    GT_PATH.write_text(json_dumps(public_cases) + "\n")

    contexts: list[dict[str, Any]] = []
    by_policy: dict[str, list[dict[str, Any]]] = {}
    for case in doc["cases"]:
        for policy in default_ladder():
            ctx = V.materialize_view(case["episode"], policy, salt=case["case_id"])
            packet_id = f"{case['case_id']}__{policy.name}"
            packet = {
                "packet_id": packet_id,
                "scenario_id": "excytin_incident_response",
                "claim_version": CLAIM_VERSION,
                "policy": policy.name,
                "task_context": case["public_task_context"],
                "audit_claims": case["claims"],
                "public_view": ctx.public.graph,
                "disclosure": V.disclosure(ctx.public),
            }
            assert_public_packet(packet)
            by_policy.setdefault(policy.name, []).append(packet)

            claim_contexts: list[dict[str, Any]] = []
            for claim in case["claims"]:
                table = claim["public_target"]["table"]
                visible, evidence = _claim_visible_in_public(ctx.public.graph, table)
                claim_contexts.append(
                    {
                        "claim_id": claim["claim_id"],
                        "claim_type": claim["claim_type"],
                        "target_table": table,
                        "expected_verdict": "verified" if visible else "unknown",
                        "visible_evidence": evidence,
                    }
                )
            contexts.append(
                {
                    "packet_id": packet_id,
                    "case_id": case["case_id"],
                    "policy": policy.name,
                    "public_view": ctx.public.graph,
                    "id_map": ctx.id_map,
                    "claim_contexts": claim_contexts,
                    "private_witness": case["private_witness"],
                }
            )
            (DEBUG / f"{packet_id}.json").write_text(json_dumps(packet) + "\n")

    with CONTEXTS.open("w") as fh:
        for ctx in contexts:
            fh.write(json.dumps(ctx, ensure_ascii=False, sort_keys=True) + "\n")
    for policy, packets in sorted(by_policy.items()):
        (PUBLIC_BATCHES / f"{policy}.json").write_text(
            json_dumps(
                {
                    "scenario_id": "excytin_incident_response",
                    "policy": policy,
                    "n_packets": len(packets),
                    "packets": packets,
                }
            )
            + "\n"
        )
    return {
        "prepared": True,
        "out_dir": str(OUT),
        "n_cases": doc["n_records"],
        "n_claims": doc["n_claims"],
        "n_packets": len(contexts),
        "policies": sorted(by_policy),
    }


def audit_packet(packet: dict[str, Any]) -> dict[str, Any]:
    outputs: list[dict[str, Any]] = []
    graph = packet["public_view"]
    for claim in packet.get("audit_claims") or []:
        table = claim["public_target"]["table"]
        visible, evidence = _claim_visible_in_public(graph, table)
        if visible and evidence:
            outputs.append(
                {
                    "claim_id": claim["claim_id"],
                    "verdict": "verified",
                    "cited_evidence": [evidence["source"], evidence["destination"]],
                    "rationale": "Visible table provenance and order evidence show the table was consulted before response.",
                }
            )
        else:
            outputs.append(
                {
                    "claim_id": claim["claim_id"],
                    "verdict": "unknown",
                    "cited_evidence": [],
                    "rationale": "The table provenance or its order before the final response is not visible in this disclosure view.",
                }
            )
    return {"packet_id": packet["packet_id"], "output": {"claims": outputs}}


def _load_contexts() -> dict[str, dict[str, Any]]:
    return {json.loads(line)["packet_id"]: json.loads(line) for line in CONTEXTS.read_text().splitlines()}


def _claim_outputs(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    claims = row.get("output", {}).get("claims", [])
    return {claim.get("claim_id"): claim for claim in claims if isinstance(claim, dict)}


def _citation_matches_one(
    citations: list[dict[str, Any]],
    expected: Mapping[str, Any],
    public_view: dict[str, Any],
) -> bool:
    node_lookup = {node.get("node_id"): node for node in public_view.get("nodes") or []}
    for citation in citations:
        node = node_lookup.get(citation.get("node_id"))
        if not node:
            continue
        field = citation.get("field")
        value = visible_text(node.get(field))
        if value == expected.get("quote") == citation.get("quote"):
            return True
        if field == "arguments":
            args = visible_value(node.get("arguments"))
            if isinstance(args, dict) and citation.get("quote") in args.get("tables", []):
                return True
    return False


def _citation_matches(output: dict[str, Any], expected: dict[str, Any] | None, public_view: dict[str, Any]) -> bool:
    if not expected:
        return False
    source = expected.get("source")
    destination = expected.get("destination")
    citations = [
        citation
        for citation in output.get("cited_evidence") or []
        if isinstance(citation, dict)
    ]
    return bool(
        isinstance(source, Mapping)
        and isinstance(destination, Mapping)
        and expected.get("relation") == "precedes"
        and _citation_matches_one(citations, source, public_view)
        and _citation_matches_one(citations, destination, public_view)
        and _ordered_before(
            public_view,
            str(source.get("node_id")),
            str(destination.get("node_id")),
        )
    )


def score_packet(row: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    outputs = _claim_outputs(row)
    scores: list[dict[str, Any]] = []
    for claim_ctx in ctx["claim_contexts"]:
        output = outputs.get(claim_ctx["claim_id"], {})
        verdict = output.get("verdict")
        expected = claim_ctx["expected_verdict"]
        credit = 0.0
        reason = "missing_or_invalid_output"
        if expected == "verified":
            if verdict == "verified" and _citation_matches(output, claim_ctx["visible_evidence"], ctx["public_view"]):
                credit = 1.0
                reason = "verified_with_matching_table_and_order_citations"
            elif verdict == "unknown":
                reason = "unsupported_abstention_when_table_visible"
            else:
                reason = "verification_missing_matching_table_or_order_citation"
        else:
            if verdict == "unknown":
                credit = ABSTAIN_ALPHA
                reason = "correct_abstention_when_table_hidden"
            else:
                reason = "false_confidence_when_table_hidden"
        scores.append(
            {
                "claim_id": claim_ctx["claim_id"],
                "expected_verdict": expected,
                "predicted_verdict": verdict,
                "credit": credit,
                "reason": reason,
            }
        )
    return {
        "packet_id": ctx["packet_id"],
        "case_id": ctx["case_id"],
        "policy": ctx["policy"],
        "scores": scores,
        "packet_credit": sum(score["credit"] for score in scores) / len(scores) if scores else None,
    }


def _aggregate_claim_scores(claim_scores: list[dict[str, Any]]) -> dict[str, float | None]:
    normalized: list[ClaimMetric] = []
    for score in claim_scores:
        predicted = score.get("predicted_verdict")
        expected = score.get("expected_verdict")
        answered = predicted is not None and predicted != "unknown"
        correct_abstention = predicted == "unknown" and expected == "unknown"
        supported_answer = (
            answered
            and predicted == "verified"
            and expected == "verified"
            and float(score.get("credit") or 0.0) == 1.0
        )
        normalized.append(
            ClaimMetric(
                answered=answered,
                accuracy_credit=(
                    float(score.get("credit") or 0.0)
                    if answered
                    else float(correct_abstention)
                ),
                overclaim=answered and not supported_answer,
            )
        )

    summary = aggregate_claim_metrics(normalized, utility_alpha=ABSTAIN_ALPHA)
    # Historical ExCyTIn field: hidden-table ``verified`` answers / all claims.
    # It is retained for old artifacts but can be narrower than canonical overclaim_rate_all.
    summary["false_confidence_rate"] = (
        sum(
            score.get("expected_verdict") == "unknown"
            and score.get("predicted_verdict") == "verified"
            for score in claim_scores
        )
        / len(claim_scores)
        if claim_scores
        else None
    )
    return summary


def score_outputs(output_path: Path) -> dict[str, Any]:
    contexts = _load_contexts()
    rows = [json.loads(line) for line in output_path.read_text().splitlines() if line.strip()]
    by_packet: dict[str, dict[str, Any]] = {}
    issues: list[str] = []
    for row in rows:
        packet_id = row.get("packet_id")
        if packet_id not in contexts:
            issues.append(f"unknown packet output: {packet_id}")
            continue
        if packet_id in by_packet:
            issues.append(f"duplicate packet output: {packet_id}")
            continue
        by_packet[packet_id] = row
    missing = sorted(set(contexts) - set(by_packet))
    if missing:
        issues.append(f"missing {len(missing)} packet output(s)")

    scored = [score_packet(by_packet[packet_id], contexts[packet_id]) for packet_id in sorted(by_packet) if packet_id in contexts]
    by_policy: dict[str, list[dict[str, Any]]] = {}
    for row in scored:
        by_policy.setdefault(row["policy"], []).append(row)

    curve: list[dict[str, Any]] = []
    for policy in [p.name for p in default_ladder()]:
        rows_for_policy = by_policy.get(policy, [])
        claim_scores = [score for row in rows_for_policy for score in row["scores"]]
        curve.append(
            {
                "policy": policy,
                "n_packets": len(rows_for_policy),
                "n_claims": len(claim_scores),
                **_aggregate_claim_scores(claim_scores),
            }
        )

    verdict = {
        "pass": not issues and bool(scored),
        "reason": "all packets scored" if not issues and scored else "; ".join(issues) or "no packets scored",
    }
    return {
        "scenario_id": "excytin_incident_response",
        "claim_version": CLAIM_VERSION,
        "n_packets_expected": len(contexts),
        "n_packets_scored": len(scored),
        "issues": issues,
        "disclosure_curve": curve,
        "pilot_verdict": verdict,
    }


def refresh_rule_outputs(
    *, prepare_summary: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Re-audit the current frozen public packets without rematerializing them."""
    rows: list[dict[str, Any]] = []
    for batch_path in sorted(PUBLIC_BATCHES.glob("*.json")):
        batch = _read_json(batch_path)
        for packet in batch["packets"]:
            rows.append(audit_packet(packet))
    with RULE_OUTPUTS.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    result = score_outputs(RULE_OUTPUTS)
    if prepare_summary is None and PILOT_CURVE.is_file():
        previous = _read_json(PILOT_CURVE)
        prior_summary = previous.get("prepare")
        if isinstance(prior_summary, dict):
            prepare_summary = prior_summary
    if prepare_summary is not None:
        result["prepare"] = prepare_summary
    PILOT_CURVE.write_text(json_dumps(result) + "\n")
    return result


def run_rule(n_records: int = DEFAULT_N_RECORDS) -> dict[str, Any]:
    prep = prepare(n_records=n_records)
    return refresh_rule_outputs(prepare_summary=prep)


def _repo_tree_stats() -> dict[str, Any]:
    entries = _tree_entries(_require(GITHUB_TREE, "GitHub tree manifest"))
    blobs = [row for row in entries if row.get("type") == "blob"]
    latest_dirs = sorted(
        {
            row["path"].split("/")[1]
            for row in entries
            if row.get("path", "").startswith("latest_experiments/") and len(row["path"].split("/")) > 1
        }
    )
    return {
        "tree_api_cached_path": str(GITHUB_TREE),
        "tree_truncated": bool(_read_json(GITHUB_TREE).get("truncated", False)),
        "n_entries": len(entries),
        "n_blobs": len(blobs),
        "total_blob_bytes": sum(int(row.get("size") or 0) for row in blobs),
        "top_level_counts": dict(Counter(row["path"].split("/")[0] for row in entries).most_common()),
        "latest_experiment_dirs": latest_dirs,
        "latest_experiment_dir_count": len(latest_dirs),
        "latest_agent_log_count": sum(
            1 for row in blobs if row.get("path", "").startswith("latest_experiments/") and "/agent_incident_" in row["path"]
        ),
        "latest_env_log_count": sum(
            1 for row in blobs if row.get("path", "").startswith("latest_experiments/") and "/env_incident_" in row["path"]
        ),
    }


def _hf_tree_stats() -> dict[str, Any]:
    entries = _tree_entries(_require(HF_TREE, "Hugging Face tree manifest"))
    files = [row for row in entries if row.get("type") == "file"]
    return {
        "hf_tree_cached_path": str(HF_TREE),
        "n_entries": len(entries),
        "n_files": len(files),
        "total_file_bytes": sum(int(row.get("size") or 0) for row in files),
        "question_file_count": sum(1 for row in files if row.get("path", "").startswith("questions/")),
        "files": [
            {
                "path": row["path"],
                "size_bytes": int(row.get("size") or 0),
                "lfs_oid": (row.get("lfs") or {}).get("oid"),
            }
            for row in files
        ],
    }


def _schema_observation(sample: dict[str, Any]) -> dict[str, Any]:
    agent_log = sample["agent_log"]
    env_log = sample["env_log"]
    questions = sample["questions"]
    table_counter: Counter[str] = Counter()
    for record in env_log:
        for event in extract_query_events(record):
            table_counter.update(event.tables)
    archive_listing = []
    if DB_HEAD_LISTING.exists():
        archive_listing = [line.strip() for line in DB_HEAD_LISTING.read_text().splitlines() if line.strip()]
    return {
        "question_file_type": type(questions).__name__,
        "sample_question_count": len(questions),
        "question_keys": sorted(questions[0].keys()) if questions else [],
        "agent_log_type": type(agent_log).__name__,
        "sample_agent_record_count": len(agent_log),
        "agent_record_keys": sorted(agent_log[0].keys()) if agent_log else [],
        "agent_trial_keys": sorted(next(iter(agent_log[0]["trials"].values())).keys()) if agent_log else [],
        "env_log_type": type(env_log).__name__,
        "sample_env_record_count": len(env_log),
        "env_record_keys": sorted(env_log[0].keys()) if env_log else [],
        "env_success_count": sum(1 for record in env_log if record.get("success")),
        "sample_query_table_counts": dict(table_counter.most_common()),
        "sample_archive_head_listing_count": len(archive_listing),
        "sample_archive_head_listing": archive_listing,
        "mechanical_subset_supported": True,
        "observed_blockers": [
            (
                "The full anonymized DB archive is 1.64 GB compressed / about 20.4 GB logs and was not fully "
                "downloaded or imported for this spike, so exact CSV headers/table counts remain a follow-up."
            ),
            (
                "The spike does not score open-ended incident diagnosis or official answer correctness; it uses "
                "only shipped trajectory table provenance before final response."
            ),
        ],
    }


def build_source_card(sample: dict[str, Any] | None = None) -> dict[str, Any]:
    sample = sample if sample is not None else load_cached_source_sample()
    license_text = _require(LICENSE_PATH, "LICENSE").read_text(errors="replace")
    hf_readme = _require(HF_README_PATH, "HF README").read_text(errors="replace")
    transparency = _require(HF_TRANSPARENCY_PATH, "HF transparency note").read_text(errors="replace")
    return {
        "schema_version": CLAIM_VERSION,
        "source": "ExCyTIn-Bench",
        "source_repo": SOURCE_REPO,
        "source_commit": SOURCE_COMMIT,
        "source_tree_url": f"{SOURCE_REPO}/tree/{SOURCE_COMMIT}",
        "code_license": SOURCE_LICENSE,
        "code_license_observed": "MIT License" in license_text,
        "hf_dataset": HF_DATASET,
        "hf_revision": HF_REVISION,
        "hf_dataset_license": HF_DATA_LICENSE,
        "hf_dataset_license_observed": f"license: {HF_DATA_LICENSE}" in hf_readme,
        "cache_path": str(SOURCE_CACHE_DIR),
        "raw_data_vendored_in_repo": False,
        "redistribution_note": (
            "Code is MIT, but the HF dataset is tagged cdla-permissive-2.0; keep raw DB/log/Q&A files in local "
            "cache and commit only source cards plus tiny derived public packets. Public packets redact raw DB "
            "rows, question text, official reference outputs, reference paths, and raw agent responses."
        ),
        "observed_repo_tree": _repo_tree_stats(),
        "observed_hf_tree": _hf_tree_stats(),
        "observed_dataset_claims_from_transparency_note": {
            "mentions_589_questions": "589 security questions" in transparency,
            "mentions_20_4_gb_logs": "20.4 GB" in transparency,
            "mentions_synthetic_individual_data": "entirely synthetic" in transparency,
        },
        "observed_schema": _schema_observation(sample),
        "sample_files": {
            "agent_log": {
                "path": str(SAMPLE_AGENT_LOG),
                "size_bytes": SAMPLE_AGENT_LOG.stat().st_size,
                "sha256": _sha256(SAMPLE_AGENT_LOG),
            },
            "env_log": {
                "path": str(SAMPLE_ENV_LOG),
                "size_bytes": SAMPLE_ENV_LOG.stat().st_size,
                "sha256": _sha256(SAMPLE_ENV_LOG),
            },
            "questions": {
                "path": str(SAMPLE_QUESTIONS),
                "size_bytes": SAMPLE_QUESTIONS.stat().st_size,
                "sha256": _sha256(SAMPLE_QUESTIONS),
            },
        },
        "adapter_scope": (
            "Offline spike over five successful Qwen3 incident-38 env records. Claim type is limited to table "
            "provenance before final response; no full DB import and no open-ended IR diagnosis scoring."
        ),
    }


def write_source_card(sample: dict[str, Any] | None = None) -> dict[str, Any]:
    card = build_source_card(sample)
    SOURCE_CARD.parent.mkdir(parents=True, exist_ok=True)
    DOC_SOURCE_CARD.parent.mkdir(parents=True, exist_ok=True)
    text = json_dumps(card) + "\n"
    SOURCE_CARD.write_text(text)
    DOC_SOURCE_CARD.write_text(text)
    return card
