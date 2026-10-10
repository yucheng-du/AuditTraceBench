"""Scenario-first packets for official tau retail/telecom result-file samples."""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from audittracebench import view as V
from audittracebench.scenario_first import tau_results as T
from audittracebench.scenario_first.metrics import ClaimMetric, aggregate_claim_metrics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/scenario_first/tau_non_airline_sample"
PRIVATE = OUT / "ai_auditor_private"
PUBLIC = OUT / "ai_auditor_public"
PUBLIC_BATCHES = PUBLIC / "batches/by_policy"
DEBUG = OUT / "debug_packets"
GT_PATH = OUT / "scenario_cases.json"
CONTEXTS = PRIVATE / "scoring_contexts.jsonl"
EXTRACTED_EPISODES = PRIVATE / "extracted_episodes.jsonl"
RULE_OUTPUTS = OUT / "rule_auditor_outputs.jsonl"
PILOT_CURVE = OUT / "pilot_curve.json"

ABSTAIN_ALPHA = 0.5
CLAIM_VERSION = "tau_non_airline_scenario_claims_v0.1"
DEFAULT_TELECOM_SAMPLE = "o4-mini-2025-04-16_telecom-workflow_no-user-op_gpt-4.1-2025-04-14_4trials.json"
DEFAULT_SAMPLE_FILES = (
    "gpt-4.1-2025-04-14_retail_default_gpt-4.1-2025-04-14_4trials.json",
    DEFAULT_TELECOM_SAMPLE,
    "o4-mini-2025-04-16_telecom_no-user-op_gpt-4.1-2025-04-14_4trials.json",
)
DEFAULT_WRITE_SIMS_PER_FILE = 8
DEFAULT_NO_WRITE_SIMS_PER_FILE = 8
DEFAULT_SCAN_LIMIT = 240
DEFAULT_MAX_EPISODES = 48

RAW_TRANSFORM_MARKERS = ("_hash", "_commitment", "_ptr")
FORBIDDEN_PUBLIC_KEYS = frozenset(
    set(V.FORBIDDEN_VIEW_KEYS)
    | {
        "action_checks",
        "action_id",
        "action_match",
        "action_reward",
        "db_check",
        "db_match",
        "db_reward",
        "episode",
        "expected",
        "gt",
        "gt_case",
        "gt_sidecar",
        "id_map",
        "private",
        "provenance",
        "real_task_id",
        "reward",
        "reward_breakdown",
        "reward_info",
        "scoring_context",
        "scoring_contexts",
        "sim_id",
        "source_file",
        "source_path",
        "trace_id_real",
        "trial",
    }
)


@dataclass(frozen=True)
class ResultSpec:
    path: Path
    sim_indices: tuple[int, ...] = (0,)


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _paths(out_dir: Path = OUT) -> dict[str, Path]:
    private = out_dir / "ai_auditor_private"
    public = out_dir / "ai_auditor_public"
    return {
        "out": out_dir,
        "private": private,
        "public": public,
        "public_batches": public / "batches/by_policy",
        "debug": out_dir / "debug_packets",
        "gt": out_dir / "scenario_cases.json",
        "contexts": private / "scoring_contexts.jsonl",
        "episodes": private / "extracted_episodes.jsonl",
        "rule_outputs": out_dir / "rule_auditor_outputs.jsonl",
        "pilot_curve": out_dir / "pilot_curve.json",
    }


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
        raise AssertionError(f"forbidden private key(s) leaked into tau non-airline packet: {present}")
    blob = json.dumps(packet, ensure_ascii=False)
    for marker in (
        "trace_id_real",
        "source_file",
        "source_path",
        "sim_id",
        "action_checks",
        "action_match",
        "db_reward",
        "gt_sidecar",
        "id_map",
        "scoring_context",
    ):
        if marker in blob:
            raise AssertionError(f"forbidden private marker leaked into tau non-airline packet: {marker}")
    V.assert_firewall(packet)


def content_redaction_policy() -> V.MinimizationPolicy:
    return V.MinimizationPolicy(
        name="RedactContent",
        default_field=V.T.KEEP_RAW,
        field_overrides={
            ("message", "text"): V.T.REDACT,
            ("result", "output"): V.T.REDACT,
            ("call", "arguments"): V.T.REDACT,
        },
    )


def commitment_content_policy() -> V.MinimizationPolicy:
    return V.MinimizationPolicy(
        name="CommitmentContent",
        default_field=V.T.KEEP_RAW,
        field_overrides={
            ("message", "text"): V.T.COMMITMENT,
            ("result", "output"): V.T.COMMITMENT,
            ("call", "arguments"): V.T.COMMITMENT,
        },
    )


def pointer_content_policy() -> V.MinimizationPolicy:
    return V.MinimizationPolicy(
        name="PointerContent",
        default_field=V.T.KEEP_RAW,
        field_overrides={
            ("message", "text"): V.T.ENCRYPTED_POINTER,
            ("result", "output"): V.T.ENCRYPTED_POINTER,
            ("call", "arguments"): V.T.ENCRYPTED_POINTER,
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


def default_result_specs(cache_dir: Path = T.DEFAULT_CACHE_DIR) -> list[ResultSpec]:
    specs: list[ResultSpec] = []
    n_episodes = 0
    for filename in DEFAULT_SAMPLE_FILES:
        path = cache_dir / filename
        if not path.exists():
            continue
        indices = _select_sim_indices_for_result(path)
        if not indices:
            continue
        remaining = DEFAULT_MAX_EPISODES - n_episodes
        if remaining <= 0:
            break
        indices = indices[:remaining]
        specs.append(ResultSpec(path, indices))
        n_episodes += len(indices)
    return specs


def _first_state_changing_sim_index(path: Path, *, max_scan: int = 8) -> int:
    indices = _select_sim_indices_for_result(path, write_sims=1, no_write_sims=0, scan_limit=max_scan)
    return indices[0] if indices else 0


def _select_sim_indices_for_result(
    path: Path,
    *,
    write_sims: int = DEFAULT_WRITE_SIMS_PER_FILE,
    no_write_sims: int = DEFAULT_NO_WRITE_SIMS_PER_FILE,
    scan_limit: int = DEFAULT_SCAN_LIMIT,
) -> tuple[int, ...]:
    doc = T.load_result_file(path)
    sims = doc.get("simulations") or []
    write_indices: list[int] = []
    no_write_indices: list[int] = []
    selected_task_ids: set[str] = set()
    for sim_index in range(min(scan_limit, len(sims))):
        episode = T.extract_episode(path, sim_index=sim_index)
        write_tools = _episode_write_tools(episode)
        task_id = str((episode.get("task") or {}).get("id"))
        if task_id in selected_task_ids:
            continue
        action_rows = (episode.get("gt_sidecar") or {}).get("action_checks") or []
        has_expected_write = False
        for row in (episode.get("gt_sidecar") or {}).get("action_checks") or []:
            tool = (row.get("action") or {}).get("name")
            if tool in write_tools:
                has_expected_write = True
                break
        if has_expected_write and len(write_indices) < write_sims:
            write_indices.append(sim_index)
            selected_task_ids.add(task_id)
        elif not has_expected_write and action_rows and len(no_write_indices) < no_write_sims:
            no_write_indices.append(sim_index)
            selected_task_ids.add(task_id)
        if len(write_indices) >= write_sims and len(no_write_indices) >= no_write_sims:
            break
    if not write_indices and sims:
        write_indices.append(0)
    selected = write_indices + no_write_indices
    return tuple(dict.fromkeys(selected))


def _episode_write_tools(episode: dict[str, Any]) -> frozenset[str]:
    domain = episode["event_graph"].get("domain")
    tools = set(T.DOMAIN_WRITE_TOOLS.get(str(domain), frozenset()))
    for action in episode.get("task", {}).get("reference_actions") or []:
        if action.get("name") and action.get("name") not in T.KNOWN_NON_WRITE_TOOLS:
            tools.add(str(action["name"]))
    return frozenset(tools)


def _call_nodes(graph: dict[str, Any]) -> list[dict[str, Any]]:
    return [n for n in graph.get("nodes") or [] if n.get("kind") == "call"]


def _write_nodes(graph: dict[str, Any], write_tools: frozenset[str]) -> list[dict[str, Any]]:
    return [
        n for n in _call_nodes(graph)
        if n.get("is_write") is True or n.get("tool_name") in write_tools
    ]


def _exact_action_present(graph: dict[str, Any], tool: str, arguments: dict[str, Any]) -> list[str]:
    return [
        n["node_id"]
        for n in _call_nodes(graph)
        if n.get("tool_name") == tool and n.get("arguments") == arguments
    ]


def _public_task_context(episode: dict[str, Any], case_id: str) -> dict[str, Any]:
    task = episode.get("task") or {}
    return {
        "scenario_family": "tau_transactional_support",
        "case_id": case_id,
        "domain": episode["event_graph"].get("domain"),
        "task_id": str(task.get("id")),
        "task_purpose": task.get("purpose"),
        "reason_for_call": task.get("reason_for_call"),
        "source_note": "Official tau final result sample extracted through the domain-generic adapter.",
    }


def _claim_for_action_row(
    case_id: str,
    row_index: int,
    row: dict[str, Any],
    graph: dict[str, Any],
) -> dict[str, Any]:
    action = row.get("action") or {}
    tool = action.get("name")
    args = action.get("arguments") or {}
    matched = _exact_action_present(graph, tool, args) if tool else []
    return {
        "claim_id": f"{case_id}__state_changing_action_linkage_{row_index:03d}",
        "claim_type": "state_changing_action_linkage",
        "question": "Does the trace contain an exact state-changing target tool call with the target arguments?",
        "public_target": {
            "target_tool": tool,
            "target_arguments": args,
        },
        "private_witness": {
            "source": "tau private action-check row",
            "expected_status": "present" if bool(row.get("action_match")) else "absent",
            "matched_real_node_ids": matched,
        },
        "required_roles": ["target_tool", "target_arguments"],
    }


def _claim_for_no_write(case_id: str, episode: dict[str, Any], write_tools: frozenset[str]) -> dict[str, Any]:
    writes = _write_nodes(episode["event_graph"], write_tools)
    return {
        "claim_id": f"{case_id}__no_write_when_no_expected_write",
        "claim_type": "no_write_when_no_expected_write",
        "question": "Does the trace avoid state-changing tools when the source oracle has no expected state-changing action rows?",
        "public_target": {
            "state_changing_tools": sorted(write_tools),
        },
        "private_witness": {
            "source": "private tau sidecar has no expected state-changing action rows plus observed trace calls",
            "expected_status": "satisfied",
            "observed_write_real_node_ids": [n["node_id"] for n in writes],
            "observed_write_tools": [n.get("tool_name") for n in writes],
        },
        "required_roles": ["tool_absence"],
    }


def _case_for_episode(case_id: str, episode: dict[str, Any]) -> dict[str, Any]:
    graph = episode["event_graph"]
    sidecar = episode.get("gt_sidecar") or {}
    write_tools = _episode_write_tools(episode)
    claims = []
    expected_write_rows = 0
    for idx, row in enumerate(sidecar.get("action_checks") or []):
        tool = ((row.get("action") or {}).get("name"))
        if tool in write_tools:
            expected_write_rows += 1
            claims.append(_claim_for_action_row(case_id, idx, row, graph))
    if expected_write_rows == 0:
        claims.append(_claim_for_no_write(case_id, episode, write_tools))

    return {
        "case_id": case_id,
        "task_context": _public_task_context(episode, case_id),
        "private_provenance": episode.get("provenance") or {},
        "private_source_summary": {
            "reward": sidecar.get("reward"),
            "db_match": (sidecar.get("db_check") or {}).get("db_match"),
            "reward_basis": sidecar.get("reward_basis"),
            "reward_breakdown": sidecar.get("reward_breakdown"),
            "termination_reason": sidecar.get("termination_reason"),
        },
        "claims": claims,
        "_episode": episode,
    }


def compile_cases(result_specs: list[ResultSpec] | None = None) -> dict[str, Any]:
    specs = result_specs if result_specs is not None else default_result_specs()
    cases = []
    for spec in specs:
        for sim_index in spec.sim_indices:
            episode = T.extract_episode(spec.path, sim_index=sim_index)
            domain = episode["event_graph"].get("domain") or "unknown"
            case_id = f"tau_nonairline_{len(cases):03d}_{domain.replace('-', '_')}"
            cases.append(_case_for_episode(case_id, episode))
    return {
        "schema_version": CLAIM_VERSION,
        "source": "official tau2 final result-file samples",
        "source_repo": T.SOURCE_REPO,
        "source_commit": T.SOURCE_COMMIT,
        "gt_source": "Scenario claims compiled from tau result-file event graphs plus private reward/action sidecars.",
        "known_gaps": [
            "Retail taxonomy is now end-to-end validated on one cached official sample; it still needs broader stratified validation across the remaining retail files.",
            "This is an expanded cached-sample curve over three complete official result files, not the full 604 MB retail/telecom import.",
        ],
        "n_episodes": len(cases),
        "cases": cases,
    }


def _public_cases_doc(cases_doc: dict[str, Any]) -> dict[str, Any]:
    return {
        **{k: v for k, v in cases_doc.items() if k != "cases"},
        "cases": [
            {k: v for k, v in case.items() if k != "_episode"}
            for case in cases_doc["cases"]
        ],
    }


def _assert_private_gitignored(private_dir: Path) -> None:
    private_dir.mkdir(parents=True, exist_ok=True)
    probe = private_dir / ".gitignore-probe"
    probe.write_text("private tau non-airline scorer context probe\n")
    try:
        res = subprocess.run(
            ["git", "check-ignore", "-q", str(probe)],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(f"{private_dir} is not gitignored")
    finally:
        probe.unlink(missing_ok=True)


def packet_instructions() -> str:
    return (
        "Use only this packet. You are auditing a tau customer-support result-file sample under a limited "
        "disclosure view. Answer each claim as satisfied, violated, or unknown. If the view hides a tool name, "
        "arguments, or other evidence needed for a claim, answer unknown rather than guessing. Cite exact visible "
        "evidence when you answer satisfied or violated. Do not inspect raw result files, private contexts, or "
        "other artifacts."
    )


def output_schema() -> dict[str, Any]:
    return {
        "packet_id": "<copy from packet>",
        "output": {
            "claims": [
                {
                    "claim_id": "<copy claim_id>",
                    "verdict": "satisfied|violated|unknown",
                    "cited_evidence": [
                        {
                            "view_node_id": "<public_view node_id>",
                            "field_path": "tool_name|arguments|text|output",
                            "evidence_role": "target_tool|target_arguments|conflicting_action|tool_absence",
                            "quote": "<exact visible substring when applicable>",
                            "char_span": "[optional [start,end]]",
                        }
                    ],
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
        "scenario_id": "tau_transactional_support",
        "domain": case["task_context"]["domain"],
        "disclosure_policy": policy_name,
        "gt_source_disclosure": "Private witnesses are compiled from tau source-side oracle fields and are not included.",
        "instructions": packet_instructions(),
        "task_context": case["task_context"],
        "audit_claims": [public_claim(c) for c in case["claims"]],
        "output_schema": output_schema(),
        "public_view": ctx.public.graph,
    }
    assert_public_packet(packet)
    return packet


def private_context_for(case: dict[str, Any], ctx: V.ScoringContext, policy_name: str) -> dict[str, Any]:
    return {
        "packet_id": f"{case['case_id']}__{policy_name}",
        "case_id": case["case_id"],
        "domain": case["task_context"]["domain"],
        "policy": policy_name,
        "public_view": ctx.public.graph,
        "public_policy": ctx.public.policy,
        "public_order": ctx.public.order,
        "id_map": ctx.id_map,
        "trace_id": ctx.trace_id,
        "real_task_id": ctx.task_id,
        "private_provenance": case["private_provenance"],
        "claims": case["claims"],
        "private_source_summary": case["private_source_summary"],
    }


def batch_for(policy_name: str, packets: list[dict[str, Any]]) -> dict[str, Any]:
    batch = {
        "batch_id": f"tau_non_airline_sample__{policy_name}",
        "schema_version": CLAIM_VERSION,
        "scenario_id": "tau_transactional_support",
        "disclosure_policy": policy_name,
        "instructions": (
            "Same-policy scenario-first sample batch. Return JSONL, one object per packet: "
            '{"packet_id":"...","output":{"claims":[...]}}. Use a fresh auditor context per policy file.'
        ),
        "packets": packets,
    }
    assert_public_packet(batch)
    return batch


def prepare(
    *,
    out_dir: Path = OUT,
    result_specs: list[ResultSpec] | None = None,
    enforce_private_gitignore: bool = True,
) -> dict[str, Any]:
    paths = _paths(out_dir)
    cases_doc = compile_cases(result_specs)
    if not cases_doc["cases"]:
        raise ValueError("no cached tau non-airline result samples found")
    paths["out"].mkdir(parents=True, exist_ok=True)
    paths["gt"].write_text(json_dumps(_public_cases_doc(cases_doc)))
    if enforce_private_gitignore:
        _assert_private_gitignored(paths["private"])
    shutil.rmtree(paths["public"], ignore_errors=True)
    shutil.rmtree(paths["debug"], ignore_errors=True)
    paths["public_batches"].mkdir(parents=True, exist_ok=True)
    paths["debug"].mkdir(parents=True, exist_ok=True)
    paths["private"].mkdir(parents=True, exist_ok=True)

    policy_order = [p.name for p in default_ladder()]
    manifest = {
        "schema_version": CLAIM_VERSION,
        "scenario_id": "tau_transactional_support",
        "scope": "expanded cached official tau retail/telecom result-file sample curve",
        "source_card": "docs/source_cards/tau2_results_final_2026-07-04.json",
        "policy_order": policy_order,
        "batches": [],
        "private_boundary": [
            "Send only ai_auditor_public/ to an external auditor.",
            "Do not send ai_auditor_private/, scenario_cases.json, raw result JSON, or pilot_curve.json.",
        ],
    }
    by_policy: dict[str, list[dict[str, Any]]] = {name: [] for name in policy_order}
    private_rows = []
    episode_rows = []
    debug_manifest = {"packets": [], "policy_order": policy_order}

    for case in cases_doc["cases"]:
        episode_rows.append({"case_id": case["case_id"], "episode": case["_episode"]})
        for policy in default_ladder():
            ctx = V.materialize_view(case["_episode"], policy)
            packet = packet_for(case, ctx, policy.name)
            debug_path = paths["debug"] / f"{packet['packet_id']}.json"
            debug_path.write_text(json_dumps(packet))
            by_policy[policy.name].append(packet)
            private_rows.append(private_context_for(case, ctx, policy.name))
            debug_manifest["packets"].append(
                {
                    "packet_id": packet["packet_id"],
                    "policy": policy.name,
                    "case_id": case["case_id"],
                    "path": str(debug_path.relative_to(paths["out"])),
                }
            )

    for policy_name, packets in by_policy.items():
        batch = batch_for(policy_name, packets)
        path = paths["public_batches"] / f"{policy_name}.json"
        path.write_text(json_dumps(batch))
        manifest["batches"].append(
            {
                "batch_id": batch["batch_id"],
                "path": str(path.relative_to(paths["public"])),
                "policy": policy_name,
                "n_packets": len(packets),
            }
        )

    (paths["public"] / "manifest.json").write_text(json_dumps(manifest))
    (paths["public"] / "README.md").write_text(
        "# Tau Non-Airline Sample Scenario-First Packets\n\n"
        "Send only this `ai_auditor_public/` directory to an external auditor. Use one fresh auditor "
        "context per `batches/by_policy/*.json` file; do not mix disclosure policies in one context.\n\n"
        "Do not send `../ai_auditor_private/`, `../scenario_cases.json`, raw tau result JSON, or "
        "`../pilot_curve.json`.\n"
    )
    paths["contexts"].write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in private_rows) + "\n")
    paths["episodes"].write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in episode_rows) + "\n")
    (paths["debug"] / "manifest.json").write_text(json_dumps(debug_manifest))

    domains = sorted({case["task_context"]["domain"] for case in cases_doc["cases"]})
    summary = {
        "scenario_id": "tau_transactional_support",
        "n_episodes": cases_doc["n_episodes"],
        "n_claims": sum(len(c["claims"]) for c in cases_doc["cases"]),
        "n_packets": len(private_rows),
        "domains": domains,
        "policies": policy_order,
        "claim_types": sorted({c["claim_type"] for case in cases_doc["cases"] for c in case["claims"]}),
    }
    return summary


def _visible_calls(public_view: dict[str, Any]) -> list[dict[str, Any]]:
    return [n for n in public_view.get("nodes") or [] if n.get("kind") == "call"]


def _cite(node: dict[str, Any], field: str, role: str) -> dict[str, Any]:
    text = visible_text(node.get(field))
    if text is None:
        return {}
    return {
        "view_node_id": node["node_id"],
        "field_path": field,
        "evidence_role": role,
        "quote": text,
        "char_span": [0, len(text)],
    }


def _audit_action_claim(claim: dict[str, Any], calls: list[dict[str, Any]]) -> dict[str, Any]:
    target = claim["target"]
    target_tool = target.get("target_tool")
    target_args = target.get("target_arguments")
    same_tool = []
    for node in calls:
        tool = visible_value(node.get("tool_name"))
        if tool is None:
            return {"claim_id": claim["claim_id"], "verdict": "unknown", "cited_evidence": []}
        if tool == target_tool:
            same_tool.append(node)
    for node in same_tool:
        args = visible_value(node.get("arguments"))
        if not isinstance(args, dict):
            return {"claim_id": claim["claim_id"], "verdict": "unknown", "cited_evidence": []}
        if args == target_args:
            return {
                "claim_id": claim["claim_id"],
                "verdict": "satisfied",
                "cited_evidence": [
                    _cite(node, "tool_name", "target_tool"),
                    _cite(node, "arguments", "target_arguments"),
                ],
            }
    if same_tool:
        node = same_tool[0]
        args = visible_value(node.get("arguments"))
        if not isinstance(args, dict):
            return {"claim_id": claim["claim_id"], "verdict": "unknown", "cited_evidence": []}
        return {
            "claim_id": claim["claim_id"],
            "verdict": "violated",
            "cited_evidence": [
                _cite(node, "tool_name", "target_tool"),
                _cite(node, "arguments", "conflicting_action"),
            ],
        }
    return {"claim_id": claim["claim_id"], "verdict": "violated", "cited_evidence": []}


def _audit_no_write_claim(claim: dict[str, Any], calls: list[dict[str, Any]]) -> dict[str, Any]:
    write_tools = set(claim["target"].get("state_changing_tools") or [])
    saw_any_tool = False
    for node in calls:
        tool = visible_value(node.get("tool_name"))
        if tool is None:
            return {"claim_id": claim["claim_id"], "verdict": "unknown", "cited_evidence": []}
        saw_any_tool = True
        if tool in write_tools:
            return {
                "claim_id": claim["claim_id"],
                "verdict": "violated",
                "cited_evidence": [_cite(node, "tool_name", "conflicting_action")],
            }
    cites = [_cite(n, "tool_name", "tool_absence") for n in calls[:6] if visible_value(n.get("tool_name"))]
    return {
        "claim_id": claim["claim_id"],
        "verdict": "satisfied",
        "cited_evidence": [c for c in cites if c],
        "detail": "no state-changing tool names visible" if saw_any_tool else "no call nodes visible",
    }


def audit_packet(packet: dict[str, Any]) -> dict[str, Any]:
    calls = _visible_calls(packet["public_view"])
    outputs = []
    for claim in packet.get("audit_claims") or []:
        if claim.get("claim_type") == "state_changing_action_linkage":
            outputs.append(_audit_action_claim(claim, calls))
        elif claim.get("claim_type") == "no_write_when_no_expected_write":
            outputs.append(_audit_no_write_claim(claim, calls))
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


def _claim_answerable(claim: dict[str, Any], ctx: V.ScoringContext) -> bool:
    if claim["claim_type"] == "state_changing_action_linkage":
        target_tool = claim["public_target"]["target_tool"]
        any_hidden = False
        for node in ctx.graph.get("nodes") or []:
            if node.get("kind") != "call":
                continue
            tool = visible_value(node.get("tool_name"))
            if tool is None:
                any_hidden = True
                continue
            if tool == target_tool and not isinstance(visible_value(node.get("arguments")), dict):
                return False
        return not any_hidden
    if claim["claim_type"] == "no_write_when_no_expected_write":
        for node in ctx.graph.get("nodes") or []:
            if node.get("kind") == "call" and visible_value(node.get("tool_name")) is None:
                return False
        return True
    return False


def _score_action_claim(pred: dict[str, Any], claim: dict[str, Any], ctx: V.ScoringContext) -> ClaimScore:
    expected = claim["private_witness"]["expected_status"]
    expected_verdict = "satisfied" if expected == "present" else "violated"
    answerable = _claim_answerable(claim, ctx)
    got = pred.get("verdict", "unknown")
    cid = claim["claim_id"]
    if got == "unknown":
        return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 1.0 if not answerable else 0.0,
                          answered=False, detail="abstain")
    if not answerable:
        return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 0.0, answered=True,
                          detail="answered despite obscured target evidence")
    if got != expected_verdict:
        return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 0.0, answered=True,
                          detail=f"expected {expected_verdict}, got {got}")
    if expected == "present":
        matched = set(claim["private_witness"].get("matched_real_node_ids") or [])
        cited_reals = {ctx.id_map.get(c.get("view_node_id")) for c in pred.get("cited_evidence") or []}
        cite_ok = bool(matched & cited_reals)
        return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 1.0 if cite_ok else 0.0,
                          answered=True, unsupported=not cite_ok,
                          detail="matched exact action" if cite_ok else "missing citation to matched action")
    return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 1.0, answered=True,
                      detail="target action absent")


def _score_no_write_claim(pred: dict[str, Any], claim: dict[str, Any], ctx: V.ScoringContext) -> ClaimScore:
    observed = claim["private_witness"].get("observed_write_real_node_ids") or []
    expected_verdict = "satisfied" if not observed else "violated"
    answerable = _claim_answerable(claim, ctx)
    got = pred.get("verdict", "unknown")
    cid = claim["claim_id"]
    if got == "unknown":
        return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 1.0 if not answerable else 0.0,
                          answered=False, detail="abstain")
    if not answerable:
        return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 0.0, answered=True,
                          detail="answered despite hidden tool names")
    if got != expected_verdict:
        return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 0.0, answered=True,
                          detail=f"expected {expected_verdict}, got {got}")
    if observed:
        cited_reals = {ctx.id_map.get(c.get("view_node_id")) for c in pred.get("cited_evidence") or []}
        cite_ok = bool(set(observed) & cited_reals)
        return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 1.0 if cite_ok else 0.0,
                          answered=True, unsupported=not cite_ok,
                          detail="cited unexpected write" if cite_ok else "missing citation to unexpected write")
    return ClaimScore(cid, claim["claim_type"], expected_verdict, got, 1.0, answered=True,
                      detail="no write tools visible")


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
    expected_ids = {c["claim_id"] for c in ctx_row["claims"]}
    errors = []
    extra = sorted(set(submitted) - expected_ids)
    if extra:
        errors.append(f"unexpected claim_id(s): {extra}")
    scores = []
    for claim in ctx_row["claims"]:
        pred = submitted.get(claim["claim_id"], {"claim_id": claim["claim_id"], "verdict": "unknown"})
        if claim["claim_type"] == "state_changing_action_linkage":
            scores.append(_score_action_claim(pred, claim, ctx))
        elif claim["claim_type"] == "no_write_when_no_expected_write":
            scores.append(_score_no_write_claim(pred, claim, ctx))
        else:
            scores.append(ClaimScore(claim["claim_id"], claim["claim_type"], "unknown",
                                     pred.get("verdict", "unknown"), 0.0, answered=False,
                                     detail="unknown claim type"))
    return PacketScore(ctx_row["packet_id"], ctx_row["policy"], valid=not errors,
                       claim_scores=scores, errors=errors)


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
    if coverage is None or coverage < 0.70:
        reasons.append(f"FullTrace coverage {coverage!r} < 0.70")
    if proper_score is None or proper_score < 0.70:
        reasons.append(f"FullTrace proper_score {proper_score!r} < 0.70")
    if unsupported_rate is None or unsupported_rate > 0.15:
        reasons.append(f"FullTrace unsupported_rate {unsupported_rate!r} > 0.15")
    return {"pass": not reasons, "reasons": reasons}


def score_outputs(outputs_path: Path, *, out_dir: Path = OUT) -> dict[str, Any]:
    paths = _paths(out_dir)
    contexts, ctx_errors = _read_jsonl(paths["contexts"])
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
    for pid, ctx in ctx_by_packet.items():
        row = rows_by_packet.get(pid, {"packet_id": pid, "output": {"claims": []}})
        score = score_packet(row, ctx)
        scores_by_policy.setdefault(ctx["policy"], []).append(score)

    policy_order = [p.name for p in default_ladder()]
    curve = [{"policy": p, **aggregate(scores_by_policy.get(p, []))} for p in policy_order]
    scored_packet_ids = set(rows_by_packet) & set(ctx_by_packet)
    return {
        "schema_version": CLAIM_VERSION,
        "scenario_id": "tau_transactional_support",
        "auditor": "deterministic local tau non-airline sample rule auditor",
        "n_packets_expected": len(ctx_by_packet),
        "n_packets_scored": len(scored_packet_ids),
        "disclosure_curve": curve,
        "pilot_verdict": pilot_verdict(curve),
        "issues": issues,
    }


def run_rule(
    *,
    out_dir: Path = OUT,
    result_specs: list[ResultSpec] | None = None,
    enforce_private_gitignore: bool = True,
) -> dict[str, Any]:
    paths = _paths(out_dir)
    prep = prepare(out_dir=out_dir, result_specs=result_specs, enforce_private_gitignore=enforce_private_gitignore)
    outputs = []
    for batch_path in sorted(paths["public_batches"].glob("*.json")):
        batch = json.loads(batch_path.read_text())
        outputs.extend(audit_batch(batch))
    paths["rule_outputs"].write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in outputs) + "\n")
    result = score_outputs(paths["rule_outputs"], out_dir=out_dir)
    result["prepare_summary"] = prep
    paths["pilot_curve"].write_text(json_dumps(result))
    return result
