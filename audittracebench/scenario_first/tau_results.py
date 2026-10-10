"""Domain-generic adapter for official tau2 result files.

This module intentionally leaves ``audittracebench.lc_gt.extract_episode`` alone.
It reuses the old event-graph builder, but supplies result-file provenance,
domain inference, richer private sidecars, and non-airline write-tool handling.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from audittracebench.lc_gt.extract_episode import (
    annotation_view,
    build_event_graph,
    embedded_task,
    find_sim,
)

SOURCE_REPO = "https://github.com/sierra-research/tau2-bench"
SOURCE_COMMIT = "1901a301961cbbe3fd11f3e84a2a376530c759e3"
RESULTS_DIR = "data/tau2/results/final"
DEFAULT_CACHE_DIR = Path.home() / ".cache/minaudit/tau2-results-final/files"

KNOWN_AGENT_MODELS = (
    "claude-3-7-sonnet-20250219",
    "gpt-4.1-mini-2025-04-14",
    "gpt-4.1-2025-04-14",
    "o4-mini-2025-04-16",
)
RESULT_SUFFIX_RE = re.compile(r"_(?P<user_model>[^_]+)_4trials$")

AIRLINE_WRITE_TOOLS = frozenset(
    {
        "book_reservation",
        "cancel_reservation",
        "send_certificate",
        "update_reservation_baggages",
        "update_reservation_flights",
        "update_reservation_passengers",
    }
)

TELECOM_WRITE_TOOLS = frozenset(
    {
        "disable_roaming",
        "disconnect_vpn",
        "enable_roaming",
        "grant_app_permission",
        "make_payment",
        "reboot_device",
        "refuel_data",
        "reseat_sim_card",
        "reset_apn_settings",
        "resume_line",
        "send_payment_request",
        "set_apn_settings",
        "set_network_mode_preference",
        "suspend_line",
        "toggle_airplane_mode",
        "toggle_data",
        "toggle_data_saver_mode",
        "toggle_roaming",
        "toggle_wifi_calling",
    }
)

RETAIL_WRITE_TOOLS = frozenset(
    {
        "cancel_pending_order",
        "exchange_delivered_order_items",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "return_delivered_order_items",
    }
)

DOMAIN_WRITE_TOOLS = {
    "airline": AIRLINE_WRITE_TOOLS,
    "retail": RETAIL_WRITE_TOOLS,
    "telecom": TELECOM_WRITE_TOOLS,
    "telecom-workflow": TELECOM_WRITE_TOOLS,
}

KNOWN_NON_WRITE_TOOLS = frozenset(
    {
        "calculate",
        "transfer_to_human_agents",
    }
)


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)


def load_result_file(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def parse_result_filename(name: str) -> dict[str, Any]:
    """Parse the official final-result filename convention."""
    stem = name
    if stem.endswith(".json"):
        stem = stem[:-5]
    for model in sorted(KNOWN_AGENT_MODELS, key=len, reverse=True):
        prefix = f"{model}_"
        if stem.startswith(prefix):
            rest = stem[len(prefix):]
            match = RESULT_SUFFIX_RE.search(rest)
            if not match:
                break
            domain_config = rest[: match.start()]
            parts = domain_config.split("_")
            return {
                "agent_model": model,
                "domain": parts[0],
                "config": "_".join(parts[1:]) if len(parts) > 1 else None,
                "user_model": match.group("user_model"),
                "trials_per_task": 4,
            }
    return {
        "agent_model": None,
        "domain": None,
        "config": None,
        "user_model": None,
        "trials_per_task": None,
    }


def default_result_path(filename: str) -> Path:
    return DEFAULT_CACHE_DIR / filename


def _domain_from_doc(doc: dict[str, Any], path: Path) -> str:
    info_domain = (
        ((doc.get("info") or {}).get("environment_info") or {}).get("domain_name")
    )
    if info_domain:
        return str(info_domain)
    parsed = parse_result_filename(path.name)
    if parsed.get("domain"):
        return str(parsed["domain"])
    return "unknown"


def _task_reference_actions(task: dict[str, Any]) -> list[dict[str, Any]]:
    actions = (task.get("evaluation_criteria") or {}).get("actions") or []
    rows = []
    for action in actions:
        rows.append(
            {
                "action_id": action.get("action_id"),
                "requestor": action.get("requestor"),
                "name": action.get("name"),
                "arguments": action.get("arguments") or {},
                "compare_args": action.get("compare_args"),
            }
        )
    return rows


def infer_write_tools(
    *,
    domain: str,
    task: dict[str, Any],
    extra_write_tools: Iterable[str] | None = None,
) -> frozenset[str]:
    """Best-effort write-tool set for graph tagging.

    The private oracle actions are included so non-airline domains are not left
    untagged just because we have not installed their live toolkits locally.
    Callers can pass ``extra_write_tools`` when a domain-specific toolkit audit
    has identified additional mutating tools.
    """
    tools = set(DOMAIN_WRITE_TOOLS.get(domain, frozenset()))
    for action in _task_reference_actions(task):
        if action.get("name") and action.get("name") not in KNOWN_NON_WRITE_TOOLS:
            tools.add(str(action["name"]))
    if extra_write_tools:
        tools.update(str(t) for t in extra_write_tools)
    return frozenset(tools)


def _select_simulation(
    doc: dict[str, Any],
    *,
    sim_id: str | None = None,
    task_id: str | None = None,
    trial: int | None = None,
    sim_index: int = 0,
) -> dict[str, Any]:
    if sim_id is not None or task_id is not None:
        return find_sim(doc, sim_id=sim_id, task_id=task_id, trial=trial)
    sims = doc.get("simulations") or []
    if not sims:
        raise KeyError("result file has no simulations")
    return sims[sim_index]


def private_sidecar(sim: dict[str, Any]) -> dict[str, Any]:
    """Private source witness copied from tau reward_info.

    This must never enter a public view. It deliberately preserves non-airline
    fields such as ``communicate_checks`` and ``nl_assertions``.
    """
    ri = sim.get("reward_info") or {}
    return {
        "trace_id_real": sim.get("id"),
        "task_id": str(sim.get("task_id")),
        "trial": sim.get("trial"),
        "reward": ri.get("reward"),
        "db_check": ri.get("db_check"),
        "env_assertions": ri.get("env_assertions"),
        "action_checks": ri.get("action_checks"),
        "communicate_checks": ri.get("communicate_checks"),
        "nl_assertions": ri.get("nl_assertions"),
        "reward_basis": ri.get("reward_basis"),
        "reward_breakdown": ri.get("reward_breakdown"),
        "reward_info": ri.get("info"),
        "termination_reason": sim.get("termination_reason"),
    }


def task_summary(task: dict[str, Any]) -> dict[str, Any]:
    desc = task.get("description") or {}
    criteria = task.get("evaluation_criteria") or {}
    scenario = task.get("user_scenario") or {}
    instructions = scenario.get("instructions") or {}
    return {
        "id": str(task.get("id")),
        "purpose": desc.get("purpose"),
        "ticket": task.get("ticket"),
        "user_scenario_domain": instructions.get("domain"),
        "reason_for_call": instructions.get("reason_for_call"),
        "reference_actions": _task_reference_actions(task),
        "reward_basis": criteria.get("reward_basis"),
        "env_assertions": criteria.get("env_assertions"),
        "nl_assertions": criteria.get("nl_assertions"),
        "communicate_info": criteria.get("communicate_info"),
    }


def result_info_summary(doc: dict[str, Any]) -> dict[str, Any]:
    info = doc.get("info") or {}
    agent = info.get("agent_info") or {}
    user = info.get("user_info") or {}
    env = info.get("environment_info") or {}
    return {
        "git_commit": info.get("git_commit"),
        "num_trials": info.get("num_trials"),
        "max_steps": info.get("max_steps"),
        "max_errors": info.get("max_errors"),
        "agent": {
            "implementation": agent.get("implementation"),
            "llm": agent.get("llm"),
            "llm_args": agent.get("llm_args"),
        },
        "user": {
            "implementation": user.get("implementation"),
            "llm": user.get("llm"),
            "llm_args": user.get("llm_args"),
        },
        "environment": {
            "domain_name": env.get("domain_name"),
        },
    }


def extract_episode(
    result_file: str | Path,
    *,
    sim_id: str | None = None,
    task_id: str | None = None,
    trial: int | None = None,
    sim_index: int = 0,
    domain: str | None = None,
    source_commit: str = SOURCE_COMMIT,
    extra_write_tools: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Extract one simulation into ``event_graph`` + private sidecar."""
    path = Path(result_file)
    doc = load_result_file(path)
    sim = _select_simulation(doc, sim_id=sim_id, task_id=task_id, trial=trial, sim_index=sim_index)
    task = embedded_task(doc, str(sim["task_id"]))
    resolved_domain = domain or _domain_from_doc(doc, path)
    write_tools = infer_write_tools(domain=resolved_domain, task=task, extra_write_tools=extra_write_tools)
    graph = build_event_graph(sim, domain=resolved_domain, write_tools=write_tools)
    return {
        "provenance": {
            "source_repo": SOURCE_REPO,
            "source_commit": source_commit,
            "source_data_dir": RESULTS_DIR,
            "source_file": path.name,
            "source_path": str(path),
            "result_info_git_commit": (doc.get("info") or {}).get("git_commit"),
            "sim_id": sim.get("id"),
            "task_id": str(sim.get("task_id")),
            "trial": sim.get("trial"),
            "note": "Task object read from the embedded result-file tasks array; no live simulator or /private/tmp clone used.",
        },
        "result_info": result_info_summary(doc),
        "task": task_summary(task),
        "event_graph": graph.to_json(),
        "gt_sidecar": private_sidecar(sim),
        "annotation_view": annotation_view(sim, write_tools=write_tools),
    }
