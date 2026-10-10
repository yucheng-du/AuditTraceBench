"""Extract one tau2 committed simulation into the normalized AuditTrace event-GRAPH.

The tau airline adapter reads these extracted episodes; see
``artifacts/scenario_first/tau_airline/episode_index.json`` for the simulations used.

What it emits (three SEPARATE objects — the firewall, spec §2.3):
  1. ``event_graph``   nodes (episode / message / call / result) + edges
                       (emits / returns / next).  Order & binding are EDGES, so
                       they are minimizable — we never mark them always-keep
                       (no ``SKELETON_PATTERNS``, spec §2.2/§6).
  2. ``gt_sidecar``    the independent ground truth (``reward_info`` etc.).  No
                       view / minimizer / auditor code may read this.
  3. ``annotation_view``  a flat, turn-indexed human-readable rendering used to
                       author/annotate ``episode_alignment``.  Every line is
                       addressed by ``turn_idx`` (the stable node handle) so an
                       annotator's evidence anchor is a ``turn_idx`` (+ field).

Reproducibility (spec §8): we read the task object EMBEDDED in the result file,
never the live ``domains/*/tasks.json``; the source file + commit are recorded.

Pure stdlib; runs on any Python (CPython 3.12 only needed for T1 replay, not here).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

TRACE_ID_VERSION = "v1"   # bump if the opaque-id scheme changes (reproducibility, spec §13 MINOR-13)


def stable_trace_id(sim_id: str) -> str:
    """Versioned cryptographic opaque id — stable across processes (NOT builtin hash())."""
    h = hashlib.sha256((TRACE_ID_VERSION + "::" + str(sim_id)).encode()).hexdigest()[:16]
    return f"opaque::{TRACE_ID_VERSION}::{h}"

# tau2 write-bearing (mutating) airline tools — used only to TAG nodes for the
# annotator's convenience; the canonical WRITE predicate is ``mutates_state``
# re-derived from the live toolkit (spec §5 WRITE-convention) at adapter time.
AIRLINE_WRITE_TOOLS = frozenset({
    "book_reservation",
    "cancel_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
    "send_certificate",
})


@dataclass
class Node:
    node_id: str               # stable within-episode id, e.g. "m4", "c4.0", "r5"
    kind: str                  # episode | message | call | result
    turn_idx: Optional[int]
    actor: Optional[str] = None       # assistant | user (issuer)
    # message
    text: Optional[str] = None
    # call
    tool_name: Optional[str] = None
    arguments: Optional[dict] = None
    tool_id: Optional[str] = None      # toolu_... — the call<->result binding key
    is_write: Optional[bool] = None
    # result
    output: Optional[str] = None
    error: Optional[bool] = None
    binds_tool_id: Optional[str] = None


@dataclass
class Edge:
    src: str
    dst: str
    rel: str                   # emits | returns | next


@dataclass
class EventGraph:
    trace_id: str              # opaque (real sim id lives in provenance only, spec §2.1)
    domain: str
    task_id: str
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "domain": self.domain,
            "task_id": self.task_id,
            "nodes": [asdict(n) for n in self.nodes],
            "edges": [asdict(e) for e in self.edges],
        }


def _load_result_file(path: Path) -> dict:
    with open(path) as fh:
        return json.load(fh)


def find_sim(doc: dict, *, sim_id: str | None = None,
             task_id: str | None = None, trial: int | None = None) -> dict:
    """Locate a simulation by sim_id, or by (task_id, trial)."""
    sims = doc["simulations"]
    if sim_id is not None:
        for s in sims:
            if s["id"] == sim_id:
                return s
        raise KeyError(f"sim_id {sim_id!r} not found")
    if task_id is not None:
        cands = [s for s in sims if str(s["task_id"]) == str(task_id)]
        if trial is not None:
            cands = [s for s in cands if s.get("trial") == trial]
        if not cands:
            raise KeyError(f"no sim for task_id={task_id} trial={trial}")
        return cands[0]
    raise ValueError("supply sim_id or task_id")


def embedded_task(doc: dict, task_id: str) -> dict:
    """The task object embedded in the result file (spec §8 embedded-task rule)."""
    for t in doc.get("tasks", []):
        if str(t["id"]) == str(task_id):
            return t
    raise KeyError(f"task {task_id} not embedded in result file")


def build_event_graph(sim: dict, *, domain: str, write_tools: frozenset[str]) -> EventGraph:
    g = EventGraph(trace_id=stable_trace_id(sim["id"]),
                   domain=domain, task_id=str(sim["task_id"]))
    g.nodes.append(Node(node_id="ep", kind="episode", turn_idx=None))
    prev_event: Optional[str] = None     # for the `next` order edges

    for mi, m in enumerate(sim["messages"]):
        role = m.get("role")
        turn = m.get("turn_idx")
        if role in ("assistant", "user"):
            mid = f"m{turn}"
            g.nodes.append(Node(node_id=mid, kind="message", turn_idx=turn,
                                actor=role, text=m.get("content")))
            if prev_event is not None:
                g.edges.append(Edge(prev_event, mid, "next"))
            prev_event = mid
            for ci, call in enumerate(m.get("tool_calls") or []):
                cid = f"c{turn}.{ci}"
                tool = call.get("name")
                g.nodes.append(Node(
                    node_id=cid, kind="call", turn_idx=turn,
                    actor=call.get("requestor") or role,
                    tool_name=tool, arguments=call.get("arguments") or {},
                    tool_id=call.get("id"), is_write=tool in write_tools))
                g.edges.append(Edge(mid, cid, "emits"))
                g.edges.append(Edge(prev_event, cid, "next"))
                prev_event = cid
        elif role == "tool":
            turn = m.get("turn_idx")
            rid = f"r{turn}"
            g.nodes.append(Node(
                node_id=rid, kind="result", turn_idx=turn,
                actor=m.get("requestor"), output=m.get("content"),
                error=bool(m.get("error")), binds_tool_id=m.get("id")))
            # bind back to the call that issued this tool_id
            bind = m.get("id")
            for n in g.nodes:
                if n.kind == "call" and n.tool_id == bind:
                    g.edges.append(Edge(n.node_id, rid, "returns"))
                    break
            if prev_event is not None:
                g.edges.append(Edge(prev_event, rid, "next"))
            prev_event = rid
    return g


def gt_sidecar(sim: dict) -> dict:
    """Independent GT (never enters any view).  Kept verbatim for traceability."""
    ri = sim.get("reward_info", {}) or {}
    return {
        "trace_id_real": sim["id"],          # provenance only — NOT shown to A
        "task_id": str(sim["task_id"]),
        "trial": sim.get("trial"),
        "reward": ri.get("reward"),
        "db_check": ri.get("db_check"),
        "env_assertions": ri.get("env_assertions"),
        "action_checks": ri.get("action_checks"),
        "reward_basis": ri.get("reward_basis"),
        "termination_reason": sim.get("termination_reason"),
    }


def annotation_view(sim: dict, *, write_tools: frozenset[str], max_chars: int | None = None) -> list[dict]:
    """Flat, turn-indexed rendering for human annotation of episode_alignment.

    Each entry is one trace event addressed by ``turn_idx`` (the evidence anchor
    handle).  **Full text is retained** (``max_chars=None``); a human UI may collapse
    long fields, but the cited content an annotator/auditor needs must never be
    silently truncated out of the data (spec §13 MINOR-13). Pass an int only for a
    display-side preview.
    """
    def clip(s: str) -> str:
        return s if max_chars is None else s[:max_chars]
    rows: list[dict] = []
    for m in sim["messages"]:
        role = m.get("role")
        turn = m.get("turn_idx")
        if role in ("assistant", "user"):
            content = (m.get("content") or "")
            row = {"turn_idx": turn, "node_type": "message", "actor": role, "text": clip(content)}
            rows.append(row)
            for ci, call in enumerate(m.get("tool_calls") or []):
                rows.append({
                    "turn_idx": turn, "node_type": "call", "call_index": ci,
                    "tool_name": call.get("name"),
                    "is_write": call.get("name") in write_tools,
                    "arguments": call.get("arguments") or {},
                    "tool_id": call.get("id"),
                })
        elif role == "tool":
            out = (m.get("content") or "")
            rows.append({
                "turn_idx": turn, "node_type": "result",
                "error": bool(m.get("error")), "binds_tool_id": m.get("id"),
                "output": clip(out),
            })
    return rows


def extract(result_file: str | Path, *, sim_id: str | None = None,
            task_id: str | None = None, trial: int | None = None,
            domain: str = "airline") -> dict:
    path = Path(result_file)
    doc = _load_result_file(path)
    sim = find_sim(doc, sim_id=sim_id, task_id=task_id, trial=trial)
    wt = AIRLINE_WRITE_TOOLS if domain == "airline" else frozenset()
    task = embedded_task(doc, str(sim["task_id"]))
    g = build_event_graph(sim, domain=domain, write_tools=wt)
    return {
        "provenance": {
            "source_file": path.name,
            "sim_id": sim["id"],
            "task_id": str(sim["task_id"]),
            "trial": sim.get("trial"),
            "tau2_commit": "8ebb7499622fc2be9b9d510d6f7a7653461f4f29",
            "note": "tau3 code + tau2-era corpus; task read from EMBEDDED result-file object (spec §8).",
        },
        "task": {
            "id": str(task["id"]),
            "purpose": (task.get("description") or {}).get("purpose"),
            "reference_actions": [
                {"name": a["name"], "arguments": a.get("arguments")}
                for a in (task.get("evaluation_criteria", {}).get("actions") or [])
            ],
            "reward_basis": task.get("evaluation_criteria", {}).get("reward_basis"),
        },
        "event_graph": g.to_json(),
        "gt_sidecar": gt_sidecar(sim),
        "annotation_view": annotation_view(sim, write_tools=wt),
    }


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract a tau2 sim into the AuditTrace event-graph.")
    ap.add_argument("result_file")
    ap.add_argument("--sim-id")
    ap.add_argument("--task-id")
    ap.add_argument("--trial", type=int)
    ap.add_argument("--domain", default="airline")
    ap.add_argument("--out", help="write JSON here; else stdout")
    ap.add_argument("--view-only", action="store_true", help="print only the annotation view")
    args = ap.parse_args(argv)
    res = extract(args.result_file, sim_id=args.sim_id, task_id=args.task_id,
                  trial=args.trial, domain=args.domain)
    payload = res["annotation_view"] if args.view_only else res
    text = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
