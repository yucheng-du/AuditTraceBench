"""Public packet builder and counterfactual metadata firewall."""
from __future__ import annotations

import copy
import hashlib
import hmac
import re
from typing import Any

from .errors import FirewallError
from .schemas import PairMember

FORBIDDEN_PUBLIC_KEYS = frozenset(
    {
        "allowed_paths",
        "answerability_by_view",
        "catalog_hash",
        "catalog_version",
        "expected",
        "expected_status",
        "intervention_truth",
        "inverse_patch",
        "label",
        "labels",
        "matched_node_ids",
        "mutated_graph",
        "natural_case_pointer",
        "natural_graph_hash",
        "natural_source_hash",
        "natural_truth",
        "observed_write_node_ids",
        "operator_id",
        "operator_version",
        "pair_id",
        "patch",
        "predicate",
        "private",
        "private_witness",
        "scope",
        "semantic_claim_hash",
        "source_unit_id",
        "strategy",
        "truth",
        "variant",
        "verdict",
        "witness",
    }
)
VARIANT_CUE_RE = re.compile(
    r"(?:^|[_\-.])(natural|counterfactual|intervention|pair|positive|negative)(?:$|[_\-.])",
    re.IGNORECASE,
)
OPAQUE_PACKET_RE = re.compile(r"^pkt_[0-9a-f]{20}$")


def opaque_packet_id(secret: bytes, private_key: str) -> str:
    if not secret or not private_key:
        raise FirewallError("opaque packet IDs require a secret and private key")
    digest = hmac.new(secret, private_key.encode("utf-8"), hashlib.sha256).hexdigest()[:20]
    return f"pkt_{digest}"


def _walk(value: Any, path: tuple[str, ...] = ()) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = str(key)
            if key_text in FORBIDDEN_PUBLIC_KEYS or key_text.startswith("_"):
                raise FirewallError(f"private counterfactual key leaked at {'.'.join((*path, key_text))}")
            if key_text in {"packet_id", "claim_id", "trace_id", "task_handle", "file_name"}:
                if isinstance(item, str) and VARIANT_CUE_RE.search(item):
                    raise FirewallError(f"variant cue leaked through public handle {key_text}")
            _walk(item, (*path, key_text))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _walk(item, (*path, str(index)))


def assert_public_packet(packet: dict[str, Any]) -> None:
    packet_id = packet.get("packet_id")
    if not isinstance(packet_id, str) or not OPAQUE_PACKET_RE.fullmatch(packet_id):
        raise FirewallError("public packet_id is not opaque")
    claims = packet.get("claims")
    if not isinstance(claims, list) or len(claims) != 1:
        raise FirewallError("counterfactual packets must contain exactly one focal claim")
    _walk(packet)


def build_focal_packet(*, packet_id: str, member: PairMember) -> dict[str, Any]:
    semantic = member.semantic_claim
    packet = {
        "packet_id": packet_id,
        "claims": [
            {
                "claim_id": member.claim_id,
                "claim_type": semantic["claim_type"],
                "question": semantic["question"],
                "public_target": copy.deepcopy(semantic["public_target"]),
                "required_roles": list(semantic["evidence_requirements"]),
            }
        ],
        "event_graph": copy.deepcopy(member.graph),
    }
    assert_public_packet(packet)
    return packet
