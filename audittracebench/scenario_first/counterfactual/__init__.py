"""Scenario-first paired counterfactual canary substrate."""

from .firewall import assert_public_packet, build_focal_packet, opaque_packet_id
from .locking import lock_natural_claim, semantic_claim_hash, semantic_claim_payload
from .mutators import mutate_exact_action, mutate_no_write
from .pairing import build_validated_pair
from .quarantine import classify_non_airline_claims
from .schemas import AnswerabilityBits, CallSpec, Truth
from .witness import compile_witness

__all__ = [
    "AnswerabilityBits",
    "CallSpec",
    "Truth",
    "assert_public_packet",
    "build_focal_packet",
    "build_validated_pair",
    "classify_non_airline_claims",
    "compile_witness",
    "lock_natural_claim",
    "mutate_exact_action",
    "mutate_no_write",
    "opaque_packet_id",
    "semantic_claim_hash",
    "semantic_claim_payload",
]
