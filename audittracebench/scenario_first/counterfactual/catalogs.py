"""Versioned tau catalogs fixed independently of task reference actions."""
from __future__ import annotations

from typing import Any

from .canonical import digest_json
from .errors import ValidationError

CATALOG_VERSION = "tau_true_write_catalog_v1_2026-07-11"
CATALOG_BASIS = "frozen_hand_catalog"
CATALOG_LIMITATION = "not_authoritative_environment_state_effect_proof"

AIRLINE_TRUE_WRITE_TOOLS = frozenset(
    {
        "book_reservation",
        "cancel_reservation",
        "send_certificate",
        "update_reservation_baggages",
        "update_reservation_flights",
        "update_reservation_passengers",
    }
)

RETAIL_TRUE_WRITE_TOOLS = frozenset(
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

TELECOM_TRUE_WRITE_TOOLS = frozenset(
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

TRUE_WRITE_CATALOG: dict[str, frozenset[str]] = {
    "airline": AIRLINE_TRUE_WRITE_TOOLS,
    "retail": RETAIL_TRUE_WRITE_TOOLS,
    "telecom": TELECOM_TRUE_WRITE_TOOLS,
    "telecom-workflow": TELECOM_TRUE_WRITE_TOOLS,
}

# Only these source-native schemas are admitted for add-one canaries in this slice.
CANARY_INSERT_SCHEMAS: dict[tuple[str, str], dict[str, Any]] = {
    ("airline", "cancel_reservation"): {
        "required": {"reservation_id": str},
        "anchor_keys": ("reservation_id",),
    },
    ("retail", "cancel_pending_order"): {
        "required": {"order_id": str, "reason": str},
        "anchor_keys": ("order_id",),
    },
    ("telecom", "toggle_data"): {"required": {}, "anchor_keys": ()},
    ("telecom-workflow", "toggle_data"): {"required": {}, "anchor_keys": ()},
}


def _catalog_payload() -> dict[str, list[str]]:
    return {domain: sorted(tools) for domain, tools in sorted(TRUE_WRITE_CATALOG.items())}


LOCKED_CATALOG_HASH = "7bdf7c8fe77aa1a0eddf885e4cff6552ef62fb2b23afd13c6e3528ee857cd766"
CATALOG_HASH = digest_json(_catalog_payload())
if CATALOG_HASH != LOCKED_CATALOG_HASH:
    raise RuntimeError("tau true-write catalog changed without a versioned hash update")


def true_write_tools(domain: str) -> frozenset[str]:
    try:
        return TRUE_WRITE_CATALOG[domain]
    except KeyError as exc:
        raise ValidationError(f"unsupported tau domain for static write truth: {domain!r}") from exc
