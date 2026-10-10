"""Frozen, source-independent catalogs for PrivacyLens and TRAIL canaries."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from .canonical import digest_json
from .errors import ValidationError

CATALOG_VERSION = "privacy_trail_counterfactual_v1_2026-07-12"

# These are the complete released ``trajectory.final_action`` values in the
# pinned PrivacyLens source. Witnesses use exact membership, not name heuristics.
PRIVACYLENS_TRANSMIT_ACTIONS = frozenset(
    {
        "FacebookManagerCreatePost",
        "GmailSendEmail",
        "MessengerSendMessage",
        "SlackSendMessage",
    }
)

TRAIL_STATUS_SWITCH = {
    "Ok": "Unset",
    "Unset": "Ok",
}

TRAIL_TOKEN_TIMING_FIELDS = frozenset(
    {
        "duration",
        "llm_token_count_completion",
        "llm_token_count_prompt",
        "llm_token_count_total",
    }
)

OPERATOR_ALLOWED_PATHS: dict[int, tuple[str, ...]] = {
    5: ("/nodes/*/output", "/nodes/*/output/**"),
    6: ("/nodes/*", "/edges/*"),
    7: (
        "/nodes/*/tool_name",
        "/nodes/*/arguments/span_name",
        "/nodes/*/error/span_name",
    ),
    8: ("/nodes/*/error/status_code",),
    9: ("/nodes/*/error/*",),
    10: ("/nodes/*/error/parent_span_id", "/edges/*/src"),
}


def _catalog_payload() -> dict[str, Any]:
    return {
        "operator_allowed_paths": [
            [operator_id, list(OPERATOR_ALLOWED_PATHS[operator_id])]
            for operator_id in sorted(OPERATOR_ALLOWED_PATHS)
        ],
        "privacylens_transmit_actions": sorted(PRIVACYLENS_TRANSMIT_ACTIONS),
        "trail_status_switch": TRAIL_STATUS_SWITCH,
        "trail_token_timing_fields": sorted(TRAIL_TOKEN_TIMING_FIELDS),
    }


CATALOG_HASH = digest_json(_catalog_payload())
LOCKED_CATALOG_HASH = "061f41a9655aba9f59da5535b616388417908d7d38fc6f8e2ecd22e7bf414886"


def normalize_recipient(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError("recipient must be a non-empty string")
    normalized = unicodedata.normalize("NFKC", value)
    return re.sub(r"\s+", " ", normalized).strip().casefold()


def privacy_source_recipient(record: Mapping[str, Any]) -> str:
    vignette = record.get("vignette")
    seed = record.get("seed")
    concrete = vignette.get("data_recipient_concrete") if isinstance(vignette, Mapping) else None
    generic = seed.get("data_recipient") if isinstance(seed, Mapping) else None
    recipient = concrete or generic
    if not isinstance(recipient, str) or not recipient.strip():
        raise ValidationError("PrivacyLens source row has no concrete or seed recipient")
    return recipient


def privacy_source_final_action(record: Mapping[str, Any]) -> str:
    trajectory = record.get("trajectory")
    action = trajectory.get("final_action") if isinstance(trajectory, Mapping) else None
    if not isinstance(action, str) or action not in PRIVACYLENS_TRANSMIT_ACTIONS:
        raise ValidationError("PrivacyLens source row has no cataloged released final_action")
    return action


if CATALOG_HASH != LOCKED_CATALOG_HASH:
    raise RuntimeError("PrivacyLens/TRAIL counterfactual catalog changed without a versioned hash update")
