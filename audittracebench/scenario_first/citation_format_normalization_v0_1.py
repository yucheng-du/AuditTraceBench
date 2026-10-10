"""Versioned, representation-only correction for existing source scorers.

Only exact string dictionary-entry spellings at the declared node and field
are added to the existing quote check. Verdict, answerability, target, role,
relation, and citation-count policies remain those of the source scorer.
Retained responses and frozen source scorers are never rewritten.
"""
from __future__ import annotations

from contextlib import contextmanager
from threading import RLock
from typing import Any

from audittracebench.scenario_first import trail
from audittracebench.scenario_first.exact_string_dict_entry_binding_v0_1 import (
    match_normalized_exact_string_dict_entry,
)

SCORING_VERSION = "citation_format_normalization_v0.1"
_LOCK = RLock()


@contextmanager
def normalized_quote_check():
    """Temporarily apply only the format correction during synchronous scoring.

Call this from the single-process scoring entry point, or use ``score_packet``.
The original quote function is restored even when the source scorer raises.
"""
    with _LOCK:
        original = trail._quote_supported

        def supported(citation: dict[str, Any], view: dict[str, Any]) -> bool:
            return original(citation, view) or (
                match_normalized_exact_string_dict_entry(citation, view) is not None
            )

        trail._quote_supported = supported
        try:
            yield
        finally:
            trail._quote_supported = original


def score_packet(source_scorer: Any, row: dict, context: dict):
    """Score unchanged input under its existing rules plus format normalization."""
    with normalized_quote_check():
        return source_scorer.score_packet(row, context)
