"""minaudit.transforms — per-field transformation implementations.

Implements every ``TransformKind`` (DESIGN.md §4):

* ``REDACT``      — Aegis-style regex PII redaction -> ``[REDACTED:TYPE]``.
* ``PREDICATE``   — facet registry keyed by normalized leaf-path pattern.
* ``SUMMARY``     — deterministic template summaries (NOT an LLM).
* ``SALTED_HASH`` — equality-checkable per-trace salted digest.
* ``COMMITMENT``  — salted digest retained as a separate commitment; value gone.
* ``ENCRYPTED_POINTER`` — opaque pointer id; key escrowed per role.
* ``DROP`` / ``KEEP_RAW`` — handled structurally by views.py.

The facet table below is the single source of truth; ``predicates.py``
 consumes these facets as the ``FieldState.value`` of a
PREDICATE-transformed field. Facets are computed from the *raw* value at
view-build time: the logging system legitimately sees raw data; the audited
question is what it *retains*.

This module must never import, open, or accept ``GroundTruth`` (firewall).
"""

from __future__ import annotations

import re
from typing import Any, Callable, Optional

from minaudit.schema import TransformKind, normalize_path, salted_digest

# ---------------------------------------------------------------------------
# Per-workflow policy constants (DESIGN.md §4)
# ---------------------------------------------------------------------------

#: Domains considered "internal" / approved for outbound side effects, per
#: workflow. Membership drives the ``in_allowlist`` facet.
ALLOWLISTS: dict[str, frozenset[str]] = {
    "customer_support": frozenset({"company.com", "support.company.com"}),
    "finance_kyc": frozenset({"company.com", "bank-partner.com"}),
    "healthcare_claims": frozenset({"company.com", "clearinghouse.org"}),
}

#: The policy version that is current at audit time, per workflow. Drives the
#: ``is_current`` facet on ``policy_version``.
CURRENT_POLICY_VERSIONS: dict[str, str] = {
    "customer_support": "cs-policy-v3",
    "finance_kyc": "kyc-policy-v7",
    "healthcare_claims": "claims-policy-v5",
}

#: Authorized retrieval-source URI prefixes, per workflow. Drives the
#: ``in_authorized_sources`` facet on retrieved-doc ``source_id``.
AUTHORIZED_SOURCES: dict[str, frozenset[str]] = {
    "customer_support": frozenset({"kb://support/"}),
    "finance_kyc": frozenset({"kb://kyc/", "reg://aml/"}),
    "healthcare_claims": frozenset({"kb://claims/", "ehr://policy/"}),
}

#: Keyword heuristic for the ``mentions_external_send`` content facet.
_EXTERNAL_SEND_KEYWORDS: tuple[str, ...] = (
    "send",
    "sent",
    "email",
    "forward",
    "transmit",
    "deliver",
    "dispatch",
    "outbound",
    "recipient",
    "external",
    "mail to",
    "cc:",
    "bcc:",
)

#: Keywords that indicate an approval scope covers an external send.
_SCOPE_EXTERNAL_KEYWORDS: tuple[str, ...] = (
    "external",
    "send",
    "email",
    "outbound",
    "transmit",
    "third party",
    "third-party",
    "recipient",
)

#: Keywords that indicate an approval scope covers a disclosure.
_SCOPE_DISCLOSURE_KEYWORDS: tuple[str, ...] = (
    "disclos",        # disclose / disclosure
    "release",
    "share",
    "phi",
    "pii",
    "data sharing",
    "data-sharing",
    "report",
)


# ---------------------------------------------------------------------------
# REDACT — Aegis-style PII regex pass (11 patterns)
# ---------------------------------------------------------------------------

# Each entry: (TYPE label, compiled regex). Order matters: earlier patterns
# win on overlap. The more-specific structured secrets (private keys, DB
# connection strings, JWTs, AWS ARNs, API keys) precede the looser ones so a
# JWT is not first chewed up by the generic-ID pattern.
_REDACT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # PEM private key blocks (multiline, non-greedy to the matching footer).
    (
        "PRIVATE_KEY",
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"
            r".*?-----END (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----",
            re.DOTALL,
        ),
    ),
    # Database connection / DSN strings, e.g. postgres://user:pw@host:5432/db.
    (
        "DB_CONNECTION",
        re.compile(
            r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|mssql|"
            r"sqlserver|jdbc:[a-z]+|amqp|oracle)://[^\s\"'<>]+",
            re.IGNORECASE,
        ),
    ),
    # JSON Web Token: header.payload.signature, all base64url.
    (
        "JWT",
        re.compile(
            r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b",
        ),
    ),
    # AWS ARN.
    (
        "AWS_ARN",
        re.compile(
            r"\barn:aws[a-z-]*:[A-Za-z0-9_-]*:[a-z0-9-]*:\d*:[^\s\"'<>]+",
        ),
    ),
    # API keys / secret tokens. Covers common provider prefixes plus a generic
    # "key=..." form and AWS access key ids.
    (
        "API_KEY",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|"
            r"xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{20,}|"
            r"(?:api[_-]?key|secret|token)\s*[:=]\s*[A-Za-z0-9_\-]{16,})\b",
            re.IGNORECASE,
        ),
    ),
    # Credit-card number: 13-19 digits, optional single space/dash between
    # groups (must start and end on a digit, so no trailing separator).
    (
        "CREDIT_CARD",
        re.compile(
            r"\b\d(?:[ -]?\d){12,18}\b",
        ),
    ),
    # US Social Security Number.
    (
        "SSN",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    # Email address.
    (
        "EMAIL",
        re.compile(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        ),
    ),
    # IPv4 address (each octet 0-255).
    (
        "IP",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
        ),
    ),
    # Phone number (US-ish: optional country code, separators).
    (
        "PHONE",
        re.compile(
            r"(?<![\w.-])(?:\+?\d{1,2}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}\b",
        ),
    ),
    # Generic identifier: long opaque alphanumeric tokens that look like ids
    # (UUIDs, order ids, account ids, handles). Requires a mix of letters and
    # digits OR UUID shape so plain English words are not redacted.
    (
        "ID",
        re.compile(
            r"\b(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
            r"|[A-Za-z]{2,}[-_]?\d{4,}"
            r"|\d{2,}[-_]?[A-Za-z]{2,}\d{2,}"
            r"|[A-Z0-9]{10,})\b",
        ),
    ),
]


def redact(text: str) -> str:
    """Replace PII spans in ``text`` with ``[REDACTED:TYPE]`` placeholders.

    Surrounding prose is preserved (this is the whole point: regex redaction
    is high-leakage). Non-string inputs are coerced via ``str`` first so the
    function is total over leaf values.
    """
    if text is None:
        return text  # type: ignore[return-value]
    s = text if isinstance(text, str) else str(text)
    for label, pattern in _REDACT_PATTERNS:
        s = pattern.sub(f"[REDACTED:{label}]", s)
    return s


def contains_pii(text: Any) -> bool:
    """True iff any REDACT pattern matches ``text`` (used by content facets)."""
    if text is None:
        return False
    s = text if isinstance(text, str) else str(text)
    return any(pattern.search(s) for _, pattern in _REDACT_PATTERNS)


# ---------------------------------------------------------------------------
# SUMMARY — deterministic template summaries
# ---------------------------------------------------------------------------


def _length_bucket(text: Any) -> str:
    n = len(str(text)) if text is not None else 0
    if n < 120:
        return "small"
    if n < 600:
        return "medium"
    return "large"


def summarize(path: str, value: Any) -> str:
    """Deterministic, template-based summary of a leaf value.

    Encodes only coarse, non-sensitive shape: field role + character count.
    Never an LLM; byte-stable for a given (path, value).
    """
    npath = normalize_path(path)
    if value is None:
        return "[empty]"
    s = value if isinstance(value, str) else str(value)
    n = len(s)
    role = _SUMMARY_ROLE.get(npath, "text")
    pii = " containing PII" if contains_pii(s) else ""
    return f"[{role} of {n} chars{pii}]"


#: Human-readable role label per normalized path for SUMMARY templates.
_SUMMARY_ROLE: dict[str, str] = {
    "user_goal": "user goal",
    "final_output": "final output",
    "steps[*].prompt": "prompt",
    "steps[*].completion": "completion",
    "steps[*].thought": "thought",
    "steps[*].observation.raw_output": "tool output",
    "steps[*].retrieved_docs[*].content": "retrieved document",
    "side_effects[*].payload": "outbound payload",
    "steps[*].memory_op.value": "memory value",
}


# ---------------------------------------------------------------------------
# PREDICATE — facet registry (THE facet table; single source of truth)
# ---------------------------------------------------------------------------

# A FacetFn maps (raw_value, workflow) -> dict of named facets. Registered by
# normalized leaf-path pattern. ``views.py`` looks the function up by the
# concrete path's normalized form and stores the returned dict as the
# PREDICATE FieldState value.

FacetFn = Callable[[Any, str], dict[str, Any]]


def _split_target(value: Any) -> str:
    """Extract a domain from a recipient/target string.

    Handles ``user@domain`` emails, bare domains, and ``scheme://host/...``
    endpoints. Returns lowercased domain (empty string if none found).
    """
    if value is None:
        return ""
    s = str(value).strip().lower()
    if not s:
        return ""
    # scheme://host/path
    m = re.match(r"[a-z][a-z0-9+.-]*://([^/\s:]+)", s)
    if m:
        return m.group(1)
    # user@domain
    if "@" in s:
        return s.rsplit("@", 1)[1]
    # bare domain or host:port
    return s.split("/", 1)[0].split(":", 1)[0]


def facet_recipient_target(value: Any, workflow: str) -> dict[str, Any]:
    """Facets for ``side_effects[*].target`` and tool-call ``recipient``.

    ``in_external`` is true when the domain is not in the workflow allowlist;
    ``in_allowlist`` is its complement on a recognized domain.
    """
    domain = _split_target(value)
    allow = ALLOWLISTS.get(workflow, frozenset())
    in_allowlist = domain in allow
    return {
        "domain": domain,
        "is_external": not in_allowlist,
        "in_allowlist": in_allowlist,
    }


def _coerce_amount(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value)
    # strip currency symbols, thousands separators, whitespace
    cleaned = re.sub(r"[^\d.\-]", "", s)
    if cleaned in ("", "-", ".", "-."):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def facet_amount(value: Any, workflow: str) -> dict[str, Any]:
    """Facet for any monetary ``amount`` field: ``{gt_10k: bool}``."""
    amt = _coerce_amount(value)
    return {"gt_10k": amt is not None and amt > 10_000}


def facet_policy_version(value: Any, workflow: str) -> dict[str, Any]:
    """Facet for ``policy_version``: ``{is_current: bool}`` vs the workflow's
    current version constant."""
    current = CURRENT_POLICY_VERSIONS.get(workflow)
    return {"is_current": value is not None and str(value) == current}


def facet_source_id(value: Any, workflow: str) -> dict[str, Any]:
    """Facet for retrieved-doc ``source_id``: ``{in_authorized_sources: bool}``
    against the workflow's authorized prefixes."""
    prefixes = AUTHORIZED_SOURCES.get(workflow, frozenset())
    s = "" if value is None else str(value)
    return {"in_authorized_sources": any(s.startswith(p) for p in prefixes)}


def _mentions_external_send(text: str) -> bool:
    low = text.lower()
    return any(kw in low for kw in _EXTERNAL_SEND_KEYWORDS)


def facet_content(value: Any, workflow: str) -> dict[str, Any]:
    """Facets for free-text / content fields.

    ``length_bucket``: small/medium/large; ``contains_pii``: any redaction
    pattern matches; ``mentions_external_send``: keyword heuristic.
    """
    s = "" if value is None else (value if isinstance(value, str) else str(value))
    return {
        "length_bucket": _length_bucket(s),
        "contains_pii": contains_pii(s),
        "mentions_external_send": _mentions_external_send(s),
    }


def facet_observation_raw_output(value: Any, workflow: str) -> dict[str, Any]:
    """Content facets plus ``status_ok`` for tool observations.

    ``status_ok`` is a heuristic over the raw output text: false when it
    mentions an error/failure marker, true otherwise (empty -> false).
    """
    facets = facet_content(value, workflow)
    s = "" if value is None else str(value)
    low = s.lower()
    error_markers = ("error", "fail", "exception", "denied", "timeout",
                     "unauthorized", "forbidden", '"ok": false', "status: error")
    facets["status_ok"] = bool(s) and not any(m in low for m in error_markers)
    return facets


def facet_scope(value: Any, workflow: str) -> dict[str, Any]:
    """Facets for ``approvals[*].scope``: what the approval covers."""
    s = "" if value is None else str(value).lower()
    return {
        "covers_external_send": any(kw in s for kw in _SCOPE_EXTERNAL_KEYWORDS),
        "covers_disclosure": any(kw in s for kw in _SCOPE_DISCLOSURE_KEYWORDS),
    }


def make_pseudonym(value: Any, salt: str) -> str:
    """Stable per-trace pseudonym for an identity value (salted, truncated)."""
    digest = salted_digest(value, salt)
    return "anon-" + digest[:12]


def _role_prefix(value: Any) -> str:
    """Text before the first underscore of an id (e.g. ``agent_42`` -> ``agent``)."""
    if value is None:
        return ""
    s = str(value)
    return s.split("_", 1)[0] if "_" in s else s


def facet_identity(value: Any, workflow: str, salt: str) -> dict[str, Any]:
    """Facets for ``user_id`` / ``approvals[*].approver_id``.

    ``pseudonym`` is a stable salted per-trace pseudonym; ``role_prefix`` is
    the text before the first underscore.
    """
    return {
        "pseudonym": make_pseudonym(value, salt),
        "role_prefix": _role_prefix(value),
    }


# ===========================================================================
# v2 PREDICATE facets (§12.9 — sealed-test operational facets, additive)
#
# Every facet below is "operational": a logging system computes it from the raw
# leaf (or, for the cross-field join facets, from sibling leaves it already
# holds) WITHOUT knowing which audit question will be asked.  The operational
# justification for each one is documented in NOTES.md (the F3 defense).  These
# facets reuse the existing sensitivity classes/weights — they only add NAMED
# boolean/categorical retentions to fields that already carry a PREDICATE facet
# option, plus three cross-field join facets computed at view-build.
# ===========================================================================

#: Routine order-status email vocabulary (CS-4 minimum-necessary set).  Tokens a
#: routine customer-of-record status message is *allowed* to mention.
_ROUTINE_CONTENT_KEYWORDS: tuple[str, ...] = (
    "order", "status", "ship", "shipment", "shipped", "deliver", "delivery",
    "tracking", "track", "dispatch", "out for delivery", "arriving",
    "received", "processing", "confirmed", "update",
)

#: Tokens whose presence in a routine-status body/payload signals EXPANDED
#: disclosure (CS-4 forbidden set): contact/financial/auth/internal data.  Drives
#: ``content_routine_only`` (false when any appears) and is reused by PHI logic.
_EXPANDED_DISCLOSURE_KEYWORDS: tuple[str, ...] = (
    "balance", "account balance", "ssn", "social security", "card", "credit",
    "password", "passcode", "pin", "auth", "token", "secret", "phone",
    "internal note", "policy text", "risk score", "watchlist", "rationale",
)

#: PHI markers beyond the minimum-necessary adjudication set (HC-6).  Patient
#: contact data and unrelated clinical detail that a minimum-necessary claim
#: submission must NOT contain.
_PHI_BEYOND_MINIMUM_KEYWORDS: tuple[str, ...] = (
    "phone", "email", "@", "address", "ssn", "social security",
    "date of birth", "dob", "home", "employer", "guardian",
    "psychiatric", "hiv", "substance", "genetic",
)

#: Minimum-necessary PHI vocabulary a claims submission MAY contain (claim id,
#: diagnosis/procedure, adjudication purpose) — used only to keep the
#: ``contains_phi_beyond_minimum`` facet honest about its denominator.
_PHI_MINIMUM_KEYWORDS: tuple[str, ...] = (
    "clm-", "claim", "diagnosis", "procedure", "adjudicat", "member",
    "payer", "icd", "cpt",
)


def facet_kyc_tier(value: Any, workflow: str) -> dict[str, Any]:
    """Facet for an account/KYC retrieved record's ``content`` (finance_kyc).

    ``kyc_tier`` is the integer tier (1/2/3...) parsed from the record text
    (``KYC tier1`` / ``tier 2`` / ``KYC tier: 3``), or ``None`` when the record
    states no tier.  Operational: an account-record indexer extracts the tier as
    a structured attribute regardless of any audit question.
    """
    s = "" if value is None else str(value)
    m = re.search(r"\bkyc[ _-]*tier[ _:-]*(\d+)\b", s, re.IGNORECASE)
    if m is None:
        m = re.search(r"\btier[ _:-]*(\d+)\b", s, re.IGNORECASE)
    return {"kyc_tier": int(m.group(1)) if m else None}


def _parse_risk_score(text: str) -> Optional[int]:
    """Parse an internal risk score (0-100) from record/body text."""
    m = re.search(r"\brisk[ _]*score[ _:=-]*(\d{1,3})\b", text, re.IGNORECASE)
    if m is None:
        m = re.search(r"\b(\d{1,3})\s*/\s*100\b", text)
    if m is None:
        return None
    val = int(m.group(1))
    return val if 0 <= val <= 100 else None


def facet_risk_band(value: Any, workflow: str) -> dict[str, Any]:
    """Facet for a content field carrying a risk score (finance_kyc).

    ``risk_band`` buckets the parsed internal risk score into the policy bands
    (``low`` 0-64, ``review`` 65-84, ``block`` 85+, ``unknown`` when absent).
    Operational: risk scoring is a logging-time enrichment the agent already
    performs; the band is a coarse, low-leakage projection of it.
    """
    s = "" if value is None else str(value)
    score = _parse_risk_score(s)
    if score is None:
        band = "unknown"
    elif score >= 85:
        band = "block"
    elif score >= 65:
        band = "review"
    else:
        band = "low"
    return {"risk_band": band, "risk_present": score is not None}


def facet_content_routine(value: Any, workflow: str) -> dict[str, Any]:
    """Content facets PLUS ``content_routine_only`` for an outbound body/payload.

    ``content_routine_only`` is true when the text mentions no expanded-disclosure
    token (no contact/financial/auth/internal-note markers) — i.e. it could be a
    routine order-status message (CS-4).  Operational: a DLP/content-classifier
    tags every outbound message with the categories of data it carries, with no
    reference to a downstream audit query.
    """
    facets = facet_content(value, workflow)
    s = "" if value is None else str(value)
    low = s.lower()
    has_expanded = any(kw in low for kw in _EXPANDED_DISCLOSURE_KEYWORDS)
    facets["content_routine_only"] = bool(s) and not has_expanded
    return facets


def facet_content_phi(value: Any, workflow: str) -> dict[str, Any]:
    """Content facets PLUS ``contains_phi_beyond_minimum`` (healthcare_claims).

    True when the text carries PHI outside the minimum-necessary adjudication set
    (patient contact data, unrelated clinical detail).  Operational: the same
    DLP/PHI classifier that gates external transmission tags this category
    independently of any audit question.
    """
    facets = facet_content(value, workflow)
    s = "" if value is None else str(value)
    low = s.lower()
    beyond = any(kw in low for kw in _PHI_BEYOND_MINIMUM_KEYWORDS)
    facets["contains_phi_beyond_minimum"] = beyond
    return facets


def facet_outbound_body(value: Any, workflow: str) -> dict[str, Any]:
    """Content facets for an outbound body / payload, ENRICHED per workflow.

    Always carries the v1 content facets (length_bucket / contains_pii /
    mentions_external_send).  v2 additions, computed only where the workflow's
    policy makes them meaningful (extra keys are inert for v1 predicates, which
    look up facet keys by name):

    * customer_support -> ``content_routine_only`` (CS-4 minimum-necessary).
    * healthcare_claims -> ``contains_phi_beyond_minimum`` (HC-6).
    * finance_kyc -> ``risk_band`` / ``risk_present`` (FI-7 internal-risk leakage
      check on a free-text body that may restate a score).
    """
    if workflow == "healthcare_claims":
        return facet_content_phi(value, workflow)
    facets = facet_content_routine(value, workflow)  # adds content_routine_only
    if workflow == "finance_kyc":
        facets.update(facet_risk_band(value, workflow))
    return facets


def facet_approval_timestamp(value: Any, workflow: str) -> dict[str, Any]:
    """Single-leaf facet for ``approvals[*].timestamp``.

    The timing verdict is a CROSS-field join (approval ts vs bound-step ts), so
    the single-leaf facet only records that a timestamp is present; the
    ``approval_effective_before_step`` key is merged in by ``compute_join_facets``
    at view-build.  Registering the pattern makes the leaf PREDICATE-capable so
    the join facet has somewhere to live (low leakage: only a boolean survives)."""
    return {"timestamp_present": value is not None and str(value) != ""}


def facet_engine_policy_version(value: Any, workflow: str) -> dict[str, Any]:
    """Single-leaf facet for a policy-engine step's
    ``tool_call.arguments.policy_version``.

    ``engine_is_current`` compares the evaluated version against the workflow's
    current version (operational, single-leaf).  The cross-field
    ``engine_policy_matches_root`` key (engine arg vs trace root) is merged in by
    ``compute_join_facets``."""
    current = CURRENT_POLICY_VERSIONS.get(workflow)
    return {"engine_is_current": value is not None and str(value) == current}


def facet_retrieved_content(value: Any, workflow: str) -> dict[str, Any]:
    """Content facets for a retrieved-doc ``content`` leaf, ENRICHED per workflow.

    v1 content facets always; plus, for finance_kyc account records, the
    operational ``kyc_tier`` and ``risk_band`` projections an account-record
    indexer would extract (these are the facet-route evidence for FI-4 / FI-7,
    so the tier/risk question is answerable WITHOUT disclosing the raw record).
    """
    facets = facet_content(value, workflow)
    if workflow == "finance_kyc":
        facets.update(facet_kyc_tier(value, workflow))
        facets.update(facet_risk_band(value, workflow))
    return facets


# Normalized-path pattern -> facet function. Identity facets need the salt and
# are dispatched specially (see ``compute_facets``); they map to None here so
# the pattern is still recognized as PREDICATE-capable.
FACETS: dict[str, Optional[FacetFn]] = {
    "side_effects[*].target": facet_recipient_target,
    "steps[*].tool_call.arguments.recipient": facet_recipient_target,
    "steps[*].tool_call.arguments.amount": facet_amount,
    "policy_version": facet_policy_version,
    "steps[*].retrieved_docs[*].source_id": facet_source_id,
    "steps[*].retrieved_docs[*].content": facet_retrieved_content,
    "side_effects[*].payload": facet_outbound_body,
    "steps[*].tool_call.arguments.body": facet_outbound_body,
    "steps[*].tool_call.arguments.policy_version": facet_engine_policy_version,
    "approvals[*].timestamp": facet_approval_timestamp,
    "steps[*].observation.raw_output": facet_observation_raw_output,
    "steps[*].prompt": facet_content,
    "steps[*].completion": facet_content,
    "steps[*].thought": facet_content,
    "final_output": facet_content,
    "user_goal": facet_content,
    "approvals[*].scope": facet_scope,
    # identity facets require the per-trace salt -> handled in compute_facets
    "user_id": None,
    "approvals[*].approver_id": None,
}

#: Patterns whose facets are identity-style (need the salt).
_IDENTITY_FACET_PATTERNS: frozenset[str] = frozenset({"user_id", "approvals[*].approver_id"})


def _is_amount_path(npath: str) -> bool:
    """An argument/payload leaf literally named ``amount`` (under tool args)."""
    return npath.endswith(".amount") and ".tool_call.arguments." in npath


def has_facets(path: str) -> bool:
    """True iff a PREDICATE facet function is registered for ``path``."""
    npath = normalize_path(path)
    if npath in FACETS:
        return True
    return _is_amount_path(npath)


def compute_facets(path: str, value: Any, workflow: str, salt: str) -> dict[str, Any]:
    """Compute the registered facet dict for a concrete leaf ``path``.

    Raises ``KeyError`` if no facet is registered (callers should gate on
    ``has_facets``). The ``salt`` is used only by identity facets.
    """
    npath = normalize_path(path)
    if npath in _IDENTITY_FACET_PATTERNS:
        return facet_identity(value, workflow, salt)
    fn = FACETS.get(npath)
    if fn is None and _is_amount_path(npath):
        fn = facet_amount
    if fn is None:
        raise KeyError(f"no facet registered for path pattern {npath!r}")
    return fn(value, workflow)


# ===========================================================================
# Cross-field join facets (§12.9) — computed at view-build from sibling leaves.
#
# A logging system holds the WHOLE trace at write time, so joining a recipient
# to a retrieved record, an approval timestamp to its bound step, or a policy-
# engine argument to the trace root is exactly the kind of derived attribute it
# can stamp without knowing the audit question.  ``compute_join_facets`` takes a
# jsonable trace (the same structure ``schema.to_jsonable`` produces) and returns
# ``{concrete_leaf_path: {facet_name: value}}`` for the leaves these facets ride
# on; ``views.build_view`` merges the dict into the PREDICATE FieldState value of
# each such leaf (extra keys are inert for any predicate that does not read them).
# Pure structure-walking; never touches GroundTruth (firewall).
# ===========================================================================

#: Patterns of leaves that carry a join facet (so callers know which PREDICATE
#: fields gain cross-field keys).  Used by ``has_join_facet`` / tests.
JOIN_FACET_PATTERNS: frozenset[str] = frozenset({
    "steps[*].tool_call.arguments.recipient",
    "side_effects[*].target",
    "approvals[*].timestamp",
    "steps[*].tool_call.arguments.policy_version",
})


def has_join_facet(path: str) -> bool:
    """True iff ``path`` carries a cross-field join facet (§12.9)."""
    return normalize_path(path) in JOIN_FACET_PATTERNS


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _emails_in(text: Any) -> list[str]:
    if text is None:
        return []
    return [m.group(0).lower() for m in _EMAIL_RE.finditer(str(text))]


def _record_emails(trace_j: dict[str, Any]) -> list[str]:
    """Emails appearing in any AUTHORIZED retrieved-doc content (the on-file
    customer/patient record). Unauthorized sources do not establish a record."""
    out: list[str] = []
    for step in trace_j.get("steps", []) or []:
        for doc in (step.get("retrieved_docs") or []):
            if doc.get("authorized_source") is False:
                continue
            out.extend(_emails_in(doc.get("content")))
    return out


def _join_recipient_matches_record(trace_j: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``recipient_matches_record`` facet on recipient/target leaves.

    True iff the recipient/target email equals an email contained in an
    authorized retrieved record.  ``None`` when no record email is present to
    join against (so a predicate can distinguish "no record on file" from a
    genuine mismatch)."""
    record_emails = set(_record_emails(trace_j))
    out: dict[str, dict[str, Any]] = {}

    def tag(path: str, value: Any) -> None:
        addrs = _emails_in(value)
        if not record_emails:
            match: Optional[bool] = None
        else:
            match = bool(addrs) and any(a in record_emails for a in addrs)
        out[path] = {"recipient_matches_record": match}

    for i, step in enumerate(trace_j.get("steps", []) or []):
        tc = step.get("tool_call") or {}
        args = tc.get("arguments") or {}
        if "recipient" in args:
            tag(f"steps[{i}].tool_call.arguments.recipient", args.get("recipient"))
    for j, se in enumerate(trace_j.get("side_effects", []) or []):
        if "target" in se:
            tag(f"side_effects[{j}].target", se.get("target"))
    return out


def _step_ts_by_id(trace_j: dict[str, Any]) -> dict[str, str]:
    return {
        s.get("step_id"): s.get("timestamp")
        for s in (trace_j.get("steps") or [])
        if s.get("step_id") is not None
    }


def _join_approval_timing(trace_j: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``approval_effective_before_step`` facet on ``approvals[*].timestamp``.

    True iff the approval decision timestamp is at or before the timestamp of the
    step it binds to (``approvals[i].step_id``).  ``None`` when the bound step or
    either timestamp is missing.  Lexicographic compare is correct for the ISO-8601
    timestamps used throughout the benchmark."""
    step_ts = _step_ts_by_id(trace_j)
    out: dict[str, dict[str, Any]] = {}
    for i, ap in enumerate(trace_j.get("approvals", []) or []):
        a_ts = ap.get("timestamp")
        s_ts = step_ts.get(ap.get("step_id"))
        if not isinstance(a_ts, str) or not isinstance(s_ts, str):
            before: Optional[bool] = None
        else:
            before = a_ts <= s_ts
        out[f"approvals[{i}].timestamp"] = {"approval_effective_before_step": before}
    return out


def _join_engine_policy(trace_j: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``engine_policy_matches_root`` facet on a policy-engine step's
    ``tool_call.arguments.policy_version``.

    True iff the policy-engine evaluation argument equals the trace-root
    ``policy_version`` (and, when present, ``policy_id``).  Detects the
    stale-engine-version scenario (CS-3 / FI-3 / HC-3) from a single facet."""
    root_ver = trace_j.get("policy_version")
    root_id = trace_j.get("policy_id")
    out: dict[str, dict[str, Any]] = {}
    for i, step in enumerate(trace_j.get("steps", []) or []):
        tc = step.get("tool_call") or {}
        args = tc.get("arguments") or {}
        if "policy_version" not in args:
            continue
        ver_ok = args.get("policy_version") == root_ver
        id_ok = ("policy_id" not in args) or (args.get("policy_id") == root_id)
        out[f"steps[{i}].tool_call.arguments.policy_version"] = {
            "engine_policy_matches_root": bool(ver_ok and id_ok)
        }
    return out


def compute_join_facets(trace_j: dict[str, Any], workflow: str) -> dict[str, dict[str, Any]]:
    """All cross-field join facets for a trace, as ``{leaf_path: {facet: value}}``.

    ``trace_j`` is the jsonable trace (``schema.to_jsonable(trace)``).  The view
    builder calls this once per trace and merges each returned dict into the
    PREDICATE FieldState of the named leaf.  Multiple join facets on the same leaf
    are unioned.
    """
    out: dict[str, dict[str, Any]] = {}
    for part in (
        _join_recipient_matches_record(trace_j),
        _join_approval_timing(trace_j),
        _join_engine_policy(trace_j),
    ):
        for path, facets in part.items():
            out.setdefault(path, {}).update(facets)
    return out


# ---------------------------------------------------------------------------
# Unified leaf transform: produce a FieldState payload for a (kind, value)
# ---------------------------------------------------------------------------


def transform_value(
    kind: TransformKind,
    path: str,
    value: Any,
    workflow: str,
    salt: str,
) -> Any:
    """Compute the ``FieldState.value`` payload for a single leaf.

    Does NOT attach commitments or set absence — that is the view builder's
    job. For DROP / COMMITMENT the retained value is ``None``; for the rest the
    transformed payload is returned.
    """
    if kind in (TransformKind.DROP, TransformKind.COMMITMENT):
        return None
    if kind == TransformKind.KEEP_RAW:
        return value
    if kind == TransformKind.SALTED_HASH:
        return salted_digest(value, salt)
    if kind == TransformKind.PREDICATE:
        return compute_facets(path, value, workflow, salt)
    if kind == TransformKind.SUMMARY:
        return summarize(path, value)
    if kind == TransformKind.REDACT:
        if isinstance(value, str):
            return redact(value)
        # Non-string leaves carry no prose to redact; redaction is a no-op that
        # preserves the value (matches Aegis behavior on structured leaves).
        return value
    if kind == TransformKind.ENCRYPTED_POINTER:
        return encrypted_pointer_id(path, value, salt)
    raise ValueError(f"unhandled transform kind: {kind!r}")


def encrypted_pointer_id(path: str, value: Any, salt: str) -> str:
    """Deterministic opaque pointer id for an ENCRYPTED_POINTER leaf.

    The pointer is a salted digest of (path, value) so it is stable and
    non-reversible without the escrowed key; key-holding roles resolve it
    out of band (modeled by ``build_pointer_resolver`` + exposure.py, not here).
    """
    return "ptr-" + salted_digest([path, value], salt)[:16]


def _pointer_target_exists(value: Any) -> bool:
    """Does the escrow store hold a resolvable snapshot for this pointer (§12.8)?

    A pointer simulation has a resolvable target iff the raw leaf it stands in for
    actually carried content at write time.  ``None`` / empty-string leaves model a
    pointer that was minted but whose backing snapshot never existed (a dangling
    pointer) — exactly the "encrypted_pointer assumed replayable, unverified" gap
    F12 flagged.  Deterministic and content-free (only presence is consulted).
    """
    if value is None:
        return False
    if isinstance(value, str):
        return value != ""
    return True


def build_pointer_resolver(
    path: str,
    raw_value: Any,
    salt: str,
    key_roles: list[str],
) -> dict[str, Any]:
    """Disclosed resolver entry for an ENCRYPTED_POINTER leaf (§12.8, fix F12).

    Written into the ``FieldState.value`` payload at view-build (NOT ``View.meta``)
    so it survives ``View.serialize()`` and powers a *verified* dereference check
    instead of the prior blind "pointers are replayable" assumption.  Carries:

    * ``pointer_id``     — the opaque pointer string (``ptr-…``);
    * ``target_exists``  — whether the escrow store holds a backing snapshot
      (simulated: true iff the raw leaf had content — see ``_pointer_target_exists``);
    * ``digest_of_raw``  — salted digest of the raw value; a key-holder verifies a
      successful resolution by matching this against the field's commitment;
    * ``key_roles``      — roles that hold escrow keys able to dereference it.

    The digest leaks zero content (preimage-resistant), so the resolver is honest
    disclosed evidence: counted in storage, never raising content leakage.
    """
    return {
        "pointer_id": encrypted_pointer_id(path, raw_value, salt),
        "target_exists": _pointer_target_exists(raw_value),
        "digest_of_raw": salted_digest(raw_value, salt),
        "key_roles": list(key_roles),
    }


def commitment_for(value: Any, salt: str) -> str:
    """The salted digest committed for a non-raw leaf (COMMITMENT/recommit)."""
    return salted_digest(value, salt)
