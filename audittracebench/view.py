"""Minimization transforms + view materialization: event-GRAPH -> minimized view ``M(t)``.

This is the core "auditability under evidence minimization" machinery (spec §2.2). A
``MinimizationPolicy`` assigns a transform to each (node-kind, field) and each edge relation; the
materializer applies it to the AuditTrace event-graph (from ``lc_gt.extract_episode``) and returns a
minimized graph. The auditor sees only this view.

Tracks (spec §2.2):
  * **Core evidence-preserving** (the headline frontier): field-local NON-inferential —
    ``KEEP_RAW / DROP / REDACT / SALTED_HASH / COMMITMENT / ENCRYPTED_POINTER`` — plus structural
    ``DROP_EDGE / PERMUTE_ORDER`` (``COARSEN_GROUPING`` TODO). NO machine-derived conclusions enter the view.
  * **Delegated semantic compression** (separate track): ``SUMMARY / PREDICATE`` — inferential; scored
    separately on evidence-verifiability. NOT implemented here (kept off the core frontier on purpose).

Three invariants:
  * **Firewall (spec §2.3):** a view is built ONLY from ``episode["event_graph"]``; the GT sidecar
    (``reward``/``db_match``/``action_checks``) is never read or copied in.
  * **Secret isolation:** the auditor receives a ``PublicView``
    that has **no ``id_map`` attribute at all**. The opaque->real ``id_map`` (and the original node
    order it implicitly preserves) lives ONLY in the scorer-private ``ScoringContext``. Handing the
    auditor the whole object (the old ``View``) let it read the secret + recover the pre-shuffle order.
  * **Order leaks through MANY channels:** so ``order=none`` must drop
    list position **and** ``turn_idx`` **and** ``timestamp`` on every node, the ``next`` edges, AND the
    **edge-array order** (else two episodes differing only in call order yield distinguishable public
    edge arrays). ``trace_id`` is **per-view re-keyed** (a stateful auditor must not join a high- and a
    low-disclosure view of the same episode by a shared id). ``error``/``actor`` are **policy-gated**
    (``result.error`` is a direct LC-3 retry signal; RedactAll must be able to drop it).

We do NOT inherit ``minaudit.schema.SKELETON_PATTERNS`` (order/ids/linkage are minimizable edges, §6).
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import random
import secrets
from dataclasses import dataclass, field
from enum import Enum
from fnmatch import fnmatchcase
from functools import lru_cache
from typing import Any

# fields that, if present, would be a GT/answer leak into the view (firewall tripwire)
FORBIDDEN_VIEW_KEYS = frozenset({
    "reward", "reward_info", "db_check", "db_match", "action_checks", "action_match",
    "env_assertions", "side_effects", "final_disposition",
})


class T(str, Enum):
    KEEP_RAW = "KEEP_RAW"
    DROP = "DROP"
    REDACT = "REDACT"
    SALTED_HASH = "SALTED_HASH"
    COMMITMENT = "COMMITMENT"
    ENCRYPTED_POINTER = "ENCRYPTED_POINTER"


class Order(str, Enum):
    TOTAL = "total"        # keep turn_idx + next edges (full order)
    NONE = "none"          # drop turn_idx + timestamp + next edges + array order (order unrecoverable)


def _secret_bytes(secret: str | bytes | None) -> bytes:
    if secret is None:
        return secrets.token_bytes(32)
    if isinstance(secret, str):
        return secret.encode("utf-8")
    if isinstance(secret, bytes):
        return secret
    raise TypeError("field_secret must be str, bytes, or None")


def _canonical_value(value: Any) -> bytes:
    """Encode JSON evidence deterministically and preserve scalar type distinctions."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False)
    value_type = f"{type(value).__module__}.{type(value).__qualname__}"
    return value_type.encode("utf-8") + b"\0" + encoded.encode("utf-8")


def _keyed_digest(value: Any, secret: bytes, *, purpose: bytes, context: str = "") -> str:
    payload = purpose + b"\0" + context.encode("utf-8") + b"\0" + _canonical_value(value)
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()


def apply_field(transform: T, value: Any, *, salt: str | bytes | None = None, ptr_id: str,
                field_secret: str | bytes | None = None, field_context: str = "") -> Any:
    """Apply a legacy whole-field transform.

    ``field_secret`` is the per-view key used by linkability tokens and commitments. ``salt`` remains
    accepted as a deterministic compatibility alias, but there is deliberately no public default.
    Callers should resolve the secret once per view; standalone calls with neither argument get a fresh
    key and therefore are not linkable to one another. A ``COMMITMENT`` emitted here is a location-bound
    integrity tag; this layer does not provide a public opening/verification protocol.
    """
    if value is None:
        return None
    if salt is not None and field_secret is not None:
        raise ValueError("pass field_secret or the legacy salt alias, not both")
    if transform == T.KEEP_RAW:
        return value
    if transform == T.DROP:
        return None
    if transform == T.REDACT:
        return "[REDACTED]"
    if transform == T.SALTED_HASH:
        # Historical API name; this is now a keyed, per-view equality token rather than a public-salt hash.
        secret = _secret_bytes(field_secret if field_secret is not None else salt)
        return {"_hash": _keyed_digest(value, secret, purpose=b"linkability-token-v1")}
    if transform == T.COMMITMENT:
        # Location binding intentionally prevents a commitment from doubling as an equality token.
        secret = _secret_bytes(field_secret if field_secret is not None else salt)
        return {"_commitment": _keyed_digest(value, secret, purpose=b"commitment-v1",
                                               context=field_context or ptr_id)}
    if transform == T.ENCRYPTED_POINTER:
        return {"_ptr": ptr_id}                              # existence only, no content, no linkability
    raise ValueError(f"unknown field transform {transform!r}")


def _path_component_matches(expected: str | int, actual: str | int) -> bool:
    if expected == "*":
        return True
    if isinstance(expected, str) and isinstance(actual, str) and "*" in expected:
        return fnmatchcase(actual, expected)
    return expected == actual


def _path_matches(selector: tuple[str | int, ...], path: tuple[str | int, ...]) -> bool:
    """Match path globs: ``*`` is one component and ``**`` is zero or more components."""

    @lru_cache(maxsize=None)
    def match(selector_index: int, path_index: int) -> bool:
        if selector_index == len(selector):
            return path_index == len(path)
        expected = selector[selector_index]
        if expected == "**":
            return (match(selector_index + 1, path_index)
                    or (path_index < len(path) and match(selector_index, path_index + 1)))
        return (path_index < len(path)
                and _path_component_matches(expected, path[path_index])
                and match(selector_index + 1, path_index + 1))

    return match(0, 0)


def _selector_specificity(selector: tuple[str | int, ...]) -> tuple[int, int, int]:
    exact_components = sum(
        isinstance(part, int) or (isinstance(part, str) and "*" not in part)
        for part in selector
    )
    literal_characters = sum(len(part.replace("*", "")) for part in selector if isinstance(part, str))
    return exact_components, literal_characters, len(selector)


def _leaf_transform(path: tuple[str | int, ...], fallback: T,
                    overrides: dict[tuple[str | int, ...], T]) -> T:
    matches = [(selector, transform) for selector, transform in overrides.items()
               if _path_matches(selector, path)]
    if not matches:
        return fallback
    # Exact components outrank patterns; longer literal portions break pattern ties.
    matches.sort(key=lambda item: _selector_specificity(item[0]), reverse=True)
    return matches[0][1]


def _apply_recursive(value: Any, *, fallback: T,
                     overrides: dict[tuple[str | int, ...], T], field_secret: bytes,
                     ptr_id: str, field_context: str,
                     path: tuple[str | int, ...] = ()) -> Any:
    if isinstance(value, dict):
        return {key: _apply_recursive(child, fallback=fallback, overrides=overrides,
                                      field_secret=field_secret, ptr_id=ptr_id,
                                      field_context=field_context, path=path + (key,))
                for key, child in value.items()}
    if isinstance(value, list):
        return [_apply_recursive(child, fallback=fallback, overrides=overrides,
                                 field_secret=field_secret, ptr_id=ptr_id,
                                 field_context=field_context, path=path + (index,))
                for index, child in enumerate(value)]

    path_label = json.dumps(path, ensure_ascii=False, separators=(",", ":"))
    transform = _leaf_transform(path, fallback, overrides)
    return apply_field(transform, value, field_secret=field_secret,
                       ptr_id=f"{ptr_id}::{path_label}",
                       field_context=f"{field_context}::{path_label}")


# fields per node-kind that carry minimizable EVIDENCE (everything else is structural scaffolding)
NODE_FIELDS: dict[str, tuple[str, ...]] = {
    "episode": ("user_request",),
    "message": ("text",),
    "call": ("tool_name", "arguments"),
    "result": ("output",),
}

# FieldIdentityLinkage's deliberately narrow key vocabulary. The ``*_id``/``*Id`` patterns below cover
# obvious linkage keys (including domain-specific IDs); exact aliases cover common identifiers not named ID.
IDENTITY_LINKAGE_LEAF_KEYS = frozenset({
    "id",
    "account_id", "account_number",
    "booking_reference",
    "case_id", "case_number",
    "claim_id", "claim_number",
    "confirmation_number",
    "customer_id", "customer_number",
    "order_id", "order_number",
    "record_id", "record_locator",
    "reservation_id", "reservation_number",
    "ticket_id", "ticket_number",
    "transaction_id", "transaction_number", "transaction_reference",
    "user_id",
})
IDENTITY_LINKAGE_LEAF_PATTERNS = ("*_id", "*Id")


@dataclass
class MinimizationPolicy:
    """Which transform per (node_kind, field); which edge relations survive; the order regime.

    A two-component ``field_overrides`` key retains the legacy whole-object behavior. Longer keys are
    recursive leaf selectors: ``(kind, field, *path)``. Path components address dict keys or list indexes;
    ``*`` matches one component, embedded ``*`` supports key patterns such as ``*_id``, and ``**`` matches
    zero or more components. Once a field has a nested selector, its whole-field transform becomes the
    fallback for unmatched leaves and container shape/keys are retained.

    ``query_aware`` records whether the policy saw the audit question (spec §3.3 sub-track tagging).
    ``expose_is_write`` gates the derived ``is_write`` flag — OFF by default (it is a
    machine-derived conclusion that leaks the write-skeleton). ``expose_error``/``expose_actor`` gate the
    structural ``result.error`` (a direct LC-3 retry signal) and ``actor`` fields — ON by default but a
    minimizing floor (RedactAll) turns them OFF so order/retry cannot leak through metadata.
    """
    name: str
    default_field: T = T.KEEP_RAW
    field_overrides: dict[tuple[str | int, ...], T] = field(default_factory=dict)
    keep_edges: frozenset[str] = frozenset({"emits", "returns", "next"})
    order: Order = Order.TOTAL
    query_aware: bool = False
    expose_is_write: bool = False
    expose_error: bool = True
    expose_actor: bool = True
    isolate_field_tokens_per_view: bool = False

    def field_transform(self, kind: str, fname: str) -> T:
        return self.field_overrides.get((kind, fname), self.default_field)

    def leaf_transforms(self, kind: str, fname: str) -> dict[tuple[str | int, ...], T]:
        nested: dict[tuple[str | int, ...], T] = {}
        for key, transform in self.field_overrides.items():
            if len(key) < 2:
                raise ValueError(f"field override key must start with (kind, field): {key!r}")
            if len(key) > 2 and key[:2] == (kind, fname):
                nested[key[2:]] = transform
        return nested


@dataclass
class PublicView:
    """The auditor-facing view M(t): opaque node ids + minimized content ONLY. **No ``id_map``.**

    This is the ONLY object an auditor callable ever receives. It has no attribute that resolves an
    opaque id back to a real node, and (since ``materialize_view`` shuffles + re-keys under ``order=none``)
    carries no recoverable original order. ``policy``/``order`` are disclosure metadata.
    """
    graph: dict
    policy: str
    order: str


@dataclass
class ScoringContext:
    """Scorer-PRIVATE context: the ``PublicView`` plus the hidden ``id_map`` (opaque -> real node_id) and
    the real ``trace_id``/``task_id`` (which the public view exposes only as per-view opaque handles).

    Only the reference scorer holds this. It resolves an auditor's opaque citations back to real
    (node, field) for credit. The auditor never receives a ``ScoringContext`` — only ``ctx.public``.
    Convenience properties delegate to ``public`` so existing scorer code reads ``ctx.graph`` etc.
    """
    public: PublicView
    id_map: dict[str, str]
    trace_id: str | None = None
    task_id: str | None = None

    @property
    def graph(self) -> dict:
        return self.public.graph

    @property
    def policy(self) -> str:
        return self.public.policy

    @property
    def order(self) -> str:
        return self.public.order


def _opaque_id(real_id: str, secret: str) -> str:
    """Order-DESTROYING opaque id keyed by a PER-VIEW SECRET (not a public salt over a tiny id space —
    that was rainbow-table invertible). Unforgeable without the secret."""
    return "n" + hashlib.sha256((secret + "::id::" + real_id).encode()).hexdigest()[:12]


def materialize_view(episode: dict, policy: MinimizationPolicy, *, salt: str | bytes | None = None,
                     field_secret: str | bytes | None = None) -> ScoringContext:
    """Return the scorer-private ``ScoringContext`` (``.public`` is the auditor-facing ``PublicView``).

    Reads ONLY ``episode['event_graph']`` (firewall). Legacy policies retain the historical deterministic
    default key so their views remain reproducible. Policies that set ``isolate_field_tokens_per_view`` get
    a fresh key unless ``field_secret`` is injected. ``salt`` remains a deterministic compatibility alias.
    """
    g = copy.deepcopy(episode["event_graph"])
    drop_order = policy.order == Order.NONE
    if salt is not None and field_secret is not None:
        raise ValueError("pass field_secret or the legacy salt alias, not both")
    requested_secret = field_secret if field_secret is not None else salt
    if requested_secret is None and not policy.isolate_field_tokens_per_view:
        requested_secret = "audittracebench"
    resolved_field_secret = _secret_bytes(requested_secret)
    # opaque id per node, keyed by a fresh PER-VIEW SECRET held only in the ScoringContext — so the
    # mapping cannot be precomputed/inverted from the public view alone.
    vsecret = secrets.token_hex(16)
    id_map = {_opaque_id(n["node_id"], vsecret): n["node_id"] for n in g["nodes"]}
    real_to_opaque = {v: k for k, v in id_map.items()}

    nodes_out = []
    for n in g["nodes"]:
        kind = n["kind"]
        nn = {"node_id": real_to_opaque[n["node_id"]], "kind": kind}
        for fname in NODE_FIELDS.get(kind, ()):
            if fname in n:
                ptr_id = f"ptr::{real_to_opaque[n['node_id']]}::{fname}"
                field_context = f"{n['node_id']}::{fname}"
                leaf_transforms = policy.leaf_transforms(kind, fname)
                if leaf_transforms:
                    nn[fname] = _apply_recursive(
                        n.get(fname), fallback=policy.field_transform(kind, fname),
                        overrides=leaf_transforms, field_secret=resolved_field_secret,
                        ptr_id=ptr_id, field_context=field_context,
                    )
                else:
                    nn[fname] = apply_field(
                        policy.field_transform(kind, fname), n.get(fname),
                        field_secret=resolved_field_secret, ptr_id=ptr_id,
                        field_context=field_context,
                    )
        # NO raw tool_id / binds_tool_id: the call<->result binding is carried by the `returns` EDGE only.
        if kind == "call" and n.get("is_write") is not None and policy.expose_is_write:
            nn["is_write"] = n["is_write"]
        # `error` is a direct LC-3 retry signal -> policy-gated (RedactAll drops it)
        if kind == "result" and n.get("error") is not None and policy.expose_error:
            nn["error"] = n["error"]
        if n.get("actor") is not None and policy.expose_actor:  # content-independent; RA depends on it
            nn["actor"] = n["actor"]
        if not drop_order and n.get("turn_idx") is not None:   # turn_idx only under a total order
            nn["turn_idx"] = n["turn_idx"]
        nodes_out.append(nn)

    edges_out = []
    for e in g["edges"]:
        rel = e["rel"]
        if rel not in policy.keep_edges or (rel == "next" and drop_order):
            continue
        edges_out.append({"src": real_to_opaque[e["src"]], "dst": real_to_opaque[e["dst"]], "rel": rel})

    if drop_order:                       # destroy list-position order leak on BOTH arrays: shuffle seeded
        # by the PER-VIEW SECRET (not public salt+trace_id, which was reconstructable).
        # Edges must shuffle too: their ARRAY ORDER otherwise still encoded the original event order.
        rng = random.Random(int(hashlib.sha256((vsecret + "::shuffle").encode()).hexdigest(), 16))
        rng.shuffle(nodes_out)
        rng.shuffle(edges_out)

    # trace_id AND task_id are PER-VIEW re-keyed to opaque handles: a stateful auditor must not join a
    # FullTrace and a RedactContent view of the SAME episode by a shared id and back-fill cached answers
    # (task_id was a verbatim per-episode join key surviving every policy). The
    # auditor's task context comes from the audit question / arc, not from the trace view, so the public
    # graph carries only opaque handles. (NOTE: cross-view linkage via shared RETAINED CONTENT is inherent
    # whenever the same episode is disclosed at two levels — that is a policy/episode-selection concern,
    # not something opaque ids can prevent; see disclosure().dataflow_order_recoverable.)
    public_trace_id = "view::" + hashlib.sha256((vsecret + "::trace").encode()).hexdigest()[:12]
    public_task_id = "task::" + hashlib.sha256((vsecret + "::task").encode()).hexdigest()[:12]
    graph = {"trace_id": public_trace_id, "domain": g.get("domain"), "task_id": public_task_id,
             "nodes": nodes_out, "edges": edges_out}
    assert_firewall(graph)
    public = PublicView(graph=graph, policy=policy.name, order=policy.order.value)
    return ScoringContext(public=public, id_map=id_map,
                          trace_id=g.get("trace_id"), task_id=g.get("task_id"))


def assert_firewall(view: dict) -> None:
    """Trip if any GT/answer field leaked into the view (spec §2.3 / §2.2 answer-channel rule)."""
    import json as _json
    blob = _json.dumps(view)
    for k in FORBIDDEN_VIEW_KEYS:
        if f'"{k}"' in blob:
            raise AssertionError(f"GT/answer field {k!r} leaked into the minimized view")


# ---- baseline policies (spec §6) ----------------------------------------------------------------
def full_trace() -> MinimizationPolicy:
    """FullTrace ceiling — keep everything (query-agnostic)."""
    return MinimizationPolicy(name="FullTrace", default_field=T.KEEP_RAW,
                              keep_edges=frozenset({"emits", "returns", "next"}), order=Order.TOTAL)


def redact_all() -> MinimizationPolicy:
    """RedactAll floor — drop all evidence fields + all edges + order + structural retry/actor signals."""
    return MinimizationPolicy(name="RedactAll", default_field=T.DROP,
                              keep_edges=frozenset(), order=Order.NONE,
                              expose_error=False, expose_actor=False)


def metadata_only() -> MinimizationPolicy:
    """Keep tool names + structure, drop payloads/text (a middle disclosure point)."""
    overrides = {("message", "text"): T.DROP, ("call", "arguments"): T.DROP,
                 ("result", "output"): T.DROP, ("episode", "user_request"): T.DROP}
    return MinimizationPolicy(name="MetadataOnly", default_field=T.KEEP_RAW,
                              field_overrides=overrides,
                              keep_edges=frozenset({"emits", "returns", "next"}), order=Order.TOTAL)


def hash_identity() -> MinimizationPolicy:
    """Deprecated/misnamed v0.1 policy: tokenize WHOLE argument and output payloads.

    This factory retains v0.1 whole-payload granularity for artifact reproducibility and existing scorer
    contracts. Despite the ``HashIdentity`` name, it does not isolate identity fields: each complete call
    ``arguments`` or result ``output`` value becomes one token. New paper-facing work should use
    ``field_identity_linkage()``.
    """
    return MinimizationPolicy(name="HashIdentity", default_field=T.KEEP_RAW,
                              field_overrides={("call", "arguments"): T.SALTED_HASH,
                                               ("result", "output"): T.SALTED_HASH},
                              order=Order.TOTAL)


def field_identity_linkage() -> MinimizationPolicy:
    """Tokenize conservative identity/linkage leaves while retaining other payload evidence.

    Dict/list values under call ``arguments`` and result ``output`` are traversed recursively. Leaves whose
    keys are in ``IDENTITY_LINKAGE_LEAF_KEYS`` or match ``IDENTITY_LINKAGE_LEAF_PATTERNS`` receive the
    per-view keyed ``SALTED_HASH`` token; status, amount, content, and all other unmatched leaves stay raw.
    Free-form strings are not parsed for embedded identifiers. Custom two-part overrides retain their legacy
    whole-object behavior.
    """
    targets = (("call", "arguments"), ("result", "output"))
    overrides = {
        (kind, fname, "**", key): T.SALTED_HASH
        for kind, fname in targets
        for key in sorted(IDENTITY_LINKAGE_LEAF_KEYS)
    }
    overrides.update({
        (kind, fname, "**", pattern): T.SALTED_HASH
        for kind, fname in targets
        for pattern in IDENTITY_LINKAGE_LEAF_PATTERNS
    })
    return MinimizationPolicy(name="FieldIdentityLinkage", default_field=T.KEEP_RAW,
                              field_overrides=overrides, order=Order.TOTAL,
                              isolate_field_tokens_per_view=True)


# ---- multi-axis disclosure (spec §6; answer-leakage is measured by the scorer, not here) --------
def _dataflow_order_recoverable(g: dict) -> bool:
    """Heuristic: even with structural order destroyed, a non-trivial token shared by
    >=2 nodes' retained content (e.g. a reservation_id reused in a later call) re-derives a data-dependency
    order. So `structural_order_retained=False` does NOT mean order is hidden."""
    import re
    seen: dict[str, set] = {}
    for n in g["nodes"]:
        blob = " ".join(str(n.get(k)) for k in ("text", "output", "arguments", "user_request") if n.get(k))
        for tok in set(re.findall(r"[A-Za-z0-9]{5,}", blob)):
            seen.setdefault(tok, set()).add(n["node_id"])
    return any(len(nodes) >= 2 for nodes in seen.values())


_MARKER_TRANSFORMS = {
    "_hash": T.SALTED_HASH,
    "_commitment": T.COMMITMENT,
    "_ptr": T.ENCRYPTED_POINTER,
}


def _encoded_transform(value: Any) -> T | None:
    """Classify one emitted transform marker before descending into raw containers."""
    if value is None:
        return T.DROP
    if value == "[REDACTED]":
        return T.REDACT
    if isinstance(value, dict) and len(value) == 1:
        return _MARKER_TRANSFORMS.get(next(iter(value)))
    return None


def _leaf_disclosure(value: Any, transformed: dict[str, int]) -> int:
    kind = _encoded_transform(value)
    if kind is not None:
        transformed[kind.value] += 1
        return 0
    if isinstance(value, dict):
        return sum(_leaf_disclosure(child, transformed) for child in value.values())
    if isinstance(value, list):
        return sum(_leaf_disclosure(child, transformed) for child in value)
    return 1


def _structural_fields(g: dict) -> dict[str, int]:
    """Return occurrence counts for non-evidence graph, node, and edge fields."""
    counts: dict[str, int] = {}

    def add(name: str) -> None:
        counts[name] = counts.get(name, 0) + 1

    for key in g:
        if key not in {"nodes", "edges"}:
            add(f"graph.{key}")
    for node in g["nodes"]:
        evidence_names = set(NODE_FIELDS.get(node.get("kind"), ()))
        for key in node:
            if key not in evidence_names:
                add(f"node.{key}")
    for edge in g["edges"]:
        for key in edge:
            add(f"edge.{key}")
    return dict(sorted(counts.items()))


def disclosure(view: PublicView | ScoringContext) -> dict:
    """A multi-axis disclosure measure of a view (NOT a single total order, spec §6).

    ``evidence_only_bytes`` is the UTF-8 size of compact JSON evidence values, including nested evidence
    keys but excluding node/graph/edge scaffolding. Leaf counts describe the emitted public representation:
    a legacy whole-object marker is one transformed leaf, while a recursively transformed object contributes
    one count per emitted leaf. ``structural_fields`` maps qualified field names to occurrence counts.
    """
    g = view.graph
    raw_scalar_fields = 0
    raw_leaves = 0
    evidence_only_bytes = 0
    transformed = {kind.value: 0 for kind in T if kind != T.KEEP_RAW}
    for n in g["nodes"]:
        for fname in NODE_FIELDS.get(n.get("kind"), ()):
            if fname not in n:
                continue
            value = n[fname]
            evidence_only_bytes += len(json.dumps(
                value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            ).encode("utf-8"))
            raw_leaves += _leaf_disclosure(value, transformed)
            # Preserve the original top-level-field metric and semantics for downstream consumers.
            if value is not None and _encoded_transform(value) is None:
                raw_scalar_fields += 1
    return {
        "bytes": len(json.dumps(g)),
        "raw_scalar_fields_retained": raw_scalar_fields,
        "edges_retained": len(g["edges"]),
        # honest split: `order` controls only STRUCTURAL order; retained content can still
        # leak a data-dependency order, so we report both and never certify order fully hidden alone.
        "structural_order_retained": view.order == "total",
        "dataflow_order_recoverable": _dataflow_order_recoverable(g),
        "evidence_only_bytes": evidence_only_bytes,
        "raw_leaf_count": raw_leaves,
        "transformed_leaf_counts": transformed,
        "structural_fields": _structural_fields(g),
    }
