"""Claim-conditioned lexical-retrieval selector baselines (firewall-only).

These selectors read a packet **only** through
:func:`aep_bridge_reference.public_selection_projection`. That projection is the
sidecar firewall: it exposes public claim metadata (``claim_id``,
``claim_type``, ``question``, ``target``) and the public FullTrace graph, and it
copies nothing else. No scoring context, expected verdict, id map, or private
witness reaches this module, and any private key injected into a claim or into
the packet is dropped by the projection before ranking.

Ranking happens at the same :func:`aep_frontier.evidence_atoms` granularity as
the ``QueryAgnosticRosterFirst`` and ``SeededRandom`` controls (one top-level
non-structural node field or one graph edge), and the same greedy budget filler
(:func:`aep_frontier._greedy_select`) fills the identical per-unit disclosure
cap. The only signal these selectors use that the two controls do not is the
public claim text. A paired ``Lexical`` minus ``QueryAgnosticRosterFirst``
contrast therefore isolates claim conditioning at fixed atom granularity and
matched spend; it does not close the granularity gap to ``QueryAwareAEP``, which
may select narrower nested paths.

Two deterministic variants are provided:

``ngram_cosine``
    Character n-gram term-frequency cosine similarity between the claim bag and
    each atom document. Robust to identifier morphology (tool names, span ids).

``bm25``
    Okapi BM25 with the unit's evidence atoms as the document corpus and the
    claim bag as the query. Rewards exact token hits (span ids, tool names).

Both are pure-Python, call no external model, and are stable across
``PYTHONHASHSEED`` (every float sum is taken over sorted keys and every ranking
tie is broken by the unique atom label).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from audittracebench.scenario_first.aep_bridge_reference import (
    canonical_json,
    canonical_sha256,
    public_selection_projection,
)
from audittracebench.scenario_first.aep_frontier import (
    CAP_KEYS,
    ControlSelection,
    EvidenceAtom,
    FrontierContractError,
    _greedy_select,
    evidence_atoms,
)

LEXICAL_RETRIEVAL = "LexicalRetrieval"

NGRAM_COSINE = "ngram_cosine"
BM25 = "bm25"
LEXICAL_VARIANTS = (NGRAM_COSINE, BM25)
DEFAULT_LEXICAL_VARIANT = NGRAM_COSINE

# Okapi BM25 saturation and length-normalization constants (standard defaults).
_BM25_K1 = 1.5
_BM25_B = 0.75

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class LexicalConfig:
    """A deterministic lexical-retrieval configuration.

    ``ngram_size`` is only consumed by the ``ngram_cosine`` variant. ``target_weight``
    multiplies the term counts contributed by the structured public ``target`` of
    each claim relative to its free-text ``question`` and ``claim_type``.
    """

    variant: str = DEFAULT_LEXICAL_VARIANT
    ngram_size: int = 3
    target_weight: int = 1

    def __post_init__(self) -> None:
        if self.variant not in LEXICAL_VARIANTS:
            raise FrontierContractError(
                f"unknown lexical variant: {self.variant!r}; expected one of {LEXICAL_VARIANTS}"
            )
        if isinstance(self.ngram_size, bool) or not isinstance(self.ngram_size, int):
            raise FrontierContractError("ngram_size must be an integer")
        if self.variant == NGRAM_COSINE and self.ngram_size < 1:
            raise FrontierContractError("ngram_cosine requires ngram_size >= 1")
        if isinstance(self.target_weight, bool) or not isinstance(self.target_weight, int):
            raise FrontierContractError("target_weight must be an integer")
        if self.target_weight < 1:
            raise FrontierContractError("target_weight must be >= 1")

    def label(self) -> str:
        if self.variant == NGRAM_COSINE:
            return f"ngram_cosine.n{self.ngram_size}.tw{self.target_weight}"
        return f"bm25.tw{self.target_weight}"

    def public_record(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "ngram_size": self.ngram_size if self.variant == NGRAM_COSINE else None,
            "target_weight": self.target_weight,
            "label": self.label(),
        }


DEFAULT_LEXICAL_CONFIG = LexicalConfig()


def _normalize_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return canonical_json(value)


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _char_ngrams(text: str, n: int) -> list[str]:
    collapsed = _WHITESPACE_RE.sub(" ", text.lower()).strip()
    if not collapsed:
        return []
    if len(collapsed) <= n:
        return [collapsed]
    return [collapsed[index : index + n] for index in range(len(collapsed) - n + 1)]


def _features(text: str, config: LexicalConfig) -> list[str]:
    if config.variant == NGRAM_COSINE:
        return _char_ngrams(text, config.ngram_size)
    return _tokens(text)


def _claim_bag(claims: Sequence[Mapping[str, Any]], config: LexicalConfig) -> Counter:
    """Build the query term multiset from public claim metadata only."""
    bag: Counter = Counter()
    for claim in claims:
        question = _normalize_text(claim.get("question") or "")
        claim_type = str(claim.get("claim_type") or "").replace("_", " ")
        for term in _features(question, config):
            bag[term] += 1
        for term in _features(claim_type, config):
            bag[term] += 1
        target = claim.get("target")
        if target is not None:
            target_text = _normalize_text(target)
            for term in _features(target_text, config):
                bag[term] += config.target_weight
    return bag


def _atom_document(atom: EvidenceAtom, nodes_by_id: Mapping[str, Mapping[str, Any]]) -> str:
    """Serialize the public content an atom would disclose, as ranking text."""
    if atom.field is not None:
        node = nodes_by_id.get(atom.field.node_id, {})
        key = atom.field.path[0]
        value = node.get(key)
        parts = [
            atom.field.node_id,
            str(node.get("kind") or ""),
            key.replace("_", " "),
            _normalize_text(value),
        ]
        return " ".join(part for part in parts if part)
    edge = atom.edge
    assert edge is not None
    src = nodes_by_id.get(edge.src, {})
    dst = nodes_by_id.get(edge.dst, {})
    parts = [
        edge.src,
        edge.rel.replace("_", " "),
        edge.dst,
        str(src.get("kind") or ""),
        str(dst.get("kind") or ""),
    ]
    return " ".join(part for part in parts if part)


def _cosine(query: Counter, document: Counter) -> float:
    if not query or not document:
        return 0.0
    common = sorted(set(query) & set(document))
    dot = sum(query[term] * document[term] for term in common)
    if dot == 0:
        return 0.0
    query_norm = math.sqrt(sum(count * count for _, count in sorted(query.items())))
    document_norm = math.sqrt(sum(count * count for _, count in sorted(document.items())))
    if query_norm == 0.0 or document_norm == 0.0:
        return 0.0
    return dot / (query_norm * document_norm)


def _ngram_cosine_scores(
    query: Counter,
    documents: Sequence[tuple[EvidenceAtom, Counter]],
) -> list[tuple[float, EvidenceAtom]]:
    return [(_cosine(query, document), atom) for atom, document in documents]


def _bm25_scores(
    query: Counter,
    documents: Sequence[tuple[EvidenceAtom, Counter]],
) -> list[tuple[float, EvidenceAtom]]:
    total_docs = len(documents)
    if total_docs == 0:
        return []
    document_frequency: Counter = Counter()
    length_sum = 0
    for _atom, document in documents:
        length_sum += sum(document.values())
        for term in document:
            document_frequency[term] += 1
    average_length = length_sum / total_docs if total_docs else 0.0

    idf: dict[str, float] = {}
    for term in sorted(query):
        freq = document_frequency.get(term, 0)
        # BM25+ style non-negative idf so common terms never subtract signal.
        idf[term] = math.log(1.0 + (total_docs - freq + 0.5) / (freq + 0.5))

    scored: list[tuple[float, EvidenceAtom]] = []
    for atom, document in documents:
        length = sum(document.values())
        norm = (
            _BM25_K1 * (1.0 - _BM25_B + _BM25_B * (length / average_length))
            if average_length > 0.0
            else _BM25_K1
        )
        score = 0.0
        for term in sorted(query):
            term_freq = document.get(term, 0)
            if term_freq == 0:
                continue
            saturated = term_freq * (_BM25_K1 + 1.0) / (term_freq + norm)
            score += query[term] * idf[term] * saturated
        scored.append((score, atom))
    return scored


def lexical_atom_order(
    claims: Sequence[Mapping[str, Any]],
    atoms: Sequence[EvidenceAtom],
    nodes_by_id: Mapping[str, Mapping[str, Any]],
    config: LexicalConfig = DEFAULT_LEXICAL_CONFIG,
) -> tuple[tuple[float, EvidenceAtom], ...]:
    """Rank atoms by claim-lexical relevance; ties break by unique atom label.

    Atoms with no lexical overlap keep a deterministic label-ordered tail so the
    greedy filler can still consume residual budget at matched spend.
    """
    query = _claim_bag(claims, config)
    documents = [
        (atom, Counter(_features(_atom_document(atom, nodes_by_id), config)))
        for atom in atoms
    ]
    if config.variant == NGRAM_COSINE:
        scored = _ngram_cosine_scores(query, documents)
    else:
        scored = _bm25_scores(query, documents)
    scored.sort(key=lambda pair: (-pair[0], pair[1].label))
    return tuple(scored)


def _nodes_by_id(public_view: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    mapping: dict[str, Mapping[str, Any]] = {}
    for node in public_view.get("nodes") or []:
        if not isinstance(node, Mapping):
            continue
        node_id = node.get("node_id")
        if isinstance(node_id, str) and node_id:
            mapping[node_id] = node
    return mapping


def lexical_order_sha256(
    ordered: Iterable[tuple[float, EvidenceAtom]], config: LexicalConfig
) -> str:
    """A public commitment to the ranking a lexical selector produced."""
    return canonical_sha256(
        {
            "selector": LEXICAL_RETRIEVAL,
            "config": config.public_record(),
            "ranked_atom_labels": [atom.label for _score, atom in ordered],
        }
    )


def select_lexical_view(
    full_packet: Mapping[str, Any],
    budget: Mapping[str, int],
    *,
    config: LexicalConfig = DEFAULT_LEXICAL_CONFIG,
) -> ControlSelection:
    """Select a claim-conditioned lexical view through the public firewall.

    The packet is inspected only via :func:`public_selection_projection`, so no
    private sidecar, scorer context, or expected verdict can influence the
    ranking. Selection stays at evidence-atom granularity and is filled by the
    shared greedy budget walker, matching the other controls' mechanism.
    """
    projected = public_selection_projection(dict(full_packet))
    public_view = projected["public_view"] or {}
    claims = projected["audit_claims"] or []
    atoms = evidence_atoms(public_view)
    nodes_by_id = _nodes_by_id(public_view)
    ordered = lexical_atom_order(claims, atoms, nodes_by_id, config)
    ordered_atoms = tuple(atom for _score, atom in ordered)
    selection = _greedy_select(
        public_view,
        {key: int(budget[key]) for key in CAP_KEYS},
        ordered_atoms,
    )
    return selection
