"""AuditTraceBench — benchmark for auditability of agent traces under evidence minimization.

Submodules
----------
``scenario_first``
    Source adapters, disclosure views, packet accounting, source-native scorers,
    selectors, statistics, the counterfactual split and the local evaluation CLI.
``view``
    The event-graph view schema shared by the adapters.
``lc_gt.extract_episode``
    Extraction of one tau2-bench simulation into the normalized event graph.

Design invariants:
  * Non-circularity: every answer key is independent of the released view and of
    the auditor.
  * The event model is a GRAPH (nodes + edges), so order/binding are minimizable;
    we do NOT inherit ``minaudit.schema.SKELETON_PATTERNS``.
"""

__all__ = ["lc_gt"]
