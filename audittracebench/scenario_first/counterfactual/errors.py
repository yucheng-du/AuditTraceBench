"""Errors raised by the scenario-first counterfactual substrate."""


class CounterfactualError(ValueError):
    """Base class for rejected counterfactual operations."""


class InapplicableMutation(CounterfactualError):
    """The requested operator cannot safely mutate the supplied natural case."""


class ValidationError(CounterfactualError):
    """A lock, patch, graph, witness, or pair invariant failed."""


class FirewallError(CounterfactualError):
    """Private counterfactual state reached a public packet boundary."""


class QuarantinedClaimError(CounterfactualError):
    """A claim is outside the true-write taxonomy for its declared template."""
