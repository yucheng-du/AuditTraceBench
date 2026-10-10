"""Allowlisted, checked, and exactly invertible JSON patch operations."""
from __future__ import annotations

import copy
from typing import Any

from .canonical import canonical_equal
from .errors import ValidationError
from .schemas import DeclarativePatch, PatchOperation

PROTECTED_ROOTS = frozenset(
    {
        "claims",
        "disclosure_policy",
        "evidence_requirements",
        "expected",
        "expected_verdict",
        "public_target",
        "question",
        "required_roles",
        "scope",
        "task",
    }
)


def pointer_escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _pointer_tokens(path: str) -> list[str]:
    if not path.startswith("/") or path == "/":
        raise ValidationError(f"patch path must be a non-root JSON pointer: {path!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in path[1:].split("/")]


def _pattern_matches(path: str, pattern: str) -> bool:
    path_tokens = _pointer_tokens(path)
    pattern_tokens = _pointer_tokens(pattern)
    for index, token in enumerate(pattern_tokens):
        if token == "**":
            return index == len(pattern_tokens) - 1
        if index >= len(path_tokens) or (token != "*" and token != path_tokens[index]):
            return False
    return len(path_tokens) == len(pattern_tokens)


def validate_patch(patch: DeclarativePatch) -> None:
    if not patch.operations:
        raise ValidationError("declarative patch must contain at least one operation")
    if not patch.allowed_paths:
        raise ValidationError("declarative patch must declare an allowlist")
    for operation in patch.operations:
        tokens = _pointer_tokens(operation.path)
        if tokens[0] in PROTECTED_ROOTS:
            raise ValidationError(f"patch writes protected semantic path: {operation.path}")
        if tokens[0] not in {"nodes", "edges"}:
            raise ValidationError(f"counterfactual patch may only write graph nodes/edges: {operation.path}")
        if not any(_pattern_matches(operation.path, pattern) for pattern in patch.allowed_paths):
            raise ValidationError(f"patch path is outside the operator allowlist: {operation.path}")


def _parent_and_key(document: Any, path: str) -> tuple[Any, str]:
    tokens = _pointer_tokens(path)
    parent = document
    for token in tokens[:-1]:
        if isinstance(parent, list):
            try:
                parent = parent[int(token)]
            except (ValueError, IndexError) as exc:
                raise ValidationError(f"invalid list path component {token!r} in {path}") from exc
        elif isinstance(parent, dict):
            if token not in parent:
                raise ValidationError(f"missing object path component {token!r} in {path}")
            parent = parent[token]
        else:
            raise ValidationError(f"patch path traverses a scalar at {token!r} in {path}")
    return parent, tokens[-1]


def _existing(parent: Any, key: str, path: str) -> Any:
    if isinstance(parent, list):
        try:
            return parent[int(key)]
        except (ValueError, IndexError) as exc:
            raise ValidationError(f"invalid list target {key!r} in {path}") from exc
    if isinstance(parent, dict):
        if key not in parent:
            raise ValidationError(f"missing object target {key!r} in {path}")
        return parent[key]
    raise ValidationError(f"patch target parent is not a container in {path}")


def _apply_operation(document: Any, operation: PatchOperation) -> None:
    parent, key = _parent_and_key(document, operation.path)
    if operation.op == "add":
        if isinstance(parent, list):
            try:
                index = int(key)
            except ValueError as exc:
                raise ValidationError(f"list add index must be numeric in {operation.path}") from exc
            if index < 0 or index > len(parent):
                raise ValidationError(f"list add index is out of range in {operation.path}")
            parent.insert(index, copy.deepcopy(operation.after))
            return
        if isinstance(parent, dict):
            if key in parent:
                raise ValidationError(f"object add target already exists in {operation.path}")
            parent[key] = copy.deepcopy(operation.after)
            return
        raise ValidationError(f"add target parent is not a container in {operation.path}")

    existing = _existing(parent, key, operation.path)
    if not canonical_equal(existing, operation.before):
        raise ValidationError(f"patch precondition failed at {operation.path}")
    if operation.op == "remove":
        if isinstance(parent, list):
            del parent[int(key)]
        else:
            del parent[key]
        return
    if operation.op == "replace":
        if isinstance(parent, list):
            parent[int(key)] = copy.deepcopy(operation.after)
        else:
            parent[key] = copy.deepcopy(operation.after)
        return
    raise ValidationError(f"unsupported patch operation: {operation.op!r}")


def apply_patch(document: Any, patch: DeclarativePatch) -> Any:
    validate_patch(patch)
    result = copy.deepcopy(document)
    for operation in patch.operations:
        _apply_operation(result, operation)
    return result


def inverse_patch(patch: DeclarativePatch) -> DeclarativePatch:
    operations: list[PatchOperation] = []
    for operation in reversed(patch.operations):
        if operation.op == "add":
            operations.append(PatchOperation("remove", operation.path, before=operation.after))
        elif operation.op == "remove":
            operations.append(PatchOperation("add", operation.path, after=operation.before))
        else:
            operations.append(
                PatchOperation("replace", operation.path, before=operation.after, after=operation.before)
            )
    result = DeclarativePatch(
        operator_id=patch.operator_id,
        operator_version=patch.operator_version,
        allowed_paths=patch.allowed_paths,
        operations=tuple(operations),
    )
    validate_patch(result)
    return result
