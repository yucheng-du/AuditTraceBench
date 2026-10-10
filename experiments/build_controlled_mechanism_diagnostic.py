#!/usr/bin/env python3
"""Build machine-readable evidence for the E13 controlled diagnostic.

The builder is deliberately offline and fail-closed. It locks every data and
algorithm input to git commit e2bbefe, decodes the committed raw/sidecar JSON
files directly, and only then imports the deterministic scoring code. README,
BENCHMARK, review, report, and other prose/result files are never inputs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import dataclasses
import enum
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types
import typing
from pathlib import Path
from typing import Any, Mapping, Sequence, get_args, get_origin, get_type_hints


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_COMMIT = "e2bbefe7381034a70acb45a98706f168f71cf3bd"
SCHEMA_VERSION = "controlled_mechanism_diagnostic.v2"
BUILD_DATE = "2026-07-13"
DEFAULT_ARTIFACT = (
    ROOT
    / "artifacts/scenario_first/controlled_mechanism_diagnostic/diagnostic.json"
)

MANIFEST_PATH = "traces/raw_v2/MANIFEST.json"
QUESTION_PATH = "policies/audit_questions_v2.yaml"
BUDGET = 0.30
SEED = 7
ORACLE_WORKERS = 8

ALGORITHM_INPUT_PATHS = (
    "experiments/run_aep.py",
    "experiments/run_answerability_gating.py",
    "minaudit/__init__.py",
    "minaudit/aep.py",
    "minaudit/answerability_oracle.py",
    "minaudit/baselines.py",
    "minaudit/commitments.py",
    "minaudit/evaluator.py",
    "minaudit/exposure.py",
    "minaudit/generators.py",
    "minaudit/generators_v2.py",
    "minaudit/independent_eval.py",
    "minaudit/necessity.py",
    "minaudit/optimize.py",
    "minaudit/predicates.py",
    "minaudit/predicates_v2.py",
    "minaudit/schema.py",
    "minaudit/transforms.py",
    "minaudit/views.py",
)

STRUCTURED_DATA_INPUT_PATHS = (
    QUESTION_PATH,
    "policies/role_access.yaml",
    "policies/sensitivity_schema.yaml",
)

_ALLOWED_INPUT_SUFFIXES = frozenset({".json", ".yaml", ".py"})
_PROSE_SUFFIXES = frozenset({".md", ".rst", ".txt", ".tex"})
_PROSE_NAMES = frozenset({"readme", "benchmark", "design", "notes"})


class DiagnosticError(RuntimeError):
    """Raised when the evidence chain or recomputation is invalid."""


class InputDriftError(DiagnosticError):
    """Raised when a committed input is absent, changed, or unsafe."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _jsonable(value: Any) -> Any:
    """Convert algorithm objects into a deterministic JSON commitment payload."""

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, enum.Enum):
        return _jsonable(value.value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(item) for item in value), key=_canonical_json)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise DiagnosticError(f"cannot commit unsupported value of type {type(value).__name__}")


def _bytes_sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _document_fingerprint(document: Mapping[str, Any]) -> str:
    payload = copy.deepcopy(dict(document))
    payload.pop("artifact_fingerprint", None)
    return _canonical_sha256(payload)


def _with_document_fingerprint(document: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(document)
    result["artifact_fingerprint"] = {
        "algorithm": "sha256(canonical_json(document_without_artifact_fingerprint))",
        "sha256": _document_fingerprint(result),
    }
    return result


def _git(repo_root: Path, *args: str) -> bytes:
    command = ["git", "-C", str(repo_root), *args]
    try:
        completed = subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = ""
        if isinstance(exc, subprocess.CalledProcessError):
            detail = exc.stderr.decode("utf-8", errors="replace").strip()
        raise InputDriftError(
            f"git evidence lookup failed for {' '.join(args)}: {detail or exc}"
        ) from exc
    return completed.stdout


def _git_file_bytes(repo_root: Path, relative_path: str) -> bytes:
    return _git(repo_root, "show", f"{EVIDENCE_COMMIT}:{relative_path}")


def _read_json_object_bytes(value: bytes, label: str) -> dict[str, Any]:
    try:
        document = json.loads(value.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise InputDriftError(f"{label} is not UTF-8 JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise InputDriftError(f"{label} must be a JSON object")
    return document


def _validate_input_spec(relative_path: str, kind: str) -> None:
    path = Path(relative_path)
    if path.is_absolute() or ".." in path.parts:
        raise InputDriftError(f"input path is not repository-relative: {relative_path}")
    suffix = path.suffix.lower()
    stem = path.stem.lower()
    if suffix in _PROSE_SUFFIXES or stem in _PROSE_NAMES:
        raise InputDriftError(f"prose is forbidden as diagnostic input: {relative_path}")
    if suffix not in _ALLOWED_INPUT_SUFFIXES:
        raise InputDriftError(f"unsupported diagnostic input type: {relative_path}")
    if kind == "executable_algorithm":
        if suffix != ".py" or path.parts[0] not in {"experiments", "minaudit"}:
            raise InputDriftError(f"invalid executable input path: {relative_path}")
    elif kind == "machine_readable_data":
        if suffix not in {".json", ".yaml"} or path.parts[0] not in {
            "policies",
            "traces",
        }:
            raise InputDriftError(f"invalid data input path: {relative_path}")
    else:
        raise InputDriftError(f"unknown input kind {kind!r}: {relative_path}")


def _validate_manifest(manifest: Mapping[str, Any], label: str) -> list[str]:
    required = {"schema_version", "seed", "set", "workflows", "count", "trace_ids"}
    if set(manifest) != required:
        raise InputDriftError(
            f"{label} keys differ: missing={sorted(required - set(manifest))}, "
            f"extra={sorted(set(manifest) - required)}"
        )
    trace_ids = manifest.get("trace_ids")
    if not isinstance(trace_ids, list) or not all(
        isinstance(item, str) and item for item in trace_ids
    ):
        raise InputDriftError(f"{label}.trace_ids must be non-empty strings")
    if trace_ids != sorted(trace_ids) or len(trace_ids) != len(set(trace_ids)):
        raise InputDriftError(f"{label}.trace_ids must be sorted and unique")
    if manifest.get("seed") != SEED:
        raise InputDriftError(f"{label}.seed must be {SEED}")
    if manifest.get("count") != len(trace_ids):
        raise InputDriftError(f"{label}.count does not match trace_ids")
    return trace_ids


def _committed_trace_ids(repo_root: Path) -> list[str]:
    manifest = _read_json_object_bytes(
        _git_file_bytes(repo_root, MANIFEST_PATH),
        f"{EVIDENCE_COMMIT}:{MANIFEST_PATH}",
    )
    return _validate_manifest(manifest, "committed trace manifest")


def _input_specs(repo_root: Path) -> list[tuple[str, str]]:
    _git(repo_root, "cat-file", "-e", f"{EVIDENCE_COMMIT}^{{commit}}")
    trace_ids = _committed_trace_ids(repo_root)

    specs: list[tuple[str, str]] = [
        (path, "executable_algorithm") for path in ALGORITHM_INPUT_PATHS
    ]
    specs.extend((path, "machine_readable_data") for path in STRUCTURED_DATA_INPUT_PATHS)
    specs.append((MANIFEST_PATH, "machine_readable_data"))
    for trace_id in trace_ids:
        specs.append((f"traces/raw_v2/{trace_id}.json", "machine_readable_data"))
        specs.append((f"traces/raw_v2/{trace_id}.gt.json", "machine_readable_data"))
    if len(specs) != len(set(path for path, _ in specs)):
        raise InputDriftError("diagnostic input specification contains duplicate paths")
    for path, kind in specs:
        _validate_input_spec(path, kind)
    return sorted(specs)


def collect_locked_inputs(repo_root: Path = ROOT) -> list[dict[str, Any]]:
    """Lock current input bytes to the evidence commit and return SHA records."""

    repo_root = repo_root.resolve()
    records: list[dict[str, Any]] = []
    for relative_path, kind in _input_specs(repo_root):
        committed = _git_file_bytes(repo_root, relative_path)
        current_path = repo_root / relative_path
        if current_path.is_symlink() or not current_path.is_file():
            raise InputDriftError(f"input is missing, non-file, or symlinked: {relative_path}")
        current = current_path.read_bytes()
        expected_sha256 = _bytes_sha256(committed)
        observed_sha256 = _bytes_sha256(current)
        if observed_sha256 != expected_sha256:
            raise InputDriftError(
                f"input drift from {EVIDENCE_COMMIT} for {relative_path}: "
                f"expected {expected_sha256}, observed {observed_sha256}"
            )
        records.append(
            {
                "path": relative_path,
                "kind": kind,
                "sha256": expected_sha256,
                "bytes": len(committed),
                "source_commit": EVIDENCE_COMMIT,
            }
        )
    return records


def verify_input_records(repo_root: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """Fail if any current file differs from its recorded SHA-256."""

    repo_root = repo_root.resolve()
    for record in records:
        relative_path = record.get("path")
        kind = record.get("kind")
        expected = record.get("sha256")
        if not isinstance(relative_path, str) or not isinstance(kind, str):
            raise InputDriftError("input record path/kind must be strings")
        _validate_input_spec(relative_path, kind)
        if not isinstance(expected, str) or len(expected) != 64:
            raise InputDriftError(f"input record has invalid sha256: {relative_path}")
        path = repo_root / relative_path
        if path.is_symlink() or not path.is_file():
            raise InputDriftError(f"locked input is missing or symlinked: {relative_path}")
        observed = _file_sha256(path)
        if observed != expected:
            raise InputDriftError(
                f"locked input sha256 mismatch for {relative_path}: "
                f"expected {expected}, observed {observed}"
            )


def _decode_typed(target_type: Any, value: Any) -> Any:
    """Decode a JSON value into the repository's nested dataclass schema."""

    if target_type is Any or target_type is typing.Any:
        return value
    origin = get_origin(target_type)
    args = get_args(target_type)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        choices = [choice for choice in args if choice is not type(None)]
        if len(choices) == 1:
            return _decode_typed(choices[0], value)
        return value
    if origin is list:
        if not isinstance(value, list):
            raise DiagnosticError(f"expected list while decoding {target_type}")
        return [_decode_typed(args[0], item) for item in value]
    if origin is dict:
        if not isinstance(value, dict):
            raise DiagnosticError(f"expected object while decoding {target_type}")
        return {
            _decode_typed(args[0], key): _decode_typed(args[1], item)
            for key, item in value.items()
        }
    if origin is typing.Literal:
        if value not in args:
            raise DiagnosticError(f"value {value!r} is outside Literal{args!r}")
        return value
    if isinstance(target_type, type) and issubclass(target_type, enum.Enum):
        return target_type(value)
    if isinstance(target_type, type) and dataclasses.is_dataclass(target_type):
        if not isinstance(value, dict):
            raise DiagnosticError(f"expected object while decoding {target_type.__name__}")
        fields = {field.name: field for field in dataclasses.fields(target_type)}
        extra = set(value) - set(fields)
        if extra:
            raise DiagnosticError(
                f"unexpected {target_type.__name__} fields: {sorted(extra)}"
            )
        hints = get_type_hints(target_type)
        kwargs = {
            name: _decode_typed(hints[name], value[name])
            for name in fields
            if name in value
        }
        try:
            return target_type(**kwargs)
        except TypeError as exc:
            raise DiagnosticError(f"invalid {target_type.__name__}: {exc}") from exc
    return value


def _load_committed_pairs(
    repo_root: Path,
    schema_module: Any,
    committed_trace_ids: Sequence[str],
) -> tuple[list[Any], dict[str, int]]:
    manifest_path = repo_root / MANIFEST_PATH
    manifest = _read_json_object_bytes(manifest_path.read_bytes(), MANIFEST_PATH)
    trace_ids = _validate_manifest(manifest, "current trace manifest")
    if trace_ids != list(committed_trace_ids):
        raise InputDriftError(
            "current trace manifest IDs differ from the committed manifest"
        )
    pairs: list[Any] = []
    default_counts = {"GroundTruth.expected_answers": 0}
    for trace_id in trace_ids:
        raw_path = repo_root / f"traces/raw_v2/{trace_id}.json"
        gt_path = repo_root / f"traces/raw_v2/{trace_id}.gt.json"
        raw = _read_json_object_bytes(raw_path.read_bytes(), str(raw_path.relative_to(repo_root)))
        sidecar = _read_json_object_bytes(gt_path.read_bytes(), str(gt_path.relative_to(repo_root)))
        if "expected_answers" not in sidecar:
            default_counts["GroundTruth.expected_answers"] += 1
        trace = _decode_typed(schema_module.RawTrace, raw)
        ground_truth = _decode_typed(schema_module.GroundTruth, sidecar)
        if trace.trace_id != trace_id or ground_truth.trace_id != trace_id:
            raise DiagnosticError(f"trace/sidecar id mismatch for {trace_id}")
        pairs.append((trace, ground_truth))
    return pairs, default_counts


def _fraction(numerator: int, denominator: int) -> dict[str, Any]:
    if denominator <= 0:
        raise DiagnosticError("fraction denominator must be positive")
    value = numerator / denominator
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": value,
        "rounded_3dp": round(value, 3),
    }


def _with_record_commitment(record: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(_jsonable(record))
    payload.pop("record_sha256", None)
    payload["record_sha256"] = _canonical_sha256(payload)
    return payload


def _view_sha256(view: Any) -> str:
    payload = {
        "trace_id": view.trace_id,
        "method": view.method,
        "role": view.role,
        "fields": view._fields,
        "chain": view._chain,
        "integrity": view._integrity,
        "salt_visible": view._salt_visible,
        "salt": view._salt,
    }
    return _canonical_sha256(_jsonable(payload))


def _question_records(
    view: Any,
    trace: Any,
    ground_truth: Any,
    questions: Sequence[Any],
    role: Any,
    run_aep_module: Any,
    independent_eval_module: Any,
    is_skeleton_fn: Any,
    *,
    mechanism_selection: Mapping[str, Mapping[str, Any]] | None = None,
    budget_gate: bool | None = None,
) -> tuple[list[dict[str, Any]], tuple[int, int, int, int]]:
    """Execute the committed reader per question and retain auditable decisions."""

    selection = mechanism_selection or {}
    records: list[dict[str, Any]] = []
    n_in_scope = n_correct = n_wrong = n_all = 0
    for question in questions:
        applicable = question.workflow == "*" or question.workflow == trace.workflow
        record: dict[str, Any] = {
            "qid": question.qid,
            "question_workflow": question.workflow,
            "workflow_applicable": applicable,
            "selected_for_scoring": False,
            "expected_in_scope": None,
            "expected_answer": None,
            "expected_basis": None,
            "auditor_executed": False,
            "auditor_answer": None,
            "auditor_note": None,
            "cited_paths": [],
            "citation_valid": False,
            "substantive_citation": False,
            "correct_before_budget_gate": False,
            "wrong_before_budget_gate": False,
            "budget_gate_applied": budget_gate is not None,
            "budget_gate_passed": budget_gate,
            "correct": False,
            "wrong": False,
            "mechanism_selection": dict(
                _jsonable(
                    selection.get(
                        question.qid,
                        {"kind": "shared_trace_view", "question_specific_search": False},
                    )
                )
            ),
        }
        if not applicable:
            records.append(_with_record_commitment(record))
            continue

        n_all += 1
        expected = independent_eval_module.expected_answer(
            question, ground_truth, trace
        )
        record["expected_in_scope"] = expected.in_scope
        record["expected_answer"] = expected.value
        record["expected_basis"] = expected.basis
        if not expected.in_scope:
            records.append(_with_record_commitment(record))
            continue

        n_in_scope += 1
        record["selected_for_scoring"] = True
        answer = independent_eval_module.rule_auditor(view, question, role)
        cited_paths = list(answer.cited_paths)
        citation_valid = independent_eval_module._citation_valid(view, cited_paths)
        substantive = any(
            path == "__integrity__" or not is_skeleton_fn(path)
            for path in cited_paths
        )
        correct_before_gate = (
            answer.answer == expected.value and citation_valid and substantive
        )
        wrong_before_gate = (
            answer.answer != "unknown" and answer.answer != expected.value
        )
        gate_passed = budget_gate is not False
        correct = correct_before_gate and gate_passed
        wrong = wrong_before_gate and gate_passed
        n_correct += int(correct_before_gate)
        n_wrong += int(wrong_before_gate)
        record.update(
            {
                "auditor_executed": True,
                "auditor_answer": answer.answer,
                "auditor_note": answer.note,
                "cited_paths": cited_paths,
                "citation_valid": citation_valid,
                "substantive_citation": substantive,
                "correct_before_budget_gate": correct_before_gate,
                "wrong_before_budget_gate": wrong_before_gate,
                "correct": correct,
                "wrong": wrong,
            }
        )
        records.append(_with_record_commitment(record))

    committed_score = run_aep_module._score_view_final(
        view, trace, ground_truth, list(questions)
    )
    detailed_score = (n_in_scope, n_correct, n_wrong, n_all)
    if committed_score != detailed_score:
        raise DiagnosticError(
            f"per-question scoring disagrees with committed scorer for {trace.trace_id}: "
            f"committed={committed_score}, detailed={detailed_score}"
        )
    return records, detailed_score


def _trace_evidence_row(
    *,
    method: str,
    trace: Any,
    ground_truth: Any,
    questions: Sequence[Any],
    view: Any,
    exposure_value: float,
    selection_payload: Mapping[str, Any],
    role: Any,
    run_aep_module: Any,
    independent_eval_module: Any,
    is_skeleton_fn: Any,
    mechanism_selection: Mapping[str, Mapping[str, Any]] | None = None,
    budget_gate: bool | None = None,
) -> dict[str, Any]:
    question_rows, score = _question_records(
        view,
        trace,
        ground_truth,
        questions,
        role,
        run_aep_module,
        independent_eval_module,
        is_skeleton_fn,
        mechanism_selection=mechanism_selection,
        budget_gate=budget_gate,
    )
    n_in_scope, n_correct_before_gate, n_wrong_before_gate, n_all = score
    final_correct = sum(int(row["correct"]) for row in question_rows)
    final_wrong = sum(int(row["wrong"]) for row in question_rows)
    selection_json = dict(_jsonable(selection_payload))
    row = {
        "method": method,
        "trace_id": trace.trace_id,
        "workflow": trace.workflow,
        "exposure": float(exposure_value),
        "within_budget": exposure_value <= BUDGET + 1e-12,
        "budget_gate_applied": budget_gate is not None,
        "selection": selection_json,
        "selection_sha256": _canonical_sha256(selection_json),
        "view_sha256": _view_sha256(view),
        "question_count": len(question_rows),
        "question_records_sha256": _canonical_sha256(question_rows),
        "n_in_scope": n_in_scope,
        "n_correct_before_budget_gate": n_correct_before_gate,
        "n_wrong_before_budget_gate": n_wrong_before_gate,
        "n_correct": final_correct,
        "n_wrong": final_wrong,
        "n_all_applicable": n_all,
        "question_records": question_rows,
    }
    if budget_gate is not None:
        row["n_correct_at_budget"] = final_correct
        row["n_wrong_at_budget"] = final_wrong
    return row


def _answerability_trace_worker(payload: tuple[Any, Sequence[Any]]) -> dict[str, Any]:
    """Run the committed answerability search and reader for one trace."""

    pair, questions = payload
    trace, ground_truth = pair
    from experiments import run_aep
    from minaudit import answerability_oracle, independent_eval
    from minaudit.exposure import exposure
    from minaudit.schema import Role, is_skeleton
    from minaudit.views import build_view

    role = Role.INTERNAL_AUDITOR
    plans: list[dict[str, Any]] = []
    per_question_selection: dict[str, dict[str, Any]] = {}
    for question in questions:
        applicable = question.workflow == "*" or question.workflow == trace.workflow
        detail: dict[str, Any] = {
            "kind": "answerability_oracle_search",
            "search_executed": False,
            "plan_selected": False,
            "min_exposure": None,
            "best_plan_sha256": None,
        }
        if applicable:
            expected = independent_eval.expected_answer(question, ground_truth, trace)
            if expected.in_scope:
                result = answerability_oracle.search_min_exposure_answerable(
                    trace,
                    ground_truth,
                    question,
                    role,
                    ceiling=BUDGET,
                    seed=SEED,
                )
                if result.qid != question.qid or result.trace_id != trace.trace_id:
                    raise DiagnosticError("answerability oracle returned mismatched IDs")
                detail["search_executed"] = True
                detail["plan_selected"] = result.best_plan is not None
                detail["min_exposure"] = result.min_exposure
                if result.best_plan is not None:
                    plans.append(result.best_plan)
                    detail["best_plan_sha256"] = _canonical_sha256(
                        _jsonable(result.best_plan)
                    )
        per_question_selection[question.qid] = detail

    union_plan = answerability_oracle._union_plan(trace, role, plans)
    view = build_view(
        trace,
        union_plan,
        role,
        answerability_oracle._METHOD,
        run_aep._salt(trace),
        recommit=True,
    )
    exposure_value = exposure(view, trace, role)
    return _trace_evidence_row(
        method="answerability_oracle",
        trace=trace,
        ground_truth=ground_truth,
        questions=questions,
        view=view,
        exposure_value=exposure_value,
        selection_payload={
            "kind": "answerability_oracle_trace_union",
            "selected_question_plan_count": len(plans),
            "union_plan_sha256": _canonical_sha256(_jsonable(union_plan)),
        },
        role=role,
        run_aep_module=run_aep,
        independent_eval_module=independent_eval,
        is_skeleton_fn=is_skeleton,
        mechanism_selection=per_question_selection,
    )


def _execute_algorithms(
    pairs: Sequence[Any],
    questions: Sequence[Any],
    role: Any,
    run_aep_module: Any,
    gating_module: Any,
    exposure_fn: Any,
    independent_eval_module: Any,
    is_skeleton_fn: Any,
) -> dict[str, list[dict[str, Any]]]:
    """Execute all three committed mechanisms from trace inputs."""

    rule_rows: list[dict[str, Any]] = []
    for trace, ground_truth in pairs:
        union_plan = run_aep_module.aep.plan_trace_union(
            trace,
            list(questions),
            role,
            BUDGET,
            seed=SEED,
            no_loop=False,
            do_prune=True,
        )
        view = run_aep_module.build_view(
            trace,
            union_plan.union_plan,
            role,
            "minaudit_aep",
            run_aep_module._salt(trace),
            recommit=True,
        )
        exposure_value = exposure_fn(view, trace, role)
        if abs(exposure_value - union_plan.union_exposure) > 1e-12:
            raise DiagnosticError(f"rule-AEP exposure mismatch for {trace.trace_id}")
        rule_rows.append(
            _trace_evidence_row(
                method="rule_aep",
                trace=trace,
                ground_truth=ground_truth,
                questions=questions,
                view=view,
                exposure_value=exposure_value,
                selection_payload={
                    "kind": "rule_aep_trace_union",
                    "union_plan_sha256": _canonical_sha256(
                        _jsonable(union_plan.union_plan)
                    ),
                },
                role=role,
                run_aep_module=run_aep_module,
                independent_eval_module=independent_eval_module,
                is_skeleton_fn=is_skeleton_fn,
            )
        )

    oracle_payloads = [(pair, list(questions)) for pair in pairs]
    with concurrent.futures.ProcessPoolExecutor(max_workers=ORACLE_WORKERS) as executor:
        answerability_rows = list(
            executor.map(_answerability_trace_worker, oracle_payloads, chunksize=1)
        )

    predicate_views = gating_module.predicate_oracle_views(
        list(pairs), list(questions), role
    )
    predicate_rows: list[dict[str, Any]] = []
    for trace, ground_truth in pairs:
        view = predicate_views[trace.trace_id]
        exposure_value = exposure_fn(view, trace, role)
        eligible = exposure_value <= BUDGET + 1e-12
        predicate_rows.append(
            _trace_evidence_row(
                method="checker_preserving_predicate_oracle",
                trace=trace,
                ground_truth=ground_truth,
                questions=questions,
                view=view,
                exposure_value=exposure_value,
                selection_payload={
                    "kind": "checker_preserving_predicate_oracle_view",
                    "view_sha256": _view_sha256(view),
                },
                role=role,
                run_aep_module=run_aep_module,
                independent_eval_module=independent_eval_module,
                is_skeleton_fn=is_skeleton_fn,
                budget_gate=eligible,
            )
        )

    return {
        "rule_aep_per_trace": rule_rows,
        "answerability_oracle_per_trace": answerability_rows,
        "checker_preserving_predicate_oracle_per_trace": predicate_rows,
    }


def _aggregate_union_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise DiagnosticError("cannot aggregate empty union rows")
    exposures = [float(row["exposure"]) for row in rows]
    n_in_scope = sum(int(row["n_in_scope"]) for row in rows)
    n_correct = sum(int(row["n_correct"]) for row in rows)
    n_wrong = sum(int(row["n_wrong"]) for row in rows)
    n_all = sum(int(row["n_all_applicable"]) for row in rows)
    selected_records = [
        record
        for row in rows
        for record in row["question_records"]
        if record["selected_for_scoring"]
    ]
    n_abstentions = sum(
        record["auditor_answer"] == "unknown" for record in selected_records
    )
    n_decisive = len(selected_records) - n_abstentions
    n_decisive_without_valid_substantive_citation = sum(
        record["auditor_answer"] != "unknown"
        and not (record["citation_valid"] and record["substantive_citation"])
        for record in selected_records
    )
    within = sum(exp <= BUDGET + 1e-12 for exp in exposures)
    return {
        "n_traces": len(rows),
        "n_in_scope": n_in_scope,
        "n_correct": n_correct,
        "n_wrong": n_wrong,
        "n_full_contract_failures": n_in_scope - n_correct,
        "n_abstentions": n_abstentions,
        "n_decisive_answers": n_decisive,
        "n_decisive_without_valid_substantive_citation": (
            n_decisive_without_valid_substantive_citation
        ),
        "n_all_applicable": n_all,
        "accuracy": _fraction(n_correct, n_in_scope),
        "all_pair_lower_bound": _fraction(n_correct, n_all),
        "wrong_rate": _fraction(n_wrong, n_in_scope),
        "exposure": {
            "budget": BUDGET,
            "mean": sum(exposures) / len(exposures),
            "max": max(exposures),
            "traces_at_or_below_budget": _fraction(within, len(exposures)),
        },
    }


def _aggregate_predicate_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise DiagnosticError("cannot aggregate empty predicate rows")
    exposures = [float(row["exposure"]) for row in rows]
    n_in_scope = sum(int(row["n_in_scope"]) for row in rows)
    n_correct = sum(int(row["n_correct"]) for row in rows)
    n_wrong = sum(int(row["n_wrong"]) for row in rows)
    n_all = sum(int(row["n_all_applicable"]) for row in rows)
    within = sum(bool(row["within_budget"]) for row in rows)
    return {
        "n_traces": len(rows),
        "n_in_scope": n_in_scope,
        "n_correct_at_budget": n_correct,
        "n_wrong_at_budget": n_wrong,
        "n_all_applicable": n_all,
        "accuracy_at_budget": _fraction(n_correct, n_in_scope),
        "wrong_rate_at_budget": _fraction(n_wrong, n_in_scope),
        "exposure": {
            "budget": BUDGET,
            "mean": sum(exposures) / len(exposures),
            "max": max(exposures),
            "traces_at_or_below_budget": _fraction(within, len(exposures)),
        },
    }


def build_document(repo_root: Path = ROOT) -> dict[str, Any]:
    """Recompute E13 from committed inputs and return a fingerprinted document."""

    repo_root = repo_root.resolve()
    input_records = collect_locked_inputs(repo_root)

    # Project imports happen only after the complete evidence lock has passed.
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from experiments import run_aep
    from experiments import run_answerability_gating as gating
    from minaudit import independent_eval, schema
    from minaudit.evaluator import load_questions_v2
    from minaudit.exposure import exposure
    from minaudit.schema import Role, is_skeleton

    committed_trace_ids = _committed_trace_ids(repo_root)
    pairs, defaults_applied = _load_committed_pairs(
        repo_root, schema, committed_trace_ids
    )
    questions = load_questions_v2(repo_root / QUESTION_PATH)
    role = Role.INTERNAL_AUDITOR
    evidence_rows = _execute_algorithms(
        pairs,
        questions,
        role,
        run_aep,
        gating,
        exposure,
        independent_eval,
        is_skeleton,
    )
    rule_rows = evidence_rows["rule_aep_per_trace"]
    answerability_rows = evidence_rows["answerability_oracle_per_trace"]
    predicate_rows = evidence_rows[
        "checker_preserving_predicate_oracle_per_trace"
    ]

    results = {
        "rule_aep": _aggregate_union_rows(rule_rows),
        "answerability_oracle": _aggregate_union_rows(answerability_rows),
        "checker_preserving_predicate_oracle": _aggregate_predicate_rows(
            predicate_rows
        ),
    }
    denominator_pairs = {
        (result["n_traces"], result["n_in_scope"], result["n_all_applicable"])
        for result in results.values()
    }
    if len(denominator_pairs) != 1:
        raise DiagnosticError("mechanisms disagree on trace/question selection")

    observed_counts = {
        "trace_count": results["rule_aep"]["n_traces"],
        "in_scope_count": results["rule_aep"]["n_in_scope"],
        "all_applicable_count": results["rule_aep"]["n_all_applicable"],
        "rule_aep_correct": results["rule_aep"]["n_correct"],
        "rule_aep_wrong": results["rule_aep"]["n_wrong"],
        "rule_aep_full_contract_failures": results["rule_aep"][
            "n_full_contract_failures"
        ],
        "rule_aep_abstentions": results["rule_aep"]["n_abstentions"],
        "rule_aep_decisive_without_valid_substantive_citation": results[
            "rule_aep"
        ]["n_decisive_without_valid_substantive_citation"],
        "rule_aep_traces_within_budget": results["rule_aep"]["exposure"][
            "traces_at_or_below_budget"
        ]["numerator"],
        "answerability_oracle_correct": results["answerability_oracle"][
            "n_correct"
        ],
        "predicate_oracle_correct_at_budget": results[
            "checker_preserving_predicate_oracle"
        ]["n_correct_at_budget"],
    }

    input_lock_sha256 = _canonical_sha256(input_records)
    builder_path = Path(__file__).resolve()
    document = {
        "schema_version": SCHEMA_VERSION,
        "status": "recomputed_from_committed_machine_readable_inputs",
        "claim_id": "E13",
        "diagnostic_name": "controlled_same_source_mechanism",
        "build_date": BUILD_DATE,
        "evidence_commit": {
            "git_commit": EVIDENCE_COMMIT,
            "all_declared_inputs_byte_match_commit": True,
        },
        "provenance": {
            "builder": {
                "path": "experiments/build_controlled_mechanism_diagnostic.py",
                "sha256": _file_sha256(builder_path),
            },
            "offline": True,
            "network_calls": 0,
            "external_model_calls": 0,
            "preexisting_result_files_used": [],
            "prose_inputs_used": [],
            "algorithm_reexecution": (
                "planner/search/view construction, exposure, expected-label selection, "
                "reader, citation checks, correct, and wrong are recomputed"
            ),
            "deserialization_defaults_applied": defaults_applied,
        },
        "inputs": {
            "policy": (
                "Only committed JSON/YAML data and executable Python algorithm "
                "sources byte-matching the evidence commit are admitted."
            ),
            "file_count": len(input_records),
            "lock_sha256": input_lock_sha256,
            "files": input_records,
        },
        "method": {
            "seed": SEED,
            "role": "internal_auditor",
            "budget": BUDGET,
            "execution": {
                "answerability_oracle_parallel_workers": ORACLE_WORKERS,
                "ordering": "executor.map preserves trace-manifest order",
                "semantic_effect": "none; one committed oracle call per trace",
            },
            "trace_manifest": MANIFEST_PATH,
            "trace_ids_sha256": _canonical_sha256(committed_trace_ids),
            "question_set": QUESTION_PATH,
            "question_count": len(questions),
            "question_ids_sha256": _canonical_sha256(
                [question.qid for question in questions]
            ),
            "scoring_unit": {
                "name": "in_scope_trace_question_pair",
                "denominator": results["rule_aep"]["n_in_scope"],
                "selection": (
                    "Question workflow is '*' or equals trace.workflow; expected_answer "
                    "from the committed GroundTruth sidecar must be in_scope."
                ),
            },
            "all_pair_denominator": {
                "name": "all_applicable_trace_question_pairs",
                "denominator": results["rule_aep"]["n_all_applicable"],
            },
            "independent_unit": {
                "name": "trace_id",
                "count": len(committed_trace_ids),
                "interpretation": (
                    "Deterministic battery unit only; scenario-family instances are not "
                    "claimed to be iid and no inferential interval is reported."
                ),
            },
            "budget_denominator": {
                "name": "trace_id",
                "denominator": len(committed_trace_ids),
            },
            "rule_aep_algorithm": {
                "planner": "minaudit.aep.plan_trace_union",
                "final_reader": "minaudit.independent_eval.rule_auditor",
                "scorer": "experiments.run_aep._score_view_final",
                "aggregation": "experiments.run_aep.aggregate semantics",
                "independence_class": (
                    "same-source upper bound (rule-verifier vs rule_auditor)"
                ),
                "correct_definition": (
                    "Decided expected label with valid citation and at least one "
                    "non-skeleton or integrity citation."
                ),
                "wrong_definition": "Decided answer differs from the sidecar label.",
            },
            "answerability_oracle_algorithm": {
                "search": "minaudit.answerability_oracle.search_min_exposure_answerable",
                "per_query_ceiling": BUDGET,
                "trace_view": "union of successful per-query plans",
                "deployable": False,
                "private_sidecar_used_for_keep_filter": True,
            },
            "checker_preserving_predicate_oracle_algorithm": {
                "necessity": "minaudit.necessity.measure_oracle",
                "minimizer": "minaudit.optimize.minimize",
                "final_reader": "minaudit.independent_eval.rule_auditor",
                "budget_gate": (
                    "A pair counts correct only when its trace view exposure is <= 0.30."
                ),
            },
        },
        "results": results,
        "evidence_rows": evidence_rows,
        "claim_check": {
            "status": "observed_values_recomputed_without_expected_count_constants",
            "observed_counts": observed_counts,
            "rounding": "nearest 3 decimal places using exact integer ratios",
        },
        "interpretation_lock": (
            "Controlled same-source mechanism diagnostic only. The answerability "
            "oracle is a private-label ceiling; external transfer and iid sampling "
            "are not claimed."
        ),
    }
    return _with_document_fingerprint(document)


def _check_fraction(value: Mapping[str, Any], numerator: int, denominator: int) -> None:
    expected = _fraction(numerator, denominator)
    if dict(value) != expected:
        raise DiagnosticError(f"fraction mismatch: expected {expected}, observed {value}")


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and value == value.lower()
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_question_record(record: Mapping[str, Any], *, label: str) -> None:
    commitment = record.get("record_sha256")
    payload = dict(record)
    payload.pop("record_sha256", None)
    if not _is_sha256(commitment) or commitment != _canonical_sha256(payload):
        raise DiagnosticError(f"{label} question commitment mismatch")
    if not isinstance(record.get("qid"), str) or not record["qid"]:
        raise DiagnosticError(f"{label} has invalid qid")
    if not isinstance(record.get("mechanism_selection"), dict):
        raise DiagnosticError(f"{label} mechanism selection is missing")

    applicable = record.get("workflow_applicable")
    selected = record.get("selected_for_scoring")
    if not isinstance(applicable, bool) or not isinstance(selected, bool):
        raise DiagnosticError(f"{label} selection flags are invalid")
    if selected != (applicable and record.get("expected_in_scope") is True):
        raise DiagnosticError(f"{label} scoring selection is inconsistent")
    if record.get("auditor_executed") is not selected:
        raise DiagnosticError(f"{label} reader execution is inconsistent")
    if not applicable and any(
        record.get(key) is not None
        for key in ("expected_in_scope", "expected_answer", "expected_basis")
    ):
        raise DiagnosticError(f"{label} non-applicable question has expected label")

    correct_before = record.get("correct_before_budget_gate")
    wrong_before = record.get("wrong_before_budget_gate")
    correct = record.get("correct")
    wrong = record.get("wrong")
    if not all(
        isinstance(value, bool)
        for value in (correct_before, wrong_before, correct, wrong)
    ):
        raise DiagnosticError(f"{label} outcome flags are invalid")
    if correct_before and wrong_before:
        raise DiagnosticError(f"{label} cannot be both correct and wrong")
    gate_applied = record.get("budget_gate_applied")
    gate_passed = record.get("budget_gate_passed")
    if not isinstance(gate_applied, bool):
        raise DiagnosticError(f"{label} budget-gate flag is invalid")
    if gate_applied:
        if not isinstance(gate_passed, bool):
            raise DiagnosticError(f"{label} applied budget gate has no result")
    elif gate_passed is not None:
        raise DiagnosticError(f"{label} unapplied budget gate has a result")
    expected_correct = bool(correct_before and gate_passed is not False)
    expected_wrong = bool(wrong_before and gate_passed is not False)
    if correct != expected_correct or wrong != expected_wrong:
        raise DiagnosticError(f"{label} post-gate outcome is inconsistent")


def _validate_trace_row(
    row: Mapping[str, Any],
    *,
    expected_trace_id: str,
    expected_method: str,
    expected_question_ids: Sequence[str],
    budget_gate_applied: bool,
) -> None:
    label = f"{expected_method}/{expected_trace_id}"
    if row.get("trace_id") != expected_trace_id:
        raise DiagnosticError(f"{label} trace ID differs from committed manifest")
    if row.get("method") != expected_method:
        raise DiagnosticError(f"{label} method mismatch")
    if not isinstance(row.get("workflow"), str) or not row["workflow"]:
        raise DiagnosticError(f"{label} workflow is invalid")
    exposure_value = row.get("exposure")
    if not isinstance(exposure_value, (int, float)) or isinstance(exposure_value, bool):
        raise DiagnosticError(f"{label} exposure is invalid")
    if row.get("within_budget") is not (exposure_value <= BUDGET + 1e-12):
        raise DiagnosticError(f"{label} within-budget flag is inconsistent")
    if row.get("budget_gate_applied") is not budget_gate_applied:
        raise DiagnosticError(f"{label} trace budget-gate mode is inconsistent")

    selection = row.get("selection")
    if not isinstance(selection, dict):
        raise DiagnosticError(f"{label} selection payload is missing")
    if row.get("selection_sha256") != _canonical_sha256(selection):
        raise DiagnosticError(f"{label} selection commitment mismatch")
    if not _is_sha256(row.get("view_sha256")):
        raise DiagnosticError(f"{label} view commitment is invalid")

    question_rows = row.get("question_records")
    if not isinstance(question_rows, list):
        raise DiagnosticError(f"{label} question records are missing")
    if row.get("question_count") != len(question_rows):
        raise DiagnosticError(f"{label} question count mismatch")
    observed_question_ids = [record.get("qid") for record in question_rows]
    if observed_question_ids != list(expected_question_ids):
        raise DiagnosticError(f"{label} question IDs differ from committed question set")
    for record in question_rows:
        if not isinstance(record, dict):
            raise DiagnosticError(f"{label} question record is not an object")
        _validate_question_record(record, label=label)
        if record.get("budget_gate_applied") is not budget_gate_applied:
            raise DiagnosticError(f"{label} question budget-gate mode differs")
        expected_gate = row.get("within_budget") if budget_gate_applied else None
        if record.get("budget_gate_passed") is not expected_gate:
            raise DiagnosticError(f"{label} question budget-gate result differs")
    if row.get("question_records_sha256") != _canonical_sha256(question_rows):
        raise DiagnosticError(f"{label} question-record commitment mismatch")

    observed_counts = {
        "n_all_applicable": sum(
            int(record["workflow_applicable"]) for record in question_rows
        ),
        "n_in_scope": sum(
            int(record["selected_for_scoring"]) for record in question_rows
        ),
        "n_correct_before_budget_gate": sum(
            int(record["correct_before_budget_gate"]) for record in question_rows
        ),
        "n_wrong_before_budget_gate": sum(
            int(record["wrong_before_budget_gate"]) for record in question_rows
        ),
        "n_correct": sum(int(record["correct"]) for record in question_rows),
        "n_wrong": sum(int(record["wrong"]) for record in question_rows),
    }
    for key, observed in observed_counts.items():
        if row.get(key) != observed:
            raise DiagnosticError(f"{label} {key} differs from question records")
    if budget_gate_applied and (
        row.get("n_correct_at_budget") != observed_counts["n_correct"]
        or row.get("n_wrong_at_budget") != observed_counts["n_wrong"]
    ):
        raise DiagnosticError(f"{label} at-budget count aliases differ")


def _assert_fieldwise_equal(expected: Any, observed: Any, *, path: str) -> None:
    """Report the first replay mismatch without relying on aggregate equality."""

    if isinstance(expected, Mapping) and isinstance(observed, Mapping):
        expected_keys = set(expected)
        observed_keys = set(observed)
        if expected_keys != observed_keys:
            raise DiagnosticError(
                f"algorithm replay field mismatch at {path}: "
                f"missing={sorted(expected_keys - observed_keys)}, "
                f"extra={sorted(observed_keys - expected_keys)}"
            )
        for key in sorted(expected_keys):
            _assert_fieldwise_equal(
                expected[key], observed[key], path=f"{path}.{key}"
            )
        return
    if isinstance(expected, list) and isinstance(observed, list):
        if len(expected) != len(observed):
            raise DiagnosticError(
                f"algorithm replay length mismatch at {path}: "
                f"expected {len(expected)}, observed {len(observed)}"
            )
        for index, (expected_item, observed_item) in enumerate(
            zip(expected, observed, strict=True)
        ):
            _assert_fieldwise_equal(
                expected_item, observed_item, path=f"{path}[{index}]"
            )
        return
    if type(expected) is not type(observed) or expected != observed:
        raise DiagnosticError(
            f"algorithm replay value mismatch at {path}: "
            f"expected {expected!r}, observed {observed!r}"
        )


def validate_document(
    document: Mapping[str, Any],
    repo_root: Path = ROOT,
    *,
    verify_files: bool = True,
) -> None:
    """Validate input inventory, manifest IDs, commitments, and row arithmetic."""

    if document.get("schema_version") != SCHEMA_VERSION:
        raise DiagnosticError("diagnostic schema_version mismatch")
    if document.get("status") != "recomputed_from_committed_machine_readable_inputs":
        raise DiagnosticError("diagnostic status is not a verified recomputation")
    if document.get("claim_id") != "E13":
        raise DiagnosticError("diagnostic claim_id mismatch")
    fingerprint = document.get("artifact_fingerprint")
    if not isinstance(fingerprint, dict) or fingerprint.get("sha256") != _document_fingerprint(
        document
    ):
        raise DiagnosticError("artifact fingerprint mismatch")

    inputs = document.get("inputs")
    if not isinstance(inputs, dict) or not isinstance(inputs.get("files"), list):
        raise DiagnosticError("diagnostic inputs/files are missing")
    records = inputs["files"]
    if inputs.get("file_count") != len(records):
        raise DiagnosticError("input file_count mismatch")
    if inputs.get("lock_sha256") != _canonical_sha256(records):
        raise DiagnosticError("input lock_sha256 mismatch")
    for record in records:
        if not isinstance(record, dict):
            raise DiagnosticError("input record must be an object")
        _validate_input_spec(str(record.get("path", "")), str(record.get("kind", "")))
        if record.get("source_commit") != EVIDENCE_COMMIT:
            raise DiagnosticError("input record evidence commit mismatch")

    if verify_files:
        freshly_locked = collect_locked_inputs(repo_root)
        if records != freshly_locked:
            raise InputDriftError("artifact input inventory differs from evidence commit")
        verify_input_records(repo_root, records)
        builder = document.get("provenance", {}).get("builder", {})
        if builder.get("sha256") != _file_sha256(Path(__file__).resolve()):
            raise InputDriftError("builder sha256 differs from artifact provenance")

    evidence_rows = document.get("evidence_rows")
    results = document.get("results")
    if not isinstance(evidence_rows, dict) or not isinstance(results, dict):
        raise DiagnosticError("results or evidence rows are missing")
    rule_rows = evidence_rows.get("rule_aep_per_trace")
    answerability_rows = evidence_rows.get("answerability_oracle_per_trace")
    predicate_rows = evidence_rows.get(
        "checker_preserving_predicate_oracle_per_trace"
    )
    if not all(isinstance(rows, list) for rows in (rule_rows, answerability_rows, predicate_rows)):
        raise DiagnosticError("per-trace evidence rows are invalid")
    committed_trace_ids = _committed_trace_ids(repo_root.resolve())
    method = document.get("method")
    if not isinstance(method, dict):
        raise DiagnosticError("method description is missing")
    if method.get("trace_ids_sha256") != _canonical_sha256(committed_trace_ids):
        raise DiagnosticError("trace manifest commitment mismatch")

    if verify_files:
        if str(repo_root.resolve()) not in sys.path:
            sys.path.insert(0, str(repo_root.resolve()))
        from minaudit.evaluator import load_questions_v2

        expected_question_ids = [
            question.qid
            for question in load_questions_v2(repo_root.resolve() / QUESTION_PATH)
        ]
    else:
        if not rule_rows:
            raise DiagnosticError("rule-AEP rows are empty")
        first_question_rows = rule_rows[0].get("question_records")
        if not isinstance(first_question_rows, list):
            raise DiagnosticError("rule-AEP question records are missing")
        expected_question_ids = [str(record.get("qid") or "") for record in first_question_rows]
    if method.get("question_count") != len(expected_question_ids):
        raise DiagnosticError("method question count mismatch")
    if method.get("question_ids_sha256") != _canonical_sha256(expected_question_ids):
        raise DiagnosticError("question-set commitment mismatch")

    row_specs = (
        (rule_rows, "rule_aep", False),
        (answerability_rows, "answerability_oracle", False),
        (predicate_rows, "checker_preserving_predicate_oracle", True),
    )
    for rows, method_name, gate_applied in row_specs:
        observed_trace_ids = [row.get("trace_id") for row in rows]
        if observed_trace_ids != committed_trace_ids:
            raise DiagnosticError(
                f"{method_name} trace IDs differ from committed manifest"
            )
        for trace_id, row in zip(committed_trace_ids, rows, strict=True):
            if not isinstance(row, dict):
                raise DiagnosticError(f"{method_name}/{trace_id} row is not an object")
            _validate_trace_row(
                row,
                expected_trace_id=trace_id,
                expected_method=method_name,
                expected_question_ids=expected_question_ids,
                budget_gate_applied=gate_applied,
            )

    recomputed_results = {
        "rule_aep": _aggregate_union_rows(rule_rows),
        "answerability_oracle": _aggregate_union_rows(answerability_rows),
        "checker_preserving_predicate_oracle": _aggregate_predicate_rows(
            predicate_rows
        ),
    }
    if results != recomputed_results:
        raise DiagnosticError("stored results differ from per-trace evidence rows")
    rule_result = results["rule_aep"]
    answerability_result = results["answerability_oracle"]
    predicate_result = results["checker_preserving_predicate_oracle"]
    if {
        (result["n_traces"], result["n_in_scope"], result["n_all_applicable"])
        for result in results.values()
    } != {
        (
            len(committed_trace_ids),
            rule_result["n_in_scope"],
            rule_result["n_all_applicable"],
        )
    }:
        raise DiagnosticError("method trace/question denominators differ")
    if method.get("scoring_unit", {}).get("denominator") != rule_result["n_in_scope"]:
        raise DiagnosticError("method scoring denominator differs from replayed rows")
    if method.get("all_pair_denominator", {}).get("denominator") != rule_result[
        "n_all_applicable"
    ]:
        raise DiagnosticError("method all-pair denominator differs from replayed rows")
    if method.get("independent_unit", {}).get("count") != len(committed_trace_ids):
        raise DiagnosticError("method independent-unit count differs from manifest")
    if method.get("budget_denominator", {}).get("denominator") != len(
        committed_trace_ids
    ):
        raise DiagnosticError("method budget denominator differs from manifest")

    observed_counts = {
        "trace_count": rule_result["n_traces"],
        "in_scope_count": rule_result["n_in_scope"],
        "all_applicable_count": rule_result["n_all_applicable"],
        "rule_aep_correct": rule_result["n_correct"],
        "rule_aep_wrong": rule_result["n_wrong"],
        "rule_aep_full_contract_failures": rule_result[
            "n_full_contract_failures"
        ],
        "rule_aep_abstentions": rule_result["n_abstentions"],
        "rule_aep_decisive_without_valid_substantive_citation": rule_result[
            "n_decisive_without_valid_substantive_citation"
        ],
        "rule_aep_traces_within_budget": rule_result["exposure"][
            "traces_at_or_below_budget"
        ]["numerator"],
        "answerability_oracle_correct": answerability_result["n_correct"],
        "predicate_oracle_correct_at_budget": predicate_result[
            "n_correct_at_budget"
        ],
    }
    claim_check = document.get("claim_check")
    if not isinstance(claim_check, dict) or claim_check.get(
        "status"
    ) != "observed_values_recomputed_without_expected_count_constants":
        raise DiagnosticError("claim-check status is invalid")
    if claim_check.get("observed_counts") != observed_counts:
        raise DiagnosticError("claim-check counts differ from replayed rows")
    _check_fraction(
        rule_result["accuracy"],
        rule_result["n_correct"],
        rule_result["n_in_scope"],
    )
    _check_fraction(
        answerability_result["accuracy"],
        answerability_result["n_correct"],
        answerability_result["n_in_scope"],
    )
    _check_fraction(
        predicate_result["accuracy_at_budget"],
        predicate_result["n_correct_at_budget"],
        predicate_result["n_in_scope"],
    )


def verify_document(
    document: Mapping[str, Any], repo_root: Path = ROOT
) -> None:
    """Reexecute every mechanism and compare every artifact field to replay."""

    validate_document(document, repo_root, verify_files=True)
    replayed = build_document(repo_root)
    _assert_fieldwise_equal(
        replayed["evidence_rows"], document["evidence_rows"], path="evidence_rows"
    )
    _assert_fieldwise_equal(replayed["results"], document["results"], path="results")
    _assert_fieldwise_equal(replayed, document, path="document")


def _assert_output_path(output_path: Path, repo_root: Path) -> Path:
    output_path = output_path.expanduser().resolve()
    allowed_root = (
        repo_root / "artifacts/scenario_first/controlled_mechanism_diagnostic"
    ).resolve()
    if output_path.parent != allowed_root or output_path.suffix != ".json":
        raise DiagnosticError(f"output must be a JSON file directly under {allowed_root}")
    return output_path


def write_document(
    document: Mapping[str, Any],
    output_path: Path = DEFAULT_ARTIFACT,
    repo_root: Path = ROOT,
) -> Path:
    output_path = _assert_output_path(output_path, repo_root.resolve())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", dir=output_path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(_json_text(document))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output_path


def _load_document(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DiagnosticError(f"cannot read diagnostic artifact {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise DiagnosticError("diagnostic artifact must be a JSON object")
    return document


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or verify the offline E13 controlled diagnostic artifact"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    if args.verify_only:
        document = _load_document(args.output)
        verify_document(document, ROOT)
        print(
            json.dumps(
                {
                    "status": "verified",
                    "artifact": str(args.output.resolve()),
                    "artifact_fingerprint_sha256": document["artifact_fingerprint"][
                        "sha256"
                    ],
                },
                sort_keys=True,
            )
        )
        return 0

    document = build_document(ROOT)
    validate_document(document, ROOT, verify_files=True)
    output = write_document(document, args.output, ROOT)
    print(
        json.dumps(
            {
                "status": document["status"],
                "artifact": str(output),
                "artifact_fingerprint_sha256": document["artifact_fingerprint"][
                    "sha256"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
