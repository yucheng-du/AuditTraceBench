#!/usr/bin/env python3
"""Recompute current-paper scores with only lossless quote-format normalization.

The original scoring contract and raw responses are retained. This version adds
exact string dictionary-entry representations, uniformly across both models and
all seven methods. Public outputs contain aggregates and hash provenance only.
No target/role/relation or supplementary-citation rule is introduced.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import importlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SCIENTIFIC_ROOT = REPO
DEFAULT_PRIVATE_ROOT = Path('<private-root>/scorer_format_normalization_v0_1')
DEFAULT_OUTPUT = REPO / 'artifacts/scenario_first/scorer_format_normalization_v0_1'
DEFAULT_OPUS_INTERFACE = Path('<private-root>/arr-october-2026-10-08/opus-rerun-v1/scoring_interface.json')
METHODS = ('FullTrace', 'MetadataOnly', 'RedactAll', 'SeededRandom', 'QueryAgnosticRosterFirst', 'LexicalRetrieval', 'QueryAwareAEP')
MODELS = {'gpt-5.6-sol': 'ultra', 'claude-opus-5': 'max'}
SCHEMA = 'scorer_format_normalization_v0.1'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + '\n')


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_runtime(scientific_root: Path) -> dict[str, Any]:
    root = scientific_root.resolve()
    sys.path.insert(0, str(root))
    names = {
        'revision': 'experiments.recompute_arr_october_scoring',
        'opus': 'experiments.score_arr_october_opus',
        'core': 'experiments.analyze_core_baseline_real_auditor',
        'wave': 'experiments.analyze_real_auditor_replicates_v0_2',
        'frontier': 'experiments.run_scenario_first_aep_frontier',
        'table': 'experiments.build_core_results_table',
        'paired': 'experiments.analyze_primary_paired_sensitivity_v0_1',
        'exposure': 'audittracebench.scenario_first.aep_packet_exposure',
        'trail': 'audittracebench.scenario_first.trail',
        'binding': 'audittracebench.scenario_first.exact_string_dict_entry_binding_v0_1',
    }
    runtime = {key: importlib.import_module(name) for key, name in names.items()}
    for key, module in runtime.items():
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ValueError(f'{key} was imported from another scientific version')
    wrapper_path = REPO / 'audittracebench/scenario_first/citation_format_normalization_v0_1.py'
    spec = importlib.util.spec_from_file_location('_format_normalization', wrapper_path)
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    if wrapper.trail is not runtime['trail']:
        raise ValueError('format correction and scorer use different trail modules')
    main_matcher = REPO / 'audittracebench/scenario_first/exact_string_dict_entry_binding_v0_1.py'
    if digest(main_matcher) != digest(Path(runtime['binding'].__file__)):
        raise ValueError('format matcher differs from the version used for replay')
    runtime['format'] = wrapper
    return runtime


def stable_record_id(model: str, replicate: str, block: str, ordinal: int) -> str:
    """Stable opaque ID; no witness, source ID, text, or output enters the hash."""
    return 'sv1-' + canonical_digest([SCHEMA, model, replicate, block, ordinal])[:24]


def average(values):
    values = list(values)
    if not values:
        raise ValueError('empty mean')
    return sum(values) / len(values)


def cluster_rows(records, regime: str, metrics):
    groups = collections.defaultdict(list)
    for row in records:
        key = tuple(row[k] for k in ('model_id', 'effort', 'replicate_id', 'source', 'cluster', 'method'))
        groups[key].append(row[regime + '_metrics'])
    result = []
    for key, values in sorted(groups.items()):
        row = dict(zip(('model_id', 'effort', 'replicate_id', 'source', 'cluster', 'method'), key))
        expected = 3 if row['method'] == 'SeededRandom' else 1
        if len(values) != expected:
            raise ValueError(f'incorrect selector seed multiplicity: {row["method"]}')
        row.update({metric: average(value[metric] for value in values) for metric in metrics})
        result.append(row)
    return result


def policy_points(rows, metrics):
    result = {}
    for model in MODELS:
        for method in METHODS:
            subset = [r for r in rows if (r['model_id'], r['method']) == (model, method)]
            if len(subset) != 60:
                raise ValueError('each model/method must contain 30 clusters times 2 replicates')
            result[(model, method)] = {}
            for metric in metrics:
                source_groups = collections.defaultdict(list)
                for row in subset:
                    source_groups[(row['replicate_id'], row['source'])].append(row[metric])
                replicate_groups = collections.defaultdict(list)
                for (replicate, source), values in source_groups.items():
                    replicate_groups[replicate].append(average(values))
                if len(replicate_groups) != 2 or any(len(v) != 3 for v in replicate_groups.values()):
                    raise ValueError('incomplete source/replicate matrix')
                result[(model, method)][metric] = average(average(v) for v in replicate_groups.values())
    return result


def current_reports(runtime):
    out = runtime['revision'].OUT
    paths = [out / 'models' / name for name in ('primary.json', 'core.json', 'opus5_new_primary.json', 'opus5_new_core.json')]
    documents = [load_json(p) for p in paths]
    cells = {}
    for document in documents:
        for cell in document['policy_cells']:
            if cell['model_id'] in MODELS:
                key = (cell['model_id'], cell['method'], cell['metric'])
                if key in cells:
                    raise ValueError('duplicate current-paper comparison cell')
                cells[key] = cell
    return paths, documents, cells


def export_records(args, runtime):
    rev, frontier, core, wave, table = (runtime[k] for k in ('revision', 'frontier', 'core', 'wave', 'table'))
    frozen = frontier.validate_frozen_inputs()
    identity = runtime['exposure'].public_scenario_source_identity_sha256
    contexts, fixed_packets, aep_packets = {}, {}, {}
    for unit in frozen.units:
        if unit.source not in contexts:
            contexts[unit.source] = {r['packet_id']: r for r in frontier._read_jsonl(Path(unit.scorer_module.CONTEXTS))}
    sample = rev.load(frontier.DEFAULT_SAMPLE_ROOT / 'ai_auditor_public/manifest.json')
    unit_docs = {(u['source'], u['unit_id']): u for u in sample['units']}
    for path in sorted(table.SAMPLE_BATCHES.glob('*.json')):
        for packet in rev.load(path)['packets']:
            fixed_packets[packet['packet_id']] = packet
    for path in sorted((frontier.DEFAULT_AEP_ROOT / 'batches').glob('*.json')):
        for packet in rev.load(path)['packets']:
            aep_packets[(path.stem, identity(path.stem, packet))] = packet
    core_input_validation = core.preparation._validate_existing()
    core_public_manifest = rev.load(core.preparation.PUBLIC_ROOT / 'manifest.json')
    core_packets = core._public_packets(core_public_manifest)
    routes = rev.load(core.preparation.ARTIFACT_ROOT / 'materialization_manifest.json')['routes']
    units_by_packet = {(u.source, u.full_packet['packet_id']): u for u in frozen.units}
    accepted = rev.locks()
    provenance = []
    cells = []
    manifest_path = args.scientific_root / 'artifacts/scenario_first/real_auditor_replicates_v0_2/input_manifest.json'
    primary_manifest = rev.load(manifest_path)
    gpt_models = [m for m in primary_manifest['models'] if m['model_id'] == 'gpt-5.6-sol' and m['effort'] == 'ultra']
    if len(gpt_models) != 1:
        raise ValueError('GPT model identity unavailable')
    for replicate in gpt_models[0]['replicates']:
        for block in ('fixed', 'aep'):
            path = args.scientific_root / replicate[block + '_outputs']
            out = rev.accepted_rows(path, accepted, provenance)
            provenance[-1].update(model_id='gpt-5.6-sol', block=block, replicate_id=replicate[block + '_replicate_id'])
            receipt = args.scientific_root / replicate[block + '_run_report']
            provenance[-1]['receipt_sha256'] = digest(receipt)
            cells.append(({'model_id': 'gpt-5.6-sol', 'effort': 'ultra', 'replicate_id': replicate[block + '_replicate_id'], 'block': block}, out))
    core_manifest = rev.load(core.preparation.ARTIFACT_ROOT / 'input_manifest.json')
    gpt_core = [m for m in core_manifest['models'] if m['model_id'] == 'gpt-5.6-sol' and m['effort'] == 'ultra']
    if len(gpt_core) != 1:
        raise ValueError('GPT core model identity unavailable')
    for replicate in gpt_core[0]['replicate_ids']:
        path = core.preparation.ARTIFACT_ROOT / 'runs/gpt_5.6_sol_ultra' / replicate / 'auditor_outputs.jsonl'
        out = rev.accepted_rows(path, accepted, provenance)
        provenance[-1].update(model_id='gpt-5.6-sol', block='core', replicate_id=replicate)
        cells.append(({'model_id': 'gpt-5.6-sol', 'effort': 'ultra', 'replicate_id': replicate, 'block': 'core'}, out))
    for cell, out, prov in runtime['opus'].validated_cells(rev.load(args.opus_interface)):
        provenance.append({'model_id': 'claude-opus-5', **prov})
        cells.append(({'model_id': 'claude-opus-5', 'effort': 'max', **cell}, out))
    records = []
    def add(cell, unit, packet, output, context, method, route, ordinal):
        strict, strict_items = rev.metrics(unit.scorer_module, packet, output, context)
        with runtime['format'].normalized_quote_check():
            normalized, normalized_items = rev.metrics(unit.scorer_module, packet, output, context)
        records.append({
            'record_id': stable_record_id(cell['model_id'], cell['replicate_id'], cell['block'], ordinal),
            'model_id': cell['model_id'], 'effort': cell['effort'], 'replicate_id': cell['replicate_id'],
            'block': cell['block'], 'source': unit.source, 'cluster': unit.cluster_id,
            'unit_id': unit.unit_id, 'method': method, 'seed': route.get('selector_seed') if route else None,
            'route': route, 'scorer_module': unit.scorer_module.__name__,
            'packet': packet, 'output': output, 'context': context,
            'strict_items': strict_items, 'normalized_items': normalized_items,
            'strict_metrics': strict, 'normalized_metrics': normalized,
        })
    for cell, outputs in cells:
        consumed = set()
        if cell['block'] == 'core':
            for ordinal, route in enumerate(sorted(routes, key=lambda r: r['packet_id'])):
                unit = units_by_packet[(route['source'], route['source_packet_id'])]
                packet = core_packets[route['packet_id']]
                context = copy.deepcopy(unit.scorer_context)
                context.update(packet_id=packet['packet_id'], policy='SparseFrontier', public_policy='SparseFrontier', public_order='none', public_view=copy.deepcopy(packet['public_view']))
                add(cell, unit, packet, outputs[packet['packet_id']], context, route['method'], route, ordinal)
                consumed.add(packet['packet_id'])
        else:
            ordinal = 0
            for unit in sorted(frozen.units, key=lambda u: (u.source, u.unit_id)):
                for method in (('FullTrace', 'MetadataOnly', 'RedactAll') if cell['block'] == 'fixed' else ('QueryAwareAEP',)):
                    if cell['block'] == 'fixed':
                        pid = unit_docs[(unit.source, unit.unit_id)]['packet_ids_by_policy'][method]
                        packet = fixed_packets[pid]
                        context = wave._aligned_fixed_context(packet=packet, context=copy.deepcopy(contexts[unit.source][pid]), label=pid)
                    else:
                        packet = aep_packets[(unit.source, identity(unit.source, unit.full_packet))]
                        pid = packet['packet_id']
                        context = copy.deepcopy(unit.scorer_context)
                        context.update(packet_id=pid, policy=packet['disclosure_policy'], public_policy=packet['disclosure_policy'], public_view=copy.deepcopy(packet['public_view']))
                    add(cell, unit, packet, outputs[pid], context, method, None, ordinal)
                    ordinal += 1
                    consumed.add(pid)
        if consumed != set(outputs):
            raise ValueError('retained output packet set differs from the complete public packet set')
    if len(records) != 1080 or len({r['record_id'] for r in records}) != 1080:
        raise ValueError('exported packet population count/identity mismatch')
    paths, documents, expected = current_reports(runtime)
    points = policy_points(cluster_rows(records, 'strict', core.METRICS), core.METRICS)
    errors = []
    for (model, method), values in points.items():
        for metric, value in values.items():
            errors.append(abs(value - expected[(model, method, metric)]['replicate_mean']))
    if len(errors) != 56 or max(errors) > 1e-12:
        raise ValueError('strict replay does not reproduce all current-paper policy cells')
    args.private_root.mkdir(parents=True, exist_ok=True)
    private_path = args.private_root / 'packets.jsonl'
    with private_path.open('w') as handle:
        for record in sorted(records, key=lambda r: r['record_id']):
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=True, separators=(',', ':')) + '\n')
    count_groups = collections.Counter((r['model_id'], r['source'], r['method']) for r in records)
    claim_groups = collections.Counter()
    states = collections.Counter()
    transitions = collections.Counter()
    for record in records:
        claim_groups[(record['model_id'], record['source'], record['method'])] += len(record['strict_items'])
        right = {i['claim_id']: i for i in record['normalized_items']}
        for item in record['strict_items']:
            credit, answered = item['accuracy_credit'], item['answered']
            status = 'abstention' if not answered else 'full_credit' if credit == 1 else 'zero_credit' if credit == 0 else 'partial_credit'
            states[(record['model_id'], record['source'], record['method'], status)] += 1
            after = right[item['claim_id']]
            if item != after:
                transitions[(record['model_id'], record['source'], record['method'], credit, after['accuracy_credit'])] += 1
    code_paths = set(rev.CODE_PATHS)
    code_paths.update(str(Path(m.__file__).relative_to(args.scientific_root)) for k, m in runtime.items() if k != 'format')
    for unit in frozen.units:
        code_paths.add(str(Path(unit.scorer_module.__file__).relative_to(args.scientific_root)))
    manifest = {
        'schema_version': SCHEMA, 'analysis_role': 'versioned_format_correction_original_scores_retained',
        'models': MODELS, 'methods': list(METHODS), 'packets': len(records),
        'claim_records': sum(claim_groups.values()), 'independent_clusters': 30, 'unique_claims_per_replicate': 125,
        'replicates_per_condition': 2, 'selector_seed_aggregation': 'three seeded-random routes averaged within source-cluster and model replicate before source macros',
        'private_packets_sha256': digest(private_path), 'raw_output_files': len(provenance),
        'raw_provenance': provenance, 'strict_point_validation': {'cells': len(errors), 'max_abs_error': max(errors)},
        'current_paper_reports': [{'path': str(p.relative_to(args.scientific_root)), 'sha256': digest(p)} for p in paths],
        'scoring_interface_sha256': digest(args.opus_interface),
        'scientific_code_sha256': {p: digest(args.scientific_root / p) for p in sorted(code_paths)},
        'format_code_sha256': {str(p.relative_to(REPO)): digest(p) for p in (Path(runtime['format'].__file__), REPO / 'audittracebench/scenario_first/exact_string_dict_entry_binding_v0_1.py')},
        'public_and_context_input_lock': frozen.input_lock, 'script_sha256': digest(Path(__file__)),
        'core_public_input_validation': {'packets_checked': core_input_validation['packets_checked'], 'handoff_fingerprint': core_input_validation['handoff_fingerprint']},
        'additional_input_file_sha256': {str(p.relative_to(args.scientific_root)): digest(p) for p in sorted(set([manifest_path, core.preparation.ARTIFACT_ROOT / 'input_manifest.json', core.preparation.ARTIFACT_ROOT / 'materialization_manifest.json', core.preparation.PUBLIC_ROOT / 'manifest.json', *table.SAMPLE_BATCHES.glob('*.json'), *(frontier.DEFAULT_AEP_ROOT / 'batches').glob('*.json'), *[core.preparation.PUBLIC_ROOT / b['path'] for b in core_public_manifest['batches']]]))},
        'population_cells': [{'model_id': k[0], 'source': k[1], 'method': k[2], 'packets': v, 'claims': claim_groups[k]} for k, v in sorted(count_groups.items())],
        'strict_state_counts': [{'model_id': k[0], 'source': k[1], 'method': k[2], 'state': k[3], 'claims': v} for k, v in sorted(states.items())],
        'format_score_transitions': [{'model_id': k[0], 'source': k[1], 'method': k[2], 'strict_credit': k[3], 'normalized_credit': k[4], 'claims': v} for k, v in sorted(transitions.items())],
        'new_model_calls': 0, 'human_semantic_validation_completed': False,
        'public_record_level_material': False, 'legacy_opus_substitution': False,
    }
    write_json(args.output / 'population_summary.json', manifest)
    print(json.dumps({'stage': 'export_complete', 'private_packets': str(private_path), 'packets': len(records), 'claims': sum(claim_groups.values()), 'strict_point_validation': manifest['strict_point_validation']}, sort_keys=True), flush=True)
    return records, manifest


def report(records, manifest, args, runtime):
    comparison_regime = "normalized"
    core, wave, paired = (runtime[k] for k in ('core', 'wave', 'paired'))
    _, historical, expected = current_reports(runtime)
    historical_contrasts = {}
    for document in historical:
        for row in document.get('paired_cluster_sensitivity', []):
            if row['model_id'] in MODELS:
                historical_contrasts[(row['model_id'], row['metric'])] = row
    strict_clusters = cluster_rows(records, 'strict', core.METRICS)
    comparison_clusters = cluster_rows(records, comparison_regime, core.METRICS)
    for cluster in strict_clusters + comparison_clusters:
        if abs(cluster['response_rate'] - cluster['supported_answer_rate'] - cluster['overclaim_rate_all']) > 1e-12:
            raise ValueError('strict S/O response partition violated')
    cells, contrasts = [], []
    for regime, rows in (('strict', strict_clusters), (comparison_regime, comparison_clusters)):
        points = policy_points(rows, core.METRICS)
        dataclass_rows = [wave.ClusterMetricRow(**r) for r in rows]
        for model in MODELS:
            subset = [r for r in dataclass_rows if r.model_id == model]
            for method in METHODS:
                for metric in core.METRICS:
                    original = expected[(model, method, metric)]
                    values_equal = all(a[metric] == b[metric] for a, b in zip(strict_clusters, rows) if a['model_id'] == model and a['method'] == method)
                    cell = copy.deepcopy(original)
                    cell.update(regime=regime, interval_provenance='unchanged_verified_current_paper_interval')
                    if not values_equal:
                        if method in core.METHODS:
                            interval = core._two_stage_interval(rows, model_id=model, method=method, metric=metric)
                        else:
                            interval = wave._condition_two_stage_interval(subset, metric=metric, method=method, n_resamples=wave.BOOTSTRAP_RESAMPLES, confidence=wave.BOOTSTRAP_CONFIDENCE, seed=wave.BOOTSTRAP_SEED, label=f'{model}/{method}')
                        rep = collections.defaultdict(list)
                        for row in rows:
                            if (row['model_id'], row['method']) == (model, method):
                                rep[(row['replicate_id'], row['source'])].append(row[metric])
                        rp = collections.defaultdict(list)
                        for (rid, source), vals in rep.items():
                            rp[rid].append(average(vals))
                        rep_points = [average(v) for v in rp.values()]
                        cell.update(replicate_mean=interval['estimate'], replicate_sd=statistics.stdev(rep_points), replicate_min=min(rep_points), replicate_max=max(rep_points), two_stage_ci_lower=interval['lower'], two_stage_ci_upper=interval['upper'], interval_provenance='recomputed_existing_bootstrap_kernel_original_seed_labels')
                    if abs(cell['replicate_mean'] - points[(model, method)][metric]) > 1e-12:
                        raise ValueError('interval and aggregate point differ')
                    cells.append(cell)
            for metric in core.METRICS:
                original = historical_contrasts[(model, metric)]
                selected_methods = {'QueryAwareAEP', 'MetadataOnly'}
                values_equal = all(a[metric] == b[metric] for a, b in zip(strict_clusters, rows) if a['model_id'] == model and a['method'] in selected_methods)
                contrast = copy.deepcopy(original)
                contrast.update(regime=regime, interval_provenance='unchanged_verified_current_paper_interval')
                target, reference = (points[(model, method)][metric] for method in ('QueryAwareAEP', 'MetadataOnly'))
                if not values_equal:
                    paired_interval = paired.paired_interval(subset, metric=metric, label=f'{model}/primary_cluster_paired_sensitivity_v0_1')
                    independent = wave._independent_condition_difference_interval(subset, metric=metric, target_method='QueryAwareAEP', reference_method='MetadataOnly', n_resamples=wave.BOOTSTRAP_RESAMPLES, confidence=wave.BOOTSTRAP_CONFIDENCE, seed=wave.BOOTSTRAP_SEED, label=f'{model}/independent_conditions')
                    contrast.update(delta=paired_interval['estimate'], target_estimate=target, reference_estimate=reference, primary_ci_lower=independent['lower'], primary_ci_upper=independent['upper'], paired_ci_lower=paired_interval['lower'], paired_ci_upper=paired_interval['upper'], point_estimate_change=paired_interval['estimate']-original['delta'], effective_stream_seeds=paired_interval['effective_stream_seeds'], interval_provenance='recomputed_existing_bootstrap_kernels_original_seed_labels')
                if max(abs(contrast['delta'] - (target-reference)), abs(contrast['target_estimate']-target), abs(contrast['reference_estimate']-reference)) > 1e-12:
                    raise ValueError('contrast point differs from policy cells')
                contrasts.append(contrast)
        print(json.dumps({'stage': 'intervals_complete', 'regime': regime}), flush=True)
    output = {
        'schema_version': SCHEMA, 'analysis_role': 'versioned_format_correction_original_scores_retained',
        'population_summary_sha256': digest(args.output / 'population_summary.json'),
        'policy_cells': cells, 'queryaware_minus_metadataonly': contrasts,
        'bootstrap': {'primary_seed': wave.BOOTSTRAP_SEED, 'core_seed': core.BOOTSTRAP_SEED, 'resamples': wave.BOOTSTRAP_RESAMPLES, 'confidence': wave.BOOTSTRAP_CONFIDENCE, 'paired_interpretation': 'natural source clusters shared across conditions; model condition replicate draws remain independent'},
        'format_score_transitions': manifest['format_score_transitions'],
        'strict_preserved': True, 'new_model_calls': 0,
        'interpretation_boundary': 'Only equivalent quote serialization is corrected. All source verdict, answerability, target, role, relation, and citation-count rules remain unchanged. This replay is not independent human semantic validation.',
    }
    write_json(args.output / 'format_normalization.json', output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scientific-root', type=Path, default=DEFAULT_SCIENTIFIC_ROOT)
    parser.add_argument('--private-root', type=Path, default=DEFAULT_PRIVATE_ROOT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--opus-interface', type=Path, default=DEFAULT_OPUS_INTERFACE)
    parser.add_argument('--mode', choices=('export', 'report', 'all'), default='all')
    args = parser.parse_args()
    args.scientific_root = args.scientific_root.resolve()
    if args.private_root.resolve().is_relative_to(REPO):
        raise ValueError('record-level outputs must stay outside the repository')
    runtime = load_runtime(args.scientific_root)
    if args.mode in ('export', 'all'):
        records, manifest = export_records(args, runtime)
    else:
        manifest = load_json(args.output / 'population_summary.json')
        path = args.private_root / 'packets.jsonl'
        if digest(path) != manifest['private_packets_sha256']:
            raise ValueError('private packet export hash mismatch')
        for relative, expected in manifest['scientific_code_sha256'].items():
            if digest(args.scientific_root / relative) != expected:
                raise ValueError('scientific code version changed since export')
        for relative, expected in manifest['format_code_sha256'].items():
            if digest(REPO / relative) != expected:
                raise ValueError('format correction code version changed since export')
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if args.mode in ('report', 'all'):
        report(records, manifest, args, runtime)


if __name__ == '__main__':
    main()
