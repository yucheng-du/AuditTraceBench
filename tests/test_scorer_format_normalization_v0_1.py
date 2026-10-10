"""Regression checks for the format-only correction and retained-output replay."""
from __future__ import annotations

import copy
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from audittracebench.scenario_first import trail
from audittracebench.scenario_first import citation_format_normalization_v0_1 as correction

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'format_replay', ROOT / 'experiments/run_scorer_format_normalization_v0_1.py'
)
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


def view(value=None):
    return {'nodes': [{'node_id': 'n1', 'output': {'hashes': value or {'text': 'AbC123'}}}]}


def cite(quote='text=AbC123', **overrides):
    return {'view_node_id': 'n1', 'field_path': 'output.hashes', 'quote': quote, **overrides}


@pytest.mark.parametrize('quote', ['text=AbC123', 'text: AbC123', '"text": "AbC123"'])
def test_actual_production_evidence_path_accepts_lossless_dictionary_entry(quote):
    citation, public = cite(quote), view()
    assert not trail._quote_supported(citation, public)
    assert trail._evidence_supported({'cited_evidence': [citation]}, public)


@pytest.mark.parametrize('citation', [
    cite(view_node_id='wrong'), cite(field_path='output.missing'),
    cite('wrong=AbC123'), cite('text=wrong'), cite('text=AbC'),
    cite('text=abc123'), cite('text=AbC123 plus'),
    cite('"text": "AbC123", "text": "AbC123"'),
])
def test_actual_production_path_rejects_wrong_identity_or_fact(citation):
    assert not trail._evidence_supported({'cited_evidence': [citation]}, view())


@pytest.mark.parametrize(('quote', 'value'), [
    ('a=b=c', {'a': 'b=c', 'a=b': 'c'}),
    ('a: b: c', {'a': 'b: c', 'a: b': 'c'}),
    ('text=AbC123', {'_hash': 'hidden', 'text': 'AbC123'}),
])
def test_actual_production_path_rejects_ambiguous_or_hidden_dictionary(quote, value):
    assert not trail._evidence_supported({'cited_evidence': [cite(quote)]}, view(value))


def test_original_citation_count_policy_and_strict_formats_unchanged():
    public = view()
    assert trail._evidence_supported({'cited_evidence': [cite('AbC123')]}, public)
    assert not trail._evidence_supported({'cited_evidence': []}, public)
    assert not trail._evidence_supported(
        {'cited_evidence': [cite(), cite(view_node_id='missing')]}, public
    )


def test_wrapper_restores_original_quote_function_after_exception():
    original = trail._quote_supported
    with pytest.raises(RuntimeError):
        with correction.normalized_quote_check():
            assert trail._quote_supported(cite(), view())
            raise RuntimeError('interrupted scoring')
    assert trail._quote_supported is original
    assert not trail._quote_supported(cite(), view())


@pytest.fixture(scope='module')
def population():
    path = replay.DEFAULT_PRIVATE_ROOT / 'packets.jsonl'
    if not path.exists():
        pytest.skip('retained private model responses are not distributed')
    receipt = json.loads((replay.DEFAULT_OUTPUT / 'population_summary.json').read_text())
    assert replay.digest(path) == receipt['private_packets_sha256']
    return [json.loads(line) for line in path.read_text().splitlines()], receipt


def test_retained_current_population_and_no_score_decreases(population):
    records, receipt = population
    assert len(records) == 1080
    assert sum(len(r['strict_items']) for r in records) == 4500
    assert receipt['strict_point_validation'] == {'cells': 56, 'max_abs_error': 0.0}
    assert len(receipt['raw_provenance']) == 12
    changed = Counter()
    for record in records:
        normalized = {i['claim_id']: i for i in record['normalized_items']}
        for item in record['strict_items']:
            after = normalized[item['claim_id']]
            assert item['answered'] == after['answered']
            assert item['accuracy_credit'] <= after['accuracy_credit']
            if item != after:
                changed[(record['model_id'], record['source'], record['method'])] += 1
                assert (item['accuracy_credit'], after['accuracy_credit']) == (0, 1)
    assert changed == {('claude-opus-5', 'trail', 'FullTrace'): 9,
                       ('claude-opus-5', 'trail', 'QueryAwareAEP'): 18}


def test_current_production_score_packet_recovers_all_27_real_format_cases(population):
    records, _ = population
    restored = 0
    for record in records:
        before = {i['claim_id']: i for i in record['strict_items']}
        changed = [i for i in record['normalized_items'] if i != before[i['claim_id']]]
        if not changed:
            continue
        assert record['source'] == 'trail'
        untouched = copy.deepcopy((record['output'], record['context']))
        score = trail.score_packet(record['output'], record['context'])
        scored = {item.claim_id: item for item in score.scores}
        for item in changed:
            assert scored[item['claim_id']].credit == 1
            assert scored[item['claim_id']].evidence_supported
            restored += 1
        assert (record['output'], record['context']) == untouched
    assert restored == 27


def test_replayed_intervals_and_replicate_ranges_are_present(population):
    _, receipt = population
    report = json.loads((replay.DEFAULT_OUTPUT / 'format_normalization.json').read_text())
    assert report['population_summary_sha256'] == replay.digest(replay.DEFAULT_OUTPUT / 'population_summary.json')
    assert len(report['policy_cells']) == 112
    assert report['new_model_calls'] == receipt['new_model_calls'] == 0
    cells = {(r['regime'], r['model_id'], r['method'], r['metric']): r for r in report['policy_cells']}
    for cell in cells.values():
        assert cell['replicate_min'] <= cell['replicate_mean'] + 1e-12
        assert cell['replicate_mean'] <= cell['replicate_max'] + 1e-12
        assert cell['two_stage_ci_lower'] <= cell['two_stage_ci_upper']
    for model in replay.MODELS:
        key = ('normalized', model, 'QueryAwareAEP', 'supported_answer_rate')
        assert cells[key]['replicate_mean'] == pytest.approx(0.8518518518518517)
    for row in report['queryaware_minus_metadataonly']:
        if row['regime'] == 'normalized' and row['metric'] == 'supported_answer_rate':
            assert row['delta'] == pytest.approx(0.1843772482661371)
            assert row['primary_ci_lower'] > 0
