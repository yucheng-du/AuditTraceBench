import json
from pathlib import Path
import pytest
from experiments import run_opus_arr_october as run


def test_only_main_table_cells_have_new_identities():
    cells = run.schedule()
    assert len(cells) == 6
    assert sum(c.expected_batches for c in cells) == 54
    assert sum(c.expected_rows for c in cells) == 540
    assert all(c.execution_id.startswith('opus5-arr-october-') for c in cells)
    assert {c.condition for c in cells} == {'primary-v02-fixed-three', 'primary-v02-query-aware-aep', 'core-five-controls'}


@pytest.mark.parametrize('claims', [
    [{'claim_id': 'c', 'verdict': 'unknown', 'cited_evidence': []}]*2,
    [],
    [{'claim_id': 'x', 'verdict': 'unknown', 'cited_evidence': []}],
    [{'claim_id': 'c', 'verdict': 'wrong', 'cited_evidence': []}],
    [{'claim_id': 'c', 'verdict': 'unknown', 'cited_evidence': 'none'}],
])
def test_response_contract_fails_before_scoring(claims):
    text = json.dumps({'packet_id': 'p', 'output': {'claims': claims}})
    with pytest.raises(ValueError):
        run.validate_answers(text, {'packet_ids': ['p'], 'n_packets_sampled': 1},
                             [{'packet_id': 'p', 'audit_claims': [{'claim_id': 'c'}]}])


def test_valid_abstention_is_accepted_without_performance_filter():
    text = json.dumps({'packet_id': 'p', 'output': {'claims': [
        {'claim_id': 'c', 'verdict': 'unknown', 'cited_evidence': []}]}})
    result = run.validate_answers(text, {'packet_ids': ['p'], 'n_packets_sampled': 1},
                                 [{'packet_id': 'p', 'audit_claims': [{'claim_id': 'c'}]}])
    assert json.loads(result)['output']['claims'][0]['verdict'] == 'unknown'


def test_existing_reservation_is_not_reinvoked(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('provider must not be called')
    monkeypatch.setattr(run.runtime, 'invoke', forbidden)
    base = tmp_path / 'attempt_01'
    base.mkdir()
    with pytest.raises(ValueError, match='cannot be duplicated'):
        run.invoke_saved('public prompt', base, 'not-called', {})


def test_transport_failure_retains_bytes_and_stops(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise run.runtime.InvocationFailure('failure', stdout='raw', stderr='err', returncode=1)
    monkeypatch.setattr(run.runtime, 'invoke', fail)
    base = tmp_path / 'attempt_01'
    with pytest.raises(run.runtime.InvocationFailure):
        run.invoke_saved('public prompt', base, 'not-called', {})
    assert (base / 'stdout.json').read_text() == 'raw'
    assert (base / 'stderr.txt').read_text() == 'err'
    assert json.loads((base / 'failure.json').read_text())['kind'] == 'transport_failure'
