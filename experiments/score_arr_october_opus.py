#!/usr/bin/env python3
"""Score six independently identified October Opus cells from retained raw.

Consumes a run manifest with model_id, effort, and six cells. Each cell has
block (fixed/aep/core), replicate_id, execution_id, outputs_path, sha256,
run_report_path and run_report_sha256. Absolute private input paths are allowed
but never copied into the public aggregate. All six receipts must be complete.
"""
from __future__ import annotations
import argparse, copy, json, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from experiments import recompute_arr_october_scoring as revision
from experiments import analyze_core_baseline_real_auditor as core
from experiments import analyze_real_auditor_replicates_v0_2 as wave
from experiments import run_scenario_first_aep_frontier as frontier
from experiments import build_core_results_table as table
from audittracebench.scenario_first.aep_packet_exposure import public_scenario_source_identity_sha256

EXECUTION_SCORER_SHA256=revision.sha(Path(__file__))

def validated_cells(manifest):
    if manifest.get('model_id')!='claude-opus-5' or manifest.get('effort')!='max':
        raise ValueError('October Opus model/effort identity is not the requested one')
    cells=manifest.get('cells') or []
    if len(cells)!=6 or Counter(c['block'] for c in cells)!={'fixed':2,'aep':2,'core':2}:
        raise ValueError('exactly two fixed, AEP and core cells are required')
    expected_replicates={'fixed':{'w2r01','w2r02'},'aep':{'aep-w2r01','aep-w2r02'},'core':{'r01','r02'}}
    for block, expected in expected_replicates.items():
        if {c['replicate_id'] for c in cells if c['block']==block}!=expected:
            raise ValueError('condition replicate identities are incomplete or duplicated')
    identities=[c['execution_id'] for c in cells]
    if len(set(identities))!=6:raise ValueError('execution identities are not unique')
    results=[]
    for cell in cells:
        out=Path(cell['outputs_path']);receipt_path=Path(cell['run_report_path'])
        if not out.is_absolute():out=ROOT/out
        if not receipt_path.is_absolute():receipt_path=ROOT/receipt_path
        if revision.sha(out)!=cell['sha256'] or revision.sha(receipt_path)!=cell['run_report_sha256']:
            raise ValueError('new raw or receipt hash mismatch')
        receipt=revision.load(receipt_path)
        if receipt.get('status')!='complete' or receipt.get('output_sha256')!=cell['sha256']:
            raise ValueError('cell receipt is incomplete or not bound to raw')
        conditions={'fixed':'primary-v02-fixed-three','aep':'primary-v02-query-aware-aep','core':'core-five-controls'}
        if (receipt['cell']['execution_id']!=cell['execution_id']
                or receipt['cell']['replicate_id']!=cell['replicate_id']
                or receipt['cell']['condition']!=conditions[cell['block']]):
            raise ValueError('receipt execution/condition/replicate identity differs')
        batches=receipt.get('batches') or []
        expected_batches={'fixed':9,'aep':3,'core':15}[cell['block']]
        if (len(batches)!=expected_batches
                or len({b['batch'] for b in batches})!=expected_batches
                or not all(b.get('tools_used') is False and b.get('execution_id')==cell['execution_id']
                           and any(str(m).startswith('claude-opus-5') for m in b.get('observed_model_usage_ids',[])) for b in batches)):
            raise ValueError('cell lacks complete observed Opus 5 batch identity')
        rows=[json.loads(line) for line in out.read_text().splitlines() if line.strip()]
        outputs={r['packet_id']:r for r in rows}
        if len(outputs)!=len(rows) or len(rows)!={'fixed':90,'aep':30,'core':150}[cell['block']]:
            raise ValueError('merged output count/uniqueness mismatch')
        results.append((cell,outputs,{'execution_id':cell['execution_id'],'block':cell['block'],'replicate_id':cell['replicate_id'],'output_sha256':cell['sha256'],'receipt_sha256':cell['run_report_sha256'],'calls':receipt['calls'],'batches':len(batches)}))
    return results


def score(manifest_path):
    manifest=revision.load(manifest_path);cells=validated_cells(manifest)
    frozen=frontier.validate_frozen_inputs();sample=revision.load(frontier.DEFAULT_SAMPLE_ROOT/'ai_auditor_public/manifest.json')
    unit_docs={(u['source'],u['unit_id']):u for u in sample['units']}
    contexts={};fixed_packets={};aep_packets={}
    for u in frozen.units:
        if u.source not in contexts:contexts[u.source]={r['packet_id']:r for r in frontier._read_jsonl(Path(u.scorer_module.CONTEXTS))}
    for path in table.SAMPLE_BATCHES.glob('*.json'):
        for p in revision.load(path)['packets']:fixed_packets[p['packet_id']]=p
    for path in (frontier.DEFAULT_AEP_ROOT/'batches').glob('*.json'):
        for p in revision.load(path)['packets']:aep_packets[(path.stem,public_scenario_source_identity_sha256(path.stem,p))]=p
    public_manifest=revision.load(core.preparation.PUBLIC_ROOT/'manifest.json');core_packets=core._public_packets(public_manifest)
    routes=revision.load(core.preparation.ARTIFACT_ROOT/'materialization_manifest.json')['routes']
    units_by_source_packet={(u.source,u.full_packet['packet_id']):u for u in frozen.units}
    primary_rows=[];core_rows=[];provenance=[];core_ids=[]
    for cell,outputs,provenance_row in cells:
        provenance.append(provenance_row);block=cell['block'];rid=cell['replicate_id'];consumed=set()
        if block=='core':
            core_ids.append(rid);groups=defaultdict(list)
            for route in routes:
                u=units_by_source_packet[(route['source'],route['source_packet_id'])];p=core_packets[route['packet_id']]
                ctx=copy.deepcopy(u.scorer_context);ctx.update(packet_id=p['packet_id'],policy='SparseFrontier',public_policy='SparseFrontier',public_order='none',public_view=copy.deepcopy(p['public_view']))
                values,_=revision.metrics(u.scorer_module,p,outputs[p['packet_id']],ctx);consumed.add(p['packet_id']);groups[(u.source,u.cluster_id,route['method'])].append(values)
            for (source,cluster,method),values in groups.items():
                core_rows.append({'model_id':manifest['model_id'],'effort':manifest['effort'],'harness':'claude','replicate_id':rid,'source':source,'cluster':cluster,'method':method,**{m:sum(v[m] for v in values)/len(values) for m in core.METRICS}})
        else:
            for u in frozen.units:
                for method in (('FullTrace','MetadataOnly','RedactAll') if block=='fixed' else ('QueryAwareAEP',)):
                    if block=='fixed':
                        pid=unit_docs[(u.source,u.unit_id)]['packet_ids_by_policy'][method];p=fixed_packets[pid];ctx=wave._aligned_fixed_context(packet=p,context=copy.deepcopy(contexts[u.source][pid]),label=pid)
                    else:
                        p=aep_packets[(u.source,public_scenario_source_identity_sha256(u.source,u.full_packet))];pid=p['packet_id'];ctx=copy.deepcopy(u.scorer_context);ctx.update(packet_id=pid,policy=p['disclosure_policy'],public_policy=p['disclosure_policy'],public_view=copy.deepcopy(p['public_view']))
                    values,_=revision.metrics(u.scorer_module,p,outputs[pid],ctx);consumed.add(pid)
                    primary_rows.append(wave.ClusterMetricRow(model_id=manifest['model_id'],effort=manifest['effort'],replicate_id=rid,source=u.source,cluster=u.cluster_id,method=method,**values))
        if consumed!=set(outputs):raise ValueError('new run contains missing or unexpected packet IDs')
    kw={'seed':wave.BOOTSTRAP_SEED,'n_resamples':wave.BOOTSTRAP_RESAMPLES,'confidence':wave.BOOTSTRAP_CONFIDENCE}
    run=wave._run_level_tables(primary_rows,**kw);policies,deltas=wave._across_replicate_tables(primary_rows,run,**kw)
    primary=revision.stamp({'schema_version':'arr_october_new_opus_primary_v1','model_id':manifest['model_id'],'status':'complete','independent_execution':True,'run_manifest_sha256':revision.sha(manifest_path),'condition_replicate_estimates':run,'policy_cells':policies,'across_condition_unpaired_deltas':deltas,'paired_cluster_sensitivity':revision.paired_summary(primary_rows,deltas),'raw_provenance':provenance,'private_rows_serialized':False})
    cm={'models':[{'model_id':manifest['model_id'],'effort':manifest['effort'],'replicate_ids':core_ids}]}
    reps,policies=core._analyze_cluster_rows(core_rows,cm)
    core_result=revision.stamp({'schema_version':'arr_october_new_opus_core_v1','status':'complete','model_id':manifest['model_id'],'independent_execution':True,'run_manifest_sha256':revision.sha(manifest_path),'replicate_cells':reps,'policy_cells':policies,'raw_provenance':provenance})
    if revision.sha(Path(__file__))!=EXECUTION_SCORER_SHA256:
        raise RuntimeError('Opus scoring entrypoint changed during computation')
    for obj in (primary,core_result):
        obj['new_model_calls']=sum(r['calls'] for r in provenance)
        obj['external_model_calls_by_scorer']=0
        obj['code_sha256']['experiments/score_arr_october_opus.py']=EXECUTION_SCORER_SHA256
    revision.write(revision.OUT/'models/opus5_new_primary.json',primary);revision.write(revision.OUT/'models/opus5_new_core.json',core_result)
    return primary,core_result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run_manifest',type=Path);args=parser.parse_args();score(args.run_manifest);print('October Opus primary/core scoring complete')
if __name__=='__main__':main()
