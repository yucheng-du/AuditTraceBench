#!/usr/bin/env python3
"""Versioned October scoring correction. Never edits retained runs or legacy artifacts.

Read accepted raw outputs only when their bytes match the historical reanalysis
manifest. Recompute strict S/O and source-scored utilities under the repaired code.
Missing raw is reported as unavailable, never reconstructed from model aggregates.
"""
from __future__ import annotations
import argparse, copy, gzip, hashlib, json, sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from experiments import run_scenario_first_aep_frontier as frontier
from experiments import run_scenario_first_selector_baseline as selectors
from experiments import build_core_results_table as table
from experiments import analyze_core_baseline_real_auditor as core
from experiments import analyze_real_auditor_replicates_v0_2 as wave
from experiments import run_query_signal_sensitivity as query
from audittracebench.scenario_first.aep_packet_exposure import public_scenario_source_identity_sha256

OUT=ROOT/'artifacts/scenario_first/arr_october_scoring_v1'
SCORING_VERSION='arr_october_2026_10_08_v1'
CODE_PATHS=tuple(sorted(set(query.CODE_FILES) | {
 'experiments/build_core_results_table.py','experiments/run_scenario_first_selector_baseline.py',
 'experiments/score_counterfactual_model_auditor_sample.py','experiments/recompute_arr_october_scoring.py',
 'experiments/analyze_real_auditor_replicates_v0_2.py','experiments/analyze_core_baseline_real_auditor.py',
 'experiments/analyze_primary_paired_sensitivity_v0_1.py',
 'audittracebench/scenario_first/support_contract_v0_2.py'}))
def load(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=True)+'\n')
EXECUTION_CODE_HASHES={str(p):sha(ROOT/p) for p in CODE_PATHS}
def stamp(obj):
 current={str(p):sha(ROOT/p) for p in CODE_PATHS}
 if current!=EXECUTION_CODE_HASHES:raise RuntimeError('scoring code changed during computation; refuse to attribute results to a later source version')
 obj['scoring_revision']=SCORING_VERSION
 obj['code_sha256']={**obj.get('code_sha256',{}),**EXECUTION_CODE_HASHES}
 obj['new_model_calls']=0
 obj['private_rows_serialized']=False
 return obj

def locks():
 doc=load(ROOT/'artifacts/scenario_first/real_auditor_metric_reanalysis_v0_1/input_manifest.json');result={}
 def walk(x):
  if isinstance(x,dict):
   if isinstance(x.get('path'),str) and x.get('sha256'):result[x['path']]=x['sha256']
   for v in x.values():walk(v)
  elif isinstance(x,list):
   for v in x:walk(v)
 walk(doc);return result

def accepted_rows(path,locked,provenance):
 path=Path(path);key=str(path.relative_to(ROOT))
 if key not in locked:raise ValueError(f'raw has no historical acceptance hash: {key}')
 digest=sha(path)
 if digest!=locked[key]:raise ValueError(f'retained input hash mismatch: {key}')
 rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
 provenance.append({'path':key,'sha256':digest,'rows':len(rows)})
 indexed={r['packet_id']:r for r in rows}
 if len(indexed)!=len(rows):raise ValueError('duplicate retained output packet')
 return indexed

def metrics(module,packet,output,ctx):
 module.assert_public_packet(packet)
 expected={c['claim_id'] for c in frontier._claim_contract(packet)}
 submitted=(output.get('output') or output).get('claims') or []
 if {c['claim_id'] for c in submitted}!=expected or len(submitted)!=len(expected):raise ValueError('retained output claim set mismatch')
 score=module.score_packet(output,ctx)
 if hasattr(score,'valid') and not score.valid:raise ValueError(str(score.errors))
 items=frontier._score_items(score)
 if {r['claim_id'] for r in items}!=expected:raise ValueError('scored claim set mismatch')
 summary=frontier.summarize_claim_items(items)
 return {m:float(summary[m]) for m in core.METRICS},items

def paired_summary(rows, deltas):
 from experiments.analyze_primary_paired_sensitivity_v0_1 import paired_interval
 output=[]
 for model_id in sorted({row.model_id for row in rows}):
  subset=[row for row in rows if row.model_id==model_id]
  for metric in wave.PRIMARY_METRICS:
   original=next(row for row in deltas if row['model_id']==model_id and row['metric']==metric)
   paired=paired_interval(subset,metric=metric,label=f"{model_id}/primary_cluster_paired_sensitivity_v0_1")
   output.append({'model_id':model_id,'effort':subset[0].effort,'metric':metric,'target_method':'QueryAwareAEP','reference_method':'MetadataOnly','delta':paired['estimate'],'target_estimate':paired['target_estimate'],'reference_estimate':paired['reference_estimate'],'primary_ci_lower':original['two_stage_ci_lower'],'primary_ci_upper':original['two_stage_ci_upper'],'paired_ci_lower':paired['lower'],'paired_ci_upper':paired['upper'],'point_estimate_change':0.0 if abs(paired['estimate']-original['delta_of_condition_means'])<1e-12 else paired['estimate']-original['delta_of_condition_means'],'effective_stream_seeds':paired['effective_stream_seeds']})
 return output

def rescore_models():
 frozen=frontier.validate_frozen_inputs();locked=locks();provenance=[];missing=[{'block':'primary','model_id':'claude-opus-5','status':'unavailable_raw','note':'Latest-harness Opus 5 private responses unavailable; historical Opus 4.8 below is a separate model and cannot substitute.'},{'block':'core','model_id':'claude-opus-5','status':'unavailable_raw','note':'Latest-harness Opus 5 private responses unavailable; new execution must have an independent run identity.'}]
 contexts={}
 for unit in frozen.units:
  if unit.source not in contexts:
   path=Path(unit.scorer_module.CONTEXTS)
   contexts[unit.source]={r['packet_id']:r for r in frontier._read_jsonl(path)}
 unit_by_source_packet={(u.source,u.full_packet['packet_id']):u for u in frozen.units}
 primary_manifest=load(wave.V0_2_INPUT_MANIFEST) if hasattr(wave,'V0_2_INPUT_MANIFEST') else load(ROOT/'artifacts/scenario_first/real_auditor_replicates_v0_2/input_manifest.json')
 sample_manifest=load(frontier.DEFAULT_SAMPLE_ROOT/'ai_auditor_public/manifest.json')
 sample_units={(r['source'],r['unit_id']):r for r in sample_manifest['units']}
 fixed_packets={}
 for path in table.SAMPLE_BATCHES.glob('*.json'):
  for p in load(path)['packets']:fixed_packets[p['packet_id']]=p
 aep_packets={}
 for path in (frontier.DEFAULT_AEP_ROOT/'batches').glob('*.json'):
  for p in load(path)['packets']:
   source=path.stem;aep_packets[(source,public_scenario_source_identity_sha256(source,p))]=p
 primary_rows=[];primary_claim_rows=[]
 for model in primary_manifest['models']:
  paths=[ROOT/r[k] for r in model['replicates'] for k in ('fixed_outputs','aep_outputs')]
  if not all(p.exists() for p in paths):
   missing.append({'block':'primary','model_id':model['model_id'],'status':'unavailable_raw','missing_paths':[str(p.relative_to(ROOT)) for p in paths if not p.exists()]});continue
  for rep in model['replicates']:
   outputs={kind:accepted_rows(ROOT/rep[kind+'_outputs'],locked,provenance) for kind in ('fixed','aep')}
   consumed={'fixed':set(),'aep':set()}
   for unit in frozen.units:
    su=sample_units[(unit.source,unit.unit_id)]
    for method in ('FullTrace','MetadataOnly','RedactAll','QueryAwareAEP'):
     kind='aep' if method=='QueryAwareAEP' else 'fixed'
     if kind=='fixed':
      pid=su['packet_ids_by_policy'][method];packet=fixed_packets[pid]
      ctx=copy.deepcopy(contexts[unit.source][pid])
      ctx=wave._aligned_fixed_context(packet=packet,context=ctx,label=pid)
     else:
      identity=public_scenario_source_identity_sha256(unit.source,unit.full_packet)
      packet=aep_packets[(unit.source,identity)];pid=packet['packet_id']
      ctx=copy.deepcopy(unit.scorer_context);ctx.update(packet_id=pid,policy=packet['disclosure_policy'],public_policy=packet['disclosure_policy'],public_view=copy.deepcopy(packet['public_view']))
     vals,items=metrics(unit.scorer_module,packet,outputs[kind][pid],ctx);consumed[kind].add(pid)
     rid=rep[kind+'_replicate_id']
     primary_rows.append(wave.ClusterMetricRow(model_id=model['model_id'],effort=model['effort'],replicate_id=rid,source=unit.source,cluster=unit.cluster_id,method=method,**vals))
     claim_types={c['claim_id']:c['claim_type'] for c in ctx['claims']}
     for item in items:
      v=frontier.summarize_claim_items([item]);primary_claim_rows.append(wave.ClaimMetricRow(model_id=model['model_id'],effort=model['effort'],replicate_id=rid,source=unit.source,cluster=unit.cluster_id,family=claim_types[item['claim_id']],method=method,**{m:float(v[m]) for m in core.METRICS}))
   if any(set(outputs[k])!=consumed[k] for k in consumed):raise ValueError('primary output packet-set mismatch')
 print('primary raw rescored',len(primary_rows),flush=True)
 kw={'seed':wave.BOOTSTRAP_SEED,'n_resamples':wave.BOOTSTRAP_RESAMPLES,'confidence':wave.BOOTSTRAP_CONFIDENCE}
 run=wave._run_level_tables(primary_rows,**kw);cells,deltas=wave._across_replicate_tables(primary_rows,run,**kw)
 sensitivity=wave._sensitivity_rows(primary_rows,primary_claim_rows)
 primary=stamp({'schema_version':'arr_october_primary_rescore_v1','status':'complete_for_available_raw','counts':{'clusters':30,'claims':125,'cluster_rows':len(primary_rows)},'condition_replicate_estimates':run,'policy_cells':cells,'across_condition_unpaired_deltas':deltas,'paired_cluster_sensitivity':paired_summary(primary_rows,deltas),'sensitivity':sensitivity,'across_sensitivity':wave._across_sensitivity(sensitivity),'overclaim':wave._overclaim_rows(primary_claim_rows),'unavailable':[m for m in missing if m['block']=='primary'],'raw_provenance':list(provenance)})
 write(OUT/'models/primary.json',primary)
 print('primary intervals complete',flush=True)
 manifest=load(core.preparation.ARTIFACT_ROOT/'input_manifest.json');public_manifest=load(core.preparation.PUBLIC_ROOT/'manifest.json');packets=core._public_packets(public_manifest);routes=load(core.preparation.ARTIFACT_ROOT/'materialization_manifest.json')['routes']
 models=[];cluster_rows=[]
 for model in manifest['models']:
  run_name='gpt_5.6_sol_ultra' if model['harness']=='codex' else 'claude_opus_4_8_max'
  paths=[core.preparation.ARTIFACT_ROOT/'runs'/run_name/r/'auditor_outputs.jsonl' for r in model['replicate_ids']]
  if not all(p.exists() for p in paths):
   missing.append({'block':'core','model_id':model['model_id'],'status':'unavailable_raw','missing_paths':[str(p.relative_to(ROOT)) for p in paths if not p.exists()]});continue
  models.append(model)
  for rid,path in zip(model['replicate_ids'],paths):
   outputs=accepted_rows(path,locked,provenance)
   if set(outputs)!=set(packets):raise ValueError('core output packet-set mismatch')
   groups=defaultdict(list)
   for route in routes:
    packet=packets[route['packet_id']];unit=unit_by_source_packet[(route['source'],route['source_packet_id'])]
    ctx=copy.deepcopy(unit.scorer_context);ctx.update(packet_id=packet['packet_id'],policy='SparseFrontier',public_policy='SparseFrontier',public_order='none',public_view=copy.deepcopy(packet['public_view']))
    vals,_=metrics(unit.scorer_module,packet,outputs[packet['packet_id']],ctx)
    groups[(unit.source,unit.cluster_id,route['method'])].append(vals)
   for (source,cluster,method),values in groups.items():
    cluster_rows.append({'model_id':model['model_id'],'effort':model['effort'],'harness':model['harness'],'replicate_id':rid,'source':source,'cluster':cluster,'method':method,**{m:sum(v[m] for v in values)/len(values) for m in core.METRICS}})
 print('core raw rescored',len(cluster_rows),flush=True)
 reps,cells=core._analyze_cluster_rows(cluster_rows,{**manifest,'models':models})
 report=stamp({'schema_version':'arr_october_core_rescore_v1','status':'complete_for_available_raw','counts':{'clusters':30,'claims':125,'cluster_rows':len(cluster_rows)},'replicate_cells':reps,'policy_cells':cells,'unavailable':[m for m in missing if m['block']=='core'],'raw_provenance':provenance})
 write(OUT/'models/core.json',report);write(OUT/'models/availability.json',{'missing_raw':missing,'raw_preserved':True,'new_model_calls':0})
 print('core intervals complete',flush=True)

def recompute_query():
 config=load(query.OUTPUT/'config.json');config['schema_version']='query_signal_sensitivity_arr_october_v1';config['scoring_revision']=SCORING_VERSION;config['primary_endpoint']='supported_answer_rate: decisive answers with full correctness-and-grounding credit / all claims';config['analysis_stage']='post-hoc scoring correction of the unchanged frozen query-signal design'
 frozen=frontier.validate_frozen_inputs();result,public=query.build(frozen,config)
 result['scoring_boundary']['supported_answer_rate_requires_correctness']=True
 result['scoring_boundary']['answered_correct_credit_reported_separately']=True
 result['legacy_comparison']={'path':str(query.OUTPUT.relative_to(ROOT)),'scores_recomputed':True,'selection_design_unchanged':True,'legacy_point_estimate_equality_not_expected':True}
 out=OUT/'query_signal';write(out/'config.json',config);write(out/'results.json',stamp(result));(out/'public_accounting.json.gz').write_bytes(gzip.compress(frontier.json_text(public).encode(),mtime=0));print('query signal complete',flush=True)

def write_table():
 """Generate corrected core table and plot-ready rows; absent new Opus stays null."""
 fixed=load(OUT/'fixed.json')
 aep=table._metadata_cap_cells(load(OUT/'aep_frontier/frontier.json'))
 lexical=table._metadata_cap_cells(load(OUT/'selector_baseline/frontier.json'))
 gpt_reports=[load(OUT/'models/primary.json'),load(OUT/'models/core.json')]
 opus_paths=[OUT/'models/opus5_new_primary.json',OUT/'models/opus5_new_core.json']
 opus_reports=[load(p) for p in opus_paths] if all(p.exists() for p in opus_paths) else []
 cells={}
 for report in gpt_reports+opus_reports:
  for cell in report['policy_cells']:
   if cell['model_id'] in {'gpt-5.6-sol','claude-opus-5'}:
    key=(cell['model_id'],cell['method'],cell['metric'])
    if key in cells:raise ValueError('duplicate main-table model-method metric')
    cells[key]=cell['replicate_mean']
 methods=[('FullTrace','FullTrace','No'),('MetadataOnly','MetadataOnly','No'),('RedactAll','RedactAll','No'),('SeededRandom','Seeded random','No'),('QueryAgnosticRosterFirst','Roster-first','No'),('LexicalRetrieval','Lexical retrieval','Yes'),('QueryAwareAEP','QueryAwareAEP','Yes')]
 rows=[]
 for method,label,aware in methods:
  det=fixed['rows'][method] if method in fixed['rows'] else (lexical if method=='LexicalRetrieval' else aep)[method]
  row={'method':method,'label':label,'claim_aware':aware,'rule_supported':det['deterministic_supported_answer_rate'],'view_ratio':det['canonical_view_bytes']/fixed['metadata_only_view_bytes'],'leaf_ratio':det['disclosed_evidence_leaf_count']/fixed['metadata_only_leaf']}
  for model,prefix in [('gpt-5.6-sol','gpt'),('claude-opus-5','opus')]:
   for metric,short in [('supported_answer_rate','supported'),('overclaim_rate_all','overclaim')]:row[prefix+'_'+short]=cells.get((model,method,metric))
  rows.append(row)
 payload=stamp({'schema_version':'arr_october_core_table_v1','rows':rows,'opus_status':'new_independent_execution' if opus_reports else 'unavailable_until_new_run_scored','historical_opus4_8_displayed':False,'claims':125,'clusters':30,'cost_denominator':{'view_bytes':fixed['metadata_only_view_bytes'],'evidence_leaves':fixed['metadata_only_leaf']}})
 write(OUT/'core_results_table.json',payload)
 lines=[r'% Generated by experiments/recompute_arr_october_scoring.py table; do not edit.',r'\begin{table*}[t]',r'\centering',r'\small',r'\renewcommand{\arraystretch}{1.13}',r'\setlength{\tabcolsep}{5.2pt}',r'\caption{\textbf{Core results on the fixed 30-cluster sample} (12 tau airline,',r'9 PrivacyLens, 9 TRAIL clusters; 125 claims; $R=2$). Exposure, deterministic',r'rule-auditor support, and LLM-auditor behavior under the registered scoring contract.}',r'\label{tab:core-results}',r'\begin{tabular}{@{}lcrrrcc@{}}',r'\toprule',r'& & \multicolumn{2}{c}{Cost / MetadataOnly $\downarrow$}',r'& \multicolumn{1}{c}{Rule auditor}',r'& \multicolumn{2}{c}{LLM auditor: $S$ / $O$} \\',r'\cmidrule(lr){3-4}\cmidrule(lr){5-5}\cmidrule(l){6-7}',r'Method & Claim-aware & Bytes & Leaves & $S$ & GPT-5.6 Sol & Opus 5 \\',r'\midrule']
 for row in rows:
  pair=lambda prefix: '---' if row[prefix+'_supported'] is None else f"{row[prefix+'_supported']:.3f} / {row[prefix+'_overclaim']:.3f}"
  values=[row['label'],row['claim_aware'],f"{row['view_ratio']:.3f}",f"{row['leaf_ratio']:.3f}",f"{row['rule_supported']:.3f}",pair('gpt'),pair('opus')]
  if row['method']=='QueryAwareAEP':values=[r'\textbf{'+v+'}' for v in values]
  lines.append(' & '.join(values)+r' \\')
 lines += [r'\bottomrule',r'\end{tabular}',r'\vspace{0.45em}',r'\parbox{0.94\textwidth}{\footnotesize',r'Costs are equal-source-cluster macros divided by paired MetadataOnly exposure',r"(5,834.2 view bytes; 130.7 leaves); controls share \methodname{}'s per-unit caps",r'but coarser atoms can underspend. Claim-aware means conditioned on the audit',r'claim. $S$ is the supported-answer rate (decisive verdict with full',r'correctness-and-grounding credit) and $O$ the overclaim rate (decisive',r'zero-credit verdict), both over all claims under the same source-native',r'scorer for the rule auditor and the LLMs; the remainder are abstentions.',r'Each LLM cell averages two replicates on the same 30 clusters; seeded random',r'averages three selector seeds within each cluster.']
 if opus_reports:lines += [r'GPT and Opus 5 use the same public packets and research prompts.']
 else:lines += [r'Dashes mark unavailable Opus 5 scores.']
 lines += ['}',r'\end{table*}','']
 (ROOT/'paper/tables/core_results.tex').write_text('\n'.join(lines))
 if opus_reports:
  import csv,io
  paired=[row for row in gpt_reports[0]['paired_cluster_sensitivity'] if row['model_id']=='gpt-5.6-sol']+opus_reports[0]['paired_cluster_sensitivity']
  write(OUT/'primary_paired_sensitivity.json',{'schema_version':'arr_october_paired_sensitivity_v1','contrasts':paired,'old_opus_scores_reused':False})
  buffer=io.StringIO();fields=[k for k in paired[0] if k!='effective_stream_seeds'];writer=csv.DictWriter(buffer,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows({k:r[k] for k in fields} for r in paired);(OUT/'primary_paired_contrasts.csv').write_text(buffer.getvalue())
 write(OUT/'paper_data.json',{'core_rows':rows,'gpt_primary':gpt_reports[0],'opus5_primary':opus_reports[0] if opus_reports else None,'selector_frontier':str((OUT/'selector_baseline/frontier.json').relative_to(ROOT)),'aep_frontier':str((OUT/'aep_frontier/frontier.json').relative_to(ROOT)),'query_signal':str((OUT/'query_signal/results.json').relative_to(ROOT))})
 print('corrected core table generated; Opus:',payload['opus_status'],flush=True)


def refresh_provenance():
 """Record the finalized correction implementation without editing old outputs."""
 for relative in ['aep_frontier/frontier.json','selector_baseline/frontier.json','selector_baseline/transfer.json']:
  path=OUT/relative
  if not path.exists():continue
  doc=load(path);doc.setdefault('original_design_date',doc.get('run_date'));doc['run_date']='2026-10-08';stamp(doc);write(path,doc)
 for subdir in ['aep_frontier','selector_baseline']:
  path=OUT/subdir/'manifest.json'
  if path.exists():
   doc=load(path);doc['run_date']='2026-10-08';stamp(doc)
   for record in doc.get('files',[]):
    target=path.parent/record['path'];record.update(sha256=sha(target),bytes=target.stat().st_size)
   write(path,doc)
 rows=[{'path':str(p.relative_to(OUT)),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(OUT.rglob('*')) if p.is_file() and p!=OUT/'manifest.json']
 write(OUT/'manifest.json',stamp({'schema_version':'arr_october_scoring_manifest_v1','status':'complete_for_available_inputs','files':rows}))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['models','frontiers','query','fixed','table','manifest']);args=p.parse_args()
 if args.mode=='models':rescore_models()
 elif args.mode=='frontiers':
  frontier.run(output_dir=OUT/'aep_frontier');selectors.run_frontier(output_dir=OUT/'selector_baseline');selectors.run_transfer(output_dir=OUT/'selector_baseline');refresh_provenance()
 elif args.mode=='query':recompute_query()
 elif args.mode=='table':write_table()
 elif args.mode=='fixed':write(OUT/'fixed.json',stamp(table._frozen_deterministic_rows(frontier.validate_frozen_inputs())))
 else:refresh_provenance()
if __name__=='__main__':main()
