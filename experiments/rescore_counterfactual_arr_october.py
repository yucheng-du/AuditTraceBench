#!/usr/bin/env python3
"""Validate frozen CF execution against its original scorer, then rescore.

The default execution runner remains fail-closed against scorer drift. This
explicit historical entrypoint verifies the frozen scorer snapshot and imports
an isolated copy of the unchanged execution runner; it never rewrites run locks.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from experiments import run_counterfactual_model_auditor_sample as runner
from experiments import score_counterfactual_model_auditor_sample as corrected
from experiments import prepare_counterfactual_model_auditor_sample as prepare
SNAPSHOT=ROOT/'artifacts/scenario_first/arr_october_scoring_v1/execution_code/counterfactual_scorer_v0_2.py'
EXECUTION_SCORER_SHA256='4a8cd8eb2353a10af3bc9a0a6b713b1249a637a48fcd21ddc34649bd211d7a3a'


def validate_historical_complete_run(sample_root, run_root, *, scorer_snapshot=SNAPSHOT):
    """Complete public/run validation precedes every private-truth read."""
    snapshot=Path(scorer_snapshot)
    if snapshot.is_symlink() or not snapshot.is_file() or prepare.file_sha256(snapshot)!=EXECUTION_SCORER_SHA256:
        raise runner.HarnessError('historical execution scorer snapshot does not match its frozen hash')
    run_lock=json.loads((Path(run_root)/runner.RUN_LOCK_NAME).read_text())
    runner_path=Path(runner.__file__).resolve()
    if prepare.file_sha256(runner_path)!=run_lock.get('harness_sha256'):
        raise runner.HarnessError('historical execution runner does not match its frozen hash')
    name='_minaudit_cf_execution_validation_arr_october'
    spec=importlib.util.spec_from_file_location(name,runner_path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    try:
        spec.loader.exec_module(module)
        if module.LOCKED_SCORER_SHA256!=EXECUTION_SCORER_SHA256:
            raise runner.HarnessError('historical runner/scorer lock mismatch')
        module.SCORER_PATH=snapshot
        return module.validate_complete_run(sample_root,run_root)
    finally:
        sys.modules.pop(name,None)


def rescore(sample_root,run_root,source_root=prepare.SOURCE_ROOT):
    complete=validate_historical_complete_run(sample_root,run_root)
    records,provenance=corrected._load_private_truth(complete_run=complete,sample_root=sample_root,source_root=source_root)
    report=corrected.build_score_report(complete_run=complete,truth_records=records,source_provenance=provenance)
    report.pop('score_report_sha256',None)
    report['rescoring_provenance']={
        'scoring_revision':'arr_october_2026_10_08_v1',
        'execution_scorer_sha256':EXECUTION_SCORER_SHA256,
        'execution_scorer_snapshot':str(SNAPSHOT.relative_to(ROOT)),
        'execution_runner_sha256':prepare.file_sha256(Path(runner.__file__)),
        'rescoring_scorer_sha256':prepare.file_sha256(Path(corrected.__file__)),
        'historical_run_lock_unchanged':True,
        'new_model_calls':0,
    }
    return prepare.with_document_digest(report,'score_report_sha256')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-root',type=Path,default=prepare.OUTPUT_ROOT)
    parser.add_argument('--source-root',type=Path,default=prepare.SOURCE_ROOT)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=rescore(args.sample_root,args.run_root,args.source_root)
    corrected.write_score_report(result,output_path=args.output,sample_root=args.sample_root,source_root=args.source_root)
    print(json.dumps({'status':result['status'],'paired':result['paired']}))
if __name__=='__main__':main()
