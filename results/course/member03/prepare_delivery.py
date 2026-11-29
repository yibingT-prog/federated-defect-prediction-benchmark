"""Recheck and summarize member03's delivered runs; no training or selection."""
import csv
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO/'experiments/course'))
from artifacts import read, save, verify, manifest, sha256
import pandas as pd

ROOT = Path(__file__).resolve().parent
TRAINING_COMMIT = 'bb08b9727c1a727ea5573da5be94ed7357bc4695'


def main():
    index = list(csv.DictReader((ROOT/'run_index.csv').open(encoding='utf-8')))
    expected = read(ROOT/'assigned_tasks.json')['tasks']
    key = lambda r: (r['method'], r['target'], r['config_id'], int(r['seed']), r['purpose'])
    assert len(index) == len({key(r) for r in index}) == 15
    assert {key(r) for r in index} == {key(r) for r in expected}
    records=[]
    required = ['config.json', 'provenance.json', 'environment.txt', 'history.json',
                'progress.json', 'data_audit.json', 'validation_predictions.csv',
                'predictions.csv', 'metrics.json', 'verification.json',
                'train_stdout.txt', 'train_stderr.txt', 'artifact_manifest.json', 'final_model.pt']
    for row in index:
        assert row['status']=='completed_pending_team_acceptance'
        folder=REPO/row['result_path']
        assert all((folder/name).is_file() for name in required), folder
        m=read(folder/'metrics.json')
        assert m['identity']['code_commit']==row['code_commit']==TRAINING_COMMIT
        assert m['rounds']==50 and m['model_round']==50
        cfg=read(folder/'config.json')
        if not (folder/'resolved_training_config.json').exists():
            save(folder/'resolved_training_config.json',cfg)
        assert read(folder/'resolved_training_config.json')==m['identity']['config']
        cfg.update(target=m['target'],seed=m['seed'])
        save(folder/'config.json',cfg)
        report=verify(folder)
        assert report['ok'] and report['training_code_committed']
        assert len([line for line in (folder/'train_stdout.txt').read_text().splitlines() if ' round=' in line])==50
        record=dict(method=m['method'],target=m['target'],config_id=cfg['config_id'],
                    seed=m['seed'],purpose=row['purpose'],rounds=m['rounds'],threshold=m['threshold'],
                    source_validation_macro_MCC=m['source_validation_macro_MCC'],
                    source_validation_macro_Recall=m['source_validation_macro_Recall'],
                    code_commit=TRAINING_COMMIT,result_path=row['result_path'],
                    verification='member03_passed',team_acceptance='pending')
        record.update({k:v for k,v in m['metrics'].items() if not isinstance(v,dict)})
        record.update(m['metrics']['confusion_matrix'])
        records.append(record)
        for entry in read(folder/'artifact_manifest.json')['files']:
            p=folder/entry['path']
            assert p.stat().st_size==entry['bytes'] and sha256(p)==entry['sha256']
        print('Verified delivery',len(records),'/15',flush=True)
    frame=pd.DataFrame(records)
    frame.to_csv(ROOT/'member03_runs.csv',index=False)
    metrics=['ROC_AUC','MCC','Recall','Precision','F1','Accuracy',
             'source_validation_macro_MCC','source_validation_macro_Recall']
    group=frame.groupby(['purpose','target','method','config_id'],sort=True)
    assert (group['seed'].apply(lambda s: set(s)=={0,1,2})).all()
    summary=group[metrics].agg(['mean','std'])  # pandas std is sample std, ddof=1.
    summary.columns=['_'.join(c) for c in summary.columns]
    summary['seeds']=3
    summary.to_csv(ROOT/'member03_summary.csv')
    assert len(summary)==5
    save(ROOT/'delivery_check.json',dict(ok=True,training_completed=15,comparison_runs=12,
         tuning_runs=3,rounds_per_run=50,member03_verification_passed=15,failed_assigned_runs=0,
         training_code_commit=TRAINING_COMMIT,team_acceptance='pending',public_frozen_commit=None,
         config_metadata='target/seed copied from original task identity; original resolved config preserved',
         summary='three seeds per group; sample standard deviation ddof=1; no test-based selection',
         required_files=required))
    # Include supplemental development/alignment attempts in a separate journal.
    checks=[]
    for root in [REPO/'outputs/course/smoke',REPO/'outputs/course/member03',REPO/'outputs/course/member03-v2']:
        for path in sorted(root.rglob('metrics.json')):
            if 'assigned' in path.parts:
                continue
            m=read(path)
            checks.append(dict(method=m['method'],target=m['target'],seed=m['seed'],rounds=m['rounds'],
                  purpose='smoke' if m['rounds']<50 else 'alignment',
                  result_path=path.parent.relative_to(REPO).as_posix(),status='completed'))
    with (ROOT/'check_run_index.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(checks[0]));writer.writeheader();writer.writerows(checks)
    failure=ROOT/'failures/alignment_frozen/attempt-01'
    manifest(failure)


if __name__=='__main__':
    main()
