"""Member03's own handoff workflow, not the shared member04 scheduler.

Runs short checks, current-environment full-method equivalence, and 15 assigned
50-round candidate runs. Team acceptance is explicitly left pending.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from artifacts import REPO, FROZEN, verify, manifest, code_state, sha256
from common import read, save
from storage import save

PYTHON = sys.executable
DELIVERY = REPO/'results/course/member03'
OUTPUT = REPO/'outputs/course/member03-v2'
TRAIN = REPO/'experiments/course/train.py'
ATOL, RTOL = 1e-6, 1e-5  # Fixed before replay; never loosened from observations.


def command(command, folder, append=False):
    folder.mkdir(parents=True, exist_ok=True)
    append = append or (folder/'train_stdout.txt').exists()
    with (folder/'train_stdout.txt').open('a' if append else 'w', encoding='utf-8') as out, (folder/'train_stderr.txt').open('a' if append else 'w', encoding='utf-8') as err:
        result = subprocess.run(command, cwd=REPO, stdout=out, stderr=err)
    if result.returncode:
        save(folder/'failure.json', dict(command=command, returncode=result.returncode,
             reason='See train_stderr.txt', timestamp_unix=time.time(), status='failed',
             retry_directory=None))
        raise RuntimeError(f'Command failed; inspect {folder}/train_stderr.txt')


def folder_for(out, method, target, config, seed):
    return out/method/target/config/str(seed)/'attempt-01'


def run(out, method, target, config, seed, rounds, purpose, stop_after=None, append=False):
    folder = folder_for(out, method, target, config, seed)
    args = [PYTHON, str(TRAIN), '--method', method, '--target', target, '--config-id', config,
            '--seed', str(seed), '--rounds', str(rounds), '--purpose', purpose, '--out', str(out)]
    if stop_after:
        args += ['--stop-after', str(stop_after)]
    command(args, folder, append=append)
    if not stop_after:
        verify(folder)
    return folder


def compare_predictions(left, right):
    report = dict(ok=True, probability_atol=ATOL, probability_rtol=RTOL, files={})
    threshold = read(left/'metrics.json')['threshold']
    for name, keys in [('predictions.csv', ['row', 'y']), ('validation_predictions.csv', ['project', 'row', 'y'])]:
        a, b = pd.read_csv(left/name), pd.read_csv(right/name)
        rows_equal = a[keys].equals(b[keys])
        close = bool(rows_equal and np.allclose(a.probability, b.probability, atol=ATOL, rtol=RTOL))
        discrete_differences = int(np.sum((a.probability >= threshold) != (b.probability >= threshold))) if rows_equal else None
        report['files'][name] = dict(rows_equal=rows_equal, probabilities_close=close,
            maximum_absolute_difference=float(np.max(np.abs(a.probability-b.probability))) if rows_equal else None,
            prediction_differences_at_left_threshold=discrete_differences)
        report['ok'] &= close and discrete_differences == 0
    report['threshold_equal'] = threshold == read(right/'metrics.json')['threshold']
    report['ok'] &= report['threshold_equal']
    return report


def deliver(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for p in source.iterdir():
        if p.is_file() and p.name != 'checkpoint.pt':
            shutil.copy2(p, destination/p.name)
    manifest(destination)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['checks', 'alignment', 'assigned'], required=True)
    args = ap.parse_args()
    print('Starting', args.phase, flush=True)
    if args.phase == 'checks':
        command([PYTHON, str(TRAIN.parent/'test_mechanisms.py')], OUTPUT/'mechanisms')
        records=[]
        for method in ('fedavg_lr', 'feddp_uniform_teacher', 'feddp'):
            target='ant-1.7' if method=='feddp' else 'lucene-2.4'
            full=run(OUTPUT/'checks/full', method, target, 'base', 0, 2, 'smoke')
            run(OUTPUT/'checks/resumed', method, target, 'base', 0, 2, 'smoke', stop_after=1)
            resumed=run(OUTPUT/'checks/resumed', method, target, 'base', 0, 2, 'smoke', append=True)
            comparison=compare_predictions(full,resumed)
            assert comparison['ok'], comparison
            # Identity mismatch must fail before overwriting config or provenance.
            original=read(resumed/'metrics.json')
            modified=dict(original);modified['identity']=dict(original['identity'], fingerprint='invalid-test-fingerprint')
            save(resumed/'metrics.json',modified)
            config_hash=sha256(resumed/'config.json')
            rejected=subprocess.run([PYTHON,str(TRAIN),'--method',method,'--target',target,'--seed','0',
                 '--rounds','2','--purpose','smoke','--out',str(OUTPUT/'checks/resumed')],cwd=REPO,capture_output=True,text=True)
            save(resumed/'metrics.json',original)
            assert rejected.returncode!=0 and sha256(resumed/'config.json')==config_hash
            manifest(resumed)
            records.append(dict(method=method,resume_equivalence=comparison,identity_mismatch_rejected=True))
            deliver(full,DELIVERY/'smoke'/method/target/'0'/'attempt-02')
            print('Passed checks',method,flush=True)
        save(DELIVERY/'mechanism_and_resume_checks.json',dict(ok=True,mechanism_tests=7,records=records))
    elif args.phase == 'alignment':
        assert (DELIVERY/'mechanism_and_resume_checks.json').exists()
        course=run(OUTPUT/'alignment/course','feddp','ant-1.7','base',0,50,'alignment')
        frozen=OUTPUT/'alignment/frozen'/'ant-1.7'/'0'
        command([PYTHON,str(FROZEN/'train.py'),'--target','ant-1.7','--seed','0','--rounds','50',
                 '--out',str(OUTPUT/'alignment/frozen')],frozen)
        current=compare_predictions(frozen,course)
        historic=compare_predictions(REPO/'results/feddp-homogeneous-20261116/runs/ant-1.7/0',course)
        save(DELIVERY/'alignment_check.json',dict(ok=current['ok'],code_state=code_state(),
             current_frozen_vs_course=current,historical_vs_course=historic,
             scope='ant-1.7 seed0 only; does not certify all 33 historical runs',
             group_acceptance='pending'))
        assert current['ok'], current
        deliver(course,DELIVERY/'alignment'/'course'/'ant-1.7'/'0')
        deliver(frozen,DELIVERY/'alignment'/'frozen'/'ant-1.7'/'0')
        print('Alignment passed; historical match:',historic['ok'],flush=True)
    else:
        assert read(DELIVERY/'alignment_check.json')['ok']
        assert not code_state()['training_code_dirty'], 'Commit training code before assigned runs'
        tasks=[(method,target,'base',seed,'comparison')
               for target in ('lucene-2.4','poi-3.0') for method in ('fedavg_lr','feddp_uniform_teacher') for seed in (0,1,2)]
        tasks += [('feddp','ant-1.7','distill_epochs_5',seed,'tuning') for seed in (0,1,2)]
        assert len(tasks)==len(set(tasks))==15
        index=DELIVERY/'run_index.csv'
        rows=[]
        for method,target,config,seed,purpose in tasks:
            print('Starting candidate',purpose,method,target,config,seed,flush=True)
            destination=DELIVERY/purpose/method/target/config/str(seed)/'attempt-01'
            row=dict(protocol_id='course-member03-candidate-v1',method=method,target=target,config_id=config,
                     seed=seed,purpose=purpose,status='running',attempt='attempt-01',
                     code_commit=code_state()['code_commit'],result_path=destination.relative_to(REPO).as_posix(),
                     verification_status='pending',retry_of='')
            rows.append(row)
            with index.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
            try:
                folder=run(OUTPUT/'assigned',method,target,config,seed,50,purpose)
                deliver(folder,destination)
                row.update(status='completed_pending_team_acceptance',verification_status='member03_passed')
            except Exception as exc:
                row.update(status='failed',verification_status='failed')
                failure=folder_for(OUTPUT/'assigned',method,target,config,seed)
                save(failure/'failure.json',dict(task=row,error=str(exc),timestamp_unix=time.time(),retry_directory=None))
                deliver(failure,destination)
                raise
            finally:
                with index.open('w',newline='',encoding='utf-8') as f:
                    w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
            print('Completed',len(rows),'/15; pending team acceptance',flush=True)
        save(DELIVERY/'completion.json',dict(training_completed=15,member03_verification_passed=15,
             team_acceptance='pending',public_frozen_commit=None,code_state=code_state()))


if __name__=='__main__':
    main()
