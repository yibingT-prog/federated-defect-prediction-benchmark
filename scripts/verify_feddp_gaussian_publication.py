"""Verify published predictions and metrics without PyTorch or private raw data."""
import hashlib,importlib.util,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiments/privacy/feddp-gaussian-extension-20261124'
OUT=ROOT/'results/feddp-gaussian-extension-20261124'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def check(actual,expected):
    for k,v in expected.items():
        if v is None:assert actual[k] is None,(k,actual[k])
        else:assert np.isclose(actual[k],v,rtol=1e-6,atol=1e-7),(k,actual[k],v)
def main():
    for n,h in read(OUT/'publication_manifest.json')['files'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
    snap=read(EXP/'provenance/source_snapshot.json')
    for folder,info in snap.items():
        for n,h in info['execution_files'].items():assert hashlib.sha256((EXP/folder/n).read_bytes()).hexdigest()==h,n
    spec=importlib.util.spec_from_file_location('feddp_metrics',EXP/'conditions/none/metrics.py');metric=importlib.util.module_from_spec(spec);spec.loader.exec_module(metric)
    expected={'none':(False,0),'clip_only':(True,0),'sigma_0p1':(True,.1),'sigma_0p25':(True,.25),'sigma_0p5':(True,.5),'sigma_1p0':(True,1)}
    allrows=[]
    for c,(enabled,sigma) in expected.items():
        exp=EXP/'conditions'/c;out=OUT/'conditions'/c;cfg=read(exp/'protocol.json');tasks=read(exp/'tasks.json');dm=read(exp/'data_manifest.json')
        assert (cfg['privacy']['enabled'],cfg['privacy']['sigma'],cfg['privacy']['clip_norm'])==(enabled,sigma,1)
        assert cfg['experiment_type']=='privacy_utility_tradeoff_extension' and cfg['rounds']==50
        records=read(out/'metrics_records.json');assert len(records)==230
        assert {(r['target'],r['seed']) for r in records}=={(t,s) for t in tasks for s in range(10)}
        for r in records:
            t=r['target'];task=tasks[t];folder=out/'runs'/t/str(r['seed']);assert r==read(folder/'metrics.json')
            assert r['privacy_condition']==c and r['rounds']==50 and r['identity']['fingerprint']==snap['conditions/'+c]['fingerprint']
            assert len(task['sources'])>=2 and task['public'] not in task['sources'] and t not in task['sources'] and task['public']!=t
            p=pd.read_csv(folder/'predictions.csv',float_precision='round_trip');v=pd.read_csv(folder/'validation_predictions.csv',float_precision='round_trip');audit=read(folder/'data_audit.json');split=read(exp/'splits'/f'{t}_splits.json')
            assert p.row.tolist()==list(range(dm[t]['n']))==audit[t]['query']
            assert len(p)==r['test_n'] and r['support_n']==0 and audit['public']['labels_used'] is False
            assert np.isfinite(p.probability).all() and p.probability.between(0,1).all()
            assert set(v.project)==set(task['sources']);pairs=[]
            for source in task['sources']:
                z=v[v.project==source];assert z.row.tolist()==split[source]['validation']==audit[source]['validation']
                assert audit[source]['train']==split[source]['train'] and not set(split[source]['train'])&set(split[source]['validation'])
                assert np.isfinite(z.probability).all() and z.probability.between(0,1).all();pairs.append((z.y.to_numpy(),z.probability.to_numpy()))
            threshold=metric.chosen_threshold(pairs);assert np.isclose(threshold,r['threshold'])
            y=p.y.to_numpy();prob=p.probability.to_numpy();assert r['effort_valid']==(dm[t]['invalid_loc']==0)
            loc=p['loc'].to_numpy() if r['effort_valid'] else np.full(len(p),np.nan)
            measured={**metric.classification(y,prob,threshold),**metric.effort(y,prob,loc)};check(r['metrics'],measured)
            check(r['native_threshold_metrics'],metric.classification(y,prob,.5))
            last=read(folder/'last10_native_metrics.json');assert [x['round'] for x in last]==list(range(41,51))
            for entry in last:
                q=pd.read_csv(folder/f'predictions_round_{entry["round"]}.csv',float_precision='round_trip');assert q.row.tolist()==p.row.tolist() and np.array_equal(q.y,y)
                check(entry,metric.classification(y,q.probability.to_numpy(),.5))
            check(r['last10_native_mean'],{k:float(np.mean([x[k] for x in last])) for k in last[0] if k!='round'})
            hist=read(folder/'round_diagnostics.json');assert [x['round'] for x in hist]==list(range(1,51))
            for x in hist:
                assert x['teacher_uses_same_perturbed_model'] and x['clients']==len(task['sources'])
                assert x['public_n']==x['public_unique']==min(700,r['public_n'])
                assert x['max_post_clip_norm']<=1.00001 and np.isfinite(x['kd_loss'])
                if sigma==0:assert x['mean_noise_norm']==0
            allrows.append(dict(privacy_condition=c,family=r['family'],target=t,seed=r['seed'],**measured))
        assert read(out/'model_verification_runs.json')=={'ok':True,'checked':230}
        print('PASS',c,'230 runs: fingerprints, splits, thresholds, final/last10 predictions, metrics, round diagnostics',flush=True)
    df=pd.DataFrame(allrows);keys=['ROC_AUC','MCC','Recall','G_mean','F1','CostEffect@20','Popt@20']
    groups=df.groupby(['privacy_condition','family','target'])[keys].mean();summary=pd.read_csv(OUT/'method_summary.csv')
    for row in summary.itertuples():
        values=groups.loc[row.privacy_condition][row.metric]
        assert np.isclose(row.mean,values.mean()) and np.isclose(row.project_sd,values.std()) and row.valid_targets==values.count()
        assert np.isclose(row.delta_vs_none,values.mean()-groups.loc['none'][row.metric].mean())
        assert np.isclose(row.delta_vs_clip_only,values.mean()-groups.loc['clip_only'][row.metric].mean())
    combined=pd.read_csv(OUT/'combined_run_metrics.csv');assert len(combined)==1380 and not combined.duplicated(['privacy_condition','target','seed']).any()
    idx=['privacy_condition','target','seed'];np.testing.assert_allclose(combined.set_index(idx).sort_index()[keys],df.set_index(idx).sort_index()[keys],equal_nan=True,rtol=1e-6,atol=1e-7)
    assert read(OUT/'pilot_gate.json')==dict(ok=True,full_round_pilot_runs=12,baseline_exact=True,resume_exact=True)
    print('PASS all 1380 runs and project-macro summaries; historical model checks preserved, not rerun by this verifier')
if __name__=='__main__':main()
