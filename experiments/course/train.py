"""Resource-aware complete-mechanism experiments. No query-based model selection."""
import argparse, copy, os, random, time
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import sys, hashlib, json, subprocess, platform
REPO=Path(__file__).resolve().parents[2]
FROZEN=REPO/'experiments/homogeneous/feddp-resource-20261116'
sys.path.insert(0,str(FROZEN))
from common import ROOT,read,save,torch_save,fingerprint as frozen_fingerprint,load_data,predict
from methods import fed_round,teacher_weights
from artifacts import input_manifest, code_state, extra_metrics, manifest
from configs import CONFIGS
from storage import save, torch_save

def fingerprint():
    h=hashlib.sha256(frozen_fingerprint().encode())
    for p in sorted(Path(__file__).parent.glob('*.py')):
        h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()

from metrics import classification,effort,chosen_threshold

class LR(nn.Module):
    def __init__(self,dim):
        super().__init__(); self.linear=nn.Linear(dim,2); nn.init.normal_(self.linear.weight,std=.01)
    def forward(self,x): return self.linear(x)

def oversample(x,y,rng):
    counts=np.bincount(y,minlength=2); idx=list(range(len(y)))
    for label in [0,1]:
        extra=int(max(counts)-counts[label])
        if extra:idx.extend(rng.choice(np.flatnonzero(y==label),extra,replace=True).tolist())
    return torch.from_numpy(x[idx]),torch.from_numpy(y[idx])

def cosine_weights(clients,public):
    # Same per-record cosine and zero-sum rule as the visible author code.
    p=torch.nn.functional.normalize(torch.from_numpy(public),dim=1,eps=1e-8)
    rows=[]
    for c in clients.values():
        x=torch.nn.functional.normalize(torch.from_numpy(c['x']),dim=1,eps=1e-8)
        rows.append((p @ x.T).mean(dim=1))
    density=torch.stack(rows);den=density.sum(dim=0)
    alpha=torch.zeros_like(density); valid=den!=0;alpha[:,valid]=density[:,valid]/den[valid]
    assert torch.isfinite(alpha).all()
    return alpha


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--method',required=True,choices=['feddp','fedavg_lr','feddp_uniform_teacher']);ap.add_argument('--config-id',default='base',choices=list(CONFIGS));ap.add_argument('--attempt',default='attempt-01');ap.add_argument('--target',required=True);ap.add_argument('--seed',required=True,type=int)
    ap.add_argument('--rounds',type=int);ap.add_argument('--out',default='outputs/course');ap.add_argument('--stop-after',type=int)
    ap.add_argument('--purpose',choices=['comparison','tuning','smoke','alignment'],default='comparison')
    args=ap.parse_args(); torch.set_num_threads(1); torch.set_num_interop_threads(1)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    cfg,task,clients,target,public,audit=load_data(args.target); rounds=args.rounds or cfg['rounds']
    assert task['family']=='PROMISE' and args.seed in [0,1,2]
    cfg['course_method']=args.method;cfg['method']=args.method;cfg['config_id']=args.config_id
    if args.config_id!='base':
        assert args.method=='feddp' and args.target=='ant-1.7'
        cfg.update(CONFIGS[args.config_id])
    cfg['rounds']=rounds
    cfg['purpose']=args.purpose
    cfg['target']=args.target
    cfg['seed']=args.seed
    cfg['source_protocol_id']=cfg['protocol_id']
    cfg['protocol_id']='course-member03-candidate-v1'
    cfg['weight_decay']=0.01
    cfg['model_aggregation']='oversampled private training sample counts'
    cfg['teacher_combination']={'feddp':'LHA weighted logits','fedavg_lr':None,'feddp_uniform_teacher':'uniform 1/K weighted logits'}[args.method]
    cfg['distillation_enabled']=args.method!='fedavg_lr'
    if not cfg['distillation_enabled']:
        cfg['aggregation']='oversampled private training row count weighted FedAvg; no distillation'

    assert rounds>0; assert args.seed in cfg['seeds']
    folder=REPO/args.out/args.method/args.target/args.config_id/str(args.seed)/args.attempt;folder.mkdir(parents=True,exist_ok=True)
    version=code_state()
    code_hash=fingerprint(); identity={'fingerprint':code_hash,'target':args.target,'seed':args.seed,'rounds':rounds,'config':cfg,'method':args.method,'inputs':input_manifest(args.target),'code_commit':version['code_commit']}
    if args.purpose in ['comparison','tuning']:
        assert rounds==50 and not version['training_code_dirty'], 'Commit training code before 50-round candidate runs'
    if (folder/'metrics.json').exists():
        assert read(folder/'metrics.json')['identity']==identity;print('already completed',flush=True);return
    if (folder/'provenance.json').exists():
        assert read(folder/'provenance.json')['identity']==identity, 'Resume provenance mismatch'
    save(folder/'config.json',cfg)
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    if not (folder/'provenance.json').exists():
        save(folder/'provenance.json',dict(**version,identity=identity,inputs=identity['inputs'],common_code_commit=None,command=sys.argv,python=sys.version,platform=platform.platform(),processor=platform.processor(),device='cpu',started_unix=time.time(),formal_status='pending_team_acceptance'))
    else:
        assert read(folder/'provenance.json')['identity']==identity, 'Resume provenance mismatch'
    (folder/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)+'\n'+platform.platform()+'\n'+platform.processor()+'\nDevice: CPU\n',encoding='utf-8')
    save(folder/'data_audit.json',audit); dim=target['x'].shape[1]; optimizer=None
    model=LR(dim)
    for c in clients.values():c['sampled']=oversample(c['x'],c['y'],rng)
    alpha=teacher_weights(args.method,clients,public,cosine_weights)
    history=[]; start=0
    if (folder/'checkpoint.pt').exists():
        state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
        assert state['identity']==identity
        model.load_state_dict(state['model']);start=state['round'];history=state['history']
        if optimizer:optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng']);rng.bit_generator.state=state['numpy_rng'];random.setstate(state['python_rng'])
    for r in range(start,rounds):
        before=time.time()
        record=fed_round(model,clients,public,alpha,cfg,rng)
        assert all(torch.isfinite(p).all() for p in model.parameters())
        record.update(round=r+1,seconds=time.time()-before);history.append(record)
        state=dict(identity=identity,round=r+1,model=model.state_dict(),optimizer=optimizer.state_dict() if optimizer else None,
                   history=history,torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state,python_rng=random.getstate())
        torch_save(folder/'checkpoint.pt',state)
        if cfg['method']=='feddp' and r>=rounds-10:torch_save(folder/f'round_{r+1}.pt',model.state_dict())
        save(folder/'progress.json',dict(round=r+1,total=rounds,updated_unix=time.time(),identity=identity))
        print(f'{args.target} seed={args.seed} round={r+1}/{rounds} seconds={record["seconds"]:.3f}',flush=True)
        if args.stop_after and r+1>=args.stop_after:return
    torch_save(folder/'final_model.pt',model.state_dict())
    values=[];val_frames=[]
    for name,c in clients.items():
        p=predict(model,c['vx']);values.append((c['vy'],p))
        val_frames.append(pd.DataFrame(dict(project=name,row=c['validation'],y=c['vy'],probability=p)))
    threshold=chosen_threshold(values);p=predict(model,target['x']);y=target['y']
    loc=target['loc'] if target['effort_valid'] else np.full(len(y),np.nan)
    pd.concat(val_frames).to_csv(folder/'validation_predictions.csv',index=False)
    pd.DataFrame(dict(row=target['query'],y=y,probability=p,loc=target['loc'])).to_csv(folder/'predictions.csv',index=False)
    result=dict(identity=identity,method=args.method,family=task['family'],target=args.target,seed=args.seed,rounds=rounds,threshold=threshold,
                metrics={**classification(y,p,threshold),**effort(y,p,loc),**extra_metrics(y,p,threshold)},native_threshold_metrics=classification(y,p,.5),
                test_n=len(y),support_n=len(target['support']),private_clients=len(clients),public_n=len(public) if public is not None else 0,
                effort_valid=target['effort_valid'],completed_unix=time.time(),train_seconds=sum(h['seconds'] for h in history))
    if cfg['method']=='feddp':
        last=[]
        for r in range(max(1,rounds-9),rounds+1):
            model.load_state_dict(torch.load(folder/f'round_{r}.pt',weights_only=True));rp=predict(model,target['x'])
            last.append(dict(round=r,**classification(y,rp,.5)))
            pd.DataFrame(dict(row=target['query'],y=y,probability=rp)).to_csv(folder/f'predictions_round_{r}.csv',index=False)
        save(folder/'last10_native_metrics.json',last)
        result['last10_native_mean']={k:float(np.mean([v[k] for v in last])) for k in last[0] if k!='round'}
    result['source_validation_macro_MCC']=float(np.mean([classification(y,p,threshold)['MCC'] for y,p in values]))
    result['source_validation_macro_Recall']=float(np.mean([classification(y,p,threshold)['Recall'] for y,p in values]))
    result['formal_status']='pending_team_acceptance'
    result['model_round']=rounds
    result['threshold_selection']='source-validation client-macro MCC; tie Recall then lower threshold'
    save(folder/'history.json',history);save(folder/'metrics.json',result)
    save(folder/'progress.json',dict(round=rounds,total=rounds,status='completed',identity=identity))
    provenance=read(folder/'provenance.json');provenance['completed_unix']=time.time();save(folder/'provenance.json',provenance)
    manifest(folder)

if __name__=='__main__': main()
