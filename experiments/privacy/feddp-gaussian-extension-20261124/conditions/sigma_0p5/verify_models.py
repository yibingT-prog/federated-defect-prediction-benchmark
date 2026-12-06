import argparse,json
import numpy as np
import pandas as pd
import torch
from train import LR
from common import ROOT,load_data,predict,read,save,fingerprint
from metrics import classification,effort,chosen_threshold
torch.set_num_threads(1)
ap=argparse.ArgumentParser();ap.add_argument('--out',default='runs');a=ap.parse_args();count=0
for file in sorted((ROOT/a.out).glob('*/*/metrics.json')):
    m=read(file);folder=file.parent;cfg,task,clients,td,public,audit=load_data(m['target'])
    assert m['rounds']==50 and m['identity']['fingerprint']==fingerprint()
    model=LR(td['x'].shape[1]);model.load_state_dict(torch.load(folder/'final_model.pt',map_location='cpu',weights_only=True))
    d=pd.read_csv(folder/'predictions.csv',float_precision='round_trip');p=predict(model,td['x'])
    np.testing.assert_array_equal(d.row,td['query']);np.testing.assert_array_equal(d.y,td['y']);np.testing.assert_allclose(d.probability,p,rtol=1e-6,atol=1e-7)
    val=pd.read_csv(folder/'validation_predictions.csv',float_precision='round_trip');pairs=[]
    for n,c in clients.items():
        v=val[val.project==n];vp=predict(model,c['vx']);np.testing.assert_array_equal(v.row,c['validation']);np.testing.assert_array_equal(v.y,c['vy']);np.testing.assert_allclose(v.probability,vp,rtol=1e-6,atol=1e-7);pairs.append((c['vy'],vp))
    threshold=chosen_threshold(pairs);assert np.isclose(threshold,m['threshold'])
    loc=td['loc'] if m['effort_valid'] else np.full(len(p),np.nan)
    for k,v in dict(**classification(td['y'],p,threshold),**effort(td['y'],p,loc)).items():assert m['metrics'][k] is None if v is None else np.isclose(v,m['metrics'][k])
    history=read(folder/'history.json');assert len(history)==50
    assert all(h['teacher_uses_same_perturbed_model'] for h in history)
    count+=1
save(ROOT/('model_verification_'+a.out+'.json'),dict(ok=True,checked=count));print('MODELS VERIFIED',count,flush=True)
