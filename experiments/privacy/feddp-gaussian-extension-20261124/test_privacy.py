import sys,copy,importlib.util
from pathlib import Path
import numpy as np
import torch
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'conditions/none'))
from privacy import protect
from train import LR,fed_round
from common import load_data
torch.set_num_threads(1)
m=LR(1);base={n:torch.zeros_like(v) for n,v in m.state_dict().items()}
with torch.no_grad():m.linear.weight[:]=3;m.linear.bias[:]=4
original=copy.deepcopy(m.state_dict());protect(m,base,dict(enabled=False),0)
assert all(torch.equal(original[k],m.state_dict()[k]) for k in original)
d=protect(m,base,dict(enabled=True,clip_norm=1.,sigma=0),0);assert d['post_clip_norm']<=1.000001 and d['noise_norm']==0
state=copy.deepcopy(m.state_dict());rng=torch.get_rng_state().clone()
protect(m,base,dict(enabled=True,clip_norm=1.,sigma=.1),('ar5',0,0))
assert torch.equal(rng,torch.get_rng_state());noisy=copy.deepcopy(m.state_dict())
m.load_state_dict(state);protect(m,base,dict(enabled=True,clip_norm=1.,sigma=.1),('ar5',0,0))
assert all(torch.equal(noisy[k],m.state_dict()[k]) for k in noisy)
spec=importlib.util.spec_from_file_location('baseline_train',R/'reference/train.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
cfg,task,clients,target,public,audit=load_data('ar5')
for c in clients.values():c['sampled']=b.oversample(c['x'],c['y'],np.random.default_rng(0))
alpha=b.cosine_weights(clients,public);m=LR(target['x'].shape[1]);other=copy.deepcopy(m)
torch.manual_seed(8);x=b.fed_round(m,clients,public,alpha,cfg,np.random.default_rng(9))
torch.manual_seed(8);y=fed_round(other,clients,public,alpha,cfg,np.random.default_rng(9),noise_key=('ar5',0,0))
assert all(torch.equal(v,other.state_dict()[k]) for k,v in m.state_dict().items())
assert all(x[k]==y[k] for k in x)
print('PASS clipping, deterministic independent noise, unmodified RNG, baseline one-round exact equivalence',flush=True)
