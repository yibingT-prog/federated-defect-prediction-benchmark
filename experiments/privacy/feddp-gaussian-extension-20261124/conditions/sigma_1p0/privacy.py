import hashlib
from collections import OrderedDict
import numpy as np
import torch
def protect(local,global_state,privacy,key):
    if not privacy['enabled']:return {'enabled':False}
    C=privacy['clip_norm'];sigma=privacy['sigma'];assert C>0 and sigma>=0
    names=[n for n,p in local.named_parameters()]
    delta=[local.state_dict()[n]-global_state[n] for n in names]
    flat=torch.cat([v.reshape(-1) for v in delta]);assert torch.isfinite(flat).all()
    norm=float(torch.linalg.vector_norm(flat));clipped=flat*min(1.,C/(norm+1e-12))
    seed=int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8],'little')
    rng=np.random.default_rng(seed)
    noise=torch.as_tensor(rng.normal(0.,sigma*C,flat.numel()),dtype=flat.dtype,device=flat.device) if sigma else torch.zeros_like(flat)
    output=clipped+noise;state=OrderedDict(local.state_dict());offset=0
    for n,v in zip(names,delta):
        state[n]=global_state[n]+output[offset:offset+v.numel()].reshape(v.shape);offset+=v.numel()
    local.load_state_dict(state)
    return dict(enabled=True,pre_norm=norm,clipped=norm>C,post_clip_norm=float(torch.linalg.vector_norm(clipped)),noise_norm=float(torch.linalg.vector_norm(noise)),sigma=sigma,C=C)
