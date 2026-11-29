"""Course methods; preserve frozen local optimization and aggregation."""
import copy
from collections import OrderedDict
import numpy as np
import torch
from torch import nn

def teacher_weights(method,clients,public,cosine_weights):
    if method=="feddp": return cosine_weights(clients,public)
    if method=="feddp_uniform_teacher": return torch.full((len(clients),len(public)),1/len(clients))
    if method=="fedavg_lr": return None
    raise ValueError(method)

def fed_round(model,clients,public,alpha,cfg,rng):
    distill=cfg['course_method']!='fedavg_lr'
    ids=rng.choice(len(public),min(cfg['public_sample_limit'],len(public)),replace=False)
    px=torch.from_numpy(public[ids]); states=[]; logits=[]; counts=[]; local_losses=[]
    for c in clients.values():
        local=copy.deepcopy(model); local.train(); opt=torch.optim.AdamW(local.parameters(),lr=cfg['local_lr'])
        sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=3,factor=.2)
        x,y=c['sampled']; loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,y),batch_size=cfg['batch_size'],shuffle=True)
        for _ in range(cfg['local_epochs']):
            correct=0; total_loss=0.
            for bx,by in loader:
                opt.zero_grad(); z=local(bx); loss=nn.functional.cross_entropy(z,by);loss.backward();opt.step()
                correct+=int((z.argmax(1)==by).sum());total_loss+=float(loss.detach())*len(by)
            sched.step(correct/len(y))
        # Author Client.train replaces local_sample_number with the trainer's
        # return value, which is the oversampled dataset size, not raw row count.
        local_losses.append(total_loss/len(y)); states.append(copy.deepcopy(local.state_dict()));counts.append(len(y))
        local.eval()
        with torch.no_grad():
            if distill: logits.append(local(px))
    state=OrderedDict((k,sum(s[k]*(n/sum(counts)) for s,n in zip(states,counts))) for k in states[0])
    model.load_state_dict(state); model.train()
    if not distill:
        return dict(local_loss=float(np.mean(local_losses)),kd_loss=None,public_indices=[],alpha_min=None,alpha_max=None,aggregation_sample_counts=dict(zip(clients,counts)))
    teacher=(torch.stack(logits)*alpha[:,ids,None]).sum(0).detach()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['distill_lr'])
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',patience=1,factor=.2)
    temp=cfg['temperature']; epoch_loss=0.
    for _ in range(cfg['distill_epochs']):
        losses=[]
        for start in range(0,len(px),cfg['batch_size']):
            bx=px[start:start+cfg['batch_size']];tz=teacher[start:start+cfg['batch_size']]
            opt.zero_grad();z=model(bx)
            # Explicit mean matches author's KLDivLoss default (batch AND class mean).
            loss=temp**2*nn.functional.kl_div(nn.functional.log_softmax(z/temp,dim=1),nn.functional.softmax(tz/temp,dim=1),reduction='none').mean()
            loss.backward();opt.step();losses.append(float(loss.detach()))
        epoch_loss=float(np.mean(losses));sched.step(epoch_loss)
    return dict(local_loss=float(np.mean(local_losses)),kd_loss=epoch_loss,public_indices=ids.tolist(),alpha_min=float(alpha[:,ids].min()),alpha_max=float(alpha[:,ids].max()),aggregation_sample_counts=dict(zip(clients,counts)))
