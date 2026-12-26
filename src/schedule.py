"""Optimizer schedule and deterministic averaging of the final training tail."""
import math
import torch
BATCH=500
RATE=.03
PEAK=(.014,.0021)
def configure(total):
    global STEPS,FIRST,WARM,DECAY
    if total<3000000 or total%BATCH:raise ValueError('Invalid total')
    STEPS=total//BATCH
    FIRST=STEPS-min(5000,STEPS*15//100)+1
    WARM=min(1000,STEPS//40)
    DECAY=STEPS*7//10
def multiplier(step):
    if not 1<=step<=STEPS:raise ValueError(step)
    if step<=WARM:return step/WARM
    if step<=DECAY:return 1.
    return .025+.975*.5*(1+math.cos(math.pi*(step-DECAY)/(STEPS-DECAY)))
@torch.no_grad()
def accumulate(average,model,step):
    if step<FIRST:return
    if step==FIRST:
        if average:raise ValueError('Unexpected earlier average')
        average.update({k:p.detach().clone() for k,p in model.named_parameters()})
    else:
        torch._foreach_lerp_([average[k] for k,p in model.named_parameters()],list(model.parameters()),RATE)
def recover(saved,model,step):
    if step<FIRST:
        if saved:raise ValueError('Early average')
        return {}
    params=dict(model.named_parameters())
    if set(saved)!=set(params):raise ValueError('Incomplete average')
    for k,x in saved.items():
        if x.shape!=params[k].shape or x.dtype!=params[k].dtype or not torch.isfinite(x).all():
            raise ValueError('Invalid average '+k)
    return {k:t.to(params[k].device) for k,t in saved.items()}
def published(model,average):
    if set(average)!=set(dict(model.named_parameters())):raise ValueError('Missing averaged parameters')
    return {**model.state_dict(),**average}
