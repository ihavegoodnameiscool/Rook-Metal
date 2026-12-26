"""Training-only long range targets. No teacher data enters the forward pass."""
import torch
from torch.nn import functional as F

def route_nll(maps,mix,first,labels):
    # Four distributions per horizon. Near uses plies 2,3. Far uses
    # two observations per role (plies 4,5 and 6,7), with censoring.
    n=len(labels)
    w=mix.gather(1,first[:,:,None,None,None].expand(-1,-1,2,4,4)).squeeze(1)
    pred=(w.unsqueeze(-1)*maps[:,None]).sum(-2)
    y=labels.long().reshape(n,3,4)
    live=y<64
    p=torch.cat([pred,pred[:,1:]],1).gather(-1,y.clamp_max(63).unsqueeze(-1)).squeeze(-1)
    err=-p.clamp_min(1e-9).log()*live
    return err.sum((1,2))/live.sum((1,2)).clamp_min(1)

def objectives(branch,labels,which,known,sequence,pressure,ids,local,gap,depth,v,active):
    maps,mix,head=branch
    plan=route_nll(maps,mix,which[:,:1],labels)*active
    # The origin of the third-ply actor is measured on the current board.
    # An opponent's reversal alone is not a return by our mover.
    src=ids.gather(1,which)//64
    actor,site,seen=sequence[:,:,1],sequence[:,:,2],sequence[:,:,4]
    valid=known&(depth>=18)
    mask=torch.cat([active[:,None],valid],1)
    observed=mask&(seen>=3)
    back=(actor==src)&(site==src)
    switch=actor!=src
    def mean(x,w):return (x*w).sum(1)/w.sum(1).clamp_min(1)
    # Teach the near horizon on the alternatives as well. Include the
    # opponent's original piece and target even if our third ply is missing.
    targets=torch.stack([pressure[:,:,0],sequence[:,:,0],actor,site],-1)[:,1:].long()
    obs=torch.stack([seen>=2,seen>=2,seen>=3,seen>=3],-1)[:,1:]&valid[...,None]&(targets<64)
    selected=mix[:,:,0].gather(1,which[:,1:,None,None].expand(-1,-1,4,4))
    at=maps.gather(-1,targets.clamp_max(63).transpose(1,2)[:,:,None,:].expand(-1,-1,4,-1))
    likelihood=(selected*at.permute(0,3,1,2)).sum(-1)
    rival=mean(-likelihood.clamp_min(1e-9).log().flatten(1),obs.float().flatten(1))
    h=head.gather(1,which[...,None].expand(-1,-1,4))
    _,hold,reverse,relay=h.unbind(-1)
    def binary(x,y):return F.binary_cross_entropy_with_logits(x,y.float(),reduction='none')
    intent=mean(binary(reverse,back)*(1+3*back.float())+binary(relay,switch),observed.float())
    # Only margins relative to the common winner. No absolute evaluation of
    # an unknown rival and no penalty for a good repetition.
    severity=((gap-.02)/.16).clamp(0,1)
    retain=mean(F.smooth_l1_loss(hold[:,:1]-hold[:,1:],1.5*severity,reduction='none'),valid.float())
    # Minimize the chance of selecting a verified inferior alternative.
    # Compare each to its own anchor separately to avoid cross-depth rankings.
    logits=local.gather(1,which)
    p_bad=(logits[:,1:]-logits[:,:1]).sigmoid()
    worse=severity*valid
    wrong_return=back[:,1:]&~back[:,:1]&observed[:,1:]&observed[:,:1]
    conversion=(p_bad*worse*(1+.7*wrong_return.float())).sum(1)/worse.sum(1).clamp_min(1)
    ahead=((v-.70)/.15).clamp(0,1)
    equal=((v-.5).abs()<=.1).float()
    route=(plan*(1+.35*equal+.55*ahead)).mean()
    risk=(conversion*ahead).mean()
    total=.085*route+.035*rival.mean()+.025*intent.mean()+.08*(retain*(.35+ahead)).mean()+.50*risk
    return total,plan.mean(),risk
