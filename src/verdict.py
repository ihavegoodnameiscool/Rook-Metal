"""V23 training-only costs. Inputs are final policy logits and offline labels."""
import torch
import torch.nn.functional as F

ARMS=('atlas','ranking','piece','combined')

def source_loss(scores,ids,policy):
    index=ids.clamp_min(0)//64
    valid=ids>=0
    def pool(x):
        return scores.new_zeros((len(ids),64)).scatter_add(1,index,x*valid)
    # Logsumexp within each source avoids underflow on a confidently wrong piece.
    x=scores.masked_fill(~valid,-1e4)
    peak=x.new_full((len(ids),64),-1e4).scatter_reduce_(1,index,x.detach(),'amax')
    group=peak+pool((x-peak.gather(1,index)).exp()).clamp_min(1e-20).log()
    return -(pool(policy)*group.log_softmax(1)).sum(1)

def preference(scores,ids,labels):
    # First two columns are ordered better, worse. Last two are weights
    # in ten-thousandths for confirmed severity and paired game outcomes.
    actions=labels[:,:2]
    hit=(ids[:,:,None]==actions[:,None,:])&(actions[:,None,:]>0)
    good=hit.any(1).all(1)&(actions[:,0]!=actions[:,1])
    selected=scores.gather(1,hit.long().argmax(1))
    gap=selected[:,0]-selected[:,1]
    weights=labels[:,2:].float().clamp(0,10000)/10000
    return (F.softplus(1-gap)*good)[:,None]*weights

def cost(arm,scores,ids,policy,labels,ok,depth,cp,wp,winner,rivals,v,quiet,eligible,metrics,sequence,which):
    if arm not in ARMS:raise ValueError(arm)
    if arm=='atlas':return 0.
    scores=scores.float()
    total=0.
    if arm in ('piece','combined'):
        source=source_loss(scores,ids,policy.float())
        multi=(policy.gt(0).sum(1)>1).float()
        scale=(.5+.5*multi)*(1+.35*quiet.float()*((v-.5).abs()<=.1))
        piece=(scale*source).mean()
        total=total+.16*piece
        if metrics is not None:metrics['source_ce']=source.mean().detach()
    if arm in ('ranking','combined'):
        # Use the worst current margin among credible same-root panel rivals.
        # Keep archived comparisons separate from independently rescored labels.
        valid=ok&(depth>=18)&(cp>0)&(wp>.03)&eligible[:,None]
        severity=((wp-.03)/.12).clamp(0,1)*valid
        # A return is useful evidence only where an observed teacher comparison
        # establishes the cost. Explicitly reinforce defensive returns too.
        origin=ids.gather(1,which)//64
        observed=sequence[:,:,4]>=3
        back=(sequence[:,:,1]==origin)&(sequence[:,:,2]==origin)
        line_known=observed[:,:1]&observed[:,1:]&valid
        squander=line_known&(v[:,None]>=.80)&~back[:,:1]&back[:,1:]
        save=line_known&(v[:,None]<=.30)&back[:,:1]&~back[:,1:]
        severity=severity*(1+.60*(squander|save).float())
        archived=(severity*F.softplus(1+rivals.float()-winner.float())).amax(1)
        panel=(archived*(1+.35*((v-.5).abs()<=.1))).mean()
        confirmed,play=(preference(scores,ids,labels)*eligible[:,None]).mean(0).unbind()
        # Fixed per-root denominator for equivalent graph and eager gradients.
        total=total+.20*panel+6.*confirmed+8.*play
        if metrics is not None:
            metrics.update(panel23=panel.detach(),verified23=confirmed.detach(),play23=play.detach())
    return total
