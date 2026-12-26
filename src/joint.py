"""Match recorded continuations to current moves. Labels never enter inference."""
import torch
from torch.nn import functional as F

def loss(traces,which,active,ok,depth,pressure,seq,policy,metrics):
    if not traces:return 0.
    seen=seq[:,:,4]
    y=torch.stack([pressure[:,:,0],seq[:,:,0],seq[:,:,1],seq[:,:,2]],-1).long()
    # Censor both members of any incomplete role pair. Unknown is encoded as 64.
    known=torch.cat([active[:,None],ok&(depth>=18)],1)
    two=known&(seen>=2)&(y[:,:,:2]<64).all(-1)
    three=two&(seen>=3)&(y[:,:,2:]<64).all(-1)
    mask=torch.stack([two,two,three,three],-1)
    valid=three[:,:1]&three[:,1:]&(y[:,:1]!=y[:,1:]).any(-1)
    valid=valid&(which[:,:1]!=which[:,1:])
    # Same reply, different follow-up: neither the board nor the
    # opponent's immediate response alone identifies the right line.
    shared=valid&(y[:,:1,:2]==y[:,1:,:2]).all(-1)
    total=0.
    for i,(logits,maps,mix) in enumerate(traces):
        # A common mixture component must explain all observed roles together.
        role=maps.gather(3,y.clamp(0,63).transpose(1,2)[:,None].expand(-1,maps.size(1),-1,-1))
        observed=(role.permute(0,3,1,2)*mask[:,:,None]).sum(-1)
        weights=mix.gather(1,which[:,:,None].expand(-1,-1,mix.size(-1)))
        aligned=(weights+observed).logsumexp(2)
        nll=-aligned/mask.sum(-1).clamp_min(1)
        root=(nll[:,0]*two[:,0]).mean()
        rival=((nll[:,1:]*two[:,1:]).sum(1)/two[:,1:].sum(1).clamp_min(1)).mean()
        # Compare actual pairings against swapping entire lines between two
        # same-board candidates. Pure board difficulty cancels in the difference.
        crossed=(weights[:,:1]+observed[:,1:]).logsumexp(2)+(weights[:,1:]+observed[:,:1]).logsumexp(2)
        margin=aligned[:,:1]+aligned[:,1:]-crossed
        swap=((F.softplus(-margin)*(valid.float()+.5*shared.float())).sum(1)/valid.sum(1).clamp_min(1)).mean()
        early=-(logits.log_softmax(1)*policy).sum(1).mean()
        total=total+.065*root+.035*rival+.045*swap+.08*early
        if metrics is not None:
            metrics.update(swap_correct=((margin.detach()>0)&valid).sum().float()/len(y),
                           swap_count=valid.sum().float()/len(y),
                           same_correct=((margin.detach()>0)&shared).sum().float()/len(y),
                           same_count=shared.sum().float()/len(y))
            metrics.update(joint_nll=root.detach(),swapped_loss=swap.detach(),draft_ce=early.detach())
    return total/len(traces)
