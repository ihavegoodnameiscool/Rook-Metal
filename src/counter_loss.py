"""Learns from current-board reference panels and optional offline audits only."""
import torch
from torch.nn import functional as F
from grouped import objective

def slots(ids,moves):
    hit=(ids[:,:,None]==moves[:,None,:])&(moves[:,None,:]>0)
    return hit.long().argmax(1),hit.any(1)

def selected(z,index):
    return z.gather(1,index[...,None].expand(-1,-1,z.size(-1)))

def joint_nll(src,dst,mix,col,s,t):
    a=selected(src.transpose(1,2),s.clamp(0,63))
    d=selected(dst.transpose(1,2),t.clamp(0,63))
    return -(a+d+selected(mix,col)).logsumexp(-1)

def avg(loss,mask):
    return ((loss*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()

def bridge_loss(outputs,ids,top,target,panels,identity,events,history,review=None,*,filter_gaps=True):
    q,pressure,src,dst,mix=outputs[-1]
    win,live=slots(ids,top[:,:1])
    enabled=live&(history[:,6:7]==0)
    rivals,seen=slots(ids,panels[:,:,0])
    observed=seen&enabled&(panels[:,:,3]>=18)&(rivals!=win)
    cols=torch.cat([win,rivals],1)
    mask=torch.cat([enabled,observed],1)
    # Learn a signed action value against the board anchor. For alternatives
    # only relative gaps within a common-winner panel are comparable.
    anchor=q.gather(1,win)
    root=F.binary_cross_entropy_with_logits(anchor,target.float()[:,None],reduction='none')
    value=(root*enabled).mean()
    gap=panels[:,:,2].float()/1000
    def distance(rival,truth):
        predicted=anchor.sigmoid()-q.gather(1,rival).sigmoid()
        return F.smooth_l1_loss(predicted,truth,beta=.05,reduction='none')
    # A gap larger than the root value would require a negative probability
    # for the rival. Keep all ordering and reply labels and the original denominator.
    amount=distance(rivals,gap)*(1+2*gap.clamp(0,.20)/.2)
    if filter_gaps:
        amount=amount.masked_fill(gap>target.float()[:,None]+.001,0.)
    loss=avg(amount,observed)
    s,t=identity[:,:,0],events[:,:,0]
    reply=mask&(events[:,:,4]>=2)&(s<64)&(t<64)
    bind=avg(joint_nll(src,dst,mix,cols,s,t),reply)
    extra=q.new_zeros(())
    if review is not None:
        rival,legal=slots(ids,review[:,1:2])
        known=enabled&legal&(top[:,:1]==review[:,:1])&(rival!=win)
        amount=review[:,2:3].float()/10000
        ok=known&(amount>0)
        sharp=review[:,5:6]
        active=known&(sharp>=0)
        penalty=F.binary_cross_entropy_with_logits(pressure.gather(1,rival),sharp.float().clamp(0,1),reduction='none')
        a,d=review[:,3:4],review[:,4:5]
        narrow=active&(sharp==1)&(a<64)&(d<64)
        local=outputs[0].gather(1,ids.clamp_min(0))
        rank=F.softplus(.5+local.gather(1,rival)-local.gather(1,win))
        w=((amount-.03)/.12).clamp(0,1)
        # Fixed denominator. An isolated review cannot dominate a microbatch.
        extra=(ok*(distance(rival,amount)+.30*w*rank)+.20*active*penalty+
               .08*narrow*joint_nll(src,dst,mix,rival,a,d)).mean()
    return .12*value+.6*loss+.035*bind+extra

def combined(parts,ds,review=None):
    b,_,top,p,v,ids,features,_,labels,roles,panels,ident,seq,clock,stats,pairs,legacy=ds
    base=objective(parts[:-1],ids,top,p,v,labels,roles,panels,ident,seq,clock,features,b,stats,
                   pairs=pairs,arm='atlas',verified=legacy)
    return base+bridge_loss(parts,ids,top,v,panels,ident,seq,stats,review)
