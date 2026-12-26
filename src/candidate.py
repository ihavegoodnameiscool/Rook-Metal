"""Isolated training interface for the next experiment. Import prototype first on sys.path."""
import torch
from torch import nn
from counterplay import Counterplay
from sovereign import Sovereign

class Isolated(Counterplay):
    """Keep the independent policy losses free of the trainable Counterplay correction."""
    def counterplay(self,*args):
        bias,fields=super().counterplay(*args)
        return bias,(fields,bias)
    def forward(self,b,a,info=None,training_parts=False):
        out=super().forward(b,a,info,training_parts)
        if not training_parts:return out
        fields,bias=out[-1]
        return (*out[:14],out[14]+bias,*out[15:-1],fields)

class Bottleneck(Sovereign):
    """Matched parent control. No Counterplay heads or bridge losses."""
    def __init__(self,parent='sovereign'):
        if parent not in ('joint','sovereign'):raise ValueError(parent)
        super().__init__(parent)
        self.pilot='atlas'
        self.v2=nn.Linear(256,36)
        self.v3=nn.Linear(36,1)

def batch_loss(net,ds,idx,device,cuda,metrics=None,*,temporal_scale=None):
    """Loss-only adapter for a future fixed-microbatch experiment. Five-column supplement in slot 17."""
    from grouped import objective
    from counter_loss import bridge_loss
    if len(ds) not in (17,18):raise ValueError('Expected 17 fields plus optional five-column labels')
    b,a,top,p,v,ids,feat,bits,labels,roles,panels,ident,seq,clock,stats,pairs,verified=[x[idx] for x in ds[:17]]
    review=None
    y=ds[17][idx] if len(ds)==18 else None
    if y is not None and y.shape[1]!=5:raise ValueError('Expected ranking supplement')
    with torch.autocast(device,dtype=torch.bfloat16,enabled=cuda):
        out=net(b,a,(ids,feat,bits),training_parts=True)
    if len(out) not in (18,19):raise ValueError('Unexpected network')
    base=objective(out[:18],ids,top,p,v,labels,roles,panels,ident,seq,clock,feat,b,stats,metrics,pairs,'atlas',verified,
                   temporal_scale=temporal_scale)
    extra=base.new_zeros(())
    if len(out)==19:
        extra=bridge_loss(out,ids,top,v,panels,ident,seq,stats,review)
    elif review is not None:raise ValueError('Parent has no review branch')
    if metrics is not None:
        with torch.no_grad():
            mask=ids>=0
            local=out[0].gather(1,ids.clamp_min(0)).masked_fill(~mask,-1e4)
            hits=ids==top[:,:1]
            metrics.update(bridge_loss=extra.detach(),top_target_nll=-(hits*local.log_softmax(-1)).sum(1).mean(),
                           top_coverage=hits.any(1).float().mean())
            if len(out)==19:
                q=out[-1][0]
                shift=(q-out[1].float()[:,None]).masked_fill(~mask,0)
                metrics.update(delta_mse=shift.square().sum()/mask.sum().clamp_min(1))
    loss=base+extra
    if y is None and getattr(net,'use_rank',False) and net.training:
        raise ValueError('Training rank requires the aligned 10M supplement')
    if y is not None and getattr(net,'use_rank',False):
        from supplement import penalties
        rank,_=penalties(out,[x[idx] for x in ds[:17]],y)
        if metrics is not None:
            metrics.update(rank_loss=rank.detach(),rank_fraction=(y[:,1]>0).float().mean())
        return loss+rank
    return loss
