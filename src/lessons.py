from fixed import constant
"""Supervision only. Never imported by the move selector."""
import torch
from torch.nn import functional as F

def targets(sequence,stamp,pressure,cp_gap,wp_gap,v):
    # Columns correspond to the reference and at most ten alternatives.
    # Only compare with the common reference inside a teacher panel.
    seq=sequence.long()
    n=seq[:,:,4]
    reset,back=stamp.long().unbind(-1)
    paid=(n>=2)&(seq[:,:,6]<=62)
    # Some sacrifices require a preparatory move. A four-ply observation
    # is required for any delayed negative. Repayment must follow the cost.
    delayed=(n>=4)&~paid&(seq[:,:,8]<=62)
    committed=paid|delayed
    pos=pressure[:,:,6]==1
    later=((n>=5)&(seq[:,:,9]>=64))|((n>=7)&(seq[:,:,11]>=64))
    recovered=(pressure[:,:,5]==2)|(delayed&later&~pos)
    stuck=(pressure[:,:,5]==3)|(delayed&~later&(n>=7)&~pos)
    # An unrecovered offer can still be correct. Use relative quality labels
    # only on clear examples, independent of whether material returns.
    first=torch.ones_like(n[:,:1],dtype=torch.bool)
    preferred=torch.cat([first,(wp_gap<=.005)&(cp_gap<=30)],1)
    good=preferred&((v[:,None]>=.50)|pos)
    bad=torch.cat([~first,wp_gap>=.05],1)
    marked=committed&(good|bad)
    resolved=(paid&(pressure[:,:,5]>=2))|(delayed&(later|(n>=7)|pos))
    offer=torch.stack([paid,good,bad,recovered,pos,stuck,delayed],2)
    observed=torch.stack([n>=2,marked,marked,resolved,committed,resolved,(n>=4)&~paid],2)
    # Right censoring. An early observed capture or pawn move determines
    # every later deadline, even if the variation ends immediately.
    steps=constant(n,[3,5,7])
    times=(reset[...,None]>0)&(reset[...,None]<=steps)
    known=(n[...,None]>=steps)|(reset[...,None]>0)
    # Only the first reversal before reset is annotated, either side.
    # Safe means no lasting drop >= 2 after our fifth and seventh plies.
    floor=seq[:,:,9:12:2].amin(-1)-64
    late=torch.stack([back>0,floor>=-1,floor>=2],2)
    completed=(n>=7)
    masks=torch.stack([completed|(reset>0)|(back>0),completed,completed],2)
    return offer,observed,torch.cat([times,late],2),torch.cat([known,masks],2)

def losses(pred,clock,sequence,stamp,pressure,cp_gap,wp_gap,v,weights,material):
    offer,mask,y,known=targets(sequence,stamp,pressure,cp_gap,wp_gap,v)
    def loss(logits,labels,importance):
        bce=F.binary_cross_entropy_with_logits(logits,labels.float(),reduction='none')
        return (bce*importance).sum()/importance.sum().clamp_min(1)
    w=weights[...,None]
    # Share a balanced sample of accepted and costly offers, without giving
    # an ambiguous label to a move missing from the teacher panel.
    emph=1+offer*constant(pred,[2.,3.,0.,0.,4.,1.,2.])
    gate=loss(pred,offer,w*mask*emph)
    focus=1+3*((material>=2)&(v>=.75)).float()
    speed=loss(clock,y,w*known*focus[:,None,None]*(1+y*constant(clock,[0.,0.,0.,3.,0.,1.])))
    return .31*gate+.24*speed
