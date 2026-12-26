"""Balance quiet and forcing policy focus."""
import torch

def balance(focus,quiet,v):
    # Match the two means within the original 100-row group while preserving
    # its total policy weight. Dampen extreme changes on very small groups.
    n=len(v);size=min(n,100)
    w=focus.view(-1,size);equal=(v-.5).abs().view_as(w)<=.1
    q=quiet.view_as(w)
    def avg(m):return (w*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1)
    ref=avg(equal)
    factors=torch.where(q,ref/avg(equal&q).clamp_min(.01),ref/avg(equal&~q).clamp_min(.01))
    proposed=w*factors.clamp(.75,1.4)
    return torch.where(equal,proposed*ref/((proposed*equal).sum(1,keepdim=True)/equal.sum(1,keepdim=True).clamp_min(1)).clamp_min(.01),w).reshape(-1)

