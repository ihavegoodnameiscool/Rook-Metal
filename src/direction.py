"""A learned direction for reversible motion. No opponent or successor is evaluated."""
import torch
from torch import nn

class Direction(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix=nn.Linear(26,15)
        self.maps=nn.Parameter(.02*torch.randn(5,3,64))
        self.register_buffer('types',torch.tensor([1,2,3,4,5,7,8,9,10,11]),persistent=False)

    def potential(self,b):
        # A return to the same position precludes any pawn move, capture
        # or castling. The only inputs here are invariant inside such a loop.
        counts=(b[...,None]==self.types).sum(1).float().log1p()
        us=(b==1).view(-1,8,8).sum(1).float()
        them=(b==7).view(-1,8,8).sum(1).float()
        w=self.mix(torch.cat([counts,us,them],1)).float().view(-1,5,3).softmax(-1)
        return (w[...,None]*self.maps).sum(2).tanh()

    def forward(self,b,index,valid):
        p=self.potential(b)
        s,t=index//64,index%64
        mover=b.long().gather(1,s)
        reversible=(mover>=2)&(mover<=6)&(b.long().gather(1,t)==0)&valid
        reversible=reversible&~((mover==6)&((t-s).abs()==2))
        row=(mover-2).clamp(0,4)*64
        field=p.flatten(1)
        delta=.5*(field.gather(1,row+t)-field.gather(1,row+s))
        return delta*reversible

def confidence(value):
    # A nonnegative gate cannot reverse the sign of the potential change.
    return ((value.detach().float().sigmoid()-.65)/.30).clamp(0,1)
