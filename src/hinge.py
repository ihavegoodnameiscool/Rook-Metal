"""Rook-1.0 candidate. Training-only move ordering on annotated alternatives."""
import torch
from population import POPULATION
from torch.nn.functional import softplus

def terms(b,v,history,panels,mate,move,ok,winner,rivals,phase=True,ordering=True,quiet=None):
    pieces=(b!=0).sum(1)
    contested=(v>.35)&(v<.65)
    middle=contested&(pieces>12)&(pieces<=20)
    # Fixed population factors preserve per-row additivity across GPU chunks.
    weight=torch.ones_like(v)
    if phase:
        weight=(weight+middle.float()*0.5466)*POPULATION["regular"]
    difference=rivals-winner
    if not ordering:
        return weight,torch.zeros_like(v),torch.zeros_like(v)
    rival,cp,gap,depth=panels.unbind(-1)
    trusted=(history[:,0]>=20)&(history[:,6]==0)&(mate[:,0]==0)&(history[:,1]==history[:,2])
    approved=(ok&trusted[:,None]&(rival>0)&(rival!=move[:,:1])&
              (cp>=65)&(gap>=60)&(depth>=20)&(depth*4>=3*history[:,:1])&
              (gap<=1000*v[:,None]+1))
    # The strongest eligible rival sets the focus. Unverified moves
    # receive no new penalty. Cap the coefficient and discount already safe leads.
    worst=difference.masked_fill(~approved,-1e4).amax(1)
    active=approved.any(1)
    focus=(.30+.70*torch.sigmoid(2*(worst.detach()+.50)))
    dose=.08+.08*contested.float()+.10*middle.float()
    from rival_focus import distribute
    cost=softplus(worst+.50) if quiet is None else distribute(difference,approved,worst,gap,depth,v,pieces,quiet)
    penalty=active.float()*dose*focus*cost
    return weight,penalty,active.float()
