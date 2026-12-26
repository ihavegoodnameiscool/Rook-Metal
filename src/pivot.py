"""Pivot. Predict the board's priorities independently of the move list."""
import torch
from torch import nn
from compass import Compass, Tempo, MODES as BASE, describe

MODES=BASE+('no_pivot','no_priority','no_intent','no_coordination')

def maneuvers(b,ids,x):
    # The native gain bit includes promotion but misses en passant.
    s,t=ids.clamp_min(0)//64,ids.clamp_min(0)%64
    pawn=b.gather(1,s)==1
    # Castling checks may be delivered by the rook on f1 or d1.
    castle=x[:,:,29]!=0
    file=torch.where(t==6,5,3)
    king=(b==12).long().argmax(1,keepdim=True)
    first=b.reshape(-1,8,8)[:,1:].ne(0).long().argmax(1)+1
    rook_check=castle&(king==first.gather(1,file)*8+file)
    return (ids>=0)&(x[:,:,3]==0)&(x[:,:,27]==0)&~(pawn&(s%8!=t%8))&~rook_check

class Pivot(Compass):
    def __init__(self):
        super().__init__()
        self.priorities=nn.Linear(96,4)
        self.pivot_strength=nn.Parameter(torch.zeros(3))

    def revise(self,b,z,ids,x,trace,prior):
        # Allocate probability first to maneuver vs forcing action, then
        # to a source among maneuvers. Correct in log space. A rook with
        # many destinations must not get extra votes from this head.
        valid=ids>=0
        src=ids.clamp_min(0)//64
        quiet=maneuvers(b,ids,x)
        own=(b>0)&(b<=6)
        actor,partner,site,intent=self.priorities(z).float().unbind(-1)
        intent=intent.mean(-1,keepdim=True)
        base=prior.detach().masked_fill(~valid,-1e4).softmax(1)*valid
        mass=torch.zeros_like(actor).scatter_add(1,src,base*quiet)
        available=torch.zeros_like(actor).scatter_add(1,src,quiet.float())>0
        actor=actor.masked_fill(~available,-1e4)
        partner=partner.masked_fill(~own,-1e4)
        q=mass.sum(1,keepdim=True)
        residual=actor.log_softmax(1)-((mass+1e-8)/(q+1e-8)).log()
        select=residual.gather(1,src)
        category=intent-torch.logit(q,eps=1e-6)
        both=quiet.any(1,keepdim=True)&(valid&~quiet).any(1,keepdim=True)
        # Compare latent follow-up piece and destination distributions
        # against board-wide forecasts. A null role has zero alignment.
        # No follow-up action is decoded or evaluated.
        forecast=torch.stack([partner,site],1).softmax(-1)
        roles=trace[:,:,2:4].float().softmax(-1)[...,:64]
        overlap=(roles*forecast[:,None]).sum(-1)
        centered=overlap-(overlap*base[...,None]).sum(1,keepdim=True)
        coordination=4*centered[:,:,0]+8*centered[:,:,1]
        use=self.mode!='no_pivot'
        weights=self.pivot_strength.tanh()
        shift=weights[0]*.85*(select/2).tanh()*quiet*(use and self.mode!='no_priority')
        shift=shift+weights[1]*.65*(category/2).tanh()*quiet*both*(use and self.mode!='no_intent')
        shift=shift+weights[2]*.45*coordination.tanh()*(use and self.mode!='no_coordination')
        return shift*valid,(actor,partner,site,intent,quiet)

def build(kind):
    if kind=='pivot':return Pivot()
    if kind=='tempo':return Tempo()
    raise ValueError(kind)
