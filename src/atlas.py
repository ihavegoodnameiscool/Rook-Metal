"""Atlas. Two time horizons, four roles, four spatial distributions per role."""
import torch
from torch import nn
from torch.nn import functional as F
from accord_base import Compass,describe
import accord

class Atlas(Compass):
    def __init__(self):
        super().__init__()
        # Spend part of the dense value projection on spatial reasoning.
        self.v2=nn.Linear(512,48)
        self.v3=nn.Linear(48,1)
        self.fields=nn.Linear(96,16,bias=False)
        self.content22=nn.Linear(96,8,bias=False)
        self.mix22=nn.Linear(64,32)
        self.decide22=nn.Linear(136,24)
        self.end22=nn.Linear(24,4,bias=False)
        nn.init.zeros_(self.end22.weight)

    def atlas(self,z,b,index,valid,evidence,signal,value,roles,cost):
        # Actor identity always refers to the piece on the current board.
        # Each of the two landing-site distributions supports any square.
        n,m=index.shape
        maps=self.fields(z).float().transpose(1,2).reshape(n,4,4,64)
        all_sq=torch.ones_like(b,dtype=torch.bool)
        support=torch.stack([b>6,all_sq,(b>0)&(b<=6),all_sq],1)
        maps=maps.masked_fill(~support[:,:,None,:],-1e4).softmax(-1)
        mix=self.mix22(evidence).float().view(n,m,2,4,4).softmax(-1)
        # Pool before conditioning on an action. No move x horizon x square tensor.
        content=(maps.flatten(1,2)@self.content22(z)).float().reshape(n,4,4,8)
        diff=mix[:,:,1]-mix[:,:,0]
        shift=torch.einsum('nmrd,nrdk->nmrk',diff,content).float().flatten(2)
        s,t=index//64,index%64
        # A cue for a potential immediate return. The distributions are marginal,
        # so this is evidence for a learned decision, never a repetition rule.
        back=roles[:,:,2:4].float().softmax(-1).gather(-1,s[:,:,None,None].expand(-1,-1,2,1)).squeeze(-1)
        reversible=(b.long().gather(1,s)>1)&(b.long().gather(1,t)==0)&valid
        reversible=reversible&~((b.long().gather(1,s)==6)&((s-t).abs()==2))
        ahead=((value.detach().float().sigmoid()-.65)/.25).clamp(0,1)[:,None]
        cues=torch.cat([back*reversible[...,None],reversible[...,None].float(),ahead.expand_as(s)[...,None],cost.sigmoid()],-1)
        features=torch.cat([evidence,signal,shift,cues],-1)
        heads=self.end22(F.silu(self.decide22(features))).float()
        plan,hold,returning,coordinate=heads.unbind(-1)
        # At most 0.85 logits. No general bonus for trades or pawn pushes.
        strategy=plan*(1+.20*coordinate.tanh())
        conversion=hold.tanh()*(1+.30*returning.tanh()*reversible)
        change=.85*(strategy+.65*ahead*conversion).tanh()*valid
        if self.mode=='no_conversion22':change=.85*strategy.tanh()*valid
        if self.mode=='no_atlas':change=change*0
        return change,(maps,mix,heads)

def build(kind):
    return Atlas() if kind=='atlas' else accord.build(kind)
