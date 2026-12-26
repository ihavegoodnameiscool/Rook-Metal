"""Rook V8 Weave. A single-board policy with joint origin, destination and witness features."""
from network import Net
from incidence import encode
import torch
from torch import nn
from torch.nn import functional as F

def describe(b,a,device):
    if torch.is_tensor(b):b,a=b.detach().cpu().numpy(),a.detach().cpu().numpy()
    ids,x,bits=encode(b,a)
    return (torch.as_tensor(ids,device=device).long(),torch.as_tensor(x,device=device),
            torch.as_tensor(bits,device=device))

def pick(z,index):
    return z.gather(1,index[...,None].expand(-1,-1,z.shape[-1]))

class Weave(Net):
    def __init__(self):
        super().__init__('rook')
        self.register_buffer('lookup',((torch.arange(256)[:,None]>>torch.arange(8))&1).float(),persistent=False)
        self.role=nn.Linear(96,12)
        self.from_to=nn.Linear(96,128)
        self.facts=nn.Linear(128,64,bias=False)
        self.relations=nn.Linear(120,64,bias=False)
        self.gate=nn.Linear(64,64)
        self.norm_edge=nn.LayerNorm(64)
        self.vote=nn.Linear(64,64)
        self.fusion=nn.Linear(128,64)
        self.readout=nn.Linear(64,1,bias=False)
        nn.init.zeros_(self.readout.weight)
        self.mode='full'
    def forward(self,b,a,info=None,training_parts=False):
        if info is None:info=describe(b,a,b.device)
        ids,x,tags=info
        dense,v,z=super().forward(b,a,tokens=True)
        valid=ids>=0
        index=ids.clamp_min(0)
        orig,dest=self.from_to(z).chunk(2,-1)
        anchor=pick(orig,index//64)+pick(dest,index%64)
        if self.mode=='no_ring':
            x=x.clone();x[:,:,:24]=0;x[:,:,101:109]=0;x[:,:,112:116]=0
        elif self.mode=='no_pressure':
            x=x.clone();x[:,:,46:84]=0;x[:,:,96:107]=0
        # Each edge pools the original square tokens incident to eight
        # independent relation sets. No new position is constructed.
        mask=self.lookup[tags.long()].reshape(len(b),-1,64)
        role=self.role(z).tanh()
        moments=(mask@torch.cat([role,role.square()],-1)).reshape(len(b),ids.size(1),8,24).float()
        totals,squares=moments.chunk(2,-1)
        # Interactions across distinct members, for gained and threatened sets.
        pairs=(totals[:,:,[0,4]].square()-squares[:,:,[0,4]])*.5
        events=torch.cat([totals.flatten(2),pairs.flatten(2)],-1)
        if self.mode=='no_witness':events=torch.zeros_like(events)
        relations=self.relations(events.asinh())
        h=F.silu(anchor+self.facts(x.float().asinh())+relations*(1+self.gate(anchor).tanh()))
        ballot=self.vote(self.norm_edge(h)).float().masked_fill(~valid[...,None],-1e4).softmax(1)
        center=(ballot*h).sum(1,keepdim=True)
        h=h+F.silu(self.fusion(torch.cat([h,h-center],-1)))
        correction=12*(self.readout(h).float().squeeze(-1)/12).tanh()
        # One score per action, including all 4,096 base logits. Padding
        # scatter writes only the sentinel column.
        delta=dense.new_zeros(len(b),4097)
        delta.scatter_(1,ids.masked_fill(~valid,4096),correction)
        logits=dense+delta[:,:4096]
        if training_parts:return logits,v,dense
        return logits,v

def build(kind):
    if kind=='weave':return Weave()
    if kind=='pawn':return Net('pawn')
    if kind=='cage':
        from cage import V5
        return V5()
    if kind=='prism':
        from prism import Prism
        return Prism()
    raise ValueError(kind)
