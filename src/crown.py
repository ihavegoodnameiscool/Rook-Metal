"""Crown. A policy over current actions, with simultaneous attribution to root squares."""
import torch
from torch import nn
from torch.nn import functional as F
from network import Net
from weave import pick
from relay import Relay
from static_map import encode

def describe(b,a,device):
    if torch.is_tensor(b):
        b,a=b.detach().cpu().numpy(),a.detach().cpu().numpy()
    ids,x,bits=encode(b,a)
    return torch.as_tensor(ids,device=device).long(),torch.as_tensor(x,device=device),torch.as_tensor(bits,device=device)

class Crown(Relay):
    def __init__(self):
        super().__init__()
        # Preserve initialization of common weights. No pretrained weights are read.
        for name in ('pool','classify','condition','square_key','square_value','query','empty','bias','outcomes','relate'):
            delattr(self,name)
        self.control=nn.Linear(128,64,False)
        self.changes=nn.Linear(96,64,False)
        self.keys=nn.Linear(96,64,False)
        self.payload=nn.Linear(96,16,False)
        self.questions=nn.Linear(64,64)
        self.absent=nn.Linear(64,4)
        self.incident=nn.Linear(24,4,False)
        self.outcomes=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,20))
        self.echo=nn.Linear(4*16,32,False)
        self.feedback=nn.Sequential(nn.Linear(64+64+32+20,96),nn.SiLU(),nn.Linear(96,64))
        self.contrast_norm=nn.LayerNorm(64)
        self.integration=nn.Linear(128,64)
        # How quickly does an annotated advantage convert, in either direction?
        # The forecast is hidden evidence, never a hard-coded priority.
        self.horizon=nn.Sequential(nn.Linear(64,48),nn.SiLU(),nn.Linear(48,14))
        self.prospect=nn.Sequential(nn.Linear(64+14,64),nn.SiLU(),nn.Linear(64,64))
        self.cost=nn.Sequential(nn.Linear(64,48),nn.SiLU(),nn.Linear(48,4))
        # Monotone loss thresholds share a single policy correction.
        self.penalty_scale=nn.Parameter(torch.tensor(-1.))
        self.register_buffer('levels',torch.tensor([.20,.40,.65,.90]),persistent=False)

    def assign(self,b,state,z,mask,valid):
        n,m=state.shape[:2]
        # Four distributions, computed together. No ordered decoding.
        # Original enemy at risk, original friendly at risk, friendly piece
        # carrying the plan and its focal square. Last slot means absent.
        q=self.questions(state).reshape(n,m,4,16).transpose(1,2)
        key=self.keys(z).reshape(n,64,4,16).transpose(1,2)
        prior=self.incident(mask.transpose(2,3)).permute(0,3,1,2)
        logits=(q@key.mT*.25+prior).float()
        support=torch.stack([(b>6)&(b<12),(b>0)&(b<6),(b>0)&(b<=6),torch.ones_like(b,dtype=torch.bool)],1)
        logits=logits.masked_fill(~support[:,:,None,:],-1e4)
        logits=torch.cat([logits,self.absent(state).transpose(1,2)[...,None].float()],-1)
        alpha=logits.softmax(-1)[...,:64]*valid[:,None,:,None]
        pooled=alpha@self.payload(z)[:,None]
        # Aggregate competing claims about the SAME original square, then read
        # back the difference from each action's own state. Exclude self exactly.
        # The nonnegative affinity is a dot product of square distributions.
        agreement=(alpha@alpha.mT).float()
        agreement=agreement.masked_fill(torch.eye(m,device=b.device,dtype=torch.bool),0)
        message=agreement@state.reshape(n,m,4,16).transpose(1,2)
        message=message.float()/(1+agreement.sum(-1,keepdim=True))
        return logits.transpose(1,2),pooled.transpose(1,2).reshape(n,m,64),message.transpose(1,2).reshape(n,m,64)

    def forward(self,b,a,info=None,training_parts=False):
        if info is None:info=describe(b,a,b.device)
        ids,x,bits=info
        dense,value,z=Net.forward(self,b,a,tokens=True)
        index=ids.clamp_min(0)
        valid=ids>=0
        n,m=ids.shape
        orig,dest=self.from_to(z).chunk(2,-1)
        anchor=pick(orig,index//64)+pick(dest,index%64)
        mask=self.lookup[bits.long()].reshape(n,m,24,64)
        if self.mode=='no_control':
            x=x.clone();x[:,:,224:]=0
            mask=mask.clone();mask[:,:,16:]=0
        role=self.role(z).tanh()
        total=(mask.flatten(1,2)@role).reshape(n,m,24,12).float()
        squares=(mask[:,:,[0,4]].flatten(1,2)@role.square()).reshape(n,m,2,12).float()
        pairs=(total[:,:,[0,4]].square()-squares)*.5
        events=torch.cat([total[:,:,:8].flatten(2),pairs.flatten(2)],-1)
        witness=self.relations(events.asinh())+self.duties(total[:,:,8:16].flatten(2).asinh())
        witness=witness+self.changes(total[:,:,16:].flatten(2).asinh())
        facts=x.float().asinh()
        board=self.facts(facts[:,:,:128])+self.extra(facts[:,:,128:224])+self.control(facts[:,:,224:])
        h=F.silu(anchor+board+witness*(1+self.gate(anchor).tanh()))
        vote=self.vote(self.norm_edge(h)).float().masked_fill(~valid[...,None],-1e4).softmax(1)
        center=(vote*h).sum(1,keepdim=True)
        h=h+F.silu(self.fusion(torch.cat([h,h-center],-1)))
        h=h+self.compare(h,index,valid,mask)
        state=self.combine(h)
        roles,pooled,message=self.assign(b,state,z,mask,valid)
        if self.mode=='no_roles':pooled=pooled*0;message=message*0
        if self.mode=='no_sharing':message=message*0
        outcomes=self.outcomes(torch.cat([state,pooled],-1)).float()
        update=self.feedback(torch.cat([state,pooled,self.echo(message),outcomes.tanh()],-1))
        refined=state+update
        # Second use of the same graph weights, still over the original move set.
        peers=self.compare(refined,index,valid,mask)
        if self.mode=='no_second':peers=peers*0
        evidence=self.contrast_norm(refined+F.silu(self.integration(torch.cat([refined,peers],-1))))
        horizon=self.horizon(evidence).float()
        if self.mode!='no_horizon':
            evidence=evidence+self.prospect(torch.cat([evidence,horizon.tanh()],-1))
        raw=self.cost(evidence).float()
        cost=torch.cat([raw[:,:,:1],raw[:,:,:1]-F.softplus(raw[:,:,1:]).cumsum(-1)],-1)
        risk=(cost.sigmoid()*self.levels).sum(-1)
        if self.mode=='no_cost':risk=risk*0
        score=(self.readout(h)+self.final(evidence)).float().squeeze(-1)
        score=score-1.5*self.penalty_scale.sigmoid()*risk
        corr=12*(score/12).tanh()
        # Reduce padding to zero before scatter. No duplicate valid indices.
        delta=dense.new_zeros(n,4096)
        delta.scatter_add_(1,index,corr*valid)
        logits=dense+delta
        if training_parts:return logits,value,dense,outcomes,roles,cost,horizon
        return logits,value

def build(kind):
    if kind=='crown':return Crown()
    if kind=='relay':return Relay()
    raise ValueError(kind)
