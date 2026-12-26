"""Rook-0.1. Fixed-depth inference on one current board. No target data in the player."""
import torch
from torch import nn
from torch.nn import functional as F
from atlas import Atlas,describe
from weave import pick

ARMS=('atlas','depth','joint','sovereign','gated','moe')

class Exchange(nn.Module):
    # Each of eight components describes four correlated square roles.
    K=8
    def __init__(self):
        super().__init__()
        self.roles=nn.Linear(96,self.K*4,bias=False)
        self.ends=nn.Linear(96,24,bias=False)
        self.mix=nn.Linear(12,self.K)
        self.send=nn.Linear(12,8)
        self.write=nn.Linear(48,96,bias=False)
        self.gate=nn.Parameter(torch.full((96,),-1.5))
        self.recall=nn.Parameter(torch.full((96,),-2.5))
        self.outer=nn.RMSNorm(96,eps=1e-5)
        self.phase=nn.Parameter(torch.randn(2,96)*.01)

    def baseline(self,x,anchor,b,ids,q,k,step,feedback):
        # A single probability distribution over moves available right now.
        # Neither an argmax nor a successor board is used inside the loop.
        n=len(b);valid=ids>=0;src=ids.clamp_min(0)//64;dst=ids.clamp_min(0)%64
        with torch.autocast(x.device.type,enabled=False):
            z=self.outer(x.float())
            logits=(pick(q(z),src)*pick(k(z),dst)).sum(-1)*32**-.5
            logits=logits.masked_fill(~valid,-1e4)
            w=(logits/1.6).softmax(1)*valid
            w=.9*w+.1*valid/valid.sum(1,keepdim=True).clamp_min(1)
            a,d=self.ends(z).chunk(2,-1)
            a,d=pick(a,src),pick(d,dst)
            h=F.silu(a+d+.3*a*d)
            mix=self.mix(h).log_softmax(-1)
            maps=self.roles(z).view(n,64,self.K,4).permute(0,2,3,1)
            any_sq=torch.ones_like(b,dtype=torch.bool)
            support=torch.stack((b>6,any_sq,(b>0)&(b<=6),any_sq),1)
            maps=maps.masked_fill(~support[:,None],-1e4).log_softmax(-1)
            # Route the same latent messages to both endpoints and to the
            # four predicted roles. Factorization avoids a moves x 4096 table.
            msg=(self.send(h).tanh()*w[...,None])
            def pool(indices):
                return msg.new_zeros(n,64,8).scatter_add_(1,indices[...,None].expand_as(msg),msg)
            packets=mix.exp().transpose(1,2)@msg
            context=maps.exp().permute(0,3,2,1).flatten(1,2)@packets
            state=torch.cat((pool(src),pool(dst),context.reshape(n,64,32)),dim=-1)
            update=self.write((16*state).asinh())
            # Reinject a position-specific anchor. Preserve the residual scale.
            rms=x.float().square().mean(-1,keepdim=True).add(1e-5).sqrt().detach()
            revised=x.float()/rms+self.recall.sigmoid()*self.outer(anchor.float())+self.phase[step]
            if feedback:revised=revised+self.gate.sigmoid()*update
            return rms*F.rms_norm(revised,(96,),eps=1e-5), (logits,maps,mix)

    def forward(self,x,anchor,b,ids,q,k,step,feedback):
        mod=getattr(self,'accel',None)
        if not (getattr(mod,'bundle',False) or getattr(mod,'anchor',False)):
            return self.baseline(x,anchor,b,ids,q,k,step,feedback)
        # A single probability distribution over moves available right now.
        # Neither an argmax nor a successor board is used inside the loop.
        n=len(b);valid=ids>=0;src=ids.clamp_min(0)//64;dst=ids.clamp_min(0)%64
        with torch.autocast(x.device.type,enabled=False):
            z=self.outer(x.float())
            mod=getattr(self,'accel',None)
            if getattr(mod,'bundle',False):
                # The two endpoint projections have bias. The other two do not.
                weights=torch.cat([q.weight,k.weight,self.ends.weight,self.roles.weight])
                bias=torch.cat([q.bias,k.bias,z.new_zeros(56)])
                qq,kk,ends,role=F.linear(z,weights,bias).split([32,32,24,32],-1)
            else:
                qq,kk,ends,role=q(z),k(z),self.ends(z),self.roles(z)
            logits=(pick(qq,src)*pick(kk,dst)).sum(-1)*32**-.5
            logits=logits.masked_fill(~valid,-1e4)
            w=(logits/1.6).softmax(1)*valid
            w=.9*w+.1*valid/valid.sum(1,keepdim=True).clamp_min(1)
            a,d=ends.chunk(2,-1)
            a,d=pick(a,src),pick(d,dst)
            h=F.silu(a+d+.3*a*d)
            mix=self.mix(h).log_softmax(-1)
            maps=role.view(n,64,self.K,4).permute(0,2,3,1)
            any_sq=torch.ones_like(b,dtype=torch.bool)
            support=torch.stack((b>6,any_sq,(b>0)&(b<=6),any_sq),1)
            maps=maps.masked_fill(~support[:,None],-1e4).log_softmax(-1)
            # Route the same latent messages to both endpoints and to the
            # four predicted roles. Factorization avoids a moves x 4096 table.
            msg=(self.send(h).tanh()*w[...,None])
            def pool(indices):
                return msg.new_zeros(n,64,8).scatter_add_(1,indices[...,None].expand_as(msg),msg)
            packets=mix.exp().transpose(1,2)@msg
            context=maps.exp().permute(0,3,2,1).flatten(1,2)@packets
            state=torch.cat((pool(src),pool(dst),context.reshape(n,64,32)),dim=-1)
            update=self.write((16*state).asinh())
            # Reinject a position-specific anchor. Preserve the residual scale.
            if feedback and getattr(mod,'anchor',False):
                from anchor import Return
                y=Return.apply(x,anchor,update,self.recall.sigmoid()*self.outer.weight,self.phase[step],self.gate.sigmoid(),mod)
                return y,(logits,maps,mix)
            rms=x.float().square().mean(-1,keepdim=True).add(1e-5).sqrt().detach()
            revised=x.float()/rms+self.recall.sigmoid()*self.outer(anchor.float())+self.phase[step]
            if feedback:revised=revised+self.gate.sigmoid()*update
            return rms*F.rms_norm(revised,(96,),eps=1e-5), (logits,maps,mix)

class Sovereign(Atlas):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.arm=arm
        self.rounds=3 if arm in ('depth','sovereign','gated','moe') else 2
        self.exchange_enabled=arm in ('joint','sovereign','gated','moe')
        self.exchange_feedback=True
        if self.exchange_enabled:
            self.v1=nn.Linear(96,4)
            self.v2=nn.Linear(256,48)
            self.exchange=Exchange()
        if arm in ('gated','moe'):
            from experts import attach
            for i in (2,3):attach(self.blocks[i],arm=='moe')

    def iterate(self,x,b,ids,edges,l,run):
        x=run(run(x,0,0),1,1)
        anchor=x;traces=[]
        for t in range(self.rounds):
            s,h=self.endpoint(self.norm(x)).chunk(2,-1)
            c=(((s@h.mT)*l).flatten(1)@self.inner.T)*(b!=0)
            x=x+c.tanh()[:,:,None]*self.route[min(t,1)]
            stage=2+2*min(t,1)
            x=run(run(x,2,stage),3,stage+1)
            if self.exchange_enabled and t+1<self.rounds:
                x,tr=self.exchange(x,anchor,b,ids,self.pq,self.pk,t,self.exchange_feedback)
                traces.append(tr)
        return run(run(x,4,6),5,7),traces

def build(kind):
    from candidate import Bottleneck,Isolated
    parent='sovereign'
    if kind=='sovereign':
        model=Sovereign(parent)
        model.pilot='atlas'
        return model
    if kind!='rank':raise ValueError(kind)
    net=Isolated('full',parent)
    net.use_rank=kind=='rank'
    return net
