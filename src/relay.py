"""V9 Relay. One square encoder, a shared graph of alternative actions, one legal argmax."""
import torch
from torch import nn
from torch.nn import functional as F
from network import Net
from weave import Weave,pick
from links import encode

def describe(b,a,device):
    if torch.is_tensor(b):
        b,a=b.detach().cpu().numpy(),a.detach().cpu().numpy()
    ids,x,tags=encode(b,a)
    return torch.as_tensor(ids,device=device).long(),torch.as_tensor(x,device=device),torch.as_tensor(tags,device=device)

class Relay(Weave):
    def __init__(self):
        super().__init__()
        self.extra=nn.Linear(96,64,bias=False)
        self.duties=nn.Linear(8*12,64,bias=False)
        # Compare mutually exclusive choices through their shared constraints.
        self.probe=nn.Linear(64,3*64,bias=False)
        self.join=nn.Linear(128,64)
        self.affinity=nn.Parameter(torch.tensor([[1.,0.,0.,0.],[0.,1.,0.,0.],
                                                 [0.,0.,2.,0.],[0.,0.,0.,2.]]))
        self.topology=nn.LayerNorm(64)
        self.square_key=nn.Linear(96,24,bias=False)
        self.square_value=nn.Linear(96,24,bias=False)
        self.query=nn.Linear(64,24)
        self.empty=nn.Linear(64,1)
        self.bias=nn.Linear(16,1,bias=False)
        self.outcomes=nn.Sequential(nn.Linear(88,64),nn.SiLU(),nn.Linear(64,20))
        self.relate=nn.Sequential(nn.Linear(64+24+20,96),nn.SiLU(),nn.Linear(96,64))
        self.combine=nn.LayerNorm(64)
        self.final=nn.Sequential(nn.Linear(64,48),nn.SiLU(),nn.Linear(48,1,bias=False))
        nn.init.zeros_(self.final[-1].weight)
        self.pool=nn.Linear(64,8)
        self.classify=nn.Sequential(nn.Linear(64*2+5,48),nn.SiLU(),nn.Linear(48,1))
        self.condition=nn.Sequential(nn.Linear(64*2,48),nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.classify[-1].weight)

    def compare(self,h,ids,valid,mask):
        # Each relation spans actions on this same input. No line of play.
        n,m=ids.shape
        src,dst=ids//64,ids%64
        def shared(t):return (t[:,:,None]==t[:,None,:]).float()
        def overlap(a):
            a=a.float()
            a=a*a.square().sum(-1,keepdim=True).clamp_min(1).rsqrt()
            return a@a.mT
        defense=mask[:,:,3]+mask[:,:,11]+mask[:,:,8]
        objective=mask[:,:,4]+mask[:,:,7]+mask[:,:,10]+mask[:,:,13]
        rel=torch.stack((shared(src),shared(dst),overlap(defense),overlap(objective)),-1)
        bias=F.linear(rel,self.affinity).permute(0,3,1,2)
        # Avoid same-action self votes. The sentinel for a single choice
        # keeps attention finite and the context is then zeroed.
        self_only=torch.eye(m,dtype=torch.bool,device=h.device)[None,None]
        bias=bias.masked_fill(self_only|~valid[:,None,None,:],-1e4)
        q,k,v=self.probe(self.topology(h)).view(n,m,3,4,16).permute(2,0,3,1,4)
        message=F.scaled_dot_product_attention(q,k,v,bias.to(q.dtype).contiguous())
        message=message.transpose(1,2).reshape(n,m,64)*(valid.sum(-1)>1)[:,None,None]
        return F.silu(self.join(torch.cat((message,h-message),-1)))

    def partition(self,h,valid,x):
        # Compare risky moves with risky moves, and quiet moves with quiet
        # moves. Estimate separately how much evidence each group has.
        # Group ids are defined entirely by the static input features.
        quiet=(x[:,:,3]==0)&(x[:,:,27]==0)
        risk=x[:,:,47]<0
        group=2*risk.long()+quiet.long()
        members=(group[:,None,:]==torch.arange(4,device=h.device)[None,:,None])&valid[:,None,:]
        counts=members.sum(2)
        present=counts>0
        votes=self.pool(h).float()[:,None].masked_fill(~members[...,None],-1e4)
        attention=votes.softmax(2)*members[...,None]
        grouped=(attention[...,None]*h.reshape(*h.shape[:2],8,8)[:,None]).sum(2).flatten(2)
        across=grouped.sum(1,keepdim=True)/present.sum(1,keepdim=True).clamp_min(1)[...,None]
        eye=torch.eye(4,device=h.device).expand(len(h),-1,-1)
        features=torch.cat([grouped,grouped-across,eye,counts.float().log1p()[...,None]],-1)
        evidence=self.classify(features).squeeze(-1).float().masked_fill(~present,-1e4)
        relative=self.condition(torch.cat([h,h-pick(grouped,group)],-1)).squeeze(-1).float()
        return group,evidence,relative

    def forward(self,b,a,info=None,training_parts=False):
        if info is None:info=describe(b,a,b.device)
        ids,x,bits=info
        dense,value,z=Net.forward(self,b,a,tokens=True)
        index=ids.clamp_min(0)
        valid=ids>=0
        n,m=ids.shape
        orig,dest=self.from_to(z).chunk(2,-1)
        anchor=pick(orig,index//64)+pick(dest,index%64)
        mask=self.lookup[bits.long()].reshape(n,m,16,64)
        if self.mode=='no_duty':
            x=x.clone();x[:,:,128:]=0
            mask=mask.clone();mask[:,:,8:]=0
        role=self.role(z).tanh()
        moments=(mask.flatten(1,2)@torch.cat([role,role.square()],-1)).reshape(n,m,16,24).float()
        total,squares=moments.chunk(2,-1)
        pairs=(total[:,:,[0,4]].square()-squares[:,:,[0,4]])*.5
        events=torch.cat([total[:,:,:8].flatten(2),pairs.flatten(2)],-1)
        witness=self.relations(events.asinh())+self.duties(total[:,:,8:].flatten(2).asinh())
        facts=x.float().asinh()
        h=F.silu(anchor+self.facts(facts[:,:,:128])+self.extra(facts[:,:,128:])+witness*(1+self.gate(anchor).tanh()))
        vote=self.vote(self.norm_edge(h)).float().masked_fill(~valid[...,None],-1e4).softmax(1)
        center=(vote*h).sum(1,keepdim=True)
        h=h+F.silu(self.fusion(torch.cat([h,h-center],-1)))
        if self.mode!='no_compare':h=h+self.compare(h,index,valid,mask)
        # Predict the original identity of an eventual material target, or none.
        # No teacher information enters this network. Only original tokens are read.
        state=self.combine(h)
        contact=self.query(state)@self.square_key(z).mT*(24**-.5)
        contact=contact+self.bias(mask.transpose(2,3)).squeeze(-1)
        allowed=(b>6)&(b<12)
        contact=contact.float().masked_fill(~allowed[:,None,:],-1e4)
        targets=torch.cat([contact,self.empty(state).float()],-1)
        pooled=targets.softmax(-1)[:,:,:64]@self.square_value(z)
        outcomes=self.outcomes(torch.cat((state,pooled),-1)).float()
        if self.mode=='no_forecast':
            pooled=torch.zeros_like(pooled);outcomes=torch.zeros_like(outcomes)
        insight=self.relate(torch.cat((state,pooled,outcomes.tanh()),-1))
        adjustment=self.readout(h)+self.final(state+insight)
        group,evidence,relative=self.partition(state+insight,valid,x)
        if self.mode!='no_groups':
            # A bounded residual, never an override. Subtract the group
            # evidence already present in the individual action logits.
            raw=dense.gather(1,index)+adjustment.float().squeeze(-1)
            members=(group[:,None,:]==torch.arange(4,device=b.device)[None,:,None])&valid[:,None,:]
            implicit=raw.detach()[:,None].masked_fill(~members,-1e4).logsumexp(-1)
            gap=(evidence.log_softmax(1)-implicit.log_softmax(1)).gather(1,group)
            # Uniform evidence conveys no information, including at initialization.
            present=members.any(-1)
            spread=(evidence.masked_fill(~present,-1e4).amax(1,keepdim=True)-
                    evidence.masked_fill(~present,1e4).amin(1,keepdim=True)).clamp_min(0)
            trust=(spread.detach()/2).tanh()
            adjustment=adjustment+(.65*trust*(gap/3).tanh()+1.5*(relative/3).tanh())[...,None]
        corr=12*(adjustment.float().squeeze(-1)/12).tanh()
        delta=dense.new_zeros(n,4097)
        delta.scatter_(1,ids.masked_fill(~valid,4096),corr)
        logits=dense+delta[:,:4096]
        if training_parts:return logits,value,dense,outcomes,targets,group,evidence,relative
        return logits,value

def build(kind):
    if kind=='relay':return Relay()
    if kind=='weave':return Weave()
    raise ValueError(kind)
