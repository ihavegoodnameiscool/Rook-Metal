"""Compass: factor the decision into choosing an actor and choosing its destination."""
import torch
from torch import nn
from torch.nn import functional as F
from tempo import Tempo, Net, pick, describe, confidence, associations

MODES=('no_plan','no_guard','no_compass','no_actor','no_board','no_direction','no_adjustment','no_return','no_ledger','no_link')

def contrast_vectors(v,source,valid,prior):
    # A soft reference over plausible actions, never over padding. Pool
    # by original actor with linear memory instead of a move-by-move matrix.
    weight=(prior.detach()/2).clamp(-8,8).exp()*valid
    payload=torch.cat([v,torch.ones_like(v[...,:1])],-1)*weight[...,None]
    groups=v.new_zeros(v.size(0),64,payload.size(-1))
    groups.scatter_add_(1,source[...,None].expand_as(payload),payload)
    def mean(t):return t[...,:-1]/t[...,-1:].clamp_min(1e-8)
    actor=pick(mean(groups),source)
    board=mean(payload.sum(1,keepdim=True))
    return v-actor,actor-board

class Compass(Tempo):
    def __init__(self):
        super().__init__()
        self.option=nn.Linear(96,24)
        self.position=nn.Linear(96,12)
        self.judge=nn.Sequential(nn.Linear(60,16),nn.SiLU(),nn.Linear(16,14))
        self.plan=nn.Linear(16,1,bias=False)
        nn.init.zeros_(self.plan.weight)

    def compass(self,z,evidence,signal,index,valid,prior):
        v=self.option(torch.cat([evidence,signal],-1)).float().tanh()
        within,between=contrast_vectors(v,index//64,valid,prior)
        if self.mode=='no_actor':within=within*0
        if self.mode=='no_board':between=between*0
        context=self.position(z.mean(1)).float().tanh()[:,None].expand(-1,index.size(1),-1)
        hidden=F.silu(self.judge[0](torch.cat([within,between,context],-1)).float()+.5*v[...,:16])
        predictions=self.judge[2](hidden).float()
        # Predict exposure and comparative quality separately. An unobserved
        # offer is never treated as evidence of a bad move.
        paid,good,bad,repaid,mate,stuck,delayed,regret=predictions[...,:8].unbind(-1)
        exposure=paid.sigmoid()+.5*(-paid).sigmoid()*delayed.sigmoid()
        guard=.28*exposure*((good-bad+.3*(repaid-stuck)+.3*mate)/2).tanh()
        plan=.50*(self.plan(hidden).float().squeeze(-1)-.35*regret.sigmoid()).tanh()
        if self.mode in ('no_guard','no_compass'):guard=guard*0
        if self.mode in ('no_plan','no_compass'):plan=plan*0
        return (plan+guard)*valid,predictions

    def forward(self,b,a,info=None,training_parts=False):
        if info is None:info=describe(b,a,b.device)
        ids,x,bits=info
        dense,value,z,traces=Net.forward(self,b,a,tokens=True,actions=ids)
        index=ids.clamp_min(0)
        valid=ids>=0
        n,m=ids.shape
        orig,dest=self.from_to(z).chunk(2,-1)
        anchor=pick(orig,index//64)+pick(dest,index%64)
        mask=self.lookup[bits[:,:,:192].long()].reshape(n,m,24,64)
        links=self.lookup[bits[:,:,192:].long()].reshape(n,m,32,64)
        if self.mode=='no_ledger':
            x=x.clone();x[:,:,352:]=0
            links=links*0
        role=self.role(z).tanh()
        total=(mask.flatten(1,2)@role).reshape(n,m,24,12).float()
        squares=(mask[:,:,0:5:4].flatten(1,2)@role.square()).reshape(n,m,2,12).float()
        pairs=(total[:,:,0:5:4].square()-squares)*.5
        events=torch.cat([total[:,:,:8].flatten(2),pairs.flatten(2)],-1)
        witness=self.relations(events.asinh())+self.duties(total[:,:,8:16].flatten(2).asinh())
        witness=witness+self.changes(total[:,:,16:].flatten(2).asinh())
        facts=x.float().asinh()
        board=self.facts(facts[:,:,:128])+self.extra(facts[:,:,128:224])+self.control(facts[:,:,224:352])
        board=board+self.ledger(facts[:,:,352:])
        h=F.silu(anchor+board+witness*(1+self.gate(anchor).tanh()))
        vote=self.vote(self.norm_edge(h)).float().masked_fill(~valid[...,None],-1e4).softmax(1)
        center=(vote*h).sum(1,keepdim=True)
        h=h+F.silu(self.fusion(torch.cat([h,h-center],-1)))
        h=h+self.compare(h,index,valid,mask)
        state=self.combine(h)
        roles,pooled,message=self.assign(b,state,z,mask,valid)
        outcomes=self.outcomes(torch.cat([state,pooled],-1)).float()
        update=self.feedback(torch.cat([state,pooled,self.echo(message),outcomes.tanh()],-1))
        signal,events,trace,now,later=self.continuity(b,z,state,index,links,valid,roles)
        refined=state+update
        peers=self.compare(refined,index,valid,mask)
        evidence=self.contrast_norm(refined+F.silu(self.integration(torch.cat([refined,peers],-1))))
        horizon=self.horizon(evidence).float()
        evidence=evidence+self.prospect(torch.cat([evidence,horizon.tanh()],-1))
        raw=self.cost(evidence).float()
        cost=torch.cat([raw[:,:,:1],raw[:,:,:1]-F.softplus(raw[:,:,1:]).cumsum(-1)],-1)
        risk=(cost.sigmoid()*self.levels).sum(-1)
        score=(self.readout(h)+self.final(evidence)).float().squeeze(-1)
        # The unadjusted policy must solve the task on its own. The
        # learned amendment is signed and bounded in FINAL logit units.
        score=score-1.5*self.penalty_scale.sigmoid()*risk
        proposal=12*(score/12).tanh()
        adjustment=self.adjust(torch.cat([signal,events.tanh(),cost.sigmoid()],-1)).float().squeeze(-1)
        adjustment=1.5*(adjustment/1.5).tanh()
        if self.mode=='no_adjustment':adjustment=adjustment*0
        slope=self.direction(b,index,valid)
        drift=.50*confidence(value)[:,None]*slope
        if self.mode=='no_direction':drift=drift*0
        corr=proposal+adjustment+drift
        change,predictions=self.compass(z,evidence,signal,index,valid,dense.gather(1,index)+corr)
        branch=None
        if hasattr(self,'atlas'):
            delta22,branch=self.atlas(z,b,index,valid,evidence,signal,value,roles,cost)
            change=change+delta22
        corr=corr+change
        bridge=None
        if hasattr(self,'counterplay'):
            with torch.autocast(z.device.type,enabled=False):
                bias,bridge=self.counterplay(z.float(),b,evidence.float(),trace.float(),value.float(),valid)
            corr=corr+bias
        delta=dense.new_zeros(n,4096)
        delta.scatter_add_(1,index,corr*valid)
        logits=dense+delta
        if training_parts:
            parts=(logits,value,dense,outcomes,roles,cost,horizon,trace,events,
                    self.signature(now).float(),self.signature(later).float(),adjustment,drift,slope,change,predictions)
            if bridge is not None:return (*parts,branch,traces,bridge)
            return parts if branch is None else (*parts,branch,traces)
        return logits,value


def build(kind):
    if kind=='compass':return Compass()
    if kind=='tempo':return Tempo()
    raise ValueError(kind)
