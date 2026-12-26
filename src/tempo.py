"""Tempo. One board encoder and a parallel readout over current legal actions."""
import torch
from torch import nn
from torch.nn import functional as F
from crown import Crown
from direction import Direction,confidence
from network import Net
from weave import pick
from aegis import Aegis,describe

MODES=('no_ledger','no_link','no_relation','no_finish','no_return','no_adjustment','no_direction')
def alignment(p,q):
    # All distributions address original identities or squares. Null mass
    # never counts as a match. These are features, not calibrated joint odds.
    return (p*q).sum(-1)
def at(p,t):
    return p.gather(2,t[...,None]).squeeze(-1)
def associations(roles,p,index,b):
    foe,own,actor,site=roles.unbind(1)
    reply,lost,finisher,goal,contact,caught=p.unbind(1)
    k=(b==12).float()[:,None]
    src,dst=index//64,index%64
    return torch.stack([
        alignment(actor,finisher),alignment(site,goal),alignment(caught,foe),alignment(lost,own),
        alignment(reply,caught),alignment(contact,site),alignment(lost,actor),alignment(reply,k),
        at(actor,src),at(lost,src),at(site,dst),at(contact,dst),
        at(site,src),at(goal,dst),caught.sum(-1),lost.sum(-1)],-1)

class Tempo(Crown):
    def __init__(self):
        super().__init__()
        self.ledger=nn.Linear(128,64,bias=False)
        self.trace_key=nn.Linear(96,48,bias=False)
        self.trace_query=nn.Linear(64,48)
        self.trace_prior=nn.Linear(32,6,bias=False)
        self.null=nn.Linear(64,6)
        # Shared representation of an identity and its focus, whether it
        # describes a current move or a latent role. No joint move decoding.
        self.binding=nn.Linear(96,32,bias=False)
        self.context=nn.Sequential(nn.Linear(64+96+16+32,32),nn.SiLU())
        self.events=nn.Linear(32,12)
        self.adjust=nn.Sequential(nn.Linear(32+12+4,32),nn.SiLU(),nn.Linear(32,1,bias=False))
        nn.init.zeros_(self.adjust[-1].weight)
        # A second training target on the SAME pair map, at the actual move
        # and at the teacher's follow-up. All head weights count in the budget.
        self.signature=nn.Linear(16,12)
        self.direction=Direction()

    def continuity(self,b,z,state,index,links,valid,roles):
        n,m=valid.shape
        q=self.trace_query(state).reshape(n,m,6,8).transpose(1,2)
        key=self.trace_key(z).reshape(n,64,6,8).transpose(1,2)
        prior=self.trace_prior(links.transpose(2,3)).permute(0,3,1,2)
        raw=(q@key.mT*(8**-.5)+prior).float()
        any_square=torch.ones_like(b,dtype=torch.bool)
        support=torch.stack([b>6,(b>0)&(b<6),b>0,any_square,any_square,(b>6)&(b<12)],1)
        raw=raw.masked_fill(~support[:,:,None,:],-1e4)
        raw=torch.cat([raw,self.null(state).transpose(1,2)[...,None].float()],-1)
        p=raw.softmax(-1)[...,:64]*valid[:,None,:,None]
        r=roles.transpose(1,2).softmax(-1)[...,:64]*valid[:,None,:,None]
        if self.mode=='no_finish':
            p=torch.cat([p[:,:2],p[:,2:4]*0,p[:,4:]],1)
        cues=associations(r,p,index,b)
        if self.mode=='no_relation':cues=cues*0
        content=(p@self.payload(z)[:,None]).transpose(1,2).reshape(n,m,96)
        left,right=self.binding(z).float().chunk(2,-1)
        now=pick(left,index//64)*pick(right,index%64)
        later=(r[:,2]@left)*(r[:,3]@right)
        if self.mode=='no_link':later=later*0
        if self.mode=='no_return':
            # Remove new evidence of the reply square and immediate payoff,
            # while keeping the original Crown representation intact.
            content=torch.cat([content[:,:,:64],content[:,:,64:]*0],-1)
            cues=cues*0;later=later*0
        h=self.context(torch.cat([state,content,cues,now,later],-1))
        return h,self.events(h).float(),raw.transpose(1,2),now,later

    def forward(self,b,a,info=None,training_parts=False):
        if info is None:info=describe(b,a,b.device)
        ids,x,bits=info
        dense,value,z=Net.forward(self,b,a,tokens=True)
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
        squares=(mask[:,:,[0,4]].flatten(1,2)@role.square()).reshape(n,m,2,12).float()
        pairs=(total[:,:,[0,4]].square()-squares)*.5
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
        delta=dense.new_zeros(n,4096)
        delta.scatter_add_(1,index,corr*valid)
        logits=dense+delta
        if training_parts:
            return (logits,value,dense,outcomes,roles,cost,horizon,trace,events,
                    self.signature(now).float(),self.signature(later).float(),adjustment,drift,slope)
        return logits,value

def build(kind):
    if kind=='tempo':return Tempo()
    if kind=='aegis':return Aegis()
    raise ValueError(kind)
