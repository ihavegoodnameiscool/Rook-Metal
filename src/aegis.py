from fixed import constant
"""Rook V11 Aegis. All alternatives share the same one-board representation."""
import torch
from torch import nn
from torch.nn import functional as F
from crown import Crown
from network import Net
from weave import pick
from ledger import encode

def describe(b,a,device):
    if torch.is_tensor(b):b,a=b.detach().cpu().numpy(),a.detach().cpu().numpy()
    ids,x,bits=encode(b,a)
    return torch.as_tensor(ids,device=device).long(),torch.as_tensor(x,device=device),torch.as_tensor(bits,device=device)

def relative_exposure(casualty,base,valid):
    """Weighted average over all other legal actions minus this action."""
    weight=(base.detach().float()*.55).masked_fill(~valid,-1e4).softmax(-1)*valid
    weight=.8*weight+.2*valid/valid.sum(1,keepdim=True).clamp_min(1)
    w=weight[...,None]
    avg=((w*casualty).sum(1,keepdim=True)-w*casualty)/(1-w).clamp_min(1e-5)
    delta=(avg-casualty)*valid[...,None]*(valid.sum(1)>1)[:,None,None]
    return delta

class Aegis(Crown):
    def __init__(self):
        super().__init__()
        # Retain the same initialization of common weights. No checkpoint input.
        self.ledger=nn.Linear(128,64,bias=False)
        self.trace_key=nn.Linear(96,48,bias=False)
        self.trace_query=nn.Linear(64,48)
        self.trace_prior=nn.Linear(32,4,bias=False)
        self.null=nn.Linear(64,4)
        # Two competing descriptions of an offer: compensated vs. costly.
        self.payoff=nn.Sequential(nn.Linear(128,32),nn.SiLU(),nn.Linear(32,8))
        self.reconcile=nn.Sequential(nn.Linear(64+64+32+8+4,40),nn.SiLU(),nn.Linear(40,64))
        self.route_gate=nn.Linear(64,4)
        self.branch=nn.Linear(64,4,bias=False)
        nn.init.zeros_(self.branch.weight)
        self.register_buffer('price',torch.tensor([0.,1.,3.,3.,5.,9.,0.,1.,3.,3.,5.,9.,0.]),persistent=False)

    def account(self,b,z,state,links,valid,base):
        n,m=valid.shape
        # One simultaneous attribution. No from/to pair for an opponent move.
        # Heads indicate an opposing actor, a friendly casualty, a mating
        # agent of either color, and a focal square. Each has a null token.
        q=self.trace_query(state).view(n,m,4,12).transpose(1,2)
        k=self.trace_key(z).view(n,64,4,12).transpose(1,2)
        prior=self.trace_prior(links.transpose(2,3)).permute(0,3,1,2)
        logits=(q@k.mT*(12**-.5)+prior).float()
        support=torch.stack([b>6,(b>0)&(b<6),b>0,torch.ones_like(b,dtype=torch.bool)],1)
        logits=logits.masked_fill(~support[:,:,None,:],-1e4)
        logits=torch.cat([logits,self.null(state).transpose(1,2)[...,None].float()],-1)
        alpha=logits.softmax(-1)[...,:64]*valid[:,None,:,None]
        if self.mode=='no_finish':alpha=torch.cat([alpha[:,:2],alpha[:,2:]*0],1)
        if self.mode=='no_danger':alpha=torch.cat([alpha[:,:2]*0,alpha[:,2:]],1)
        payload=self.payload(z)
        summaries=(alpha@payload[:,None]).transpose(1,2).reshape(n,m,64)
        # For each identity, compare exposure to what *other* plausible moves
        # concede. Detach the policy weights to avoid gaming the reference set.
        # Diagonal excluded in O(actions*squares), with finite singleton handling.
        casualty=alpha[:,1]
        delta=relative_exposure(casualty,base,valid)
        # Keep savings and new risks separate even when their total cancels.
        rescued=delta.relu()
        exposed=(-delta).relu()
        contrast=torch.cat([rescued@payload,exposed@payload],-1)
        prices=self.price[b.long()][:,None,:]
        stakes=torch.stack([(casualty*prices).sum(-1),(rescued*prices).sum(-1),
                             (exposed*prices).sum(-1),casualty.sum(-1)],-1)
        if self.mode=='no_rescue':
            contrast=contrast*0
            stakes=stakes*constant(stakes,[1,0,0,1])
        payout=self.payoff(torch.cat([state,summaries],-1)).float()
        hidden=payout.tanh() if self.mode!='no_payoff' else payout*0
        addition=self.reconcile(torch.cat([state,summaries,contrast,hidden,stakes],-1))
        return addition,logits.transpose(1,2),payout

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
        residual,trace,payout=self.account(b,z,state,links,valid,dense.gather(1,index))
        refined=state+update+residual
        peers=self.compare(refined,index,valid,mask)
        evidence=self.contrast_norm(refined+F.silu(self.integration(torch.cat([refined,peers],-1))))
        horizon=self.horizon(evidence).float()
        evidence=evidence+self.prospect(torch.cat([evidence,horizon.tanh()],-1))
        raw=self.cost(evidence).float()
        cost=torch.cat([raw[:,:,:1],raw[:,:,:1]-F.softplus(raw[:,:,1:]).cumsum(-1)],-1)
        risk=(cost.sigmoid()*self.levels).sum(-1)
        score=(self.readout(h)+self.final(evidence)).float().squeeze(-1)
        # Separate gradients for checks, captures, offers and quiet play.
        # Soft routing allows overlapping explanations. No fixed action bonuses.
        clue=torch.stack([x[:,:,3]>0,x[:,:,27]>0,x[:,:,356]>0,(x[:,:,3]==0)&(x[:,:,27]==0)],-1)
        gate=(self.route_gate(state).float()+1.5*clue.float()).softmax(-1)
        specialists=(gate*self.branch(evidence).float()).sum(-1)
        if self.mode!='no_specialists':score=score+specialists
        score=score-1.5*self.penalty_scale.sigmoid()*risk
        corr=12*(score/12).tanh()
        delta=dense.new_zeros(n,4096)
        delta.scatter_add_(1,index,corr*valid)
        logits=dense+delta
        if training_parts:return logits,value,dense,outcomes,roles,cost,horizon,trace,payout
        return logits,value

def build(kind):
    if kind=='aegis':return Aegis()
    if kind=='crown':return Crown()
    raise ValueError(kind)
