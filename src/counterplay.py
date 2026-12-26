"""Rook-0.2 Counterplay. All action features come from one board encoding."""
import torch
from torch import nn
from torch.nn import functional as F
from sovereign import Sovereign,describe

class Counterplay(Sovereign):
    def __init__(self, mode='full', parent='sovereign'):
        if parent not in ('joint','sovereign') or mode not in ('full','aux','no_binding','no_pressure'):
            raise ValueError((mode,parent))
        super().__init__(parent)
        self.pilot='atlas'
        self.variant=mode
        self.v2=nn.Linear(256,36)
        self.v3=nn.Linear(36,1)
        self.binding_mix=nn.Linear(64,8)
        self.contents=nn.Linear(96,8,bias=False)
        self.response=nn.Linear(64+24+4,16)
        self.change_value=nn.Linear(16,36,bias=False)
        self.pressure=nn.Linear(16,1)
        self.channel=nn.Parameter(torch.tensor(-.50))
        nn.init.zeros_(self.change_value.weight)

    def counterplay(self,z,b,evidence,trace,value,valid):
        # Reuse the latent role basis from the recurrent exchanges. Each
        # component binds an opposing actor to a destination, without decoding.
        n=len(b)
        role=self.exchange.roles(z).view(n,64,8,4).permute(0,2,3,1)
        src=role[:,:,0].masked_fill((b<=6)[:,None],-1e4).log_softmax(-1)
        dst=role[:,:,1].log_softmax(-1)
        # Current move's direct forecasts act as a prior on components.
        prior=trace[:,:,0:5:4,:64].softmax(-1)
        agreement=(prior[:,:,0]@src.exp().mT)*(prior[:,:,1]@dst.exp().mT)
        mix=(self.binding_mix(evidence)+.5*(agreement+1.e-6).log()).log_softmax(-1)
        w=mix.exp()
        content=self.contents(z).tanh()
        actor,site=src.exp()@content,dst.exp()@content
        a,d=w@actor,w@site
        # Keep the interaction inside the expectation, not a product of
        # independently averaged squares. No reply tree or successor tokens.
        bind=w@(actor*site)-a*d
        if self.variant=='no_binding':
            a,d,bind=a*0,d*0,bind*0
        u=w@src.exp();v=w@dst.exp()
        cert=torch.stack([u.square().sum(-1),v.square().sum(-1),
                          w.square().sum(-1),(w*agreement).sum(-1)],-1)
        if self.variant=='no_binding':cert=cert*0
        h=F.silu(self.response(torch.cat((evidence,a,d,bind,cert),-1)))
        pressure=self.pressure(h).squeeze(-1)
        # A signed difference in the shared board value readout. The board
        # intercept cancels. No assumption that forcing a reply is bad.
        delta=F.linear(self.change_value(h),self.v3.weight).squeeze(-1)
        q=value.detach()[:,None]+delta
        gain=1. if self.variant=='no_pressure' else .75+.5*pressure.sigmoid()
        bias=2.5*self.channel.sigmoid()*gain*delta.tanh()
        if self.variant=='aux':bias=bias*0
        return bias*valid,(q,pressure,src,dst,mix)
