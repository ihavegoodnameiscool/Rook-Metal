import torch
from torch import nn
from torch.nn import functional as F
from geometry import REACH, INNER

def norm(d=96):
    return nn.RMSNorm(d,eps=1e-5)

class Bias(nn.Module):
    def __init__(self):
        super().__init__()
        self.compress=nn.Linear(256,32)
        self.norm1=nn.LayerNorm(32)
        self.mix=nn.Linear(32,64)
        self.norm2=nn.LayerNorm(16)

    def forward(self,x,templates):
        z=x.reshape(-1,64,4,24).mean(-1).flatten(1)
        z=self.norm1(F.gelu(self.compress(z)))
        return templates(self.norm2(F.gelu(self.mix(z)).view(-1,4,16))).view(-1,4,64,64)

class Block(nn.Module):
    def __init__(self,width=192):
        super().__init__()
        self.n1,self.n2,self.qn,self.kn=norm(),norm(),norm(24),norm(24)
        self.qkv=nn.Linear(96,288,False)
        self.proj=nn.Linear(96,96,False)
        self.gab=Bias()
        self.up=nn.Linear(96,2*width,False)
        self.down=nn.Linear(width,96,False)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.proj.weight)

    def forward(self,x,templates,extra):
        y=self.n1(x)
        q,k,v=self.qkv(y).view(-1,64,3,4,24).permute(2,0,3,1,4)
        bias=self.gab(y,templates)
        if extra is not None:
            bias=bias+extra.to(v.dtype)
        a=F.scaled_dot_product_attention(self.qn(q).to(v.dtype),self.kn(k).to(v.dtype),v,bias)
        x=x+self.proj(a.transpose(1,2).reshape(-1,64,96))
        if hasattr(self,'select'):
            from experts import routed
            return x+routed(self,self.n2(x))
        g,u=self.up(self.n2(x)).chunk(2,-1)
        return x+self.down(F.silu(g)*u)

class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=norm()
        self.send=nn.Linear(96,48,False)
        self.write=nn.Linear(192,96)
        self.read=nn.Linear(48,96,False)

    def forward(self,x,m,r):
        z=self.norm(x)
        p=self.send(z).view(-1,64,4,12).transpose(1,2)
        a=(r@p).transpose(1,2).reshape(-1,64,48)
        g,u=self.write(torch.cat([z,a,m],-1)).chunk(2,-1)
        m=m+g.sigmoid()*(u.tanh()-m)
        return x+self.read(m),m

class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.spec=None
        if isinstance(kind,dict) and 'builtin' in kind:
            from recipe import check
            kind=check(kind)['builtin']
        if isinstance(kind,dict):
            from recipe import check
            self.spec=check(kind)
            kind='custom'
        self.kind=kind
        self.piece,self.castle,self.ep=[nn.Embedding(n,96) for n in (13,16,9)]
        for e in (self.piece,self.castle,self.ep):
            nn.init.normal_(e.weight,std=96**-.5)
        self.square=nn.Parameter(torch.randn(64,96)*.02)
        self.templates=nn.Linear(16,4096)
        nn.init.normal_(self.templates.weight,std=.02)
        nn.init.zeros_(self.templates.bias)
        if self.spec:
            seq=self.spec['layers']
            ids=[i for i in seq if type(i)==int]
            self.blocks=nn.ModuleList(Block(self.spec['width']) for _ in set(ids))
            self.phase=nn.Parameter(torch.randn(len(ids),96)*.02)
            if any(i in seq for i in ('carry','reset','forget')):
                self.threat=Memory()
            if 'forget' in seq:
                self.forget=nn.Linear(144,48)
            if 'experts' in seq:
                self.router=nn.Linear(96,4)
                self.experts=nn.ModuleList(nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,96)) for _ in range(4))
            if 'merge' in seq:
                self.merge=nn.Linear(192,96)
            if 'anchor' in seq:
                self.anchor=nn.Parameter(torch.full((96,),-2.0))
        else:
            self.blocks=nn.ModuleList(Block() for _ in range(dict(pawn=8,rook=6,v2=4)[kind]))
        self.register_buffer('inner',INNER,persistent=False)
        self.register_buffer('reach',REACH,persistent=False)
        if kind!='pawn':
            self.gains=nn.Parameter(torch.full((len(ids) if self.spec else 10 if kind=='v2' else 8,4),1.5))
        if kind=='v2':
            self.phase=nn.Parameter(torch.randn(4,96)*.02)
            self.threat=Memory()
        if kind=='rook':
            self.endpoint=nn.Linear(96,16,False)
            self.route=nn.Parameter(torch.randn(2,96)*.03)
        self.norm=norm()
        self.pq,self.pk=nn.Linear(96,32),nn.Linear(96,32)
        self.v1,self.v2,self.v3=nn.Linear(96,8),nn.Linear(512,64),nn.Linear(64,1)

    def correction(self,z,b,a,count,edges):
        return 0.0

    def forward(self,b,a,tokens=False,actions=None):
        traces=[]
        x=self.piece(b)+self.square+(self.castle(a[:,0])+self.ep(a[:,1]))[:,None]
        if self.kind=='pawn':
            for block in self.blocks:
                x=block(x,self.templates,None)
        else:
            n=((b!=0).float()@self.inner).view(-1,64,64)
            p=self.reach[b*64+torch.arange(64,device=b.device)]
            d,l=p*(n==0),p*(n==1)
            edges=torch.stack([d,d.mT,l,l.mT],1)
            def run(x,i,t):
                return self.blocks[i](x,self.templates,edges*self.gains[t,:,None,None])
            if hasattr(self,'iterate'):
                x,traces=self.iterate(x,b,actions,edges,l,run)
            elif self.spec:
                routes=edges*edges.sum(-1,keepdim=True).clamp_min(1).rsqrt()
                initial=x
                m=x.new_zeros(len(x),64,48)
                t=0
                for op in self.spec['layers']:
                    if type(op)==int:
                        x=run(x+self.phase[t],op,t)
                        t+=1
                    elif op=='save':
                        skip=x
                    elif op=='merge':
                        gate=self.merge(torch.cat([self.norm(x),self.norm(skip)],-1)).sigmoid()
                        x=x+gate*(skip-x)
                    elif op=='experts':
                        z=self.norm(x)
                        weights=self.router(z).softmax(-1)
                        x=x+sum(expert(z)*weights[...,i:i+1] for i,expert in enumerate(self.experts))
                    elif op=='anchor':
                        x=x+self.anchor.sigmoid()*initial
                    else:
                        if op=='reset':
                            m=torch.zeros_like(m)
                        if op=='forget':
                            m=m*self.forget(torch.cat([self.norm(x),m],-1)).sigmoid()
                        x,m=self.threat(x,m,routes)
            elif self.kind=='v2':
                r=edges*edges.sum(-1,keepdim=True).clamp_min(1).rsqrt()
                x=run(x,0,0)
                m=x.new_zeros(len(x),64,48)
                for t in range(4):
                    x=run(x+self.phase[t],1,1+2*t)
                    x,m=self.threat(x,m,r)
                    x=run(x,2,2+2*t)
                x=run(x,3,-1)
            else:
                for t,i in enumerate((0,1,2,3,2,3,4,5)):
                    if t in (2,4):
                        s,h=self.endpoint(self.norm(x)).chunk(2,-1)
                        c=(((s@h.mT)*l).flatten(1)@self.inner.T)*(b!=0)
                        x=x+c.tanh()[:,:,None]*self.route[t//2-1]
                    x=run(x,i,t)
        with torch.autocast(x.device.type,enabled=False):
            x=self.norm(x.float())
            pol=(self.pq(x)@self.pk(x).mT)*32**-.5
            if self.kind=='rook':
                pol=pol+self.correction(x,b,a,n,edges)
            val=self.v3(F.gelu(self.v2(F.gelu(self.v1(x)).flatten(1))))
            if tokens and actions is not None:return pol.flatten(1),val.flatten(),x,traces
            if tokens:return pol.flatten(1),val.flatten(),x
            return pol.flatten(1),val.flatten()
