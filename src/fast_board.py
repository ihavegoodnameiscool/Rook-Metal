import torch
from torch.nn import functional as F
from tuned import Piece
def forward(self,b,a,tokens=False,actions=None):
    traces=[]
    x=Piece.apply(b,self.piece.weight)+self.square+(self.castle(a[:,0])+self.ep(a[:,1]))[:,None]
    if self.kind=='pawn':
        for block in self.blocks:
            x=block(x,self.templates,None)
    else:
        n=((b!=0).float()@self.inner).view(-1,64,64)
        p=self.reach[b*64+torch.arange(64,device=b.device)]
        d,l=p*(n==0),p*(n==1)
        edges=torch.stack([d,d.mT,l,l.mT],1).to(torch.uint8)
        def run(x,i,t):
            return self.blocks[i](x,self.templates,(edges,self.gains[t]))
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
