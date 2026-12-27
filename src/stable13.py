"""Reference forward rounding with fused recomputation of local derivatives."""
import torch
from torch.nn import functional as F
import edge64,driver

def checked(x,dtype,tail):
    if x.dtype!=dtype or not x.is_contiguous() or x.shape[1:]!=tail or not x.size(0):
        raise ValueError('Unexpected packed input')

class Pool(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,mod):
        checked(x,torch.float32,(64,96))
        ctx.mod=mod
        ctx.save_for_backward(x,w)
        y=F.rms_norm(x,(96,),w,1e-5)
        return y.bfloat16(),y.reshape(-1,64,4,24).mean(-1).flatten(1)
    @staticmethod
    def backward(ctx,dy,dm):
        x,w=ctx.saved_tensors
        n=len(x)*64
        dx,dw=torch.empty_like(x),x.new_empty(n//8,96)
        assert dy.dtype==torch.bfloat16 and dm.dtype==w.dtype==torch.float32
        ctx.mod('norm_pool13',n,x,w,dy.contiguous(),dm.contiguous(),dx,dw)
        return dx,dw.sum(0),None

class Residual(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,u,w,mod):
        checked(x,torch.float32,(64,96))
        checked(u,torch.bfloat16,(64,96))
        ctx.mod=mod
        y=x+u
        ctx.save_for_backward(y,w)
        return y,F.rms_norm(y,(96,),w,1e-5).bfloat16()
    @staticmethod
    def backward(ctx,skip,dy):
        y,w=ctx.saved_tensors
        n=len(y)*64
        dx,dw=torch.empty_like(y),y.new_empty(n//8,96)
        du=torch.empty_like(y,dtype=torch.bfloat16)
        assert dy.dtype==torch.bfloat16 and skip.dtype==w.dtype==torch.float32
        ctx.mod('residual13',n,y,w,skip.contiguous(),dy.contiguous(),dx,du,dw)
        return dx,du,dw.sum(0),None

class QKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,qw,kw,mod):
        checked(x,torch.bfloat16,(64,288))
        ctx.mod=mod
        ctx.save_for_backward(x,qw,kw)
        q,k,v=x.view(-1,64,3,4,24).permute(2,0,3,1,4)
        return F.rms_norm(q,(24,),qw,1e-5).bfloat16(),F.rms_norm(k,(24,),kw,1e-5).bfloat16(),v
    @staticmethod
    def backward(ctx,dq,dk,dv):
        x,qw,kw=ctx.saved_tensors
        assert dq.dtype==dk.dtype==dv.dtype==torch.bfloat16 and qw.dtype==kw.dtype==torch.float32
        n=len(x)*256
        dx,dw=torch.empty_like(x),qw.new_empty(n//8,2,24)
        g=[a.transpose(1,2).contiguous() for a in (dq,dk,dv)]
        ctx.mod('token_qkv13',n,x,qw,kw,*g,dx,dw)
        a,b=dw.sum(0).unbind()
        return dx,a,b,None

class Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,mod):
        checked(x,torch.bfloat16,(64,384))
        ctx.mod=mod
        ctx.save_for_backward(x)
        g,u=x.chunk(2,-1)
        return F.silu(g)*u
    backward=staticmethod(driver.SwiGLU.backward)

def block(mod):
    def forward(self,x,templates,extra):
        edges,gain=extra
        y,means=Pool.apply(x,self.n1.weight,mod)
        g=self.gab
        z=g.norm1(F.gelu(g.compress(means)))
        z=g.norm2(F.gelu(g.mix(z).view(-1,4,16)))
        bias=templates(z).view(-1,4,64,64)
        q,k,v=QKV.apply(self.qkv(y),self.qn.weight,self.kn.weight,mod)
        a=edge64.Fused.apply(q,k,v,bias,edges,gain,mod)
        u=self.proj(a.transpose(1,2).reshape(-1,64,96))
        x,z=Residual.apply(x,u,self.n2.weight,mod)
        return x+self.down(Gate.apply(self.up(z),mod))
    return forward

def configure(graph):
    """Enable before first graph capture. Keep the exchange in reference math."""
    import packed
    if graph.graph is not None:raise ValueError('Already captured')
    m=graph.mod
    packed.setup(m)
    m.anchor=m.bundle=m.extended=False
    m.stable13=m.planes=m.incident=m.edge64=True
    m.square12=m.vote12=m.affinity12=m.ledger12=True
    graph.combined_check=True
    return graph
