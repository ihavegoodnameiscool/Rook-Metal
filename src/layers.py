import torch
from torch.nn import functional as F
from driver import QKV,SwiGLU

class Residual(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,u,w,mod):
        assert x.dtype==w.dtype==torch.float32 and u.dtype==torch.bfloat16
        assert x.shape==u.shape and x.shape[-1]==96 and w.shape==(96,)
        y,z=torch.empty_like(x),torch.empty_like(x)
        inv=x.new_empty(x.numel()//96)
        mod('residual',inv.numel(),x,u,w,y,z,inv)
        ctx.save_for_backward(y,inv,w)
        ctx.mod=mod
        return y,z
    @staticmethod
    def backward(ctx,dy,dz):
        y,inv,w=ctx.saved_tensors
        dx,part=torch.empty_like(y),torch.empty_like(y)
        du=torch.empty_like(y,dtype=torch.bfloat16)
        ctx.mod('residual_grad',inv.numel(),y,inv,w,dy.contiguous(),dz.contiguous(),dx,du,part)
        return dx,du,part.view(-1,96).sum(0),None

class Bias(torch.autograd.Function):
    @staticmethod
    def forward(ctx,b,e,mod):
        assert e.dtype==torch.float32 and b.dtype==torch.bfloat16 and b.shape==e.shape
        out=torch.empty_like(b)
        mod('bias_only',b.numel(),b,e,out)
        return out
    @staticmethod
    def backward(ctx,grad):return grad,grad.float(),None

class Chess(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,b,e,mod):
        assert q.shape==k.shape==v.shape and q.shape[1:]==(4,64,24)
        assert b.shape==e.shape==(len(q),4,64,64)
        assert all(t.dtype==torch.bfloat16 and t.is_contiguous() for t in (q,k,v,b)) and e.dtype==torch.float32
        q,k,v=[t.view(-1,64,24) for t in (q,k,v)]
        score=torch.bmm(q,k.mT,out_dtype=torch.float32)
        p=b.new_empty(score.shape)
        full=torch.empty_like(score)
        mod('chess_prob',score.numel()//64,score,b,e,p,full)
        ctx.save_for_backward(q,k,v,p,full)
        ctx.mod=mod
        return torch.bmm(p,v).view(-1,4,64,24)
    @staticmethod
    def backward(ctx,grad):
        q,k,v,p,full=ctx.saved_tensors
        d=grad.reshape(-1,64,24)
        dp=torch.bmm(d,v.mT,out_dtype=torch.float32)
        dv=torch.bmm(p.mT,d)
        db,ds=torch.empty_like(p),torch.empty_like(p)
        de=torch.empty_like(full)
        ctx.mod('chess_grad',p.numel()//64,full,dp,ds,db,de)
        dq,dk=torch.bmm(ds,k),torch.bmm(ds.mT,q)
        return (*(t.reshape_as(grad) for t in (dq,dk,dv)),db.view(-1,4,64,64),de.view(-1,4,64,64),None)

def block_fn(mod,mode,residual):
    def block(self,x,templates,extra):
        y=self.n1(x)
        q,k,v=QKV.apply(self.qkv(y),self.qn.weight,self.kn.weight,mod)
        b=self.gab(y,templates)
        if mode=='custom':a=Chess.apply(q,k,v,b,extra,mod)
        else:
            bias=Bias.apply(b,extra,mod) if mode=='bias' else b+extra.to(b.dtype)
            a=F.scaled_dot_product_attention(q,k,v,bias)
        u=self.proj(a.transpose(1,2).reshape(-1,64,96))
        if residual:x,z=Residual.apply(x,u,self.n2.weight,mod)
        else:
            x=x+u
            z=self.n2(x)
        return x+self.down(SwiGLU.apply(self.up(z),mod))
    return block
