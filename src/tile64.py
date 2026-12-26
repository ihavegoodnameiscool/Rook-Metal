import torch
from torch.nn import functional as F

class Board(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,b,mod):
        n=len(q)
        assert q.shape==k.shape==v.shape==(n,4,64,24) and b.shape==(n,4,64,64)
        assert all(t.dtype==torch.bfloat16 for t in (q,k,v,b))
        a,c,d=[t.transpose(1,2).contiguous() for t in (q,k,v)]
        y=torch.empty_like(a)
        b=b.contiguous()
        ctx.mod=mod
        ctx.save_for_backward(a,c,d,b)
        mod('rook_attn',4*n,a,c,d,b,y)
        return y.transpose(1,2)
    @staticmethod
    def backward(ctx,dy):
        q,k,v,b=ctx.saved_tensors
        assert dy.dtype==q.dtype
        dq,dk,dv,db=[torch.empty_like(t) for t in (q,k,v,b)]
        ctx.mod('rook_back',4*len(q),q,k,v,b,dy.transpose(1,2).contiguous(),dq,dk,dv,db)
        return dq.transpose(1,2),dk.transpose(1,2),dv.transpose(1,2),db,None

def check(mod):
    from bench import error
    results=[]
    for n in (8,140,352):
        def rand(*s):return torch.randn(*s,device='cuda',dtype=torch.bfloat16,requires_grad=True)
        q,k,v=[rand(n,64,4,24).transpose(1,2) for _ in range(3)]
        b=rand(n,4,64,64)
        args=q,k,v,b
        y=Board.apply(*args,mod)
        with torch.autocast('cuda',enabled=False):
            ref=F.scaled_dot_product_attention(*(t.float() for t in args))
        dy=torch.randn_like(y)
        got=torch.autograd.grad(y,args,dy)
        want=torch.autograd.grad(ref,args,dy.float())
        vals=[error(x,z) for x,z in zip((y,*got),(ref,*want))]
        print('board errors',n,vals,flush=True)
        assert all(0<=e<.008 for e in vals)
        results.append(vals)
    return results
