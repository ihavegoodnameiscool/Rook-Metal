import torch
class Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,b,e,g,mod):
        n=len(q)
        assert q.shape==k.shape==v.shape==(n,4,64,24) and b.shape==e.shape==(n,4,64,64)
        assert all(t.dtype==torch.bfloat16 for t in (q,k,v,b))
        assert e.dtype==torch.uint8 and g.dtype==torch.float32 and g.shape==(4,)
        tensors=(*(t.transpose(1,2).contiguous() for t in (q,k,v)),b.contiguous(),e.contiguous(),g.contiguous())
        ctx.mod=mod
        ctx.save_for_backward(*tensors)
        if getattr(mod,'stable13',False):
            bias=torch.empty_like(tensors[3])
            mod('edge_bias',bias.numel(),*tensors[3:],bias)
            return torch.nn.functional.scaled_dot_product_attention(q,k,v,bias)
        out=torch.empty_like(tensors[0])
        mod('edge_fwd',4*n,*tensors,out)
        return out.transpose(1,2)
    @staticmethod
    def backward(ctx,dy):
        t=ctx.saved_tensors
        assert dy.dtype==torch.bfloat16
        dq,dk,dv,db=[torch.empty_like(x) for x in t[:4]]
        dg=t[-1].new_empty((len(dq),4,4))
        ctx.mod('edge_bwd',4*len(dq),*t,dy.transpose(1,2).contiguous(),dq,dk,dv,db,dg)
        return dq.transpose(1,2),dk.transpose(1,2),dv.transpose(1,2),db,None,dg.sum((0,2)),None
def check(mod):
    import tuned,tile64
    n=8
    x=[torch.randn(n,4,64,i,device='cuda',dtype=torch.bfloat16,requires_grad=True) for i in (24,24,24,64)]
    e=torch.randint(0,2,x[-1].shape,device='cuda',dtype=torch.uint8)
    g=torch.randn(4,device='cuda',requires_grad=True)
    a=Fused.apply(*x,e,g,mod)
    b=tile64.Board.apply(*x[:3],tuned.Edge.apply(x[3],e,g,mod),mod)
    dy=torch.randn_like(a)
    assert torch.equal(a,b)
    u=torch.autograd.grad(a,(*x,g),dy)
    v=torch.autograd.grad(b,(*x,g),dy)
    for i in range(4):assert torch.equal(u[i],v[i])
    torch.testing.assert_close(u[4],v[4],atol=1e-4,rtol=1e-5)
    return True
