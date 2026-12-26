import torch
class Cue(torch.autograd.Function):
    @staticmethod
    def forward(ctx,r,p,index,b,mod):
        n,m=index.shape
        assert r.shape==(n,4,m,64) and p.shape==(n,6,m,64) and b.shape==(n,64)
        assert b.dtype==index.dtype==torch.long and r.dtype==p.dtype==torch.float32
        assert m in mod.widths
        width=mod.widths[m]
        # Invalid slots have already been clamped to zero in fast_readout.
        out=r.new_empty((n,m,16))
        mod('chess_cue',n*m,r,p,index,b,out,width)
        ctx.save_for_backward(r,p,index,b,width)
        ctx.mod=mod
        return out
    @staticmethod
    def backward(ctx,g):
        r,p,index,b,width=ctx.saved_tensors
        dr=torch.empty_like(r);dp=torch.empty_like(p)
        ctx.mod('chess_cue_grad',index.numel(),r,p,index,b,g.contiguous(),dr,dp,width)
        return dr,dp,None,None,None

def setup(mod):
    mod.widths={m:torch.tensor([m],device='cuda',dtype=torch.int32) for m in (32,40,48,56,80,96,128)}

def check(mod):
    from tempo import associations
    for m in mod.widths:
        n=8
        ids=torch.randint(4096,(n,m),device='cuda')
        b=torch.randint(13,(n,64),device='cuda')
        r,p=[torch.rand(n,h,m,64,device='cuda',requires_grad=True) for h in (4,6)]
        y=Cue.apply(r,p,ids,b,mod)
        ref=associations(r,p,ids,b)
        torch.testing.assert_close(y,ref)
        g=torch.randn_like(y)
        torch.testing.assert_close(torch.autograd.grad(y,(r,p),g),torch.autograd.grad(ref,(r,p),g))
    return True
