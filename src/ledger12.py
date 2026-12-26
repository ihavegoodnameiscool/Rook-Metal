import torch

class Moments(torch.autograd.Function):
    @staticmethod
    def forward(ctx,bits,x,x2,mod):
        n,m,d=bits.shape
        assert bits.dtype==torch.uint8 and d==448 and m in (40,56,128)
        assert x.shape==x2.shape==(n,64,12) and x.dtype==x2.dtype==torch.bfloat16
        y=x.new_empty(n,m,24,12);z=x.new_empty(n,m,2,12)
        ctx.mod=mod
        ctx.save_for_backward(bits)
        mod(f'chess_mom{m}',n*m,bits,x.contiguous(),x2.contiguous(),y,z)
        return y,z
    @staticmethod
    def backward(ctx,dy,dz):
        bits,=ctx.saved_tensors
        n,m,_=bits.shape
        assert dy.dtype==dz.dtype==torch.bfloat16
        dx=dy.new_empty(n,64,12);dx2=torch.empty_like(dx)
        ctx.mod(f'chess_dmom{m}',n*4,bits,dy.contiguous(),dz.contiguous(),dx,dx2)
        return None,dx,dx2,None

def check(mod):
    import packed
    records={}
    for m in (40,56,128):
        n=8
        bits=torch.randint(256,(n,m,448),device='cuda',dtype=torch.uint8)
        bits[0]=0;bits[1]=255
        x=torch.randn(n,64,12,device='cuda',dtype=torch.bfloat16,requires_grad=True)
        x2=x.square()
        mask=packed.mask(mod,bits)[0]
        y=(mask.flatten(1,2)@x).reshape(n,m,24,12)
        z=(mask[:,:,0:5:4].flatten(1,2)@x2).reshape(n,m,2,12)
        a,b=Moments.apply(bits,x,x2,mod)
        seeds=(torch.randn_like(y),torch.randn_like(z))
        u,v=[torch.autograd.grad(t,x,seeds,retain_graph=True)[0] for t in [(y,z),(a,b)]]
        gaps=[((p.float()-q.float()).norm()/q.float().norm().clamp_min(1e-6)).item() for p,q in ((a,y),(b,z),(v,u))]
        assert all(g<.004 for g in gaps),gaps
        assert not a[0].any() and not b[0].any() and not v[0].any()
        records[m]=gaps
    return records
