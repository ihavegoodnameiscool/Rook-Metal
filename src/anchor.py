import torch
class Return(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,a,u,r,p,g,mod):
        assert x.ndim==3 and x.shape[1:]==(64,96) and a.shape==u.shape==x.shape
        assert r.shape==p.shape==g.shape==(96,) and all(t.dtype==torch.float32 for t in (x,a,u,r,p,g))
        n=len(x)*64
        y=torch.empty_like(x);scale=x.new_empty(n,3)
        mod('chess_anchor',n,x,a,u,r,p,g,y,scale)
        ctx.save_for_backward(y,a,u,r,g,scale)
        ctx.mod=mod
        return y
    @staticmethod
    def backward(ctx,dy):
        y,a,u,r,g,scale=ctx.saved_tensors
        n=len(y)*64
        dx,da,du=[torch.empty_like(y) for _ in range(3)]
        part=y.new_empty(n//8,3,96)
        ctx.mod('chess_anchor_grad',n,dy.contiguous(),y,a,u,r,g,scale,dx,da,du,part)
        return dx,da,du,*part.sum(0).unbind(),None
def verify(mod):
    import torch.nn.functional as F
    result=[]
    for n in (8,140,352):
        args=[torch.randn(s,device='cuda',requires_grad=True) for s in [(n,64,96)]*3+[(96,)]*3]
        x,a,u,r,p,g=args
        rms=x.square().mean(-1,keepdim=True).add(1e-5).sqrt().detach()
        ref=rms*F.rms_norm(x/rms+F.rms_norm(a,(96,),eps=1e-5)*r+p+u*g,(96,),eps=1e-5)
        got=Return.apply(*args,mod)
        dy=torch.randn_like(x)
        def compare(y):return [y,*torch.autograd.grad(y,args,dy)]
        err=[((z-v).norm()/v.norm()).item() for z,v in zip(compare(got),compare(ref))]
        assert max(err)<2e-5,err
        result.append(err)
    return result
