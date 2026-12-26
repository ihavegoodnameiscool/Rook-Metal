import torch
class Bias(torch.autograd.Function):
    @staticmethod
    def forward(ctx,bits,ids,live,w,mod):
        n,m=ids.shape
        assert m in (40,56,128) and bits.shape==(n,m,448) and w.shape==(4,4)
        assert live.shape==ids.shape and (bits.dtype,ids.dtype,live.dtype,w.dtype)==(torch.uint8,torch.long,torch.bool,torch.float32)
        vec=w.new_empty(2*n,m,64,dtype=torch.bfloat16)
        mod('chess_vectors12',n*m,bits.contiguous(),vec)
        dots=torch.bmm(vec,vec.mT)
        features=vec.new_empty(n,m,m,4)
        bias=vec.new_empty(n,4,m,m)
        mod(f'aff12_{m}',n*m*m,dots,ids.contiguous(),live.contiguous(),w.bfloat16().contiguous(),features,bias)
        ctx.save_for_backward(features)
        ctx.mod=mod
        return bias
    @staticmethod
    def backward(ctx,dy):
        features,=ctx.saved_tensors
        n,m=features.shape[:2]
        assert dy.dtype==torch.bfloat16
        parts=dy.new_empty((n*m*m+31)//32,4,4,dtype=torch.float32)
        ctx.mod(f'daff12_{m}',n*m*m,dy.contiguous(),features,parts)
        return None,None,None,parts.sum(0).bfloat16().float(),None

def check(net,mod):
    import packed,tuned
    result={}
    for m in (40,56,128):
        bits=torch.randint(256,(8,m,448),dtype=torch.uint8,device='cuda')
        bits[0]=0;bits[1]=255
        ids=torch.randint(4096,(8,m),device='cuda')
        live=ids>900
        live[0]=False;live[1]=True
        mask,_=packed.mask(mod,bits)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            reference=tuned.relation(net,ids,live,mask)
            y=Bias.apply(bits,ids,live,net.affinity,mod)
        seed=torch.randn_like(y)
        a,b=[torch.autograd.grad(v,net.affinity,seed)[0] for v in (reference,y)]
        err=(a-b).norm()/a.norm().clamp_min(1e-8)
        assert err<.01 and torch.isfinite(y).all()
        assert torch.equal(reference<-1000,y<-1000)
        torch.testing.assert_close(y,reference,atol=.016,rtol=.008)
        result[m]=[(y-reference).abs().max().item(),err.item()]
    return result
