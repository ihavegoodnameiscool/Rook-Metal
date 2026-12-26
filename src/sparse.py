import torch,math
class Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx,mod,inverse,slots,lo,hi,*parts):
        assert len(parts)==3 and [x.shape[:2] for x in parts]==[(352,40),(140,56),(8,128)]
        assert slots.shape[0]==500 and inverse.shape==(500,) and slots.dtype==inverse.dtype==torch.long
        size=math.prod(parts[0].shape[2:])
        assert 0<=lo<hi<=size and all(x.dtype==torch.float32 and x.shape[2:]==parts[0].shape[2:] for x in parts)
        key=(size,lo,hi-lo,slots.size(1))
        meta=mod.panel_meta[key]
        slots=slots.contiguous()
        ctx.save_for_backward(inverse,slots,meta)
        ctx.shapes=[x.shape for x in parts];ctx.mod=mod
        out=parts[0].new_empty((*slots.shape,hi-lo))
        mod('panel_read',out.numel(),inverse,slots,meta,*(x.contiguous() for x in parts),out)
        return out
    @staticmethod
    def backward(ctx,grad):
        inv,slots,meta=ctx.saved_tensors
        dst=[grad.new_zeros(s) for s in ctx.shapes]
        ctx.mod('panel_write',grad.numel(),inv,slots,meta,*dst,grad.contiguous())
        return None,None,None,None,None,*dst
class Panel:
    def __init__(self,mod,inv,parts):self.args=mod,inv,parts
    def pick(self,slots,lo,hi):
        mod,inv,parts=self.args
        return Read.apply(mod,inv,slots,lo,hi,*parts)
def setup(mod):
    mod.panel_meta={k:torch.tensor(k,device='cuda',dtype=torch.int32) for k in
                   [(20,0,20,5),(4,0,4,11),(14,0,14,5),(12,0,12,11),(14,0,14,11),(260,0,65,5),(260,65,65,5),(260,130,130,11),(390,0,390,11)]}
def test(mod):
    setup(mod)
    for size,lo,c,k in mod.panel_meta:
        xs=[torch.randn(n,w,size,device='cuda',requires_grad=True) for n,w in [(352,40),(140,56),(8,128)]]
        inv=torch.randperm(500,device='cuda')
        slots=torch.randint(0,128,(500,k),device='cuda')
        slots[:,:3]=0
        out=Panel(mod,inv,xs).pick(slots,lo,lo+c)
        ref=torch.cat([torch.nn.functional.pad(t,(0,0,0,128-t.size(1))) for t in xs])[inv]
        ref=ref.gather(1,slots[...,None].expand(-1,-1,size))[:,:,lo:lo+c]
        assert torch.equal(ref,out)
        g=torch.randn_like(out)
        torch.testing.assert_close(torch.autograd.grad(out,xs,g),torch.autograd.grad(ref,xs,g))
    return True
