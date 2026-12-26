import torch
class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx,bits,w,mod):
        n,m,k=bits.shape
        assert k==448 and bits.dtype==torch.uint8 and w.shape==(6,32) and w.dtype==torch.float32
        ctx.mod=mod
        ctx.save_for_backward(bits)
        y=w.new_empty((n,m,6,64),dtype=torch.bfloat16)
        mod('chess_planes',n*m,bits,w.bfloat16().contiguous(),y)
        return y
    @staticmethod
    def backward(ctx,dy):
        bits,=ctx.saved_tensors
        assert dy.dtype==torch.bfloat16
        n=bits.numel()//448
        p=dy.new_empty(((n+7)//8,6,32),dtype=torch.float32)
        ctx.mod('chess_planes_grad',n,bits,dy.contiguous(),p)
        return None,p.sum(0).bfloat16().float(),None
def mask(mod,bits):
    x=bits.new_empty((*bits.shape[:2],24,64),dtype=torch.bfloat16)
    mod('mask_only',bits.numel()//448*192,bits,x)
    return x,bits
def facts(mod,x):
    assert x.dtype==torch.int8 and x.numel()%4==0
    y=torch.empty_like(x,dtype=torch.bfloat16,memory_format=torch.contiguous_format)
    mod('facts_cast',x.numel()//4,x.contiguous(),mod.lut,y)
    return y
def setup(mod):
    mod.lut=torch.arange(256,device='cuda').to(torch.int8).float().asinh().bfloat16()
def check(mod):
    import tuned
    setup(mod)
    t=torch.arange(256,device='cuda').to(torch.int8)
    assert torch.equal(facts(mod,t),t.float().asinh().bfloat16())
    out=[]
    for n,m in [(3,7),(8,128),(140,56),(352,40)]:
        x=torch.randint(256,(n,m,448),device='cuda',dtype=torch.uint8)
        x[0,0]=0;x[0,1]=255
        a,b=tuned.decode(mod,x)
        assert torch.equal(mask(mod,x)[0],a)
        w=torch.randn((6,32),device='cuda',requires_grad=True)
        u=Projection.apply(x,w,mod)
        v=torch.nn.functional.linear(b.transpose(2,3),w.bfloat16()).transpose(2,3)
        assert torch.equal(u,v),(u-v).abs().max()
        delta=torch.randn_like(u)
        g,h=[torch.autograd.grad(y,w,delta)[0] for y in (u,v)]
        ref=(delta.transpose(2,3).reshape(-1,6).float().T@b.transpose(2,3).reshape(-1,32).float())
        err=lambda z:((z-ref).norm()/ref.norm()).item()
        out.append([err(g),err(h)])
        assert err(g)<.004,out
    return out

class Incident(torch.autograd.Function):
    @staticmethod
    def forward(ctx,bits,w,mod):
        n,m,k=bits.shape
        assert k==448 and bits.dtype==torch.uint8 and w.shape==(4,32) and w.dtype==torch.float32
        ctx.mod=mod
        ctx.save_for_backward(bits)
        y=w.new_empty((n,m,4,64),dtype=torch.bfloat16)
        mod('chess_incident',n*m,bits,w.bfloat16().contiguous(),y)
        return y
    @staticmethod
    def backward(ctx,dy):
        bits,=ctx.saved_tensors
        assert dy.dtype==torch.bfloat16
        n=bits.numel()//448
        p=dy.new_empty(((n+7)//8,4,32),dtype=torch.float32)
        ctx.mod('chess_incident_grad',n,bits,dy.contiguous(),p)
        return None,p.sum(0).bfloat16().float(),None

def prior(bits,w,mod):
    assert w.shape==(4,24)
    return Incident.apply(bits,torch.nn.functional.pad(w,(0,8)),mod).transpose(1,2)
def check_incident(mod):
    import tuned
    x=torch.randint(256,(140,56,448),device='cuda',dtype=torch.uint8)
    x[0,0]=0;x[0,1]=255
    w=torch.randn(4,24,device='cuda',requires_grad=True)
    mask,_=tuned.decode(mod,x)
    ref=torch.nn.functional.linear(mask.transpose(2,3),w.bfloat16()).permute(0,3,1,2)
    y=prior(x,w,mod)
    assert torch.equal(ref,y)
    delta=torch.randn_like(y)
    a,b=[torch.autograd.grad(z,w,delta)[0] for z in (y,ref)]
    e=((a-b).norm()/b.norm()).item()
    assert e<.005,e
    return e
