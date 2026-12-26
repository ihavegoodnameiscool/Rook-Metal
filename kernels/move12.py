import torch

class Square(torch.autograd.Function):
    """Scale plus board mask, incident projection, null class and role probabilities."""
    @staticmethod
    def forward(ctx,dot,prior,absent,board,valid,mod):
        n,h,m,w=dot.shape
        assert h in (4,6) and w==64 and m in (40,56,128)
        assert board.shape==(n,64) and valid.shape==(n,m)
        assert board.dtype==torch.long and valid.dtype==torch.bool
        assert prior.shape==dot.shape and absent.shape==(n,m,h)
        assert dot.dtype==prior.dtype==absent.dtype==torch.bfloat16
        out=dot.new_empty(n,h,m,65,dtype=torch.float32)
        p=out.new_empty(dot.shape);null=out.new_empty(n,h,m)
        ctx.mod=mod
        ctx.key=f'{h}_{m}'
        mod('chess_sq'+ctx.key,n*h*m,dot.contiguous(),prior.transpose(1,2).contiguous(),
            absent.contiguous(),board.contiguous(),valid.contiguous(),out,p,null)
        ctx.save_for_backward(p,null,board)
        return out,p

    @staticmethod
    def backward(ctx,dl,dp):
        p,null,board=ctx.saved_tensors
        n,h,m,w=p.shape
        assert dl.dtype==dp.dtype==torch.float32
        dq=p.new_empty(p.shape,dtype=torch.bfloat16)
        dw=dq.new_empty(n,m,h,w);dn=dq.new_empty(n,m,h)
        ctx.mod('chess_dsq'+ctx.key,n*h*m,dl.contiguous(),dp.contiguous(),p,null,board.contiguous(),dq,dw,dn)
        return dq,dw.transpose(1,2),dn,None,None,None

class Vote(torch.autograd.Function):
    """Return BF16 input to fusion linear, keeping just probabilities and features."""
    @staticmethod
    def forward(ctx,h,raw,valid,mod):
        n,m,c=h.shape
        assert m in (40,56,128) and c==64 and valid.shape==(n,m)
        assert raw.shape==h.shape and h.dtype==raw.dtype==torch.bfloat16 and valid.dtype==torch.bool
        pair=h.new_empty(n,m,128);p=h.new_empty(h.shape,dtype=torch.float32)
        ctx.mod=mod
        mod(f'vote{m}',512*n,h.contiguous(),raw.contiguous(),valid.contiguous(),p,pair)
        ctx.save_for_backward(h,p,valid)
        return pair

    @staticmethod
    def backward(ctx,dy):
        h,p,valid=ctx.saved_tensors
        assert dy.dtype==torch.bfloat16
        dh=h.new_empty(h.shape);dr=torch.empty_like(dh)
        ctx.mod(f'dvote{h.shape[1]}',512*len(h),h.contiguous(),valid.contiguous(),p,dy.contiguous(),dh,dr)
        return dh,dr,None,None

def check(mod):
    from moves import Roles
    errors={}
    def compare(key,baseline,custom,inputs,tol):
        assert all(torch.isfinite(v).all() for v in custom)
        seeds=[torch.randn_like(v) for v in baseline]
        refs=torch.autograd.grad(baseline,inputs,seeds)
        grads=torch.autograd.grad(custom,inputs,seeds)
        for i,(x,y) in enumerate(zip((*baseline,*refs),(*custom,*grads),strict=True)):
            err=(x.float()-y.float()).norm()/x.float().norm().clamp_min(1e-8)
            assert torch.isfinite(y).all() and err<=tol,(key,i,err.item())
            errors[key+str(i)]=err.item()
    def sample(*shape):
        return torch.randn(*shape,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    for m in (40,56,128):
        n=8
        b=torch.randint(0,13,(n,64),device='cuda')
        b[0]=0;b[1]=12
        valid=torch.rand(n,m,device='cuda')>.3
        valid[0]=False;valid[1]=False;valid[1,0]=True;valid[2]=True
        for h in (4,6):
            dot=sample(n,h,m,64);prior=sample(n,m,h,64).transpose(1,2);null=sample(n,m,h)
            any_sq=torch.ones_like(b,dtype=torch.bool)
            masks=[(b>6)&(b<12),(b>0)&(b<6),(b>0)&(b<=6),any_sq] if h==4 else [b>6,(b>0)&(b<6),b>0,any_sq,any_sq,(b>6)&(b<12)]
            score=dot*(.25 if h==4 else 8**-.5)+prior
            ref=Roles.apply(score,null.transpose(1,2),torch.stack(masks,1),valid,mod)
            out=Square.apply(dot,prior,null,b,valid,mod)
            assert torch.equal(out[0],ref[0]) and (out[1][0]==0).all()
            compare(f'sq{m}_{h}_',ref,out,(dot,prior,null),.0001)
        h,raw=sample(n,m,64),sample(n,m,64)
        weight=raw.float().masked_fill(~valid[...,None],-1e4).softmax(1)
        center=(weight*h).sum(1,keepdim=True)
        ref=torch.cat([h,h-center],-1).bfloat16()
        compare(f'vote{m}_',(ref,),(Vote.apply(h,raw,valid,mod),),(h,raw),.008)
    return errors
