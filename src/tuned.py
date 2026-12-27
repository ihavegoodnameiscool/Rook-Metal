"""Opt-in variants for frozen graph comparison. No global monkey patches."""
from contextlib import contextmanager
import torch
import torch.nn.functional as F
import driver,trainer,runtime,replay,fast_readout

def decode(mod,bits):
    n,m,k=bits.shape
    assert k==448 and bits.dtype==torch.uint8 and bits.is_contiguous()
    mask=torch.empty((n,m,24,64),device=bits.device,dtype=torch.bfloat16)
    links=torch.empty((n,m,64,32),device=bits.device,dtype=torch.bfloat16)
    mod('expand_bits',bits.numel(),bits,mask,links)
    return mask,links.transpose(2,3)

def relation(net,index,valid,mask):
    def shared(a):return (a[:,:,None]==a[:,None,:]).float()
    def overlap(a):
        a=a.float()
        a=a*a.square().sum(-1,keepdim=True).clamp_min(1).rsqrt()
        return a@a.mT
    defense=mask[:,:,3]+mask[:,:,11]+mask[:,:,8]
    objective=mask[:,:,4]+mask[:,:,7]+mask[:,:,10]+mask[:,:,13]
    rel=torch.stack((shared(index//64),shared(index%64),overlap(defense),overlap(objective)),-1)
    prior=F.linear(rel,net.affinity).permute(0,3,1,2)
    diag=torch.eye(index.size(1),device=index.device,dtype=torch.bool)
    return prior.masked_fill(diag|~valid[:,None,None,:],-1e4).contiguous()

def compare(net,h,valid,bias):
    n,m=valid.shape
    q,k,v=net.probe(net.topology(h)).view(n,m,3,4,16).permute(2,0,3,1,4)
    msg=F.scaled_dot_product_attention(q,k,v,bias)
    msg=msg.transpose(1,2).reshape(n,m,64)*(valid.sum(-1)>1)[:,None,None]
    return F.silu(net.join(torch.cat((msg,h-msg),-1)))

@contextmanager
def install(net,mod,mode):
    assert 'forward' not in vars(net) and net.mode=='full' and net.variant=='full'
    def forward(b,a,info=None,training_parts=False):
        assert training_parts and info is not None and torch.is_autocast_enabled('cuda')
        out=compact(net,b,a,info,mod,mode) if "pack" in mode else fast_readout.forward(net,b,a,info,True,mod,mode)
        fields,bias=out[-1]
        return (*out[:14],out[14]+bias,*out[15:-1],fields)
    try:
        assert 'accel' not in vars(net.exchange)
        net.exchange.accel=mod
        net.forward=forward
        yield
    finally:
        del net.forward
        del net.exchange.accel

class Edge(torch.autograd.Function):
    @staticmethod
    def forward(ctx,bias,edges,gain,mod):
        assert bias.shape==edges.shape and edges.shape[1:]==(4,64,64) and gain.shape==(4,)
        assert bias.dtype==torch.bfloat16 and edges.dtype==torch.uint8 and gain.dtype==torch.float32
        out=torch.empty_like(bias)
        mod('edge_bias',bias.numel(),bias,edges,gain,out)
        ctx.save_for_backward(edges)
        ctx.mod=mod
        return out
    @staticmethod
    def backward(ctx,dy):
        e,=ctx.saved_tensors
        tmp=e.new_empty((len(e),4,128),dtype=torch.float32)
        ctx.mod('edge_grad',e.numel(),dy.contiguous(),e,tmp)
        return dy,None,tmp.sum((0,2)),None

class NormPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,mod):
        assert x.shape[1:]==(64,96) and w.shape==(96,) and x.dtype==w.dtype==torch.float32
        y=torch.empty_like(x)
        means=x.new_empty(len(x),256)
        inv=x.new_empty(len(x)*64)
        mod('norm_pool',inv.numel(),x,w,y,means,inv)
        ctx.save_for_backward(x,w,inv)
        ctx.mod=mod
        return y,means
    @staticmethod
    def backward(ctx,dy,dm):
        x,w,inv=ctx.saved_tensors
        assert dy.dtype==dm.dtype==torch.float32
        dx,dw=torch.empty_like(x),torch.empty_like(x)
        ctx.mod('norm_pool_grad',inv.numel(),x,w,inv,dy.contiguous(),dm.contiguous(),dx,dw)
        return dx,dw.view(-1,96).sum(0),None

class Piece(torch.autograd.Function):
    @staticmethod
    def forward(ctx,b,w):
        ctx.save_for_backward(b)
        assert w.shape==(13,96)
        return F.embedding(b,w)
    @staticmethod
    def backward(ctx,d):
        b,=ctx.saved_tensors
        hot=(b.reshape(-1,1)==torch.arange(13,device=b.device)).float()
        with torch.autocast('cuda',enabled=False):
            return None,hot.T@d.reshape(-1,96).float()

def board_block(mod,mode):
    if getattr(mod,'stable13',False):
        import stable13
        return stable13.block(mod)
    import layers
    def block(self,x,templates,extra):
        edges,gain=extra
        if mode=='edges':
            y=self.n1(x)
            bias=self.gab(y,templates)
        else:
            y,means=(CastPool if 'cast' in mode else NormPool).apply(x,self.n1.weight,mod)
            g=self.gab
            z=g.norm1(F.gelu(g.compress(means)))
            z=g.norm2(F.gelu(g.mix(z).view(-1,4,16)))
            bias=templates(z).view(-1,4,64,64)
        q,k,v=(driver.Token if 'token' in mode else driver.QKV).apply(self.qkv(y),self.qn.weight,self.kn.weight,mod)
        if getattr(mod,'edge64',False):
            import edge64
            a=edge64.Fused.apply(q,k,v,bias,edges,gain,mod)
        else:
            bias=Edge.apply(bias,edges,gain,mod)
            import tile64
            a=tile64.Board.apply(q,k,v,bias,mod) if getattr(mod,'board',False) else F.scaled_dot_product_attention(q,k,v,bias)
        u=self.proj(a.transpose(1,2).reshape(-1,64,96))
        x,z=(CastResidual if 'cast' in mode else layers.Residual).apply(x,u,self.n2.weight,mod)
        return x+self.down(driver.SwiGLU.apply(self.up(z),mod))
    return block

def compact(net,b,a,info,mod,mode):
    # Every graph processes all 500 boards. Restore row order BEFORE the original loss.
    ids,features,bits=info
    n,w=ids.shape
    assert n==500 and w==plan(mode)[-1][1]
    order=torch.argsort((ids>=0).sum(1),stable=True)
    inverse=torch.argsort(order)
    splits=plan(mode)
    chunks=[]
    trunk=None
    if getattr(mod,'stable13',False):
        # Recurrent exchange sees every legal action in original batch order.
        # Only the move network needs width buckets.
        import fast_board
        trunk=fast_board.forward(net,b,a,tokens=True,actions=ids)
    start=0
    for end,width in splits:
        ix=order[start:end]
        data=tuple(t[:,:width].index_select(0,ix) for t in info)
        context=None
        if trunk is not None:
            dense,value,z,traces=trunk
            def get(x):return x.index_select(0,ix)
            sub=[(get(l[:,:width]),get(m),get(v[:,:width])) for l,m,v in traces]
            context=(get(dense),get(value),get(z),sub)
        chunks.append(fast_readout.forward(net,b.index_select(0,ix),a.index_select(0,ix),data,True,mod,mode,context))
        start=end
    def join(xs,key=()):
        first=xs[0]
        if isinstance(first,(tuple,list)):
            return type(first)(join(items,key+(i,)) for i,items in enumerate(zip(*xs,strict=True)))
        if (key in ((4,),(7,)) or (getattr(mod,'extended',False) and key in ((3,),(5,),(6,),(8,),(9,),(10,),(15,)))) and hasattr(mod,'panel_meta') and w==128:
            from sparse import Panel
            return Panel(mod,inverse,xs)
        if first is None:
            assert all(x is None for x in xs)
            return None
        if 'merge' in mode and first.dtype==torch.float32:
            return Restore.apply(mod,inverse,key[0]==17 and key[-1]==0,*xs)
        if any(x.shape[1:]!=first.shape[1:] for x in xs):
            # Exchange logits participate in a full-width log_softmax.
            fill=-1e4 if key[0]==17 and key[-1]==0 else 0.
            assert all(x.size(1)==width and x.shape[2:]==first.shape[2:] for x,(_,width) in zip(xs,splits))
            xs=[F.pad(x,(0,0)*(x.ndim-2)+(0,w-x.size(1)),value=fill) for x in xs]
        return Unsort.apply(torch.cat(xs),order,inverse) if 'perm' in mode else torch.cat(xs).index_select(0,inverse)
    return join(chunks)

def plan(mode):
    if mode.endswith('_80'):return [(192,32),(464,48),(500,80)]
    if mode.endswith('_96'):return [(352,40),(492,56),(500,96)]
    if 'slim' in mode:return [(352,40),(492,56),(500,128)]
    return [(300,40),(480,56),(500,96)] if 'tri' in mode else [(440,48),(500,96)]

class Unsort(torch.autograd.Function):
    """A permutation has one contributor per row. Its derivative needs no scatter-add."""
    @staticmethod
    def forward(ctx,x,order,inverse):
        ctx.save_for_backward(order)
        return x.index_select(0,inverse)
    @staticmethod
    def backward(ctx,grad):
        order,=ctx.saved_tensors
        return grad.index_select(0,order),None,None

class Restore(torch.autograd.Function):
    @staticmethod
    def forward(ctx,mod,inverse,masked,a,b,c):
        parts=a,b,c
        width=getattr(mod,'width',128)
        layout=plan('slim_'+str(width))
        sizes=[layout[0][0],layout[1][0]-layout[0][0],500-layout[1][0]]
        ctx.suffix=str(width) if width!=128 else ''
        assert [len(x) for x in parts]==sizes and inverse.shape==(500,) and inverse.dtype==torch.long
        assert all(x.dtype==torch.float32 for x in parts)
        moves=a.shape[1:]!=c.shape[1:]
        if moves:
            assert [x.size(1) for x in parts]==[w for n,w in layout] and a.shape[2:]==b.shape[2:]==c.shape[2:]
        else:assert a.shape[1:]==b.shape[1:]==c.shape[1:]
        y=c.new_empty(500,*c.shape[1:])
        ctx.mod,ctx.shapes,ctx.moves=mod,[x.shape for x in parts],moves
        ctx.save_for_backward(inverse)
        name=('restore_logits' if masked else 'restore_moves') if moves else 'restore_rows'
        mod(name+ctx.suffix,y.numel(),inverse,a.contiguous(),b.contiguous(),c.contiguous(),y)
        return y
    @staticmethod
    def backward(ctx,grad):
        inverse,=ctx.saved_tensors
        assert grad.dtype==torch.float32
        dst=[grad.new_empty(s) for s in ctx.shapes]
        ctx.mod(('split_moves' if ctx.moves else 'split_rows')+ctx.suffix,grad.numel(),inverse,*dst,grad.contiguous())
        return None,None,None,*dst

class CastResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,u,w,mod):
        assert x.dtype==w.dtype==torch.float32 and u.dtype==torch.bfloat16
        assert x.shape==u.shape and x.shape[-1]==96 and w.shape==(96,)
        y,z=torch.empty_like(x),torch.empty_like(u)
        inv=x.new_empty(x.numel()//96)
        mod('residual_cast',inv.numel(),x,u,w,y,z,inv)
        ctx.save_for_backward(y,inv,w)
        ctx.mod=mod
        return y,z
    @staticmethod
    def backward(ctx,dy,dz):
        y,inv,w=ctx.saved_tensors
        short=getattr(ctx.mod,'short',False)
        assert inv.numel()%8==0
        dx,part=torch.empty_like(y),y.new_empty((inv.numel()//8,96)) if short else torch.empty_like(y)
        du=torch.empty_like(y,dtype=torch.bfloat16)
        ctx.mod('residual_short_grad' if short else 'residual_cast_grad',inv.numel(),y,inv,w,dy.contiguous(),dz.contiguous(),dx,du,part)
        return dx,du,part.view(-1,96).sum(0),None

class CastPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,mod):
        assert x.shape[1:]==(64,96) and w.shape==(96,) and x.dtype==w.dtype==torch.float32
        y=torch.empty_like(x,dtype=torch.bfloat16)
        means=x.new_empty(len(x),256)
        inv=x.new_empty(len(x)*64)
        mod('norm_pool_cast',inv.numel(),x,w,y,means,inv)
        ctx.save_for_backward(x,w,inv)
        ctx.mod=mod
        return y,means
    @staticmethod
    def backward(ctx,dy,dm):
        x,w,inv=ctx.saved_tensors
        assert dy.dtype==torch.bfloat16 and dm.dtype==torch.float32
        short=getattr(ctx.mod,'short',False)
        assert inv.numel()%8==0
        dx,dw=torch.empty_like(x),x.new_empty((inv.numel()//8,96)) if short else torch.empty_like(x)
        ctx.mod('norm_pool_short_grad' if short else 'norm_pool_cast_grad',inv.numel(),x,w,inv,dy.contiguous(),dm.contiguous(),dx,dw)
        return dx,dw.view(-1,96).sum(0),None

