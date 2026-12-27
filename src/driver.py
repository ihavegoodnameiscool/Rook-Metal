"""Windows NVRTC binding. Launch on PyTorch's current device stream, including during capture."""
import ctypes as c
from pathlib import Path
import torch
from torch.nn import functional as F

P,I,S,C=c.c_void_p,c.c_int,c.c_size_t,c.c_char_p
def api(lib,name,*types):
    fn=getattr(lib,name)
    fn.restype=I
    fn.argtypes=types
    def call(*args):
        code=fn(*args)
        if code:raise RuntimeError(f'{name} failed ({code})')
    return call

class Module:
    def __init__(self):
        torch.cuda.init()
        self.device=torch.cuda.current_device()
        cc=torch.cuda.get_device_capability()
        nv=c.WinDLL(str(Path(torch.__file__).parent/'lib/nvrtc64_120_0.dll'))
        self.driver=c.WinDLL('nvcuda.dll')
        src=Path(__file__).with_name('fused.cu').read_bytes()+b'\n'+Path(__file__).with_name('ops.cu').read_bytes()+b'\n'+Path(__file__).with_name('optimizer.cu').read_bytes()+b'\n'+Path(__file__).with_name('fast.cu').read_bytes()
        prog=P()
        api(nv,'nvrtcCreateProgram',P,C,C,I,P,P)(c.byref(prog),src,b'fused.cu',0,None,None)
        def extract(key):
            size=S()
            api(nv,'nvrtcGet'+key+'Size',P,P)(prog,c.byref(size))
            out=c.create_string_buffer(size.value)
            api(nv,'nvrtcGet'+key,P,P)(prog,out)
            return out
        try:
            opts=(C*2)(b'--std=c++17',f'--gpu-architecture=sm_{cc[0]}{cc[1]}'.encode())
            try:api(nv,'nvrtcCompileProgram',P,I,P)(prog,len(opts),opts)
            except RuntimeError as e:raise RuntimeError(extract('ProgramLog').value.decode()) from e
            code=extract('CUBIN')
        finally:
            api(nv,'nvrtcDestroyProgram',P)(c.byref(prog))
        self.context=P()
        self.current=api(self.driver,'cuCtxGetCurrent',P)
        self.current(c.byref(self.context))
        if not self.context.value:raise RuntimeError('No CUDA context at module creation')
        self.push=api(self.driver,'cuCtxPushCurrent_v2',P)
        self.pop=api(self.driver,'cuCtxPopCurrent_v2',P)
        self.module=P()
        api(self.driver,'cuModuleLoadData',P,P)(c.byref(self.module),code)
        self.funcs={}
        for key in ('token_qkv13','residual13','norm_pool13','chess_role','chess_role_grad','rook_attn','rook_back','chess_cue','chess_cue_grad','restore_moves80','restore_logits80','restore_rows80','split_moves80','split_rows80','restore_moves96','restore_logits96','restore_rows96','split_moves96','split_rows96','panel_read','panel_write','edge_fwd','edge_bwd','residual_short_grad','norm_pool_short_grad','mask_only','chess_planes','chess_planes_grad','facts_cast','chess_anchor','chess_anchor_grad','chess_incident','chess_incident_grad','chess_sq4_40','chess_dsq4_40','chess_sq6_40','chess_dsq6_40','vote40','dvote40','chess_sq4_56','chess_dsq4_56','chess_sq6_56','chess_dsq6_56','vote56','dvote56','chess_sq4_128','chess_dsq4_128','chess_sq6_128','chess_dsq6_128','vote128','dvote128','chess_vectors12','aff12_40','daff12_40','aff12_56','daff12_56','aff12_128','daff12_128','chess_mom40','chess_dmom40','chess_mom56','chess_dmom56','chess_mom128','chess_dmom128','swiglu','reverse_swiglu','normalize_qkv','reverse_qkv','chess_prob','chess_grad','bias_only','residual','residual_grad','momentum','apply_muon','expand_bits','edge_bias','edge_grad','norm_pool','norm_pool_grad','token_qkv','token_reverse_qkv','residual_cast','residual_cast_grad','norm_pool_cast','norm_pool_cast_grad','restore_moves','restore_logits','restore_rows','split_moves','split_rows'):
            ptr=P()
            api(self.driver,'cuModuleGetFunction',P,P,C)(c.byref(ptr),self.module,key.encode())
            self.funcs[key]=ptr
        self.launch=api(self.driver,'cuLaunchKernel',P,I,I,I,I,I,I,I,P,P,P)
    def __call__(self,name,n,*args):
        assert 0<n<2**26 and all(x.is_contiguous() and x.is_cuda and x.device.index==self.device for x in args)
        values=[I(n),*[P(t.data_ptr()) for t in args]]
        pointers=(P*len(values))(*(c.addressof(v) for v in values))
        threads=n*32 if 'qkv' in name or name.startswith(('chess','residual','norm_pool')) else n
        active=P()
        self.current(c.byref(active))
        switch=active.value!=self.context.value
        if switch:self.push(self.context)
        try:
            special=name in ('rook_attn','rook_back','edge_fwd','edge_bwd')
            self.launch(self.funcs[name],n if special else (threads+255)//256,1,1,128 if special else 256,1,1,0,
                        torch.cuda.current_stream(self.device).cuda_stream,pointers,None)
        finally:
            if switch:self.pop(c.byref(active))

class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,mod):
        assert x.dtype==torch.bfloat16 and x.shape[-1]==384
        y=x.new_empty((*x.shape[:-1],192))
        mod('swiglu',y.numel(),x,y)
        ctx.save_for_backward(x)
        ctx.mod=mod
        return y
    @staticmethod
    def backward(ctx,dy):
        x,=ctx.saved_tensors
        assert dy.dtype==x.dtype and dy.numel()*2==x.numel()
        dx=torch.empty_like(x)
        ctx.mod('reverse_swiglu',dy.numel(),x,dy.contiguous(),dx)
        return dx,None

class QKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,qw,kw,mod):
        assert x.dtype==torch.bfloat16 and x.shape[1:]==(64,288)
        assert all(w.dtype==torch.float32 and w.shape==(24,) for w in (qw,kw))
        out=tuple(x.new_empty((len(x),4,64,24)) for _ in range(3))
        inv=qw.new_empty((len(x)*256,2))
        mod('normalize_qkv',len(inv),x,qw,kw,*out,inv)
        ctx.save_for_backward(x,qw,kw,inv)
        ctx.mod=mod
        return out
    @staticmethod
    def backward(ctx,dq,dk,dv):
        x,qw,kw,inv=ctx.saved_tensors
        assert all(d.dtype==x.dtype and d.numel()*3==x.numel() for d in (dq,dk,dv))
        dx=torch.empty_like(x)
        partial=qw.new_empty((len(inv),2,24))
        ctx.mod('reverse_qkv',len(inv),x,qw,kw,dq.contiguous(),dk.contiguous(),dv.contiguous(),inv,dx,partial)
        a,b=partial.sum(0).unbind()
        return dx,a,b,None

def forward(mod,qnorm=True,gate=True):
    def block(self,x,templates,extra):
        y=self.n1(x)
        packed=self.qkv(y)
        if qnorm:
            q,k,v=QKV.apply(packed,self.qn.weight,self.kn.weight,mod)
        else:
            q,k,v=packed.view(-1,64,3,4,24).permute(2,0,3,1,4)
            q,k=self.qn(q).to(v.dtype),self.kn(k).to(v.dtype)
        bias=self.gab(y,templates)
        if extra is not None:bias=bias+extra.to(v.dtype)
        a=F.scaled_dot_product_attention(q,k,v,bias)
        x=x+self.proj(a.transpose(1,2).reshape(-1,64,96))
        pair=self.up(self.n2(x))
        if gate:out=SwiGLU.apply(pair,mod)
        else:
            g,u=pair.chunk(2,-1)
            out=F.silu(g)*u
        return x+self.down(out)
    return block

class Token(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,qw,kw,mod):
        assert x.dtype==torch.bfloat16 and x.shape[1:]==(64,288)
        assert all(w.dtype==torch.float32 and w.shape==(24,) for w in (qw,kw))
        out=tuple(x.new_empty((len(x),64,4,24)) for _ in range(3))
        inv=qw.new_empty((len(x)*256,2))
        mod('token_qkv',len(inv),x,qw,kw,*out,inv)
        ctx.save_for_backward(x,qw,kw,inv)
        ctx.mod=mod
        return tuple(a.transpose(1,2) for a in out)
    @staticmethod
    def backward(ctx,dq,dk,dv):
        x,qw,kw,inv=ctx.saved_tensors
        assert all(d.dtype==x.dtype and d.numel()*3==x.numel() for d in (dq,dk,dv))
        dx=torch.empty_like(x)
        assert len(inv)%8==0
        partial=qw.new_empty((len(inv)//8,2,24))
        ctx.mod('token_reverse_qkv',len(inv),x,qw,kw,dq.transpose(1,2).contiguous(),dk.transpose(1,2).contiguous(),dv.transpose(1,2).contiguous(),inv,dx,partial)
        a,b=partial.sum(0).unbind()
        return dx,a,b,None

