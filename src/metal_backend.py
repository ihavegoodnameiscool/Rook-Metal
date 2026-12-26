"""Opt-in CUDA backend. Only the forward/backward graph reorders model inputs."""
import torch
import replay,driver,tuned,runtime
from guard import NormGuard
from fixed import pad

MODE='tokencastpackslimpermmerge_500'

def fits(ids,mode=MODE):
    if ids.ndim!=2 or ids.shape[0]!=500 or ids.size(1)>128:return False
    live=ids>=0
    counts=live.sum(1)
    ok=(live==(torch.arange(ids.size(1),device=ids.device)<counts[:,None])).all()
    for end,width in tuned.plan(mode):
        ok=ok&((counts<=width).sum()>=end)
    return ok.item()

class Dispatch:
    def __init__(self,net,loss):
        if not __debug__ or torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError('Metal requires assertions and TF32 disabled')
        if not torch.all((net.reach==0)|(net.reach==1)):raise ValueError('Nonbinary reach mask')
        self.net,self.loss,self.mod=net,loss,driver.Module()
        self.mod.roles=True
        self.mod.board=True
        self.mod.width=128
        import cue
        cue.setup(self.mod)
        self.graph=None
        self.norm=NormGuard(net)
        self.counts=dict(packed=0,wide=0,capacity=0,memory=0)
        self.packed=False

    def __call__(self,ds):
        if len(ds)!=18 or len(ds[0])!=500 or ds[17].shape!=(500,5):
            raise ValueError('Expected 500 aligned labeled positions')
        self.packed=False
        w=ds[5].size(1)
        reason=None
        limit=getattr(self.mod,'width',128)
        assert limit in (80,96,128)
        mode=MODE+'_'+str(limit)
        from staging import Prepared
        host_ok=ds.fits(ds[5]) if limit==128 and type(ds) is Prepared else None
        if w>limit:reason='wide'
        elif not (fits(ds[5],mode) if host_ok is None else host_ok):reason='capacity'
        elif self.graph is None and torch.cuda.mem_get_info()[0]<4700*2**20:reason='memory'
        if reason:
            self.counts[reason]+=1
            return replay.eager(self.net,ds,self.loss,100)
        data=pad(ds,limit)
        if self.graph is None:
            with tuned.install(self.net,self.mod,mode),runtime.replace(self.net,tuned.board_block(self.mod,MODE)):
                self.graph=replay.Replay(self.net,data,self.loss,limit,500,getattr(self,"combined_check",False))
        self.graph.restore=True
        result=self.graph(data)
        self.counts['packed']+=1
        self.packed=True
        return result

    def check(self):
        if self.packed:return self.norm(128)
        return torch.nn.utils.clip_grad_norm_(self.net.parameters(),float('inf'),error_if_nonfinite=True)

class GraphMuon(torch.optim.Muon):
    """Stock parameter/state layout. Only fixed-shape direction math is captured."""
    graph=None
    def load_state_dict(self,state_dict):
        self.graph=None
        return super().load_state_dict(state_dict)

    def directions(self):
        from torch.optim._muon import _zeropower_via_newtonschulz
        group=self.param_groups[0]
        m=group['momentum']
        out=[]
        for g,buf in zip(self.inputs,self.buffers,strict=True):
            buf.lerp_(g,1-m)
            out.append(_zeropower_via_newtonschulz(g.lerp(buf,m),group['ns_coefficients'],group['ns_steps'],group['eps']))
        return out

    @torch.no_grad()
    def step(self,closure=None):
        from torch.optim._muon import _adjust_lr
        if closure is not None or len(self.param_groups)!=1:raise ValueError('Fixed recipe required')
        group=self.param_groups[0]
        ps=group['params']
        if group['weight_decay'] or not group['nesterov']:raise ValueError('Unsupported Muon recipe')
        if any(p.grad is None or p.dtype!=torch.float32 or not p.is_cuda or p.ndim!=2 for p in ps):
            raise ValueError('Invalid Muon gradient')
        if self.graph is None:
            self.inputs=[torch.zeros_like(p) for p in ps]
            self.buffers=[]
            for p in ps:
                if 'momentum_buffer' not in self.state[p]:
                    self.state[p]['momentum_buffer']=torch.zeros_like(p)
                self.buffers.append(self.state[p]['momentum_buffer'])
            # Warm up with private zeros. Capture records kernels without executing them.
            real=self.buffers
            self.buffers=[torch.zeros_like(p) for p in ps]
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):self.directions()
                self.buffers=real
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):self.output=self.directions()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=graph
        torch._foreach_copy_(self.inputs,[p.grad for p in ps])
        self.graph.replay()
        for p,x in zip(ps,self.output,strict=True):
            p.add_(x,alpha=-_adjust_lr(group['lr'],group['adjust_lr_fn'],p.shape))
