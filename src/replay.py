"""One CUDA graph for typical widths. Wide boards use unpadded eager chunks."""
import torch
from fixed import pad

def eager(model,ds,lossfn,micro=100):
    model.zero_grad(set_to_none=True)
    size=len(ds[0])
    assert size%100==0 and micro%100==0
    mean=0
    metrics={}
    for i in range(0,size,micro):
        parts={}
        part=min(micro,size-i)
        term=lossfn(model,ds,slice(i,i+micro),'cuda',True,parts)*(part/size)
        term.backward()
        mean=mean+term.detach()
        for k,v in parts.items():metrics[k]=metrics.get(k,0)+v*(part/size)
    return mean,metrics

class Replay:
    def __init__(self,model,ds,lossfn,width=72,micro=100,combined=False):
        self.model,self.fn,self.width=model,lossfn,width
        self.params=tuple(model.parameters())
        # Capture only the pure forward/backward. Optimizer, averaging and IO stay outside.
        self.static=pad([x.clone() for x in ds],width)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):eager(model,self.static,lossfn,micro)
            model.zero_grad(set_to_none=True)
            stream.synchronize()
            torch.cuda.empty_cache()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.loss,self.metrics=eager(model,self.static,lossfn,micro)
                if combined:
                    grads=[p.grad for p in self.params if p.grad is not None]
                    norm=torch.stack(torch._foreach_norm(grads,2.)).norm()
                    self.finite=torch.isfinite(torch.stack((norm,self.loss.detach().reshape(())))).all()
            self.buffers=tuple(p.grad for p in self.params)
        torch.cuda.current_stream().wait_stream(stream)
        self.restore=False
    def __call__(self,ds):
        if ds[5].shape[1]>self.width:
            self.restore=True
            return eager(self.model,ds,self.fn)
        if self.restore:
            for p,g in zip(self.params,self.buffers):p.grad=g
            self.restore=False
        for dest,src in zip(self.static,pad(ds,self.width)):
            if src.shape!=dest.shape or src.dtype!=dest.dtype:raise ValueError('Static input changed')
            dest.copy_(src)
        self.graph.replay()
        return self.loss,self.metrics

class ScaleDispatch:
    def __init__(self,model,fn,small):
        self.model,self.fn,self.small=model,fn,small
        self.graphs={}
    def __call__(self,data):
        width=data[5].shape[1]
        if self.small or width>96:return eager(self.model,data,self.fn)
        # One fast path plus a smaller microbatch for rare wide rows.
        bucket=64 if width<=64 else 96
        if bucket not in self.graphs:
            if torch.cuda.mem_get_info()[0]<2600*2**20:return eager(self.model,data,self.fn)
            self.graphs[bucket]=Replay(self.model,data,self.fn,bucket,200 if bucket==64 else 100)
        g=self.graphs[bucket]
        g.restore=True
        return g(data)
