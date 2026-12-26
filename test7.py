"""No optimization steps. Compare actual frozen losses, gradients and pipeline times."""
from bench import *
import numpy as np,gc,hashlib
import trainer,stream180 as st,staging,fast,tuned,metal_backend
from fixed import pad
r=start('FLAG_FROM_DESK')
net=model()
net.pilot='atlas'
r.update(before=digest(net),runs=[])
with np.load(H/'sample.npz') as z:
    data=[z[k] for k in st.FIELDS[:-1]+('route','line')]
ix=np.arange(len(data[0])).reshape(-1,500)
ix.sort(axis=1)
assert len(np.unique(data[-1]))==34000
r.update(order=hashlib.sha256(data[-1].astype('<u8').tobytes()).hexdigest(),positions=30000)
def rows(i,n):
    for j in ix[i:i+n]:yield tuple(a[j] for a in data)

import driver,runtime,collections
from torch.utils._python_dispatch import TorchDispatchMode
r['profiles']=[]
def enable(mod):
    mod.square12=True
    mod.vote12=True
    mod.affinity12=True
    mod.ledger12=True
    mod.anchor=mod.bundle=mod.planes=mod.incident=True
def coarse():
    graph,pipe=trainer.execution(net,'metal',False)
    import sparse
    enable(graph.mod)
    graph.mod.edge64=True
    graph.combined_check=True
    sparse.setup(graph.mod)
    pipe=lambda it:staging.pipeline(it,verify=True)
    records=[]
    for j,ds in enumerate(pipe(rows(0,60))):
        stop()
        stamps=[]
        def mark():
            e=torch.cuda.Event(enable_timing=True);e.record();stamps.append(e)
        mark()
        assert ds.fits(ds[5])
        full=pad(ds,128)
        mark()
        if j==0:trainer.backward_batch(net,graph,ds);continue
        g=graph.graph
        for p,t in zip(g.params,g.buffers):p.grad=t
        for dest,x in zip(g.static,full):dest.copy_(x)
        mark()
        g.graph.replay()
        mark()
        assert g.finite.item()
        mark()
        stamps[-1].synchronize()
        records.append([ds[5].size(1)]+[a.elapsed_time(b) for a,b in zip(stamps,stamps[1:])])
    r['events']=records
    r['allocated']=torch.cuda.max_memory_allocated()/2**20
    r['peak']=torch.cuda.max_memory_reserved()/2**20
    net.zero_grad(set_to_none=True)
    save(r)
coarse()
gc.collect();torch.cuda.empty_cache()
class Recorder(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.events=[]
        self.backward=False
    def mark(self,name):
        e=torch.cuda.Event(enable_timing=True,external=True)
        e.record()
        self.events.append((('B ' if self.backward else 'F ')+name,e))
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        return func(*args,**(kwargs or {}))
rec=None
Module=driver.Module
def hook(name):
    def enter(m,args):
        if rec is not None:rec.mark(name)
    def leave(m,args,y):
        if rec is None:return
        if isinstance(y,(tuple,list)):y=y[0]
        if torch.is_tensor(y) and y.requires_grad:
            y.register_hook(lambda g:rec.mark(name))
    m=net.get_submodule(name)
    m.register_forward_pre_hook(enter)
    m.register_forward_hook(leave)
for name in ('piece','from_to','gate','combine','trace_query','contrast_norm','cost','signature'):
    hook(name)
import cue
mod=Module()
mod.board=mod.roles=True
mod.width=128
cue.setup(mod)
import sparse
enable(mod)
mod.edge64=True
sparse.setup(mod)
def run(w):
    global rec
    stop()
    ds=pad([v.cuda() for v in fast.host(next(rows(w,1)))],128)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream),runtime.replace(net,tuned.board_block(mod,metal_backend.MODE)),tuned.install(net,mod,metal_backend.MODE):
        def step():
            net.zero_grad(set_to_none=True)
            loss=trainer.batch_loss(net,ds,slice(None),'cuda',True,{})
            if rec:rec.backward=True;rec.mark('start_backward')
            loss.backward()
            return loss
        for _ in range(3):step()
        stream.synchronize()
        graph=torch.cuda.CUDAGraph()
        log=Recorder()
        with torch.cuda.graph(graph,stream=stream),log:
            rec=log
            log.mark('start')
            loss=step()
            log.mark('finish')
            rec=None
        times=[]
        for _ in range(5):
            graph.replay()
            stream.synchronize()
            times.append([x[1].elapsed_time(y[1]) for x,y in zip(log.events,log.events[1:])])
        assert torch.isfinite(loss)
        intervals=[(x[0],statistics.median(samples)) for x,samples in zip(log.events,zip(*times))]
        sums=collections.Counter()
        for name,t in intervals:sums[name]+=t
        result=dict(batch=w,markers=len(log.events),loss=loss.item(),ms=[sum(s) for s in times],
                    totals=sums.most_common(),intervals=intervals,top=sorted(intervals,key=lambda x:-x[1])[:60])
        r['profiles'].append(result)
        print(w,len(log.events),sums.most_common(12),flush=True)
        save(r)
    net.zero_grad(set_to_none=True)
for w in (0,50):
    run(w)
    gc.collect();torch.cuda.empty_cache()
# Finite forward with infinite derivative, then a safe input on the same graph.
def inject():
    import replay
    dummy=torch.nn.Linear(1,1,bias=False,device='cuda')
    def loss(m,ds,idx,device,amp,metrics):
        return (m.weight[0,0]-m.weight.detach()[0,0]+ds[0][0]).sqrt()
    xs=[torch.ones(500,device='cuda') for _ in range(5)]+[torch.zeros(1,128,dtype=torch.long,device='cuda')]
    graph=replay.Replay(dummy,xs,loss,128,500,True)
    for val in [1.,0.,1.]:
        xs[0].fill_(val)
        y,_=graph(xs)
        assert torch.isfinite(y).item() and graph.finite.item()==bool(val)
        assert torch.isfinite(dummy.weight.grad).all().item()==bool(val)
    return True
r['infinite_gradient']=inject()
r['after']=digest(net)
assert r['before']==r['after']
save(r,True)
