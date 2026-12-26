"""Paired frozen replay. No optimizer, recovery writes or changes to model weights."""
from bench import *
import numpy as np,gc,hashlib
import trainer,stream180 as st,staging,fast,metal_backend,sparse,edge64
from fixed import pad
r=start('FLAG_FROM_DESK')
net=model()
net.pilot='atlas'
r.update(before=digest(net),runs=[],orders=[],checks={})
def load(fname):
    with np.load(H/fname) as z:
        a=[z[k] for k in st.FIELDS[:-1]+('route','line')]
    assert len(np.unique(a[-1]))==34000
    r['orders'].append(hashlib.sha256(a[-1].astype('<u8').tobytes()).hexdigest())
    return a
data=[load(f) for f in ('sample.npz','tail.npz')]
assert not np.intersect1d(data[0][-1],data[1][-1]).size
def batches(k,start,end):
    for j in range(start,end):
        yield tuple(a[j*500:(j+1)*500] for a in data[k])
for k in range(2):
    for x in batches(k,0,68):
        stop()
        a=fast.host(x,False);b=staging.views(*staging.host(x,False))
        assert len(a)==18 and all(t.dtype==u.dtype and torch.equal(t,u) for t,u in zip(a,b,strict=True))
        assert staging.capacity(a[5].numpy())==metal_backend.fits(a[5].cuda())
r['checks']['aligned']=136
save(r)
def trial(mode):
    stop()
    net.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    graph,pipe=trainer.execution(net,'stock' if mode=='stock' else 'metal',False)
    if mode!='stock':
        import move12,packed
        packed.setup(graph.mod)
        graph.mod.anchor=graph.mod.planes=graph.mod.incident=graph.mod.bundle=True
        graph.mod.ledger12='ledger' in mode
        graph.mod.affinity12='affinity' in mode
        graph.mod.square12='square' in mode
        graph.mod.vote12='vote' in mode
        if mode=='previous':
            import affinity,ledger12
            r['checks']['tensor']=ledger12.check(graph.mod)
            r['checks']['relations']=affinity.check(net,graph.mod)
        if mode=='previous':r['checks']['isolated']=move12.check(graph.mod)
        graph.mod.edge64=True
        graph.mod.extended=False
        graph.combined_check=True
        pipe=lambda it:staging.pipeline(it,verify=True)
        r['checks']['panel']=sparse.test(graph.mod)
        r['checks']['edge']=edge64.check(graph.mod)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    for k in [0,1]:
        for j,ds in enumerate(pipe(batches(k,60,68))):
            avg,_=trainer.backward_batch(net,graph,ds)
            g=torch.cat([p.grad.flatten() for p in net.parameters()]).cpu()
            refs[k,j,mode]=(g,avg.item())
    for k in [0]:
        stop()
        loss=[];widths=[];times=[]
        old=getattr(graph,'counts',{}).copy()
        torch.cuda.synchronize()
        start=time.perf_counter()
        for j,ds in enumerate(pipe(batches(k,0,60)),1):
            avg,_=trainer.backward_batch(net,graph,ds)
            loss.append(avg.item());widths.append(ds[5].shape[1])
            if j%10==0:
                torch.cuda.synchronize()
                now=time.perf_counter()
                times.append(now-start);start=now
        counts={key:graph.counts[key]-old[key] for key in old}
        assert digest(net)==r['before'] and len(loss)==60
        item=dict(mode=mode,sample=k,times=times,rate=30000/sum(times),peak=torch.cuda.max_memory_reserved()/2**20,
                  allocated=torch.cuda.max_memory_allocated()/2**20,losses=loss,widths=widths,counts=counts)
        r['runs'].append(item)
        print(mode,k,item['rate'],times,counts,flush=True);save(r)
refs={}
for mode in ('previous','square_vote','affinity_square_vote','ledger_affinity_square_vote','ledger_affinity','reference'):trial(mode)
for item in r['runs']:
    k=item['sample']
    item['errors']=[]
    for j in range(8):
        g,loss=refs[k,j,item['mode']]
        ref,target=refs[k,j,'previous']
        item['errors'].append([abs(loss-target),error(g,ref)])
r['after']=digest(net)
assert r['before']==r['after']
save(r,True)
