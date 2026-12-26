"""Paired frozen replay. No optimizer, recovery writes or changes to model weights."""
from bench import *
import numpy as np,gc,hashlib
import trainer,stream180 as st,staging,fast,metal_backend,sparse,edge64
from fixed import pad
flags=['square12', 'vote12', 'affinity12', 'ledger12']
r=start('FLAG_FROM_DESK')
r['flags']=flags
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
@torch.no_grad()
def policies(mode,graph,pipe):
    import tuned,runtime,contextlib
    def forward(ds):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return net(ds[0],ds[1],tuple(ds[5:8]),training_parts=True)[0]
    outputs=[]
    with contextlib.ExitStack() as ctx:
        if mode!='stock':
            mod=graph.mod
            ctx.enter_context(tuned.install(net,mod,metal_backend.MODE+'_128'))
            ctx.enter_context(runtime.replace(net,tuned.board_block(mod,metal_backend.MODE)))
        for k in (0,1):
            for ds in pipe(batches(k,60,68)):
                if mode=='stock':
                    logits=torch.cat([forward([x[i:i+100] for x in ds]) for i in range(0,500,100)])
                else:logits=forward(pad(ds,128))
                ids=ds[5]
                scores=logits.float().gather(1,ids.clamp_min(0)).masked_fill(ids<0,-1e4)
                assert torch.isfinite(scores).all() and (ids>=0).any(1).all()
                outputs.append(torch.nn.functional.pad(scores,(0,128-ids.size(1)),value=-1e4).cpu())
    predictions[mode]=torch.cat(outputs)
def compare_moves(a,b):
    i,j=a.argmax(1),b.argmax(1)
    diff=i!=j
    top=b.topk(2).values
    margin=top[:,0]-top[:,1]
    regret=top[:,0]-b.gather(1,i[:,None]).flatten()
    gap=(a-b).abs()
    return dict(n=len(a),changed=diff.sum().item(),flips_above_01=(diff&(margin>.1)).sum().item(),
                max_gap=gap.max().item(),max_regret=regret.max().item(),
                mean_tv=(a.softmax(1)-b.softmax(1)).abs().sum(1).mean().item()/2)
predictions={}

def trial(mode):
    stop()
    net.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    graph,pipe=trainer.execution(net,'stock' if mode=='stock' else 'metal',False)
    if mode!='stock':
        import move12,packed,affinity,ledger12
        packed.setup(graph.mod)
        graph.mod.anchor=graph.mod.planes=graph.mod.incident=graph.mod.bundle=True
        if mode=='new':
            r['checks']['isolated']=move12.check(graph.mod)
            r['checks']['tensor']=ledger12.check(graph.mod)
            r['checks']['relations']=affinity.check(net,graph.mod)
        for flag in flags:setattr(graph.mod,flag,mode.startswith('new'))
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
    for k in ([1,0] if mode in ('new','previous2') else [0,1]):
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
    policies(mode,graph,pipe)
    if mode=='new':
        bad=list(ds);bad[4]=torch.full_like(ds[4],float('nan'))
        try:trainer.backward_batch(net,graph,bad)
        except FloatingPointError:r['checks']['nan']=True
        else:raise AssertionError('NaN accepted')
        # Padded stress case forces the original eager code.
        wide=pad(ds,144)
        a=trainer.backward_batch(net,graph,wide)[0].item()
        assert not graph.packed
        b=trainer.backward_batch(net,graph,ds)[0].item()
        assert graph.packed and abs(a-b)<.005
        r['checks']['recover']=abs(a-b)
        assert ds.fits(ds[5]) and ds.fits(ds[5].clone()) is None
        ds[5].add_(0)
        assert ds.fits(ds[5]) is None
refs={}
for mode in ('previous','new','stock','new2','previous2'):trial(mode)
for item in r['runs']:
    k=item['sample']
    item['errors']=[]
    for j in range(8):
        g,loss=refs[k,j,item['mode']]
        ref,target=refs[k,j,'stock']
        item['errors'].append([abs(loss-target),error(g,ref)])
r['direct']={}
for mode in ('new','new2','previous2'):
    r['direct'][mode]=[error(refs[k,j,mode][0],refs[k,j,'previous'][0]) for k in range(2) for j in range(8)]
r['policy']={m+' vs '+n:compare_moves(predictions[m],predictions[n]) for m,n in (
    ('new','stock'),('previous','stock'),('new','previous'),('new2','new'),('previous2','previous'),('new2','previous2'))}
r['after']=digest(net)
assert r['before']==r['after']
save(r,True)
