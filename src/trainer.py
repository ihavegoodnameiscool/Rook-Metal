from recipe import write,replace_file
import schedule,recovery,secondary
import dataset,json,hashlib,itertools
import time,shutil,math
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file
from sovereign import build,describe
from grouped import objective
import fast,replay
from scoring import Engine,puzzle_accuracy

from candidate import batch_loss

@torch.no_grad()
def development(net,device,amp,limit=None):
    import stream180
    old=net.training
    net.eval()
    try:
        with np.load(dataset.ROOT/'development.npz') as z:
            rows=[z[k][:limit] for k in stream180.FIELDS]
        n=len(rows[0])
        sums={}
        for i in range(0,n,100):
            group=[r[i:i+100] for r in rows]
            ds=stream180.fetch(__import__(__name__),group,device)
            stats={}
            stats['total_loss']=batch_loss(net,ds,slice(None),device,amp,stats)
            for k,v in stats.items():sums[k]=sums.get(k,0)+v.item()*len(group[0])/n
        if not all(map(math.isfinite,sums.values())):raise ValueError('Nonfinite development result')
        # Development roots have no seven-ply sidecar. Do not report a
        # misleading zero cross-entropy for a target that was never supplied.
        sums.pop('route_ce',None)
        return dict(n=n,**sums)
    finally:net.train(old)

def execution(net,backend,small):
    if backend=='metal13' and not small:
        from functools import partial
        import metal_backend,staging,stable13
        return stable13.configure(metal_backend.Dispatch(net,batch_loss)),partial(staging.pipeline,verify=True)
    if backend=='faithful':
        from faithful import execution as aligned
        return aligned(net,batch_loss,small)
    if backend=='stock' or small:
        return replay.ScaleDispatch(net,batch_loss,small),fast.pipeline
    if backend!='metal':raise ValueError('Unknown backend')
    from metal_backend import Dispatch
    from staging import pipeline
    return Dispatch(net,batch_loss),pipeline

def optimizers(net,backend):
    matrix,other=[],[]
    for name,p in net.named_parameters():
        (matrix if name.startswith('blocks.') and p.ndim==2 else other).append(p)
    muon=torch.optim.Muon
    if backend=='metal':
        from metal_backend import GraphMuon
        muon=GraphMuon
    elif backend not in ('stock','faithful','metal13'):raise ValueError('Unknown backend')
    return [muon(matrix,lr=.02,weight_decay=0),torch.optim.AdamW(other,lr=.003,weight_decay=0)]

def backward_batch(net,graph,tr):
    avg,diagnostics=graph(tr)
    if getattr(graph,'combined_check',False) and graph.packed:
        if not graph.graph.finite.item():raise FloatingPointError('Nonfinite packed batch')
        return avg,diagnostics
    if not math.isfinite(avg.item()):raise RuntimeError('Nonfinite loss')
    if hasattr(graph,'check'):graph.check()
    else:torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
    return avg,diagnostics

def advance(opts,step):
    for opt,base in zip(opts,schedule.PEAK,strict=True):
        opt.param_groups[0]['lr']=base*schedule.multiplier(step)
        opt.step()

def train(kind,total,micro,out,report,stop,device='cuda',batch=500,limit=None,epochs=1,resume=True,state_dir=None,seed=0,revision="development"):
    if kind not in dataset.plan()['arms'] or (total,batch,epochs,device,micro)!=(dataset.plan()['total'],500,1,'cuda',500) or seed!=dataset.plan()['seed']:
        raise ValueError('This comparison requires the fixed Rook-1.0 recipe')
    if limit is not None:raise ValueError('Full validation required')
    torch.manual_seed(seed)
    epochs=1
    version='Rook-1.0-180M'
    net=build('rank').to(device)
    net.pilot='atlas'
    if sum(p.numel() for p in net.parameters())!=939451:raise ValueError('Model exceeds cap')
    report(f'{sum(x.numel() for x in net.parameters()):,} parameters | update {micro} / adaptive CUDA dispatch',0)
    cuda=device=='cuda'
    if cuda and not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA bfloat16 unavailable. Check NVIDIA drivers.')
    backend=dataset.plan().get('backend','stock')
    opts=optimizers(net,backend)
    matrix,other=[o.param_groups[0]['params'] for o in opts]
    def data(name):
        with np.load(dataset.ROOT/'data'/(name+'.npz')) as f:
            b,a,i,p,v=[torch.as_tensor(f[k].astype(np.int64 if k in ('boards','aux','pol_idx') else np.float32),device=device)
                        for k in ('boards','aux','pol_idx','pol_p','value')]
            i[i==65535]=0
            return b,a,i,p,v
    schedule.configure(total*epochs)
    batches,make_loader=dataset.open_data(total,seed)
    manifest=dict(**dataset.plan(),arm=kind,revision=revision,epochs=epochs,
        validation=dataset.digest(dataset.ROOT/'data/val.npz'),puzzles=dataset.digest(dataset.ROOT/'data/puzzles.csv'))
    write(out/'dataset.json',manifest)
    va=data('val')
    fetch=make_loader(__import__(__name__),device)
    per_epoch=total//batch
    steps=per_epoch*epochs
    if steps!=schedule.STEPS:raise ValueError('Step count')
    average={}
    diagnostic=secondary.Secondary()
    secondary_file=None
    # Resume files stay on the station, never read a serialized optimizer from the bridge.
    private=Path(state_dir or '.station-state')
    private.mkdir(exist_ok=True,parents=True)
    key=hashlib.sha256(json.dumps([version,kind,manifest,batch],sort_keys=True).encode()).hexdigest()
    state=private/(key+'.pt')
    first=0
    previous_seconds=0.0
    previous=state.with_suffix('.previous')
    own=state.exists() or previous.exists()
    from_backup=False
    if resume and own:
        saved,from_backup=recovery.load(state,with_origin=True)
        if len(saved['opts'])!=len(opts):raise ValueError('Optimizer count')
        net.load_state_dict(saved['model'])
        for opt,values in zip(opts,saved['opts']):opt.load_state_dict(values)
        first=saved['step']
        if type(first)!=int or not 0<=first<=steps:raise ValueError('Invalid resume step')
        average=schedule.recover(saved['average'],net,first)
        diagnostic=secondary.Secondary(first,saved['secondary'],net)
        previous_seconds=saved['elapsed']
        torch.set_rng_state(saved['rng'])
        if cuda and saved['gpu'] is not None:torch.cuda.set_rng_state(saved['gpu'])
        del saved
        report(f'Resuming after {first*batch:,} examples',first/(steps or per_epoch))
    elif state.exists():
        state.unlink()
    def snapshot(step):
        nonlocal from_backup,secondary_file
        if step%20000==0:
            tag=f'raw-{step//2000}M'
            dst=out/(tag+'.safetensors')
            tmp=dst.with_suffix('.tmp')
            save_file(net.state_dict(),str(tmp))
            replace_file(tmp,dst)
            write(out/(tag+'.json'),dict(step=step,sha=dataset.digest(dst),revision=revision))
        payload=dict(elapsed=previous_seconds+time.monotonic()-started,model=net.state_dict(),opts=[o.state_dict() for o in opts],step=step,average=average,secondary=diagnostic.state(),
                        rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if cuda else None)
        recovery.save(state,payload,preserve_backup=from_backup)
        from_backup=False
        # Recovery stays local. Publish weights to the SMB folder only once,
        # at the last update. Readers must wait for done.json.
        if step==steps:
            secondary_file=diagnostic.publish(net,out)
            staging=out/'weights.tmp'
            save_file(schedule.published(net,average),str(staging))
            replace_file(staging,out/'model.safetensors')
            write(out/'model.json',dict(version=version,kind='rank',arm=kind))
        write(out/'progress.json',dict(examples=step*batch,unique_positions=total,
            epochs_completed=step//per_epoch,mode='finite' if steps else 'continuous'))
    def stream():
        yield from batches(first*batch)
    def correct(idx):
        b,a,i=[x[idx] for x in va[:3]]
        with torch.autocast(device,dtype=torch.bfloat16,enabled=cuda):
            logits,_=net(b,a)
        return (logits.argmax(1)==i[:,0]).sum()
    if first==0:
        preview=next(batches(0))
        with torch.no_grad():
            net.eval()
            probe=batch_loss(net,[x.to(device) for x in fast.host(preview,False)],slice(0,100),device,cuda)
            if not torch.isfinite(probe):raise RuntimeError("CUDA loss preflight failed")
            net.train()
            report('CUDA forward preflight passed',0)
        del preview,probe
    started=time.monotonic()
    if steps and first==steps:snapshot(first)
    completed=first
    graph=None
    small=(dataset.ROOT/'small-batches').exists() or torch.cuda.mem_get_info()[0] < 5000*2**20
    if small:report('Using 100-position memory fallback',first/steps)
    graph,pipeline=execution(net,backend,small)
    report(f'Backend {backend} | memory fallback {small}',first/steps)
    for s,tr in enumerate(pipeline(stream()),first):
        avg,diagnostics=backward_batch(net,graph,tr)
        advance(opts,s+1)
        completed=s+1
        schedule.accumulate(average,net,completed)
        diagnostic.observe(net,completed)
        seen=completed*batch
        interval=max(5,steps//2400)
        if s%interval==0 or s+1==steps or s%5==0 and steps>6000 and s<100:

            speed=(s+1-first)*batch/max(1e-6,time.monotonic()-started)
            for label,params in [('muon',matrix),('adamw',other)]:
                diagnostics=dict(diagnostics)
                diagnostics[label+'_grad_norm']=torch.stack([x.grad.detach().float().norm() for x in params if x.grad is not None]).norm()
            with (out/'loss.jsonl').open('a',encoding='utf8') as f:
                print(json.dumps(dict(step=s+1,total_loss=avg.item(),**{k:v.item() for k,v in diagnostics.items()})),file=f)
            target=f'{steps*batch:,}' if steps else 'continuous'
            eta=f' | {(steps-s-1)*batch/speed/3600:.1f}h left' if steps else ''
            report(f'{seen:,} / {target} | pass {s//per_epoch+1} | loss {avg.item():.3f} | {speed:,.0f} pos/s'+eta,
                   (s+1)/steps if steps else (s%per_epoch+1)/per_epoch)
        if seen%100000==0 or s+1==steps or stop.is_set():snapshot(s+1)
        if stop.is_set():return 'Stopped at '+str(seen)
        if completed%max(500,steps//30)==0 and completed<steps:
            summary=development(net,device,cuda,1000)
            write(out/f'development-{completed}.json',summary)
            report(f"Development move CE {summary['move_ce']:.3f} | legal top-1 {summary['legal_top1']:.2%}",completed/steps)
    if completed!=steps:raise RuntimeError("Incomplete pass")
    dispatch=dict(getattr(graph,'counts',{}))
    del graph,opts
    net.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    micro=100
    elapsed=previous_seconds+time.monotonic()-started
    with torch.no_grad():
        net.eval()
        # The official result always uses the prespecified average, even
        # when the last iterate wins the validation diagnostic.
        report('Validating moves',1)
        n=len(va[0]) if not limit else limit
        last_acc=sum(correct(slice(i,min(n,i+micro))) for i in range(0,n,micro)).item()/n
        if secondary_file is None:raise RuntimeError('Missing diagnostic export')
        net.load_state_dict(schedule.published(net,diagnostic.values))
        write(out/'development-secondary.json',development(net,device,False))
        net.load_state_dict(schedule.published(net,average))
        write(out/'development-final.json',development(net,device,False))
        acc=sum(correct(slice(i,min(n,i+micro))) for i in range(0,n,micro)).item()/n
        report(f'Raw {acc:.2%}   •   scoring puzzles',1)
        def predict(b,a):
            if stop.is_set(): raise InterruptedError('Stopped during puzzles')
            with torch.autocast(device,dtype=torch.bfloat16,enabled=cuda):
                return net(b.to(device),a.to(device))
        score,bands=puzzle_accuracy(Engine(predict,batch=micro),str(dataset.ROOT/'data/puzzles.csv'),limit,out/'solutions.json',out/'failures.json')
        from solve_report import breakdown
        write(out/'solve-report.json',breakdown(dataset.ROOT/'data/puzzles.csv',out))
        subsets=np.load(dataset.ROOT/'subsets.npz')
        sel=subsets['validation_keep']
        clean=sum(correct(z) for z in np.array_split(sel,60)).item()/len(sel)
        solved=np.array(json.loads((out/'solutions.json').read_text()))
        write(out/'metrics.json',dict(validation_subset=clean,dm_any=float(solved[subsets["dm_any_keep"]].mean()),dm_solver=float(solved[subsets["dm_solver_keep"]].mean()),checkpoint=dataset.digest(out/'model.safetensors'),training_seconds=elapsed,positions_per_second=steps*batch/elapsed,raw=acc,last_top1=last_acc,secondary=secondary_file,average_from=schedule.FIRST,updates=steps,puzzles=score,bands=bands,eval_micro=micro,backend=backend,dispatch=dispatch,micro_max=100 if small else (500 if backend in ('metal','metal13') else 200),positions=total,epochs=epochs,examples=steps*batch,shared_examples=0,parameters=sum(x.numel() for x in net.parameters())))
        state.unlink(missing_ok=True)
        previous.unlink(missing_ok=True)
        for suffix in ('.sha256','.previous-sha'):state.with_suffix(suffix).unlink(missing_ok=True)
        return f'Complete   •   raw {acc:.2%}   •   puzzles {score:.2%}'

