"""Run Scale after explicit launch."""
from pathlib import Path
import sys,os,subprocess,time,json,traceback,hashlib
H=Path(__file__).resolve().parent
R=H/'results'
W=H/'workers'
P=H/'parallel.json'
from recipe import write
import monitor

def note(msg):
    print(msg,flush=True)
    with (H/'parallel.log').open('a',encoding='utf-8') as f:print(time.time(),msg,file=f)

def worker(seed,kind):

    import threading,torch,dataset
    if kind not in dataset.plan()['arms']:raise ValueError(kind)
    import trainer
    torch.set_num_threads(2)
    stop=threading.Event()
    name=f'{seed}-{kind}'
    path=W/(name+'.json')
    def report(msg,p=0):
        stamp=time.time()
        write(path,dict(pid=os.getpid(),seed=seed,model=kind,message=msg,time=stamp,progress=p))
        with (W/(name+'.log')).open('a',encoding='utf8') as f:print(stamp,msg,file=f)
        if (H/'STOP').exists() or (W/(name+'.pause')).exists():stop.set()
    runtime=json.loads((H/'runtime.json').read_text())
    signature=hashlib.sha256((dataset.digest(H/'manifest.json')+str(torch.__version__)).encode()).hexdigest()
    if runtime['revision']!=signature:raise RuntimeError('Version mismatch')
    out=R/f'seed{seed}'/kind
    out.mkdir(parents=True,exist_ok=True)

    if not (out/'metrics.json').exists():
        report('Loading verified dataset')
        result=trainer.train(kind,dataset.plan()["total"],500,out,report,stop,state_dir=H/'private',seed=seed,revision=signature)
        if not result.startswith('Complete'):raise InterruptedError()
    metrics=verify(kind,signature)
    write(out/'done.json',dict(kind=kind,seed=seed,revision=signature,weights=metrics['checkpoint'],files={n:dataset.digest(out/n) for n in ('metrics.json','solutions.json','failures.json','solve-report.json','dataset.json','development-secondary.json','diagnostic-ema003.safetensors')}))
    report(f"Complete. DeepMind {metrics['puzzles']:.2%}",1)

def verify(kind,signature):
    import dataset
    out=R/'seed0'/kind
    meta=json.loads((out/'dataset.json').read_text())
    metrics=json.loads((out/'metrics.json').read_text())
    expected=dataset.TOTAL
    if meta['arm']!=kind or meta['seed']!=0 or meta['revision']!=signature or metrics['updates']!=expected//500 or metrics['examples']!=expected or metrics['epochs']!=1 or metrics['checkpoint']!=dataset.digest(out/'model.safetensors'):raise RuntimeError('Invalid result')
    import secondary
    info=metrics['secondary']
    if (info['file']!=secondary.NAME or info['rate']!=secondary.RATE or
        info['step']!=expected//500 or info['first']!=metrics['average_from'] or
        info['sha256']!=dataset.digest(out/secondary.NAME)):
        raise RuntimeError('Invalid secondary average')
    return metrics

def telemetry():
    try:
        r=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],timeout=5,text=True)
        u,t,g,c=map(int,r.strip().split(','))
        return dict(usedMiB=u,totalMiB=t,gpuPercent=g,tempC=c)
    except Exception:return {}

def take(lock):
    import msvcrt
    lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:return False
    return True

def supervise():
    import ctypes
    gate=(H/'parallel.lock').open('a+b')
    if not take(gate):raise RuntimeError('Parallel supervisor already active')
    (H/'parallel-error.txt').unlink(missing_ok=True)
    import dataset
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    status=H.parent/'status.json'
    if status.exists() and json.loads(status.read_text())['busy']:raise RuntimeError('Rook Desk busy')
    if (H/'STOP').exists():raise RuntimeError('STOP file present')
    for file,expected in json.loads((H/'manifest.json').read_text()).items():
        if dataset.digest(H/file)!=expected:raise RuntimeError('File mismatch '+file)

    import numpy as np
    order=[dataset.verify_order()]
    inputs=json.loads((H/'inputs.json').read_text())
    for file,expected in inputs.items():
        if dataset.digest(H/file)!=expected:raise RuntimeError('Data mismatch '+file)
    signature=hashlib.sha256((dataset.digest(H/'manifest.json')+str(torch.__version__)).encode()).hexdigest()
    runtime=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),revision=signature,inputs=inputs,order=order)
    if '5060 Ti' not in runtime['gpu']:raise RuntimeError('Expected RTX 5060 Ti')
    if (H/'runtime.json').exists() and json.loads((H/'runtime.json').read_text())!=runtime:raise RuntimeError('Environment changed')
    write(H/'runtime.json',runtime)
    note('Rook-1.0 180M on '+runtime['gpu'])
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:queue(signature)
    finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

def queue(signature):
    W.mkdir(exist_ok=True)
    import dataset
    jobs=[(0,k) for k in dataset.plan()['arms']]
    pending=[j for j in jobs if not (R/f'seed{j[0]}'/j[1]/'done.json').is_file()]
    active={}
    limit=1
    retries={}
    last=0
    gpu={}
    start=0
    fail=None
    note('Flagship started. Leave this window open.')
    while pending or active:
        for job,p in list(active.items()):
            rc=p.poll()
            if rc is None:continue
            del active[job]
            note(f'{job} exit {rc}')
            if rc==0:continue
            pending.insert(0,job)
            if rc==42:
                retries[job]=retries.get(job,0)+1
                limit=1
                (H/'small-batches').touch()
                if retries[job]>1:fail='Out of GPU memory'
            elif rc!=43:fail=f'Failed job {job}, see workers directory'
        stop=(H/'STOP').exists()
        try:slots=max(1,min(limit,int((H/'slots.txt').read_text().strip())))
        except Exception:slots=min(2,limit)
        if stop or fail:slots=0
        for s,k in list(active)[slots:]:
            (W/f'{s}-{k}.pause').touch()
        if not slots and not active:break
        now=time.time()
        if now-last>=10:
            gpu=telemetry()
            last=now
            with (H/'gpu.jsonl').open('a') as f:print(json.dumps(dict(time=now,active=list(active),**gpu)),file=f)
        free=gpu.get('totalMiB',8192)-gpu.get('usedMiB',0)
        if pending and len(active)<slots and now-start>=12 and (not active or free>=2100):
            s,k=job=pending.pop(0)
            (W/f'{s}-{k}.pause').unlink(missing_ok=True)
            with (W/f'{s}-{k}.txt').open('a') as log:
                active[job]=subprocess.Popen([sys.executable,'-u',str(H/'parallel.py'),'worker',str(s),k],stdout=log,stderr=subprocess.STDOUT)
            start=now
            note(f'Starting seed {s} {k}')
        summary=dict(time=time.time(),slots=slots,active=list(active),pending=pending,gpu=gpu)
        write(P,summary)
        monitor.publish('Workers',processes={f'{s}-{k}':proc.pid for (s,k),proc in active.items()})
        if int(now)%15==0:
            print(gpu,flush=True)
            for s,k in active:
                try:
                    print(s,k,json.loads((W/f'{s}-{k}.json').read_text())['message'],flush=True)
                except (OSError,ValueError):pass
        time.sleep(1)
    if fail:raise RuntimeError(fail)
    if not pending and not (H/'STOP').exists():

        for k in dataset.plan()['arms']:verify(k,signature)
    msg='Stopped' if pending or (H/'STOP').exists() else 'Complete'
    write(P,dict(time=time.time(),message=msg))
    monitor.publish(msg)
    note(msg)

if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='worker':
        import torch
        try:worker(int(sys.argv[2]),sys.argv[3])
        except torch.cuda.OutOfMemoryError:
            traceback.print_exc();sys.exit(42)
        except InterruptedError:sys.exit(43)
    elif sys.argv[1:] in (['--train-flagship'],):
        try:supervise()
        except Exception:
            (H/'parallel-error.txt').write_text(traceback.format_exc(),encoding='utf8')
            raise
    else:
        raise SystemExit('Idle. Launch via Rook Link only when ready to train.')
