"""Best effort telemetry for Rook Monitor. Job state is owned by the supervisor."""
import json,os,threading,time
from pathlib import Path
from recipe import write
ROOT=Path(__file__).resolve().parent

def publish(phase,**details):
    try:
        write(ROOT/'workers'/'monitor.json',dict(time=time.time(),pid=os.getpid(),phase=phase,**details))
    except OSError:
        pass

def watch_gpu(read,stop):
    while not stop.is_set():
        try:
            sample=dict(time=time.time(),active=[],stage='evaluation',**read())
            with (ROOT/'gpu.jsonl').open('a',encoding='utf8') as f:
                print(json.dumps(sample),file=f)
        except Exception:
            pass
        stop.wait(10)

def evaluation(read):
    stop=threading.Event()
    threading.Thread(target=watch_gpu,args=(read,stop),daemon=True).start()
    return stop
