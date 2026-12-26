"""Prefetch host features in a bounded FIFO. Preserve the order of every batch."""
import torch,stream180 as st,accord
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from supplement import Supplement
from pathlib import Path
_root=Path(__file__).resolve().parent
labels=Supplement(_root,_root/'shards/index.json')
def host(rows,pin=True):
    active=labels
    if len(rows)!=len(st.FIELDS)+1:raise ValueError('Wrong row structure')
    ds=st.fetch(accord,rows,'cpu',training=True)
    ds=active.attach(rows,ds)
    # Preserve the reply columns in the archive for a separate experiment.
    # No reply-derived label is exposed to the matched ranking experiment.
    ds[-1][:,2:]=0
    return [x.pin_memory() for x in ds] if pin else ds
def prepared(rows,device='cuda',workers=3):
    rows=iter(rows)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending=deque()
        def enqueue():
            batch=next(rows,None)
            if batch is not None:pending.append(pool.submit(host,batch,device=='cuda'))
        for _ in range(workers+1):enqueue()
        while pending:
            result=pending.popleft().result()
            enqueue()
            yield result

def pipeline(rows,device='cuda',workers=3):
    iterator=prepared(rows,device,workers)
    if device!='cuda':
        yield from iterator
        return
    stream=torch.cuda.Stream()
    consumer=torch.cuda.current_stream()
    def stage():
        host=next(iterator,None)
        if host is None:return None
        with torch.cuda.stream(stream):
            batch=[x.to(device,non_blocking=True) for x in host]
            ready=stream.record_event()
        return batch,ready
    current=stage()
    while current:
        batch,event=current
        consumer.wait_event(event)
        for x in batch:x.record_stream(consumer)
        current=stage()
        yield batch
