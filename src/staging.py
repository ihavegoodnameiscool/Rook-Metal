"""Native ledger encoder with one contiguous pinned transfer. Keep the original row order."""
import numpy as np
import torch
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ledger,fast,stream180 as st

def encode(b,a,limit=96):
    b=np.ascontiguousarray(b,dtype=np.uint8)
    a=np.ascontiguousarray(a,dtype=np.uint8)
    n=len(b)
    if not 0<n<=4096 or b.shape!=(n,64) or a.shape!=(n,2):raise ValueError('board shape')
    while True:
        ids=np.full((n,limit),-1,np.int16)
        facts=np.zeros((n,limit,480),np.int8)
        bits=np.zeros((n,limit,448),np.uint8)
        width=ledger.lib.aegis(n,b.ctypes.data,a.ctypes.data,limit,ids.ctypes.data,facts.ctypes.data,bits.ctypes.data)
        if not 0<=width<=4096:raise ValueError('invalid encoder result')
        if width<=limit:break
        limit=width
    return [t[:,:max(1,width)] for t in (ids,facts,bits)]

def host(rows,pin=True):
    if len(rows)!=len(st.FIELDS)+1:raise ValueError('expected first pass')
    ts=[torch.from_numpy(np.asarray(x,dtype=np.float32 if k in ('pol_p','value') else np.int64))
        for k,x in zip(st.CORE+st.AUX,rows)]
    ts[2]=ts[2].masked_fill(ts[2]==65535,0)
    ids,x,bits=encode(*rows[:2])
    extra=[torch.as_tensor(rows[-2],dtype=torch.long),torch.zeros(len(ids),4,dtype=torch.long)]
    ds=ts[:5]+[torch.from_numpy(ids.astype(np.int64)),torch.from_numpy(x),torch.from_numpy(bits)]+ts[5:]+extra
    ds=fast.labels.attach(rows,ds)
    ds[-1][:,2:]=0
    layout=[]
    end=0
    for t in ds:
        offset=(end+255)//256*256
        end=offset+t.numel()*t.element_size()
        layout.append((offset,end,t.dtype,t.shape))
    storage=torch.empty(end,dtype=torch.uint8,pin_memory=pin)
    # Compact strided native arrays directly into pinned storage, no intermediate dense copy.
    for dest,source in zip(views(storage,layout),ds,strict=True):
        np.copyto(dest.numpy(),source.numpy())
    return storage,layout

def views(storage,layout):
    return [storage[i:j].view(dtype).reshape(shape) for i,j,dtype,shape in layout]

class Prepared(list):
    # A versioned capacity result only for the exact tensor transferred by this loader.
    def fits(self,ids):
        return self.ok if ids is self.ids and ids._version==self.version else None

def capacity(ids):
    live=ids>=0
    counts=live.sum(1)
    return bool(len(ids)==500 and ids.shape[1]<=128 and
        np.array_equal(live,np.arange(ids.shape[1])<counts[:,None]) and
        (counts<=40).sum()>=352 and (counts<=56).sum()>=492)

def checked(rows):
    storage,layout=host(rows)
    ok=capacity(views(storage,layout)[5].numpy())
    return storage,layout,ok

def prepared(rows,workers=3,verify=False):
    rows=iter(rows)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending=deque()
        def enqueue():
            batch=next(rows,None)
            if batch is not None:pending.append(pool.submit(checked if verify else host,batch))
        for _ in range(workers+1):enqueue()
        while pending:
            batch=pending.popleft().result()
            enqueue()
            yield batch

def pipeline(rows,verify=False):
    iterator=prepared(rows,verify=verify)
    stream=torch.cuda.Stream()
    consumer=torch.cuda.current_stream()
    def stage():
        item=next(iterator,None)
        if item is None:return None
        storage,layout,ok=item if verify else (*item,None)
        with torch.cuda.stream(stream):
            data=storage.cuda(non_blocking=True)
            event=stream.record_event()
        return data,layout,event,ok
    pending=stage()
    while pending:
        data,layout,event,ok=pending
        consumer.wait_event(event)
        data.record_stream(consumer)
        pending=stage()
        ds=views(data,layout)
        if verify:
            ds=Prepared(ds)
            ds.ids=ds[5]
            ds.version=ds.ids._version
            ds.ok=ok
        yield ds
