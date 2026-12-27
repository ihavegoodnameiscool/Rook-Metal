"""Sealed, aligned, externally stored shards. Deterministic grouped shuffle."""
from pathlib import Path
import numpy as np,json,hashlib
from control_data import digest
from concurrent.futures import ThreadPoolExecutor
CORE=('boards','aux','pol_idx','pol_p','value')
AUX=('labels','roles','panels','identity','events','clock','stats')
FIELDS=CORE+AUX+('line',)
BATCH=500
def require(ok,msg):
    if not ok:raise ValueError(msg)
def catalog(root,total,pin):
    path=Path(root)/'index.json'
    require(digest(path)==pin,'Dataset index changed')
    d=json.loads(path.read_text())
    require(d['format']==1 and d['total']==total and d['shard']%BATCH==0 and d['shard']>0 and total>0,'Invalid budget or format')
    require(len(d['hashes'])*d['shard']==total,'Missing shards')
    require(len(set(d['hashes']))==len(d['hashes']),'Repeated file')
    return d
def plan(d,seed,skip=0):
    require(0<=skip<=d['total'] and skip%BATCH==0,'Bad resume offset')
    from mixing import blocks
    base=blocks(len(d['hashes']),seed)
    if '_balanced' in d:
        from balance import validate
        base=validate(d['_balanced'],base)
    order=base.ravel()
    for j in range(0,len(order),12):
        group=order[j:j+12]
        n=len(group)*d['shard']
        if skip>=n:
            skip-=n
            continue
        rng=np.random.default_rng([seed,j,20])
        ids=rng.permutation(n).reshape(-1,BATCH)
        ids.sort(axis=1)
        yield group,ids[skip//BATCH:]
        skip=0
def order_digest(d,seed):
    h=hashlib.sha256()
    for group,ids in plan(d,seed):
        size=d['shard']
        h.update((group[ids//size]*size+ids%size).astype('<u8').tobytes())
    return h.hexdigest()
def load(root,d,group):
    from labels import blank
    schema=blank(1)
    data={k:np.empty((len(group)*d['shard'],*schema[k].shape[1:]),schema[k].dtype) for k in FIELDS}
    data['route']=np.empty((len(group)*d['shard'],12),'u1')
    for j,k in enumerate(group):
        path=Path(root)/f'{k:06d}.npz'
        with path.open('rb') as f:
            require(hashlib.file_digest(f,'sha256').hexdigest()==d['hashes'][k],f'Damaged shard {k}')
            f.seek(0)
            with np.load(f,allow_pickle=False) as z:
                require(set(z.files)==set(FIELDS)|({'route'} if k>=d['embedded_from'] else set()),'Unexpected fields')
                for name,arr in data.items():
                    if name=='route' and k<d['embedded_from']:
                        from pairs import lookup
                        a=lookup(z['line'])
                    else:
                        a=z[name]
                    require(a.shape==(d['shard'],*arr.shape[1:]) and a.dtype==arr.dtype,'Bad field '+name)
                    arr[j*d['shard']:(j+1)*d['shard']]=a
    return data
def batches(root,d,seed,skip=0):
    groups=iter(plan(d,seed,skip))
    with ThreadPoolExecutor(max_workers=1) as pool:
        def advance():
            pair=next(groups,None)
            return (pool.submit(load,root,d,pair[0]),pair[1]) if pair is not None else None
        cur=advance()
        while cur:
            arrays=cur[0].result()
            ids=cur[1]
            cur=advance()
            for idx in ids:yield tuple(arrays[k][idx] for k in FIELDS[:-1]+('route','line'))
            del arrays
def fetch(trainer,rows,device,training=False):
    import torch
    a=[torch.as_tensor(x.astype(np.float32 if k in ('pol_p','value') else np.int64),device=device) for k,x in zip(CORE+AUX,rows)]
    a[2].masked_fill_(a[2]==65535,0)
    extra=rows[-2] if training else np.full((len(rows[0]),12),64,np.int32)
    a.append(torch.as_tensor(extra,device=device,dtype=torch.long))
    # Keep the legacy slot neutral. Neither pilot uses old V23 review targets.
    a.append(torch.zeros((len(rows[0]),4),device=device,dtype=torch.long))
    return a[:5]+list(trainer.describe(rows[0],rows[1],device))+a[5:]
