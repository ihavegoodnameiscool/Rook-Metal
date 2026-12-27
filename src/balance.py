"""Reorder shards inside each source stratum. No change to sampling weights."""
import numpy as np
FEATURES=('eligible','middle','quiet','single','depth','mate','competitive','late')
def validate(matrix,original):
    x=np.asarray(matrix)
    if x.shape!=original.shape or x.dtype.kind not in 'iu' or not np.array_equal(np.sort(x,axis=0),np.sort(original,axis=0)):
        raise ValueError('Expected a permutation within every source stratum')
    return x.astype(np.int64)
def optimize(original,receipts):
    x=original.copy()
    a=np.array([[row[k]/50000 for k in FEATURES] for row in receipts],dtype=np.float64)
    if len(a)!=x.size or not np.isfinite(a).all() or any(r['n']!=50000 for r in receipts):
        raise ValueError('Incomplete audit')
    def sd(o):return a[o].mean(1).std(0)
    start=sd(original)
    z=(a-a.mean(0))/np.maximum(start,1.e-9)
    z[:,:2]*=1.5
    sums=z[x].sum(1)
    rng=np.random.default_rng(903)
    for i,j,k in zip(rng.integers(0,len(x),x.size*10),rng.integers(0,len(x),x.size*10),rng.integers(0,x.shape[1],x.size*10)):
        change=z[x[j,k]]-z[x[i,k]]
        if change@(sums[i]-sums[j]+change)<-1.e-10:
            sums[i]+=change
            sums[j]-=change
            x[i,k],x[j,k]=x[j,k],x[i,k]
    validate(x,original)
    end=sd(x)
    if np.any(end>start+1.e-10):raise ValueError('At least one coverage measure deteriorated')
    return x,{k:[float(b),float(c)] for k,b,c in zip(FEATURES,start,end)}
