"""Paired resampling within each sample keeps both repetitions of every bin together."""
from pathlib import Path
import numpy as np
import json
from collect import collect,read

def assess(r,summary):
    assert r['before']==r['after'] and not r['training']
    assert all(r['checks'][k] for k in ('isolated','relations','tensor','panel','edge','nan'))
    assert r['checks']['recover']<.005 and r['checks']['aligned']==136
    names=['stock','previous','new','previous2','new2']
    keyed={(x['mode'],x['sample']):x for x in r['runs']}
    assert len(keyed)==len(r['runs'])==10
    for k in range(2):
        assert all(keyed[m,k]['widths']==keyed['stock',k]['widths'] for m in names)
    t=np.array([[keyed[m,k]['times'] for k in range(2)] for m in names],float)
    assert t.shape==(5,2,6) and np.isfinite(t).all() and (t>0).all()
    stock,left,right,revleft,revright=t
    old=(left+revleft)/2
    new=(right+revright)/2
    rng=np.random.default_rng(1049)
    bins=rng.integers(0,6,size=(20000,2,6))
    def resample(a):return a[np.arange(2)[:,None],bins].sum((1,2))
    def interval(x,y):return np.quantile(resample(x)/resample(y),[.025,.975]).tolist()
    gain=interval(old,new)
    passed=all(summary[m]['pass_limits'] and summary[m]['n']==60000 for m in names)
    assert all(x['n']==8000 for x in r['policy'].values())
    for mode in ('new vs previous','new2 vs previous2'):
        p=r['policy'][mode]
        passed=passed and p['flips_above_01']==0 and p['changed']/p['n']<.01 and p['mean_tv']<.002
    order=[left.sum()/right.sum(),revleft.sum()/revright.sum()]
    return dict(frozen_limits=passed,stock_ratio=stock.sum()/new.sum(),stock_range=interval(stock,new),
        previous_ratio=old.sum()/new.sum(),previous_range=gain,order_ratios=order,
        wins=int((new<old).sum()),matched_bins=int(new.size),target=2.5,
        promote=bool(passed and min(order)>1 and gain[0]>1))
if __name__=='__main__':
    d=assess(read('result6.json'),collect(6))
    Path('decision.json').write_text(json.dumps(d,indent=2,allow_nan=False))
    print(d)
