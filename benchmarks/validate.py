"""Offline consistency checks only. No CUDA, launch or training dependencies."""
from pathlib import Path
import copy,hashlib
from decision import assess
from collect import read

def main():
    for i in [1,2,3,5,6,7]:
        pin=read(f'V12MetalTest{i}.manifest.json')
        worker=Path(f'test{i}.py').read_text().replace('FLAG_FROM_DESK',f'--train-metaltest{i}').encode()
        assert hashlib.sha256(worker).hexdigest()==pin['parallel.py']
        data=read(f'result{i}.json')
        assert data['training'] is False and data['before']==data['after']==read('result1.json')['before']
    left,right=[read(f'V12MetalTest{i}.manifest.json') for i in (6,7)]
    assert left.keys()==right.keys() and {k for k in left if left[k]!=right[k]}=={'parallel.py'}
    r=read('result6.json')
    summary=read('summary6.json')
    assert assess(r,summary)==read('decision.json')
    for i in range(2):
        a,b=[read(f'result{k}.json')['profiles'][i] for k in (1,7)]
        assert abs(a['loss']-b['loss'])<.005
        for p in (a,b):
            assert p['markers']==len(p['intervals'])+1
            assert all(t>=0 for _,t in p['intervals'])
    # Fixtures below only exercise decision logic and never enter reports.
    for factor,other,qualified in [(.9,.9,True),(1.,1.,False),(.85,1.01,False)]:
        toy=copy.deepcopy(r)
        for p in toy["policy"].values():p.update(flips_above_01=0,changed=0,mean_tv=0.)
        for row in toy['runs']:
            scale={'new':factor,'new2':other}.get(row['mode'],1.)
            row['times']=[scale]*6
        good={m:dict(pass_limits=True,n=60000) for m in summary}
        assert assess(toy,good)['promote']==qualified
        good['new']['pass_limits']=False
        assert not assess(toy,good)['promote']
    print('Verified worker hashes, profile linkage, weights, decision and regression cases.')
if __name__=='__main__':main()
