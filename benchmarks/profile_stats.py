from pathlib import Path
import json,collections,statistics,sys
def profile(i):
    p=Path(f'result{i}.json')
    d=Path(f'/Volumes/RookBridge/V12MetalTest{i}')
    if not p.exists():
        assert json.loads((d/'manifest.json').read_bytes())==json.loads(Path(f'V12MetalTest{i}.manifest.json').read_bytes())
        assert json.loads((d/'parallel.json').read_bytes())['message']=='Complete'
        p.write_bytes((d/'comparison.json').read_bytes())
        Path(f'worker{i}.log').write_bytes((d/'launcher.log').read_bytes())
    r=json.loads(p.read_bytes());ref=json.loads(Path('../phase10/result3.json').read_bytes())
    assert r['before']==r['after']==ref['before'] and r['order']==ref['orders'][0] and not r['training'] and r['infinite_gradient']
    assert len(r['events'])==59 and [p['batch'] for p in r['profiles']]==[0,50]
    c=collections.Counter();f=collections.Counter()
    for x in r['profiles']:
        assert len(x['ms'])==5
        for key,v in x['totals']:
            c[key.split()[1]]+=v/2;f[key]+=v/2
    return dict(stages=[statistics.median(a) for a in list(zip(*r['events']))[1:]],mib=r['allocated'],groups=dict(c.most_common()),detail=dict(f.most_common()))
if __name__=='__main__':
    a=profile(int(sys.argv[1]));print(a['stages'],a['mib']);print([(s,round(t,2)) for s,t in list(a['groups'].items())[:25]])
    print([(s,round(t,3)) for s,t in a['detail'].items() if '4096' in s and t>.1])
