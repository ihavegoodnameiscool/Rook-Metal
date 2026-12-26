from pathlib import Path
import json,sys,math
def read(p):return json.loads(Path(p).read_bytes())
def publish(path,content):
    import tempfile,os
    json.loads(content)
    with tempfile.NamedTemporaryFile(dir=Path(path).parent,delete=False) as f:
        f.write(content)
    os.replace(f.name,path)

def collect(i):
    name=f'V12MetalTest{i}'
    base=Path('/Volumes/RookBridge')/name
    if not Path(f'result{i}.json').exists() or 'after' not in read(f'result{i}.json'):
        assert read(base/'parallel.json')['message']=='Complete'
        assert read(base/'manifest.json')==read(name+'.manifest.json')
        Path(f'worker{i}.log').write_bytes((base/'launcher.log').read_bytes())
        publish(f'result{i}.json',(base/'comparison.json').read_bytes())
    r=read(f'result{i}.json')
    old=read('../phase8/result6.json')
    assert r['training'] is False and r['before']==r['after']==old['before'] and r['orders']==old['orders']
    c=r['checks'];assert c['aligned']==136 and c['panel'] and c['edge']
    print('checks',c)
    runs={(x['mode'],x['sample']):x for x in r['runs']}
    assert len(runs)==len(r['runs'])
    modes=list(dict.fromkeys(k[0] for k in runs))
    ref='stock' if 'stock' in modes else 'previous'
    summary={}
    for mode in modes:
        sec=count=loss=grad=mem=0
        for sample in [k for m,k in runs if m==mode]:
            x=runs[mode,sample];baseline=runs[ref,sample]
            assert len(x['losses'])==60 and len(x['times'])==6 and len(x['errors'])==8
            assert all(math.isfinite(v) for v in x['losses']+sum(x['errors'],[]))
            assert all(math.isfinite(t) and t>0 for t in x['times'])
            assert abs(x['rate']-30000/sum(x['times']))<.001
            if mode!='stock':assert x['counts']['packed']==60
            sec+=sum(x['times']);count+=30000
            loss=max(loss,max(abs(a-b) for a,b in zip(x['losses'],baseline['losses'],strict=True)),max(a for a,b in x['errors']))
            grad=max(grad,max(b for a,b in x['errors']))
            mem=max(mem,x.get('allocated',0))
        summary[mode]=dict(rate=count/sec,n=count,loss=loss,gradient=grad,allocated=mem,pass_limits=loss<.005 and grad<.03)
        print(mode,summary[mode])
    publish(f'summary{i}.json',json.dumps(summary,indent=2).encode())
    return summary
if __name__=='__main__':collect(int(sys.argv[1]))
