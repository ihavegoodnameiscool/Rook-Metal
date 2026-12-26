"""Summarize CUDA events without combining instrumented and uninstrumented times."""
from profile_stats import profile
from pathlib import Path
import json
def main():
    a,b=profile(1),profile(7)
    before,after=[json.loads(Path(f'result{i}.json').read_bytes()) for i in (1,7)]
    assert before['order']==after['order'] and before['before']==after['before']
    assert [e[0] for e in before['events']]==[e[0] for e in after['events']]
    lines=['# Rook Metal GPU profile','', 'Median CUDA event times across 59 warmed batches of 500. The safety check includes a scalar readback.','',
           '| Stage | Metal 10 ms | Candidate ms | Change |','|---|---:|---:|---:|']
    for name,x,y in zip(['Padding','Copy','Forward and backward','Safety'],a['stages'],b['stages'],strict=True):
        lines.append(f'| {name} | {x:.3f} | {y:.3f} | {y/x-1:+.2%} |')
    lines+=['','## Intervals by starting landmark','','Each graph was replayed five times for each of two batches. Intervals include event overhead and can include work from adjacent operations. These estimates are for attribution only.','',
            '| Group | Metal 10 ms | Candidate ms | Difference ms |','|---|---:|---:|---:|']
    for k in sorted(a['groups'].keys()|b['groups'].keys(),key=lambda k:(-a['groups'].get(k,0),k)):
        x,y=a['groups'].get(k,0),b['groups'].get(k,0)
    lines+=['','## Approximate move readout intervals','',
            'Forward runs from the origin and destination projection to the first signature projection in each of three move groups. Backward runs from the first signature gradient to the origin and destination gradient. This excludes some readout work and can include other branches. The backward interval starting at from_to includes the board encoder, so it is excluded here.','',
            '| Input | Direction | Metal 10 ms | Metal 12 ms | Difference ms |','|---|---|---:|---:|---:|']
    def spans(profile,start,stop):
        active=False;total=0;count=0
        for key,t in profile['intervals']:
            if key==start:active=True
            if key==stop and active:active=False;count+=1
            if active:total+=t
        assert count==3 and not active
        return total
    for x,y in zip(before['profiles'],after['profiles'],strict=True):
        assert x['batch']==y['batch'] and x['markers']==y['markers']
        for direction,start,stop in [('Forward','F from_to','F signature'),('Backward','B signature','B from_to')]:
            s,t=[spans(p,start,stop) for p in (x,y)]
            lines.append(f"| {x['batch']} | {direction} | {s:.3f} | {t:.3f} | {t-s:+.3f} |")
    Path('PROFILE.md').write_text('\n'.join(lines)+'\n')
    print(*lines[:10],*lines[-4:],sep='\n')
if __name__=='__main__':main()
