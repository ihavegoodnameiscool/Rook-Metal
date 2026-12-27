"""Post-evaluation only. Track where a searchless solver drops the line."""
import json,csv
from collections import Counter
def breakdown(file,out):
    with open(file,encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    hits=json.loads((out/'solutions.json').read_text())
    fail=json.loads((out/'failures.json').read_text())
    bins={k:Counter() for k in ('all','long','hard','hard_long','short','under')}
    for r,ok,j in zip(rows,hits,fail,strict=True):
        n=len(r['Moves'].split())//2
        if not 0<=j<=n or ok!=int(j==0):raise ValueError('Invalid solver trace')
        hard=int(r['Rating'])>=2000
        for k in ['all','hard' if hard else 'under','long' if n>=3 else 'short']+(['hard_long'] if hard and n>=3 else []):
            bins[k]['n']+=1
            bins[k]['solved']+=ok
            if j:bins[k]['failed_on_'+str(j)]+=1
    return bins
