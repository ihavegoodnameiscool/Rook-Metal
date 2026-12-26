"""Embed a compact, independent breakdown of CUDA intervals in the offline report."""
from pathlib import Path
from collections import Counter
import json,html

def embed(page):
    inputs=[json.loads(Path(f'result{i}.json').read_bytes()) for i in (1,7)]
    groups=[]
    for data in inputs:
        batches=[]
        for sample in data['profiles']:
            counts=Counter(k for k,v in sample['intervals'])
            parts=[]
            for k,ms in sample['totals']:
                name=k.split()[1]
                parts.append([k[0],html.escape(name),html.escape(k[2:]),ms,counts[k]])
            batches.append(parts)
        groups.append(batches)
    panel="""<section><h2>Inside the GPU graph</h2>
<p>Each row groups intervals by the module boundary that starts them. Intervals can include adjacent work, especially the board encoder after the backward pass reaches from_to. These are timing landmarks, not isolated module costs.</p>
<label>Batch <select id="batch"><option value="0">61 moves max</option><option value="1">121 moves max</option></select></label>
<label>Pass <select id="phase"><option value="all">Both</option><option value="F">Forward</option><option value="B">Backward</option></select></label>
<label>Sort <select id="sort"><option value="cost">Largest cost</option><option value="gain">Time saved</option><option value="lost">Regressions</option></select></label>
<p id="overview"></p><div id="groups" style="overflow:auto"></div>
<p>Expand a group for direction. Times are medians per marked interval across five instrumented replays. Unmarked work and event overhead can be charged to adjacent intervals. Use the main graph for throughput.</p></section>"""
    script="""
const profile=PROFILE_DATA;
function inspect(){
 const pass=el('phase').value,idx=+el('batch').value,sort=el('sort').value;
 const totals=new Map(), sums=[0,0], count=[0,0];
 profile.forEach((series,i)=>series[idx].forEach(([p,k,shape,ms,n])=>{
  if(pass!='all' && p!=pass)return;
  if(!totals.has(k))totals.set(k,{name:k,t:[0,0],parts:new Map()});
  const g=totals.get(k),key=p+' '+shape;
  if(!g.parts.has(key))g.parts.set(key,[0,0]);
  g.parts.get(key)[i]+=ms;g.t[i]+=ms;sums[i]+=ms;count[i]+=n;
 }));
 const key=g=>sort=='cost'?g.t[1]:sort=='gain'?g.t[0]-g.t[1]:g.t[1]-g.t[0];
 el('overview').textContent='Metal 10 and candidate · '+count.join(' → ')+' intervals · '+sums.map(x=>x.toFixed(2)).join(' → ')+' ms';
 el('groups').innerHTML='<table><tr><th>Boundary</th><th>Metal 10 ms</th><th>Metal 12 ms</th><th>Δ ms</th></tr>'+
 [...totals.values()].sort((x,y)=>key(y)-key(x)).slice(0,16).map(g=>{
  const [a,b]=g.t, diff=b-a;
  const details=[...g.parts].sort((x,y)=>Math.max(...y[1])-Math.max(...x[1])).map(([name,v])=>'<p>'+name+' · '+v.map(t=>t.toFixed(3)).join(' → ')+' ms</p>').join('');
  return '<tr><td><details><summary style="cursor:pointer">'+g.name+'</summary><small>'+details+'</small></details></td><td>'+a.toFixed(3)+'</td><td>'+b.toFixed(3)+'</td><td style="color:'+(diff>0?'#ffbe88':'#81ddca')+'">'+(diff>0?'+':'')+diff.toFixed(3)+'</td></tr>';
 }).join('')+'</table>';
}
el('batch').value='0';el('phase').value='all';el('sort').value='cost';
for(const k of ['batch','phase','sort'])el(k).onchange=inspect;
inspect();
"""
    return page.replace('<p>Each pass',panel+'<p>Each pass').replace('</script>',script.replace('PROFILE_DATA',json.dumps(groups,allow_nan=False))+'</script>')
