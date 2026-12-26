from pathlib import Path
import json
r=json.loads(Path('result6.json').read_bytes())
from decision import assess
d=assess(r,json.loads(Path('summary6.json').read_bytes()))
verdict='Candidate qualifies for staging' if d['promote'] else 'Keep Metal 10'
rows=[{k:x[k] for k in ['mode','sample','times','allocated','errors','losses']} for x in r['runs']]
page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rook Metal · 12</title><style>
*{box-sizing:border-box}body{margin:0 auto;max-width:940px;background:#0c1220;color:#eef3fa;padding:5vw 4vw;font:16px/1.5 system-ui}small,p{color:#adbbd1}header{letter-spacing:.1em;color:#87f1cf;font-size:13px}h1{font-size:clamp(29px,5vw,48px);margin:.3em 0}h2{font-size:17px;margin:0 0 16px}section{border-top:1px solid #314157;padding:24px 0}select{background:#172438;color:inherit;border:1px solid #52637a;border-radius:7px;font:inherit;padding:7px;margin:4px}
#metrics{display:flex;gap:6%;margin:20px 0;flex-wrap:wrap}strong{display:block;font-size:clamp(22px,4vw,36px);font-variant-numeric:tabular-nums}article{display:grid;grid-template-columns:100px 1fr 70px;align-items:center;gap:10px;margin:16px 0}b{text-align:right;font-variant-numeric:tabular-nums}aside{background:#1b293e;position:relative;height:26px;border-radius:4px}i{display:block;height:100%;background:var(--c);border-radius:4px}aside:after{content:'';position:absolute;left:var(--mark);top:-4px;bottom:-4px;border-left:2px dashed #ffc67c}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:10px 5px;border-bottom:1px solid #26354f}th{color:#adbbd1;font-size:13px}td:first-child,th:first-child{text-align:left}#table{overflow:auto}a{color:#87f1cf}</style>
<header>ROOK METAL &nbsp; / &nbsp; 12 &nbsp; · &nbsp; RTX 5060 Ti</header>
<h1>Frozen GPU replay</h1><p style="color:#81ddca">DECISION</p>
<label>Positions <select id="sample"><option value="-1">Both samples</option><option value="0">First 30,000</option><option value="1">Last 30,000</option></select></label>
<label>Metal order <select id="order"><option value="0">Both passes</option><option value="1">Previous first</option><option value="2">Candidate first</option></select></label>
<div id="metrics"></div>
<section><h2>Positions per second</h2><div id="bars"></div><small id="goal"></small></section>
<section><h2>Peak allocation and maximum difference from stock</h2><div id="table"></div></section>
<p>Each pass uses identical historical positions. Stock ran once between the two Metal passes. Timing includes input staging, forward and backward computation and safety checks. It excludes optimization, checkpoint writes and archive reads. Gradients use separate verification batches. No weights changed.</p>
<a href="PROFILE.md">GPU profile</a> · <a href="REPORT.md">Benchmark report</a> · <a href="METHODS.md">Methods</a> · <a href="result6.json">Raw measurements</a>
<script>
const rows=DATA,el=id=>document.getElementById(id),sample=el("sample"),order=el("order");
function render(){
const names=['Stock','Metal 10','Metal 12'],colors=['#8195b2','#72adf5','#62e8c0'];
const stats=['stock','previous','new'].map((key,i)=>{
 const list=rows.filter(x=>x.mode.startsWith(key)&&(sample.value==-1||sample.value==x.sample)&&(!i||order.value==0||x.mode==key+(order.value==2?'2':'')));
 const errors=list.flatMap(x=>x.errors),losses=list.flatMap(x=>{const r=rows.find(t=>t.mode=='stock'&&t.sample==x.sample);return x.losses.map((v,j)=>Math.abs(v-r.losses[j]))});
 return {pps:30000*list.length/list.flatMap(x=>x.times).reduce((a,b)=>a+b,0),mem:Math.max(...list.map(x=>x.allocated)),grad:Math.max(...errors.map(x=>x[1])),loss:Math.max(...losses,...errors.map(x=>x[0]))}
});
const [a,b,c]=stats.map(x=>x.pps),goal=2.5*a,max=Math.max(a,b,c,goal)*1.04;
el('metrics').innerHTML=[[(c/a).toFixed(3)+'×','vs stock'],[((c/b-1)*100).toFixed(2)+'%','vs Metal 10'],[(stats[2].mem-stats[1].mem).toFixed(1)+' MiB','peak allocation change']].map(([v,t])=>'<div><strong>'+v+'</strong><small>'+t+'</small></div>').join('');
el('bars').innerHTML=stats.map((s,i)=>'<article>'+names[i]+'<aside style="--mark:'+100*goal/max+'%"><i style="--c:'+colors[i]+';width:'+100*s.pps/max+'%"></i></aside><b>'+Math.round(s.pps)+'</b></article>').join('');
el('goal').textContent='Dashed line marks 2.5× stock at '+Math.round(goal)+' positions/s.';
el('table').innerHTML='<table><tr><th>Backend</th><th>MiB</th><th>Loss</th><th>Gradient</th></tr>'+stats.map((s,i)=>'<tr><td>'+names[i]+'</td><td>'+s.mem.toFixed(1)+'</td><td>'+s.loss.toFixed(6)+'</td><td>'+(100*s.grad).toFixed(3)+'%</td></tr>').join('')+'</table>';
}
sample.onchange=order.onchange=render;render();
</script></html>"""
from explorer import embed
policy='<section><h2>Legal move agreement · 8,000 fixed positions</h2><div style="overflow:auto"><table><tr><th>Comparison</th><th>Different moves</th><th>Margin &gt; 0.1</th><th>Mean TV</th></tr>'
for key,row in r['policy'].items():
    label=key.replace('previous2','Metal 10 repeat').replace('previous','Metal 10').replace('new2','Metal 12 repeat').replace('new','Metal 12')
    policy+=f"""<tr><td>{label}</td><td>{row['changed']}</td><td>{row['flips_above_01']}</td><td>{row['mean_tv']:.6f}</td></tr>"""
policy+='</table></div><p>Mean TV measures how much probability shifted between legal moves. The margin is the logit lead of the second named model’s top choice. The same positions are used for every row. These comparisons do not measure playing strength.</p></section>'
page=embed(page.replace('<p>Each pass',policy+'<p>Each pass'))
Path('dashboard.html').write_text(page.replace('DECISION',f"{verdict} · {d['wins']}/12 matched windows faster · {'Numerical checks passed' if d['frozen_limits'] else 'Numerical checks failed'}").replace('rows=DATA' ,'rows='+json.dumps(rows,allow_nan=False)))
