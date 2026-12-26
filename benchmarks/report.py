"""Balanced order comparison. No selection by the fastest single sample."""
from collect import read
from pathlib import Path
import math,statistics
def main():
    r=read('result6.json');summary=read('summary6.json')
    assert r['checks']['nan'] and r['checks']['recover']<.005
    assert list(summary)==['previous','new','stock','new2','previous2']
    from decision import assess
    decision=assess(r,summary)
    verdict='Qualified for optional staging' if decision['promote'] else 'Keep Metal 10'
    lo,hi=decision['previous_range']
    a,b=decision['order_ratios']
    groups={'Stock':['stock'],'Metal 10':['previous','previous2'],'Metal 12':['new','new2']}
    lines=[];rates={};alloc={}
    for label,names in groups.items():
        q=[x for x in r['runs'] if x['mode'] in names]
        assert sorted(x['sample'] for x in q)==sorted([0,1]*len(names))
        for k in (0,1):
            widths=[x['widths'] for x in q if x['sample']==k]
            assert widths[0]==widths[-1]
        def rate(items):return 30000*len(items)/sum(sum(x['times']) for x in items)
        rates[label]=rate(q)
        alloc[label]=max(x['allocated'] for x in q)
        first,last=[rate([x for x in q if x['sample']==k]) for k in (0,1)]
        loss=max(summary[m]['loss'] for m in names)
        grad=max(summary[m]['gradient'] for m in names)
        lines.append(f'| {label} | {first:,.0f} | {last:,.0f} | {rate(q):,.0f} | {rate(q)/rates["Stock"]:.3f}× | {alloc[label]:,.1f} | {loss:.6f} | {grad:.3%} |')
    baseline,prev,new=rates.values()
    text=f"""# Rook Metal 12 on the 8 GB RTX 5060 Ti

**{verdict}.** The candidate won {decision['wins']} of 12 paired time windows. The two test orders changed throughput by {a-1:+.2%} and {b-1:+.2%}. The 95% paired resampling range was {lo-1:+.2%} to {hi-1:+.2%}. {'All variants passed the numerical checks.' if decision['frozen_limits'] else 'At least one variant failed the numerical checks.'}

[Interactive dashboard](dashboard.html) · [Matched decision](decision.json)

The candidate used {', '.join(r['flags'])}. Pooled throughput reached **{new/baseline:.3f}× stock** and changed by **{new/prev-1:+.2%}** against Metal 10. The 2.5× threshold for this run was {baseline*2.5:,.0f} positions/s. Reaching it would require a further {2.5*baseline/new-1:.1%} throughput increase, equivalent to saving {500000/new-500000/(baseline*2.5):.1f} ms per batch of 500. Peak allocated memory changed by {alloc['Metal 12']-alloc['Metal 10']:+.1f} MiB against Metal 10.

| Backend | First pos/s | Last pos/s | Pooled pos/s | Speedup | Peak MiB | Max loss gap | Max gradient error |
|---|---:|---:|---:|---:|---:|---:|---:|
""" + '\n'.join(lines)
    text+='\n\n## Run order\n\n'
    for name,row in summary.items():
        text+=f"* {name} averaged {row['rate']:,.0f} positions/s.\n"
    text+='\n## Legal move agreement\n\n| Comparison | Changes / 8000 | Changes with margin > 0.1 | Mean total variation |\n|---|---:|---:|---:|\n'
    for name,row in r['policy'].items():
        text+=f"| {name} | {row['changed']} | {row['flips_above_01']} | {row['mean_tv']:.6f} |\n"
    text+='\n## Exploratory screens\n\n| Test | Variant | Positions/s | Max loss gap | Max gradient error |\n|---|---|---:|---:|---:|\n'
    for i in (2,3,5):
        for name,row in read(f'summary{i}.json').items():
            text+=f"| {i} | {name} | {row['rate']:,.0f} | {row['loss']:.6f} | {row['gradient']:.3%} |\n"
    text+='\n[GPU profile](PROFILE.md) · [Methods and limitations](METHODS.md) · [First screen](result2.json) · [Second screen](result3.json) · [Third screen](result5.json) · [Final receipt](result6.json)\n'
    Path('REPORT.md').write_text(text)
    print(text[:1120])
if __name__=='__main__':main()
