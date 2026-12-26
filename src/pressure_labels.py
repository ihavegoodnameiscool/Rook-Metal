"""Derive piece identities from stored lines on the same roots used by V10."""
from extract import *
def record(b,pv,flip):
    seq=pv['line'].split()
    mate=(-1 if flip else 1)*pv.get('mate',0)
    end=2*abs(mate)-int(mate>0)
    valid_finish=mate!=0 and 1<=end<=min(11,len(seq))
    # Original identity of opposing actor and any friendly casualty at ply 2.
    # Also record the eventual mating agent and its terminal square if observed.
    own=foe=finisher=site=64
    promo=0;gain=0;net=[];places={}
    for j,m in enumerate(seq[:end if valid_finish else 7]):
        s,t=divmod(uci_to_idx(m,flip),64)
        p,i=places.get(s,(b[s],s))
        if not p or (p>6)!=bool(j%2):raise ValueError('side')
        kind=(p-1)%6+1
        if kind==6 and m[:4] in CASTLE_KING_TAKES_ROOK:t=uci_to_idx(CASTLE_KING_TAKES_ROOK[m[:4]],flip)%64
        if kind==6 and abs(t-s)==2:
            if s not in (4,60) or t//8!=s//8:raise ValueError('castle')
            rook=s+3 if t>s else s-4
            places[(s+t)//2]=places.get(rook,(b[rook],rook));places[rook]=(0,64)
        h=t
        victim,old=places.get(h,(b[h],h))
        if kind==1 and not victim and t%8!=s%8:
            h=s//8*8+t%8
            victim,old=places.get(h,(b[h],h))
            if victim not in (1,7):raise ValueError('ep')
            places[h]=(0,64)
        if victim and ((victim>6)==(p>6) or victim in (6,12)):raise ValueError('capture')
        if j==1:
            foe=i
            if victim:own=old
            promo=int(len(m)==5)
        if valid_finish and j+1==end:
            finisher,site=i,t
        sign=(-1 if j%2 else 1)
        gain+=sign*price[victim]
        if len(m)==5:
            p=' pnbrq'.index(m[4])+6*(j%2)
            gain+=sign*(price[p]-1)
        places[s]=(0,64);places[t]=(p,i);net.append(gain)
    n=min(7,len(net))
    if n<2 and not valid_finish:raise ValueError('short')
    debt=int(n>=2 and net[1]<=-2)
    recovery=any(x>=0 for x in net[2:7:2])
    # 0 unknown, 1 no deficit, 2 recovered, 3 persistent, 4 compensated by mate.
    category=1 if not debt else 4 if mate>0 else 2 if recovery else 3 if n==7 or valid_finish else 0
    return (foe,own,finisher,site,promo,category,1 if mate>0 else 2 if mate<0 else 0,n)
def choose(d,idx,wp,v,codes,flip,panel):
    ranked=sorted(d['evals'],key=lambda ev:(ev['depth'],len(ev['pvs'])),reverse=True)
    pvs=[p for p in ranked[0]['pvs'][:5] if p.get('line')]
    ids=[move_id(p['line'].split()[0],flip,codes) for p in pvs]
    if not ids or ids+[65535]*(5-len(ids))!=idx.tolist():return None
    prob=np.array([1-pv_wp_white(p) if flip else pv_wp_white(p) for p in pvs])
    w=np.exp((prob-prob.max())/.02)
    if np.float16(prob[0])!=v or not np.array_equal((w/w.sum()).astype(np.float16),wp[:len(ids)]):return None
    root=pvs[0]['line'].split()[0]
    selected={int(x[0]):(k+1,int(x[3]),int(x[1]),int(x[2])) for k,x in enumerate(panel) if x[0]}
    out={0:pvs[0]}
    for ev in ranked:
        if not selected:break
        a=ev['pvs']
        if not a or not a[0].get('line') or a[0]['line'].split()[0]!=root:continue
        for alt in a[1:]:
            if not alt.get('line'):continue
            u=alt['line'].split()[0]
            if len(u)>4 and u[-1]!='q':continue
            i=move_id(u,flip,codes)
            if i not in selected:continue
            k,dep,cp,loss=selected[i]
            if min(ev['depth'],512)!=dep or strength(a[0],flip)-strength(alt,flip)!=cp:continue
            wd=(pv_wp_white(a[0])-pv_wp_white(alt))*(-1 if flip else 1)
            if wd<-.0001 or round(max(0,wd)*1000)!=loss:continue
            out[k]=alt;del selected[i]
    if selected:raise ValueError('wrong comparison')
    if len(root)>4 and root[-1]!='q' or ids.count(ids[0])!=1:out.pop(0)
    return out
def main():
    raw=Path('../../work/million.zst')
    data=Path('../RookDesk/data/train_000.npz')
    meta=json.loads(Path('source/contrast.json').read_text())
    assert digest(raw)==meta['source'] and digest(data)==meta['train']
    assert digest('source/contrast.npz')==meta['sha256']
    with np.load(data) as z:boards,aux,idx,wp,v=(z[k] for k in ('boards','aux','pol_idx','pol_p','value'))
    panel=np.load('source/contrast.npz')['panels']
    keys={bytes(k):j for j,k in enumerate(np.column_stack((boards,aux)))}
    assert len(keys)==1000000
    pack=np.zeros((len(keys),11,8),np.uint8);pack[:,:,:4]=64
    bad=count=0
    with raw.open('rb') as f,zstandard.ZstdDecompressor(max_window_size=2**28).stream_reader(f) as r:
        for line in io.BufferedReader(r):
            d=json.loads(line)
            if not d['evals']:continue
            b,c,e,flip=encode_fen(d['fen'])
            key=bytes(b)+bytes([c,e]);j=keys.get(key)
            if j is None:continue
            codes=b.tolist()
            chosen=choose(d,idx[j],wp[j],v[j],codes,flip,panel[j])
            if chosen is None:continue
            del keys[key]
            for k,pv in chosen.items():
                try:pack[j,k]=record(codes,pv,flip)
                except ValueError:bad+=1
            count+=1
            if count%200000==0:print(count,flush=True)
            if not keys:break
    assert count==1000000 and not keys
    path=Path('source/pressure.npz');np.savez_compressed(path,identity=pack)
    move=np.column_stack((idx[:,0],panel[:,:,0]))
    actor,victim,finisher,site,promo,debt,sign,length=pack.transpose(2,0,1)
    stats=dict(roots=count,source=meta['source'],train=meta['train'],contrast=meta['sha256'],sha256=digest(path),
        usable=int((length>0).sum()),alternatives=int((length[:,1:]>0).sum()),invalidOrTruncated=bad,
        enemyActor=int((actor<64).sum()),immediateCasualty=int((victim<64).sum()),
        otherCasualty=int(((victim<64)&(victim!=move//64)).sum()),enemyPromotion=int(promo.sum()),
        recovered=int((debt==2).sum()),persistent=int((debt==3).sum()),mateWithDeficit=int((debt==4).sum()),
        recordedFinisher=int((finisher<64).sum()),winningFinish=int(((sign==1)&(finisher<64)).sum()))
    Path('source/pressure.json').write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=='__main__':main()
