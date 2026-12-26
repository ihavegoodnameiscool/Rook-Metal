"""Offline labels only. Read the original annotations, never run a chess engine."""
from pathlib import Path
import json,sys,io,hashlib,zstandard,numpy as np
from board import encode_fen,uci_to_idx,pv_wp_white
from prep import CASTLE_KING_TAKES_ROOK
price=(0,)+(1,3,3,5,9,0)*2
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def trace(b,moves,flip):
    # Track identities on the recorded line to account for captures, including
    # promoted pieces. This is accounting on a fixed annotation, no branching.
    danger=actor=landing=64
    touched={};balance=0;net=[];victims=[];accepted=0
    for j,m in enumerate(moves[:7]):
        i=uci_to_idx(m,flip)
        s,t=divmod(i,64)
        p,origin=touched.get(s,(b[s],s))
        if not p or (p>6)!=bool(j%2):raise ValueError('side')
        piece=(p-1)%6+1
        if piece==6 and m[:4] in CASTLE_KING_TAKES_ROOK:
            t=uci_to_idx(CASTLE_KING_TAKES_ROOK[m[:4]],flip)%64
        if piece==6 and abs(t-s)==2:
            if s not in (4,60) or t//8!=s//8:raise ValueError("castle") 
            rook=s+3 if t>s else s-4
            touched[(s+t)//2]=touched.get(rook,(b[rook],rook))
            touched[rook]=(0,64)
        victim,old=touched.get(t,(b[t],t))
        if piece==1 and not victim and s%8!=t%8:
            square=(s//8)*8+t%8
            victim,old=touched.get(square,(b[square],square))
            if victim not in (1,7):raise ValueError('ep')
            touched[square]=(0,64)
        if j==2:actor,landing=origin,t
        sign=(-1 if j%2 else 1)
        if victim:
            if (victim>6)==(p>6) or victim in (6,12):raise ValueError('victim')
            balance+=sign*price[victim]
            if j%2 and danger==64:danger=old
            if j==1:accepted=int(old==root)
            if j>=2 and j%2==0:victims.append(old)
        if len(m)==5:
            p=' pnbrq'.index(m[4])+6*(j%2)
            balance+=sign*(price[p]-1)
        if j==0:root=origin
        touched[s]=(0,64);touched[t]=(p,origin)
        net.append(balance)
    return [len(net),accepted,*net,*([0]*(7-len(net))),victims[0] if victims else 64], [danger,actor,landing]

def move_id(s,flip,b):
    if s in CASTLE_KING_TAKES_ROOK and b[uci_to_idx(s,flip)//64]==6:s=CASTLE_KING_TAKES_ROOK[s]
    return uci_to_idx(s,flip)
def strength(pv,flip):
    sign=-1 if flip else 1
    if 'mate' in pv:
        m=sign*pv['mate']
        return (1 if m>0 else -1)*(3150-min(abs(m),100)*10)
    return max(-2000,min(2000,sign*pv['cp']))
def gaps(records,root,b,flip):
    # Use a common winner as the anchor. Never subtract evaluations from
    # different depths. First occurrence of a move uses its deepest panel.
    found={}
    for ev in sorted(records,key=lambda e:(e['depth'],len(e['pvs'])),reverse=True):
        depth=ev['depth']
        if depth<12:continue
        pvs=ev['pvs']
        if not pvs or not pvs[0].get('line'):continue
        first=pvs[0]['line'].split(' ',1)[0]
        if first!=root or (len(first)>4 and first[-1]!='q'):continue
        top=strength(pvs[0],flip);win=pv_wp_white(pvs[0]);main=move_id(root,flip,b)
        for alt in pvs[1:]:
            if not alt.get('line'):continue
            u=alt['line'].split(' ',1)[0]
            if len(u)>4 and u[-1]!='q':continue
            i=move_id(u,flip,b)
            if not 0<i<4096 or i==main or i in found:continue
            gap=top-strength(alt,flip)
            wd=(win-pv_wp_white(alt))*(-1 if flip else 1)
            if gap<0 or wd<-.0001:continue
            found[i]=[i,gap,round(1000*max(0,wd)),min(depth,512)]
            if len(found)==10:return list(found.values())
    return list(found.values())
def main():
    data=Path('../RookDesk/data/train_000.npz')
    raw=Path('../../work/million.zst')
    meta=json.loads(Path('source/targets.json').read_text())
    assert digest(raw)==meta['sha256Source'] and digest(data)==meta['train']
    assert digest('source/targets.npz')==meta['targets']
    with np.load(data) as z:
        boards,aux,idx,wp,v=(z[k] for k in ('boards','aux','pol_idx','pol_p','value'))
    old=np.load('source/targets.npz')['labels']
    keys={bytes(k):j for j,k in enumerate(np.column_stack((boards,aux)))}
    n=len(keys);assert n==1000000
    panels=np.zeros((n,10,4),np.int16)
    extra=np.full((n,5,3),64,np.uint8)
    count=0
    with raw.open('rb') as f,zstandard.ZstdDecompressor(max_window_size=2**28).stream_reader(f) as r:
        for line in io.BufferedReader(r):
            d=json.loads(line)
            if not d['evals']:continue
            b,c,e,flip=encode_fen(d['fen'])
            key=bytes(b)+bytes([c,e]);j=keys.get(key)
            if j is None:continue
            best=max(d['evals'],key=lambda ev:(ev['depth'],len(ev['pvs'])))
            pvs=[p for p in best['pvs'][:5] if p.get('line')]
            lines=[p['line'].split() for p in pvs]
            codes=b.tolist()
            ids=[move_id(seq[0],flip,codes) for seq in lines]
            if not ids or ids+[65535]*(5-len(ids))!=idx[j].tolist():continue
            prob=np.array([1-pv_wp_white(p) if flip else pv_wp_white(p) for p in pvs])
            w=np.exp((prob-prob.max())/.02)
            if np.float16(prob[0])!=v[j] or not np.array_equal((w/w.sum()).astype(np.float16),wp[j,:len(ids)]):continue
            del keys[key]
            for k,seq in enumerate(lines):
                if old[j,k,0]==0:continue
                history,roles=trace(codes,seq,flip)
                if old[j,k,:10].tolist()!=history:raise ValueError((j,k))
                extra[j,k]=roles
            alts=gaps(d['evals'],lines[0][0],codes,flip)
            if alts:panels[j,:len(alts)]=alts
            count+=1
            if count%200000==0:print(count,flush=True)
            if not keys:break
    assert count==1000000 and not keys
    out=Path('source/contrast.npz')
    np.savez_compressed(out,panels=panels,roles=extra)
    ids=panels[:,:,0];ok=ids>0
    present=(ids[:,:,None]==idx[:,None,:]).any(2)
    details=dict(roots=n,source=meta['sha256Source'],train=meta['train'],targets=meta['targets'],sha256=digest(out),
        annotatedAlternatives=int(ok.sum()),additional=int((ok&~present).sum()),rowsWithComparison=int(ok.any(1).sum()),
        rowsWithNewComparison=int((ok&~present).any(1).sum()),formerlySingle=int(((idx[:,1]==65535)&ok.any(1)).sum()),
        highCost=int((panels[:,:,2]>=100).sum()),ownVictim=int((extra[:,:,0]<64).sum()),followUp=int((extra[:,:,1]<64).sum()))
    Path('source/contrast.json').write_text(json.dumps(details,indent=2))
    print(details)
if __name__=='__main__':main()
