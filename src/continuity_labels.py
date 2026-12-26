"""Offline annotations. Track identities in the EXISTING teacher lines on the 1M roots."""
from pressure_labels import choose
from extract import *
def continuity(b,pv,flip):
    line=pv['line'].split()
    mate=(-1 if flip else 1)*pv.get('mate',0)
    end=2*abs(mate)-int(mate>0)
    path=line[:min(7,end) if mate else 7]
    gain=0;values=[];places={}
    site2=actor3=site3=victim3=64
    for j,m in enumerate(path):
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
        if j==1:site2=t
        if j==2:
            actor3=i;site3=t
            if victim:victim3=old
        sign=(-1 if j%2 else 1)
        gain+=sign*price[victim]
        if len(m)==5:
            p=' pnbrq'.index(m[4])+6*(j%2)
            gain+=sign*(price[p]-1)
        places[s]=(0,64);places[t]=(p,i);values.append(gain)
    n=len(values)
    if not n:raise ValueError('empty')
    # Raw signed material changes encoded with +64. Unknown plies masked by n.
    return [site2,actor3,site3,victim3,n,*[64+v for v in values],*([64]*(7-n))]
def main():
    raw=Path('../../work/million.zst')
    data=Path('../RookDesk/data/train_000.npz')
    meta=json.loads(Path('source/pressure.json').read_text())
    assert digest(raw)==meta['source'] and digest(data)==meta['train']
    assert digest('source/pressure.npz')==meta['sha256'] and digest('source/contrast.npz')==meta['contrast']
    with np.load(data) as z:boards,aux,idx,wp,v=(z[k] for k in ('boards','aux','pol_idx','pol_p','value'))
    panel=np.load('source/contrast.npz')['panels']
    known=np.load('source/pressure.npz')['identity']
    keys={bytes(k):j for j,k in enumerate(np.column_stack((boards,aux)))}
    assert len(keys)==1000000
    pack=np.full((len(keys),11,12),64,np.uint8);pack[:,:,4]=0
    count=0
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
                if not known[j,k,7]:continue
                pack[j,k]=continuity(codes,pv,flip)
            count+=1
            if count%200000==0:print(count,flush=True)
            if not keys:break
    assert count==1000000 and not keys
    path=Path('source/continuity.npz');np.savez_compressed(path,events=pack)
    move=np.column_stack((idx[:,0],panel[:,:,0]))
    s2,actor,s3,victim,n=pack[:,:,:5].transpose(2,0,1)
    valid=n>=3
    drop=(n>=5)&(pack[:,:,7:10].max(-1)<=61)
    take=(victim<64)
    recover=(n>=5)&(pack[:,:,6]<=62)&(pack[:,:,7:10:2].max(-1)>=64)
    stats=dict(roots=count,source=meta['source'],train=meta['train'],contrast=meta['contrast'],pressure=meta['sha256'],sha256=digest(path),
        usable=int((n>0).sum()),follow=int(valid.sum()),followAlternatives=int(valid[:,1:].sum()),
        newActor=int((valid&(actor!=move//64)).sum()),sameSite=int(((s2==s3)&valid).sum()),
        captures=int(take.sum()),differentVictim=int((take&(victim!=known[:,:,0])).sum()),
        sustained=int(drop.sum()),recoveredByFive=int(recover.sum()),fiveObserved=int((n>=5).sum()))
    Path('source/continuity.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
if __name__=='__main__':main()
