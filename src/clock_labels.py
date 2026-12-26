"""Offline annotations. Track identities in the EXISTING teacher lines on the 1M roots."""
from pressure_labels import choose
from extract import *
def clock(b,pv,flip):
    line=pv['line'].split()
    mate=(-1 if flip else 1)*pv.get('mate',0)
    end=2*abs(mate)-int(mate>0)
    path=line[:min(7,end) if mate else 7]
    gain=0;values=[];places={};reset=back=0;last={}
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
        if not reset and (kind==1 or victim):reset=j+1
        if not reset and last.get(i)==t and not back:back=j+1
        last[i]=s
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
    return [reset,back]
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
    pack=np.zeros((len(keys),11,2),np.uint8)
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
                pack[j,k]=clock(codes,pv,flip)
            count+=1
            if count%200000==0:print(count,flush=True)
            if not keys:break
    assert count==1000000 and not keys
    path=Path('source/clock.npz')
    seq=np.load('source/continuity.npz')['events']
    n=seq[:,:,4]
    reset,back=pack.transpose(2,0,1)
    assert ((reset<=n)&(back<=n)).all()
    assert not ((back>0)&(reset>0)&(reset<=back)).any()
    assert ((reset==1)==((n>0)&((seq[:,:,5]!=64)|(boards[np.arange(len(boards))[:,None],np.column_stack((idx[:,0],panel[:,:,0]))//64]==1)))).all()
    np.savez_compressed(path,clock=pack)
    stats=dict(roots=count,source=meta['source'],train=meta['train'],pressure=meta['sha256'],continuity=digest('source/continuity.npz'),sha256=digest(path),
        observed=int((n>0).sum()),firstZeroing=np.bincount(reset[n>0]).tolist(),firstReversal=np.bincount(back[n>0]).tolist())
    Path('source/clock.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
if __name__=='__main__':main()
