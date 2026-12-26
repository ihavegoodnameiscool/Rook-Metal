"""Rebuild aligned teacher targets from Lichess evaluation records, no engine."""
from extract import *
from pressure_labels import record,choose
from continuity_labels import continuity
from clock_labels import clock
import chess,collections,multiprocessing as mp,math
def blank(n):
 a=dict(boards=np.zeros((n,64),'u1'),aux=np.zeros((n,2),'u1'),pol_idx=np.full((n,5),65535,'u2'),pol_p=np.zeros((n,5),'f2'),value=np.zeros(n,'f2'),labels=np.zeros((n,5,12),'i2'),panels=np.zeros((n,10,4),'i2'),roles=np.full((n,5,3),64,'u1'),identity=np.zeros((n,11,8),'u1'),events=np.full((n,11,12),64,'u1'),clock=np.zeros((n,11,2),'u1'),stats=np.zeros((n,7),'i2'),line=np.zeros(n,'u4'))
 a['labels'][:,:,9]=64;a['identity'][:,:,:4]=64;a['events'][:,:,4]=0
 return a
def emit(d,row):
 ev=sorted(d['evals'],key=lambda r:(r['depth'],len(r['pvs'])),reverse=True)
 if not ev or ev[0]['depth']<18:return 'depth'
 top=ev[0]
 pvs=[p for p in top['pvs'][:5] if p.get('line')]
 if not pvs:return 'missing'
 lines=[p['line'].split() for p in pvs]
 if any(len(m[0])>4 and m[0][-1]!='q' for m in lines):return 'promotion'
 if len(lines[0])<3 and not pvs[0].get('mate'):return 'short'
 b,c,e,flip=encode_fen(d['fen']);codes=b.tolist()
 ids=[move_id(l[0],flip,codes) for l in lines]
 if len(set(ids))<len(ids):return 'alias'
 wp=np.array([1-pv_wp_white(p) if flip else pv_wp_white(p) for p in pvs])
 if wp.max()>wp[0]+.0001:return 'ordering'
 probs=np.exp((wp-wp.max())/.02)
 row['boards'][:]=b;row['aux'][:]=[c,e];row['pol_idx'][:len(ids)]=ids
 row['pol_p'][:len(ids)]=probs/probs.sum();row['value'][...]=wp[0]
 first=lines[0][0]
 others=[r for r in ev[1:] if 12<=r['depth']<top['depth'] and r['pvs'] and r['pvs'][0].get('line')]
 votes=[r['pvs'][0]['line'].split()[0] for r in others]
 row['stats'][:]=[top['depth'],len(votes),votes.count(first),others[0]['depth'] if votes else 0,move_id(votes[0],flip,codes) if votes else 0,int(bool(votes and votes[0]==first)),0]
 sign=-1 if flip else 1
 for k,(pv,line) in enumerate(zip(pvs,lines)):
  history,roles=trace(codes,line,flip)
  mate=sign*pv.get('mate',0)
  cp=max(-2000,min(2000,sign*pv.get('cp',0))) if not mate else (1 if mate>0 else -1)*(3100-min(99,abs(mate))*10)
  row['labels'][k]=[*history,cp,max(-100,min(100,mate))]
  row['roles'][k]=roles
 alts=gaps(ev,first,codes,flip)
 if alts:row['panels'][:len(alts)]=alts
 chosen=choose(d,row['pol_idx'],row['pol_p'],row['value'],codes,flip,row['panels'])
 if not chosen or 0 not in chosen or len(chosen)!=1+len(alts):return 'mismatch'
 for k,pv in chosen.items():
  row['identity'][k]=record(codes,pv,flip)
  row['events'][k]=continuity(codes,pv,flip)
  row['clock'][k]=clock(codes,pv,flip)
 return 'ok'
def verify(a):
 b=a['boards'];ids=a['pol_idx'].astype('i4');p=a['pol_p'].astype('f4');v=a['value'];depth=a['stats']
 mask=ids!=65535
 assert (mask[:,0]).all() and (ids[mask]<4096).all() and (ids[mask]>0).all()
 assert (p[~mask]==0).all() and (p>=0).all() and (abs(p.sum(1)-1)<.001).all()
 assert ((v>=0)&(v<=1)).all() and (depth[:,0]>=18).all() and (depth[:,6]==0).all()
 assert (depth[:,1]>=depth[:,2]).all() and (depth[:,3]<depth[:,0]).all()
 assert (b==6).sum(1).min()==1 and (b==12).sum(1).min()==1
 assert ((b==6).sum(1)==1).all() and ((b==12).sum(1)==1).all()
 i=np.arange(len(ids));move=ids[:,0]
 assert np.all((b[i,move//64]>0)&(b[i,move//64]<=6))
 y=a['labels'];g=a['panels'];events=a['events'].astype('i2');pressure=a['identity']
 assert np.array_equal(y[:,:,0]>0,mask)
 assert np.array_equal(g[:,:,0]>0,events[:,1:,4]>0)
 assert (events[:,0,4]>0).all() and np.array_equal(pressure[:,:,7],events[:,:,4])
 assert np.array_equal(events[:,0,4],y[:,0,0])
 assert np.array_equal(events[:,0,5:]-64,y[:,0,2:9])
 assert np.array_equal(events[:,0,1:3],a['roles'][:,0,1:])
 assert (a['clock']<=events[:,:,4,None]).all()
 assert (g>=0).all() and (g[:,:,0]!=move[:,None]).all()
 assert (g[:,:,2]<=1000).all()
 assert (events[:,:,:4]<=64).all()
 for col,us in [(events[:,:,1],True),(events[:,:,3],False),(pressure[:,:,0],False),(pressure[:,:,1],True)]:
  piece=np.take_along_axis(b,col.clip(max=63),axis=1)
  assert ((col==64)|((piece>0)&(piece<=6) if us else (piece>=7))).all()
