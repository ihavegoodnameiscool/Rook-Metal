"""Opt-in Counterplay loss additions. Training side only. No board evaluation or search."""
from pathlib import Path
import hashlib,json
import numpy as np
import torch
from torch.nn import functional as F
from counter_loss import slots,joint_nll,bridge_loss
from grouped import objective

class Supplement:
    def __init__(self,directory,shard_index):
        directory=Path(directory)
        metadata=json.loads((directory/'supplement.json').read_text())
        file=directory/'supplement.npz'
        for path,key in [(Path(shard_index),'pin'),(file,'sha')]:
            if hashlib.sha256(path.read_bytes()).hexdigest()!=metadata[key]:
                raise ValueError('Supplement provenance mismatch')
        with np.load(file,allow_pickle=False) as z:
            self.keys,self.data=z['line'],z['labels']
        x=self.data
        if (len(self.keys)!=metadata['roots'] or not len(x) or x.shape!=(len(self.keys),5)
            or not (self.keys[1:]>self.keys[:-1]).all() or not (x[:,0]>0).all()
            or (x[:,:3]<0).any() or (x[:,:3]>=4096).any() or (x[:,0:1]==x[:,1:3]).any()
            or (x[:,3:]<0).any() or (x[:,3:]>=64).any() or ((x[:,1]==0)&(x[:,2]==0)).any()):
            raise ValueError('Malformed supplement')
    def lookup(self,lines):
        lines=np.asarray(lines)
        if lines.ndim!=1:raise ValueError('Expected one source ID per position')
        i=np.minimum(self.keys.searchsorted(lines),len(self.keys)-1)
        return np.where((self.keys[i]==lines)[:,None],self.data[i],0).astype('i8')
    def attach(self,rows,ds):
        """Call on a CPU 17-field batch before pinning and device transfer."""
        if len(ds)!=17:raise ValueError('Supplement requires the archive-only base')
        y=torch.from_numpy(self.lookup(rows[-1]))
        if len(y)!=len(ds[0]) or not torch.equal(ds[0],torch.as_tensor(rows[0],dtype=ds[0].dtype)):
            raise ValueError('Source order mismatch')
        if ((y[:,0]!=0)&(ds[2][:,0]!=y[:,0])).any():raise ValueError('Wrong winner')
        return [*ds,y]

def penalties(parts,ds,y):
    ids=ds[5];win=y[:,:1]
    active=(win==ds[2][:,:1])&(win>0)&(ds[14][:,6:7]==0)
    def supported(move):
        s,ok=slots(ids,move)
        old=(move==ds[2]).any(1,keepdim=True)|(move==ds[10][:,:,0]).any(1,keepdim=True)
        return s,ok&active&~old
    rival,legal=supported(y[:,1:2]);col,seen=supported(y[:,2:3])
    logits=parts[0]
    # Bounded derivative. Do not regress a cross-depth score as an exact gap.
    margin=logits.gather(1,win)-logits.gather(1,y[:,1:2])
    from capture_focus import loss as capture_loss
    ranking=capture_loss(ds,y,legal,margin)
    _,_,src,dst,mix=parts[-1]
    reply=.035*(joint_nll(src,dst,mix,col,y[:,3:4],y[:,4:5])*seen).mean()
    return ranking,reply

def incompatible_gap_penalty(parts,d):
    """Isolate the existing Q-gap term where the target exceeds the root anchor.

    Keep the original per-row denominator. Neither the relative ordering labels
    nor the reply targets change. Only used in the distinct guard experiment.
    """
    ids,panels=d[5],d[10]
    win,live=slots(ids,d[2][:,:1])
    rival,seen=slots(ids,panels[:,:,0])
    active=seen&live&(d[14][:,6:7]==0)&(panels[:,:,3]>=18)&(rival!=win)
    y=panels[:,:,2].float()/1000
    skip=active&(y>d[4].float()[:,None]+.001)
    q=parts[-1][0]
    pred=q.gather(1,win).sigmoid()-q.gather(1,rival).sigmoid()
    err=F.smooth_l1_loss(pred,y,beta=.05,reduction="none")
    amount=err*(1+2*y.clamp(0,.20)/.2)*skip
    return .60*(amount.sum(1)/active.sum(1).clamp_min(1)).mean()

class AnnotatedLoss:
    """Pass as a loss callable only for a separate fixed-order experiment."""
    def __init__(self,arm):
        if arm not in ('control','guard','rank','reply','both'):raise ValueError(arm)
        self.arm=arm
    def __call__(self,net,ds,idx,device,cuda,metrics=None):
        if len(ds)!=18 or ds[17].shape[1]!=5:raise ValueError('Expected a five-column supplement')
        d=[x[idx] for x in ds]
        b,a,t,p,v,ids,ft,bits,labels,roles,panel,ident,seq,clock,stats,pairs,legacy,y=d
        with torch.autocast(device,dtype=torch.bfloat16,enabled=cuda):
            parts=net(b,a,d[5:8],training_parts=True)
        if len(parts)!=19:raise ValueError('Requires Counterplay')
        loss=objective(parts[:18],ids,t,p,v,labels,roles,panel,ident,seq,clock,ft,b,stats,metrics,pairs,'atlas',legacy)
        loss=loss+bridge_loss(parts,ids,t,v,panel,ident,seq,stats,filter_gaps=False)
        if self.arm=='control':return loss
        if self.arm=='guard':return loss-incompatible_gap_penalty(parts,d)
        rank,reply=penalties(parts,d,y)
        if self.arm in ('rank','both'):loss=loss+rank
        if self.arm in ('reply','both'):loss=loss+reply
        if metrics is not None:
            metrics.update(rank_probe=rank.detach(),reply_probe=reply.detach(),
                rank_fraction=(y[:,1]>0).float().mean(),reply_fraction=(y[:,2]>0).float().mean())
        return loss
