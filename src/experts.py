"""Board-local expert choice for two shared feed-forward layers.
The existing 192 SwiGLU channels are partitioned, never duplicated.
The dense and sparse paths share the very same routing weights.
"""
import torch
from torch.nn import functional as F

def attach(block, sparse):
    block.select=torch.nn.Linear(96,4,bias=False)
    block.capacity=32 if sparse else 64

def routed(block,z):
    # All 64 squares receive 96 channels. Each of four experts picks its
    # own 32 squares per board. Boards cannot consume each other's capacity.
    n=len(z);size=block.capacity
    up=block.up.weight.reshape(2,192,96)
    down=block.down.weight
    a,b=F.linear(z,up[:,:96].reshape(192,96)).chunk(2,-1)
    shared=F.linear(F.silu(a)*b,down[:,:96])
    with torch.autocast(z.device.type,enabled=False):
        scores=block.select(z.float()).transpose(1,2)
        values,ids=scores.topk(size,dim=2,sorted=False)
        weight=2.*values.sigmoid()
    loc=ids.reshape(n,4*size,1).expand(-1,-1,96)
    tokens=z.gather(1,loc).reshape(n,4,size,96)
    bank=up[:,96:].reshape(2,4,24,96).permute(1,0,2,3).reshape(4,48,96)
    g,u=(tokens@bank.mT).chunk(2,-1)
    result=(F.silu(g)*u)@down[:,96:].reshape(96,4,24).permute(1,2,0)
    values=(result.float()*weight[...,None]).reshape(n,-1,96)
    # Accumulate in float. A square may be selected by multiple experts.
    return shared.float().scatter_add(1,loc,values)
