"""Opt-in graph runner for the verified Hinge draft shapes."""
import torch,driver,layers,replay,trainer
from contextlib import contextmanager

@contextmanager
def replace(net,fn):
    blocks=list(net.blocks)
    if len(blocks)!=6 or any('forward' in vars(b) or hasattr(b,'select') or
          b.up.weight.shape!=(384,96) or b.qkv.weight.shape!=(288,96) or
          b.n2.eps!=1e-5 or b.qn.eps!=1e-5 or b.kn.eps!=1e-5 for b in blocks):
        raise ValueError('Unexpected block')
    patched=[]
    try:
        for block in blocks:
            block.forward=fn.__get__(block)
            patched.append(block)
        yield
    finally:
        for block in patched:del block.forward

