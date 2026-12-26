"""Sparse relation tensor from the current board and its geometry, without a move simulator."""
from pathlib import Path
import ctypes as c,sys,numpy as np
lib=c.CDLL(str(Path(__file__).resolve().with_name('aegis_native.dll' if sys.platform=='win32' else 'aegis_native.so')))
lib.setup.restype=None
lib.setup()
lib.aegis.argtypes=[c.c_int,c.c_void_p,c.c_void_p,c.c_int,c.c_void_p,c.c_void_p,c.c_void_p]
lib.aegis.restype=c.c_int

def encode(b,a,limit=96):
    b=np.ascontiguousarray(b,dtype=np.uint8)
    a=np.ascontiguousarray(a,dtype=np.uint8)
    n=len(b)
    if b.shape!=(n,64) or a.shape!=(n,2) or not 0<n<=4096 or not 1<=limit<=4096:
        raise ValueError('bad shape')
    idx=np.full((n,limit),-1,np.int16)
    x=np.zeros((n,limit,480),np.int8)
    tags=np.zeros((n,limit,448),np.uint8)
    width=lib.aegis(n,b.ctypes.data,a.ctypes.data,limit,idx.ctypes.data,x.ctypes.data,tags.ctypes.data)
    if width>limit:return encode(b,a,width)
    return tuple(v[:,:max(1,width)].copy() for v in (idx,x,tags))
