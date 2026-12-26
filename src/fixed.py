import torch
constants={}
def constant(ref,values):
    key=ref.device,ref.dtype,tuple(values)
    if key not in constants:constants[key]=ref.new_tensor(values)
    return constants[key]
def pad(ds,width):
    extra=width-ds[5].shape[1]
    if extra<0:raise ValueError('wide batch')
    if not extra:return ds
    out=list(ds)
    for i in [5,6,7]:
        x=ds[i]
        out[i]=torch.cat([x,x.new_full((len(x),extra,*x.shape[2:]),-1 if i==5 else 0)],dim=1)
    return out
