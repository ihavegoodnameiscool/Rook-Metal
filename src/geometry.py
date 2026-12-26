import numpy as np, torch
def tables():
    reach=np.zeros((13,64,64),np.float32)
    inner=np.zeros((64,4096),np.float32)
    for i in range(64):
        for j in range(64):
            x,y=j%8-i%8,j//8-i//8
            d=max(abs(x),abs(y))
            if not d:
                continue
            diag=abs(x)==abs(y)
            axis=x*y==0
            if axis or diag:
                for k in range(1,d):
                    inner[i+k*((x+8*y)//d),64*i+j]=1
            for side in (0,1):
                reach[1+6*side:7+6*side,i,j]=[
                    diag and y==1-2*side,abs(x*y)==2,diag,axis,diag or axis,d==1]
    return torch.tensor(reach.reshape(-1,64)),torch.tensor(inner)

REACH,INNER=tables()
