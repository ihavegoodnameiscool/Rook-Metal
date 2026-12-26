from dataset import open_data,plan,verify_order
from sovereign import build
from candidate import batch_loss
from fast import pipeline
def inputs(arm,seed=0,skip=0,device='cpu'):
    if arm not in plan()['arms']:raise ValueError(arm)
    batches,_=open_data(10000000,seed)
    return pipeline(batches(skip),device=device)
