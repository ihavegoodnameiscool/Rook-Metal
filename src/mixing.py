"""Each group spans 12 disjoint 15M source strata. No padding or repeats."""
import numpy as np
def blocks(count,seed):
    if count!=3600 or type(seed)!=int or seed!=0:raise ValueError('Require 3,600 shards and seed 0')
    rng=np.random.default_rng([100,seed])
    return np.stack([300*i+rng.permutation(300) for i in range(12)],1)
