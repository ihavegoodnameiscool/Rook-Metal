from pathlib import Path
import numpy as np
from functools import lru_cache

@lru_cache(None)
def catalog():
    with np.load(Path(__file__).with_name('routes.npz'),allow_pickle=False) as z:
        line,route=z['line'],z['route']
    if len(line)!=10000000 or not (line[1:]>line[:-1]).all() or route.shape!=(len(line),12) or route.max()>64:
        raise ValueError('Bad route table')
    return line,route

def lookup(lines):
    ids,data=catalog()
    i=np.searchsorted(ids,lines)
    if (i>=len(ids)).any() or not np.array_equal(ids[i],lines):raise ValueError('Missing route label')
    return data[i]
