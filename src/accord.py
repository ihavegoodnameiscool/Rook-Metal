"""V16 is a training intervention. Use the unchanged Compass policy network."""
from accord_base import Compass, Tempo, MODES, describe

def build(kind):
    if kind=='accord':return Compass()
    if kind=='tempo':return Tempo()
    raise ValueError(kind)
