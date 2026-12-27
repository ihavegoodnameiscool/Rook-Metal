"""Share a bounded fraction of the existing ordering penalty among plausible mistakes."""
import torch
from torch.nn.functional import softplus
def distribute(difference,approved,worst,gap,depth,v,pieces,quiet):
    primary=softplus(worst+.50)
    # Only move weight on close, non-saturated decisions. Keep the same maximum dose.
    mask=quiet & (v>=.25) & (v<=.85) & (pieces>12) & (approved.sum(1)>1)
    with torch.no_grad():
        # Highest-scoring alternatives compete for a fixed pool. Confidence is bounded.
        near=approved & (difference>=worst[:,None]-1.5)
        reliability=(gap.float()/120).clamp(.5,1.)*(depth.float()/28).clamp(.7,1.)
        weights=(difference-worst[:,None]).clamp(-20,0).exp()*near*reliability
        weights=weights/weights.sum(1,keepdim=True).clamp_min(.001)
    shared=(weights*softplus(difference.masked_fill(~near,-1e4)+.50)).sum(1)
    return torch.where(mask,.8*primary+.2*shared,primary)
