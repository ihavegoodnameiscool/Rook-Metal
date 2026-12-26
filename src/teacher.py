"""Offline teacher signals. Does not form part of the inference model."""
import torch

def agreement(policy,ids,move,panels,history,mate,active,unique):
    # A single reported move does not imply all alternatives were refuted.
    # Admit only legal alternatives from a panel sharing that same winner.
    depth,number,votes,next_depth,runner,same,promo=history.long().unbind(1)
    single=(move[:,1]==0)&active[:,0]&unique[:,0]&(mate[:,0]==0)&(promo==0)
    rival,gap,wp,at=panels.long().unbind(2)
    support=(ids[:,:,None]==rival[:,None])&(ids[:,:,None]>=0)
    eligible=(rival>0)&(rival!=move[:,:1])&(gap>=0)&(gap<=30)&(wp>=0)&(wp<=5)
    eligible=eligible&(at>=16)&(at*3>=2*depth[:,None])&single[:,None]
    closeness=(-gap.float().clamp_min(0)/30-wp.float().clamp_min(0)/5).exp()
    alt=(support*(closeness*eligible)[:,None]).sum(-1)
    total=alt.sum(1,keepdim=True)
    shift=.16*total.clamp_max(1)
    out=policy*(1-shift)+shift*alt/total.clamp_min(1e-7)
    # Lower confidence only on real dissent. Missing panels are neutral.
    # Even a reversal gets at least 75% of ordinary policy weight.
    dissent=((number-votes)/number.clamp_min(1))*(number>0)
    weight=1-.25*dissent
    decisive=(move[:,1]>0)&(policy.amax(1)>.95)&(same==1)&active[:,0]&unique[:,0]
    weight=weight+.18*decisive
    return out,weight

def contrast_loss(score,ids,columns,legal,delta,ref,paid,seen):
    # Separate good sacrifices from bad offers. A cost on its own never
    # gives a move a bonus. Compare only against annotated, inferior moves.
    first=score.gather(1,ref)
    other=score.gather(1,columns)
    src=ids.gather(1,ref)//64
    rivals=ids.gather(1,columns)//64
    verified=legal&(delta>=.05)&(seen[:,:1]>=4)&(seen[:,1:]>=4)
    w=((delta-.025)/.10).clamp(0,1)*verified
    invest=paid[:,:1]&~paid[:,1:]
    avoid=~paid[:,:1]&paid[:,1:]
    # Use a fixed per-root denominator so a rare label in one microbatch
    # cannot acquire the whole microbatch's gradient.
    loss=torch.nn.functional.softplus(.7+other-first)*w
    def strongest(mask):
        return (loss*mask).amax(1)
    within=strongest(src==rivals)
    between=strongest(src!=rivals)
    # Estimated panel weight before legality checks is .01728 vs .07023.
    # Round the ratio to four. No dependence on benchmark outcomes.
    return (4.*strongest(invest)+strongest(avoid)+.24*(within+between)).mean()
