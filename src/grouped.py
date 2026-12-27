from fixed import constant
from hinge import terms
"""Privileged supervision is confined to this file and offline label preparation."""
import torch
from teacher import agreement,contrast_loss
from torch.nn import functional as F

def gather(values,index):
    if hasattr(values,'pick'):return values.pick(index,0,values.args[2][0].size(-1))
    return values.gather(1,index[...,None].expand(-1,-1,values.size(-1)))

def resolve_mates(soft,mate,valid,unique):
    # A saturated teacher WP can assign equal mass to mates in one and ten.
    # Allocate a fraction of the existing mass WITHIN each mate-sign group.
    # Preserve its total probability, including when nonmate alternatives exist.
    for sign in (1,-1):
        members=(mate*sign>0)&valid&unique
        amount=(soft*members).sum(1,keepdim=True)
        speed=(-sign*2.5*mate.abs().log1p()).masked_fill(~members,-1e4).softmax(1)
        soft=soft+.7*members*(amount*speed-soft)
    return soft

def weighted(loss,w):
    # Preserve the five original 100-row denominators in one larger forward.
    if len(loss)<=100:return (loss*w).sum()/w.sum().clamp_min(1.)
    if len(loss)%100:raise ValueError('Loss requires aligned 100-position groups')
    numerator=(loss*w).reshape(len(loss)//100,-1).sum(1)
    denominator=w.reshape(len(loss)//100,-1).sum(1).clamp_min(1.)
    return (numerator/denominator).mean()

def signature_loss(scores,piece,victim,w):
    # Six actor types and six target types (none or a nonking unit).
    # Targets refer to the ORIGINAL identity, even on promoted lines.
    actor=-scores[:,:,:6].log_softmax(-1).gather(2,(piece-1).clamp(0,5)[...,None]).squeeze(2)
    target=-scores[:,:,6:].log_softmax(-1).gather(2,victim.clamp(0,5)[...,None]).squeeze(2)
    return weighted(actor,w)+weighted(target,w*(1+(victim>0).float()))

def temporal_loss(trace,events,roles,now,later,annotations,sequence,which,weights,index,b):
    a=annotations.long()
    reply,lost,agent,site,promote,debt,sign,seen=a.unbind(-1)
    seq=sequence.long()
    contact,actor,focus,caught,n=seq[:,:,:5].unbind(-1)
    balance=seq[:,:,5:]-64
    live=weights*(seen>0)*(n>0)
    two=live*(n>=2)
    three=live*(n>=3)
    five=live*(n>=5)
    targets=torch.stack([reply,lost,agent,site,contact,caught],-1)
    ptr=trace.pick(which,0,390).view(len(b),-1,6,65) if hasattr(trace,'pick') else trace.gather(1,which[:,:,None,None].expand(-1,-1,6,65))
    nll=-ptr.log_softmax(-1).gather(-1,targets[...,None]).squeeze(-1)
    finish=live*((agent<64).float()+.10*(sign==0).float())
    cost=two*(1+.6*(lost<64))
    out=.05*weighted(nll[:,:,0],cost)+.05*weighted(nll[:,:,1],cost)
    out+=.05*weighted(nll[:,:,2],finish)+.04*weighted(nll[:,:,3],finish)
    out+=.065*weighted(nll[:,:,4],two)+.08*weighted(nll[:,:,5],three*(1+(caught<64)))
    # Reuse the SAME role heads on teacher alternatives. No extra board
    # tokens and no feedback of teacher information to the model.
    follow=roles.pick(which,130,260).view(len(b),-1,2,65) if hasattr(roles,'pick') else roles[:,:,2:].gather(1,which[:,:,None,None].expand(-1,-1,2,65))
    truth=torch.stack([actor,focus],-1)
    ce=-follow.log_softmax(-1).gather(-1,truth[...,None]).squeeze(-1)
    out+=.09*weighted(ce[:,:,0],three)+.08*weighted(ce[:,:,1],three)
    root=index.gather(1,which)
    src,dst=root//64,root%64
    deficit=balance[:,:,1]<=-2
    restore=balance[:,:,2:5:2].amax(-1)>=0
    persistent=balance[:,:,2:5].amax(-1)<=-3
    # Same-site exchanges and changes of initiative are independent.
    y=torch.stack([lost==src,promote==1,sign==1,sign==2,actor==src,
            contact==focus,(reply==caught)&(caught<64),caught<64,deficit,
            deficit&restore,persistent,balance[:,:,2:5].amin(-1)>=2],-1)
    obs=torch.stack([two,two,live,live,three,three,three,three,two,five,five,five],-1)
    scores=gather(events,which)
    error=F.binary_cross_entropy_with_logits(scores,y.float(),reduction='none')
    emph=constant(error,[2,10,3,3,1,2,2,1,2,3,4,3])
    out+=.27*weighted(error,obs*(1+y*emph))
    pieces=F.pad(b.long(),(0,1))
    current=pieces.gather(1,src)
    target=pieces.gather(1,dst)
    ep=(current==1)&(src%8!=dst%8)&(target==0)
    captured=torch.where(ep,1,(target-6).clamp_min(0))
    out+=.026*signature_loss(gather(now,which),current,captured,live)
    out+=.045*signature_loss(gather(later,which),pieces.gather(1,actor),
                            (pieces.gather(1,caught)-6).clamp_min(0),three)
    return out

def supported_targets(p,active):
    # A missing reference must not silently promote an inferior alternative.
    usable=active&active[:,:1]
    kept=p*usable
    return kept/kept.sum(1,keepdim=True).clamp_min(1e-7)

def objective(outputs,ids,move,p,v,labels,extra,panels,pressure,sequence,stamp,features,b,history,metrics=None,pairs=None,arm='atlas',verified=None,*,temporal_scale=None):
    logits,val,base,forecast,attribution,regret,horizon,trace,events,now,later,amend,drift,slope,change14,predictions,branch,traces=outputs
    y=labels.float()
    length,accept=y[:,:,0],y[:,:,1]
    balance=y[:,:,2:9]
    victim=y[:,:,9].long()
    cp,mate=y[:,:,10],y[:,:,11]
    target_logits=None if hasattr(attribution,'pick') else attribution[:,:,0]
    # 65535 becomes zero in the loader. A1-A1 is never a valid action.
    valid=move>0
    same=ids[:,:,None].eq(move[:,None,:]) & valid[:,None,:]
    slot=same.int().argmax(1)
    active=same.any(1)
    # The action vocabulary represents promotions as queens.
    active=active&active[:,:1]&(history[:,6:7]==0)
    # Merge probabilities but discard ambiguous outcome labels for collapsed promotions.
    unique=move[:,:,None].eq(move[:,None,:]).sum(-1)==1
    teach=active&unique&(length>0)
    # The original WP target saturates for winning lines. Mix a bounded
    # alternative distribution using teacher score and signed mate distance.
    precise=(cp/85).masked_fill(~active,-1e4).softmax(1)
    blend=.12+.24*((v-.5).abs()*2).square()
    p=supported_targets(p,active)
    soft=p+blend[:,None]*(precise-p)
    soft=supported_targets(resolve_mates(soft,mate,active,unique),active)
    policy=(same*soft[:,None,:]).sum(-1)
    policy=policy/policy.sum(-1,keepdim=True).clamp_min(1e-7)
    policy,certainty=agreement(policy,ids,move,panels,history,mate,active,unique)
    local=logits.gather(1,ids.clamp_min(0)).masked_fill(ids<0,-1e4)
    support=-(local.log_softmax(-1)*policy).sum(-1)
    full=-(logits.log_softmax(-1).gather(1,ids.clamp_min(0))*policy).sum(-1)
    aux=-(base.log_softmax(-1).gather(1,ids.clamp_min(0))*policy).sum(-1)
    # Supervise 7 material horizons with two binary events each (loss and gain),
    # plus acceptance, short mate, eventual mate, loss by mate, WP and recovery.
    known=length[:,:,None]>=torch.arange(1,8,device=ids.device)
    debt=balance[:,:,1]<0
    recovered=((balance[:,:,2::2]>=0)&known[:,:,2::2]).any(-1)
    targets=torch.cat([(balance<0).float(),(balance>0).float(),
        torch.stack([accept,((mate>0)&(mate<=3)).float(),(mate>0).float(),(mate<0).float(),
                     (cp*.00368208).sigmoid(),recovered.float()],-1)],-1)
    masks=torch.cat([known,known,torch.stack([length>=2,*([length>0]*4),debt&((length>=7)|recovered)],-1)],-1)
    observed=masks&teach[:,:,None]
    event=F.binary_cross_entropy_with_logits(gather(forecast,slot),targets,reduction='none')
    prediction=weighted(event,observed)
    # 'No victim' is known only for a complete window or a recorded forced mate.
    see=teach&((victim!=64)|(length>=7)|((mate!=0)&(length>=2*mate.abs()-(mate>0).float())))
    loss_id=-(attribution.pick(slot,0,65) if target_logits is None else gather(target_logits,slot)).log_softmax(-1).gather(2,victim[...,None]).squeeze(-1)
    identity=weighted(loss_id,see)
    # A truncated teacher line never implies a safe piece. The new
    # temporal loss supervises the two follow-up roles on all panels.
    extra=extra.long()
    complete=(length>=7)|((mate!=0)&(length>=2*mate.abs()-(mate>0).float()))
    casualties=teach&((extra[:,:,0]<64)|complete)
    logp=(attribution.pick(slot,65,130) if target_logits is None else gather(attribution[:,:,1],slot)).log_softmax(-1)
    own_nll=-logp.gather(2,extra[:,:,0,None]).squeeze(-1)
    own_identity=weighted(own_nll,casualties.float())
    # Cumulative time thresholds for annotated wins and losses. "No reported mate"
    # does not mean a forced draw. Depth is a property of the source analysis.
    distance=(mate.abs()[...,None]>constant(mate,[1,2,3,5,10,20])).sum(-1)
    # Model two separate ordinal series, including the longest recorded mates.
    lo=torch.arange(7,device=ids.device)
    flags=torch.cat([(mate>0)[...,None]&(lo>=distance[...,None]),
                     (mate<0)[...,None]&(lo>=distance[...,None])],-1)
    clock_errors=F.binary_cross_entropy_with_logits(gather(horizon,slot),flags.float(),reduction='none')
    importance=teach.float()*(1+2*(mate!=0).float())
    clock_loss=weighted(clock_errors.mean(-1),importance)
    # The training shard keeps only the deepest panel's first five actions.
    # Extra comparisons use within-depth gaps to the SAME preferred action.
    # No label is constructed for an unobserved alternative.
    panel_id=panels[:,:,0].long()
    present=(panel_id>0)&unique[:,0:1]&active[:,0:1]
    candidates=(ids[:,:,None]==panel_id[:,None,:])&present[:,None,:]
    pos=candidates.int().argmax(1)
    ok=candidates.any(1)
    cp_gap=panels[:,:,1].float()
    wp_gap=panels[:,:,2].float()/1000
    reliability=(panels[:,:,3].float()/25).clamp(.5,1.)
    confidence=reliability*ok
    first=slot[:,:1]
    winner=local.gather(1,first)
    rivals=local.gather(1,pos)
    # A close runner-up should not be labelled a blunder just because it
    # missed first place. Fit the annotated odds only within the known set.
    drop=(.75*wp_gap/.02+.25*cp_gap/85).clamp_max(12.)
    desired=torch.cat([torch.zeros_like(winner),(-drop+reliability.log()).masked_fill(~ok,-1e4)],1).softmax(-1)
    observed=torch.cat([winner,rivals.masked_fill(~ok,-1e4)],1)
    panel_ce=-(desired*observed.log_softmax(-1)).sum(1)
    penalty=confidence*((wp_gap-.025)/.10).clamp(0,1)
    margin=F.softplus(rivals-winner+(.25+wp_gap*4).clamp_max(1.5))
    pair=(margin*penalty).sum(1)/penalty.sum(1).clamp_min(1)
    # Ordinal probabilities of at least 2, 5, 10 and 20 percentage points
    # of win probability lost relative to the leading annotated move.
    bins=wp_gap[...,None]>=constant(wp_gap,[.02,.05,.10,.20])
    which=torch.cat([first,pos],1)
    known_regret=gather(regret,which)
    gold=torch.cat([torch.zeros_like(bins[:,:1]),bins],1).float()
    weights=torch.cat([(unique[:,0:1]&active[:,0:1]).float(),confidence],1)
    ordinal=F.binary_cross_entropy_with_logits(known_regret,gold,reduction='none').mean(-1)
    ordinal=weighted(ordinal,weights)
    signals=temporal_loss(trace,events,attribution,now,later,pressure,sequence,
                          which,weights,ids.clamp_min(0),b)
    if temporal_scale is not None:
        if metrics is not None:
            metrics.update(continuation_raw=signals.detach(),
                           continuation_scale=temporal_scale.detach().clone())
        signals=signals*temporal_scale
        if metrics is not None:
            metrics['continuation_weighted']=signals.detach()
    # Bidirectional contrast. Both taking a real loss to secure a larger
    # payoff and avoiding an expensive offer are possible. A material drop
    # alone supplies no ordering. Require an observed within-panel gap.
    obs=sequence[:,:,4].long()
    paid=(obs>=2)&(sequence[:,:,6]<=62)
    contrast=contrast_loss(local,ids,pos,ok,wp_gap,first,paid,obs)
    # A detached residual target focuses the bounded correction on annotated
    # pairs where the proposal is still too timid, or too sure for a near tie.
    proposal=(local-amend-drift-change14).masked_fill(ids<0,-1e4)
    basegap=(proposal.gather(1,first)-proposal.gather(1,pos)).detach()
    residual=(drop.clamp_max(2.5)-basegap).clamp(-1.1,1.1)
    residual=torch.where((drop>2.5)&(basegap>2.5),torch.zeros_like(drop),residual)
    change=amend.gather(1,first)-amend.gather(1,pos)
    fit=weighted(F.smooth_l1_loss(change,residual,reduction='none'),confidence)
    root=gather(features,first).squeeze(1)
    quiet=(root[:,3]==0)&(root[:,27]==0)
    proof=(~valid|active).all(1)&(cp[:,0]-cp[:,1:].masked_fill(~valid[:,1:],-1e4).amax(1)>=100)&valid[:,1]&unique[:,0]&active[:,0]
    high=teach[:,0]&(v>=.52)&(p[:,0]>=.5)
    # Upweight real boards that already require recovery after an investment.
    # These are existing roots. No teacher intermediate states enter training.
    price=constant(features,[0,1,3,3,5,9,0,-1,-3,-3,-5,-9,0]).long()
    material=price[b.long()].sum(-1)
    improves=(length[:,0]>=5)&(balance[:,0,2:5:2].amax(1)>=2)
    recovery=(material<=-2)&high&((mate[:,0]>0)|improves)
    convert=(material>=3)&(v>=.85)&(mate[:,0]==0)&high
    # Learn the direction of strong quiet technique, without promoting
    # all trades or forcing every choice to increase material.
    src=move[:,0:1]//64
    actor=b.long().gather(1,src).squeeze(1)
    eligible=(high&quiet&(v>=.75)&(material>=1)&(mate[:,0]==0)&(actor>=2)&
              (root[:,29]==0)&(root[:,124]==0)&((ids>=0).sum(1)>1))
    direction=F.softplus(-3*slope.gather(1,first).squeeze(1))
    lesson=weighted(direction,eligible.float())
    investment=paid[:,0]&high
    short=(mate[:,0]>=1)&(mate[:,0]<=5)
    focus=1.+.90*investment+.70*recovery+.45*convert+.40*short
    focus=focus+.38*(proof&(v>=.45))+.42*(quiet&proof)
    # The corpus underrepresents forcing decisions. Increase emphasis
    # only where the teacher indicates separation, including quiet moves.
    contested=(ok&(wp_gap>=.05)).any(1)&(p[:,0]>=.50)&active[:,0]
    focus=(focus+.40*contested+.20*(contested&~quiet))*certainty
    focus=focus.clamp_max(3.5)/1.40
    import regent_loss
    from pivot import maneuvers
    focus=regent_loss.balance(focus,maneuvers(b.long(),ids,features).gather(1,first).squeeze(1),v)
    proof=proof&~((mate>0).sum(1)>1)
    strongest=local.masked_fill(same[:,:,0],-1e4).amax(1)
    rank=F.softplus(strongest-winner.squeeze(1)+.50)*proof
    independent=-(proposal.log_softmax(-1)*policy).sum(-1)
    phase,order,eligible=terms(b,v,history,panels,mate,move,ok,winner,rivals,quiet=quiet)
    main=focus*(.60*support+.25*full+.15*independent+.16*rank)
    primary=(phase*main+.20*aux+order).mean()
    if metrics is not None:
        metrics.update(order_penalty=order.detach().mean(),order_eligible=eligible.mean(),
                       phase_weight=phase.mean(),phase_change=((phase-1)*main.detach()).mean())
    distinctions=.32*panel_ce.mean()+.25*pair.mean()+.55*ordinal
    # Fit the actual size of the disadvantage on teacher-scored alternatives.
    # Weight quiet decisions without removing tactical examples from the policy.
    from lessons import targets
    offer,mask,deadlines,observed14=targets(sequence,stamp,pressure,cp_gap,wp_gap,v)
    predicted=gather(predictions,which)
    observed_offer=F.binary_cross_entropy_with_logits(predicted[:,:,:7],offer.float(),reduction='none')
    insurance=weighted(observed_offer,mask*weights[...,None])
    # Only predict deadlines where the supplied line settles the question.
    # The move selector learns its own use for these features.
    future=F.binary_cross_entropy_with_logits(predicted[:,:,8:],deadlines.float(),reduction='none')
    circumstances=weighted(future,observed14*weights[...,None])
    gap14=(.6*wp_gap/.10+.4*cp_gap/160).clamp(0,1)
    target14=torch.cat([torch.zeros_like(winner),gap14],1)
    calibration=F.binary_cross_entropy_with_logits(predicted[:,:,7],target14,reduction='none')
    positional=weighted(calibration,weights*(1+quiet[:,None].float()))
    # Keep the original policy competent without the new branch.
    core=(local-change14).masked_fill(ids<0,-1e4)
    anchor14=-(core.log_softmax(-1)*policy).sum(-1).mean()
    # Distinguish choosing the wrong piece from misplacing the right one.
    # Marginalize the teacher distribution by original square. Within a
    # piece the relative loss compares only annotated destinations.
    actors=ids.gather(1,which).clamp_min(0)//64
    same_piece=actors[:,:,None]==actors[:,None,:]
    log_prob=observed.log_softmax(1)
    group_mass=log_prob[:,None,:].masked_fill(~same_piece,-1e4).logsumexp(2)
    actor_ce=-(desired*group_mass).sum(1)
    destination_ce=-(desired*(log_prob-group_mass)).sum(1)
    actor_needed=(ok&(actors[:,1:]!=actors[:,:1])).any(1)
    target_needed=(ok&(actors[:,1:]==actors[:,:1])).any(1)
    hierarchy=weighted(actor_ce,actor_needed.float()*(1+quiet.float()))
    hierarchy=hierarchy+weighted(destination_ce,target_needed.float())
    from atlas_loss import objectives
    extra22,route_ce,conversion_risk=objectives(branch,pairs,which,ok,sequence,pressure,ids,local,wp_gap,panels[:,:,3],v,teach[:,0])
    if metrics is not None:
        metrics.update(route_ce=route_ce.detach(),conversion_risk=conversion_risk.detach())
        metrics.update(move_ce=support.detach().mean(),primary=primary.detach(),
            legal_top1=(local.argmax(1)==slot[:,0]).float().mean().detach())
    from joint import loss as joint_loss
    new_loss=joint_loss(traces,which,active[:,0]&unique[:,0],ok,panels[:,:,3],pressure,sequence,policy,metrics)
    from verdict import cost
    extra23=cost(arm,local,ids,policy,verified,ok,panels[:,:,3],cp_gap,wp_gap,winner,rivals,v,quiet,active[:,0]&unique[:,0],metrics,sequence,which)
    return (new_loss+extra23+extra22+.09*hierarchy+.08*circumstances+.10*insurance+.18*positional+.07*anchor14+primary+signals+.055*lesson+.36*contrast+.08*fit+.32*clock_loss+distinctions+
            .10*identity+.10*own_identity+.45*prediction+.50*F.binary_cross_entropy_with_logits(val,v))
