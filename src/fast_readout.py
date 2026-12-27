from accord_base import Net,describe,pick,confidence,torch,F
def forward(self,b,a,info,training_parts,mod,mode,context=None):
    if info is None:info=describe(b,a,b.device)
    ids,x,bits=info
    import fast_board
    fn=fast_board.forward if mode not in ('shared','decode') else Net.forward
    dense,value,z,traces=context if context is not None else fn(self,b,a,tokens=True,actions=ids)
    index=ids.clamp_min(0)
    valid=ids>=0
    n,m=ids.shape
    orig,dest=self.from_to(z).chunk(2,-1)
    anchor=pick(orig,index//64)+pick(dest,index%64)
    from tuned import decode,relation,compare
    import packed
    if getattr(mod,'ledger12',False):
        import move12
        assert mod.planes and mod.incident and mod.roles and mod.affinity12 and self.mode=='full'
        mask,links=None,bits
    else:
        mask,links=packed.mask(mod,bits) if getattr(mod,'planes',False) else decode(mod,bits)
    if self.mode=='no_ledger':
        x=x.clone();x[:,:,352:]=0
        links=links*0
    role=self.role(z).tanh()
    if getattr(mod,'ledger12',False):
        import move12
        import ledger12
        total,squares=ledger12.Moments.apply(bits,role.bfloat16(),role.square().bfloat16(),mod)
        total,squares=total.float(),squares.float()
    else:
        total=(mask.flatten(1,2)@role).reshape(n,m,24,12).float()
        squares=(mask[:,:,0:5:4].flatten(1,2)@role.square()).reshape(n,m,2,12).float()
    pairs=(total[:,:,0:5:4].square()-squares)*.5
    events=torch.cat([total[:,:,:8].flatten(2),pairs.flatten(2)],-1)
    if getattr(mod,'combine',False) or 'wide' in mode:
        witness=F.linear(torch.cat([events,total[:,:,8:].flatten(2)],-1).asinh(),
                         torch.cat([self.relations.weight,self.duties.weight,self.changes.weight],1))
        board=F.linear(packed.facts(mod,x) if getattr(mod,"lut_enabled",False) else x.float().asinh(),
                       torch.cat([self.facts.weight,self.extra.weight,self.control.weight,self.ledger.weight],1))
    else:
        witness=self.relations(events.asinh())+self.duties(total[:,:,8:16].flatten(2).asinh())
        witness=witness+self.changes(total[:,:,16:].flatten(2).asinh())
        facts=packed.facts(mod,x) if getattr(mod,"lut_enabled",False) else x.float().asinh()
        board=self.facts(facts[:,:,:128])+self.extra(facts[:,:,128:224])+self.control(facts[:,:,224:352])
        board=board+self.ledger(facts[:,:,352:])
    h=F.silu(anchor+board+witness*(1+self.gate(anchor).tanh()))
    if getattr(mod,'vote12',False):
        import move12
        h=h+F.silu(self.fusion(move12.Vote.apply(h,self.vote(self.norm_edge(h)),valid,mod)))
    else:
        vote=self.vote(self.norm_edge(h)).float().masked_fill(~valid[...,None],-1e4).softmax(1)
        center=(vote*h).sum(1,keepdim=True)
        h=h+F.silu(self.fusion(torch.cat([h,h-center],-1)))
    if getattr(mod,'affinity12',False):
        import move12
        import affinity
        shared=affinity.Bias.apply(bits,index,valid,self.affinity,mod)
    else:
        shared=relation(self,index,valid,mask) if mode!='decode' else None
    h=h+(compare(self,h,valid,shared) if shared is not None else self.compare(h,index,valid,mask))
    state=self.combine(h)
    import moves
    if getattr(mod,'roles',False):
        roles,pooled,message,alpha=moves.assign(self,b,state,z,mask,valid,mod,bits)
    else:roles,pooled,message=self.assign(b,state,z,mask,valid)
    outcomes=self.outcomes(torch.cat([state,pooled],-1)).float()
    update=self.feedback(torch.cat([state,pooled,self.echo(message),outcomes.tanh()],-1))
    args=b,z,state,index,links,valid,roles
    signal,events,trace,now,later=moves.continuity(self,*args,alpha,mod) if getattr(mod,'roles',False) else self.continuity(*args)
    refined=state+update
    peers=compare(self,refined,valid,shared) if shared is not None else self.compare(refined,index,valid,mask)
    evidence=self.contrast_norm(refined+F.silu(self.integration(torch.cat([refined,peers],-1))))
    horizon=self.horizon(evidence).float()
    evidence=evidence+self.prospect(torch.cat([evidence,horizon.tanh()],-1))
    raw=self.cost(evidence).float()
    cost=torch.cat([raw[:,:,:1],raw[:,:,:1]-F.softplus(raw[:,:,1:]).cumsum(-1)],-1)
    risk=(cost.sigmoid()*self.levels).sum(-1)
    score=(self.readout(h)+self.final(evidence)).float().squeeze(-1)
    # The unadjusted policy must solve the task on its own. The
    # learned amendment is signed and bounded in FINAL logit units.
    score=score-1.5*self.penalty_scale.sigmoid()*risk
    proposal=12*(score/12).tanh()
    adjustment=self.adjust(torch.cat([signal,events.tanh(),cost.sigmoid()],-1)).float().squeeze(-1)
    adjustment=1.5*(adjustment/1.5).tanh()
    if self.mode=='no_adjustment':adjustment=adjustment*0
    slope=self.direction(b,index,valid)
    drift=.50*confidence(value)[:,None]*slope
    if self.mode=='no_direction':drift=drift*0
    corr=proposal+adjustment+drift
    change,predictions=self.compass(z,evidence,signal,index,valid,dense.gather(1,index)+corr)
    branch=None
    if hasattr(self,'atlas'):
        delta22,branch=self.atlas(z,b,index,valid,evidence,signal,value,roles,cost)
        change=change+delta22
    corr=corr+change
    bridge=None
    if hasattr(self,'counterplay'):
        with torch.autocast(z.device.type,enabled=False):
            bias,bridge=self.counterplay(z.float(),b,evidence.float(),trace.float(),value.float(),valid)
        corr=corr+bias
    delta=dense.new_zeros(n,4096)
    delta.scatter_add_(1,index,corr*valid)
    logits=dense+delta
    if training_parts:
        parts=(logits,value,dense,outcomes,roles,cost,horizon,trace,events,
                self.signature(now).float(),self.signature(later).float(),adjustment,drift,slope,change,predictions)
        if bridge is not None:return (*parts,branch,traces,bridge)
        return parts if branch is None else (*parts,branch,traces)
    return logits,value

