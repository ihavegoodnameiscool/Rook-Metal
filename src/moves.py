import torch
class Roles(torch.autograd.Function):
    @staticmethod
    def forward(ctx,score,absent,support,valid,mod):
        n,h,m,w=score.shape
        assert w==64 and absent.shape==(n,h,m) and support.shape==(n,h,64) and valid.shape==(n,m)
        assert score.dtype==absent.dtype==torch.bfloat16 and valid.dtype==support.dtype==torch.bool
        mask=support[:,:,None].expand_as(score).contiguous()
        live=valid[:,None].expand_as(absent).contiguous()
        logits=score.new_empty((n,h,m,65),dtype=torch.float32)
        p=logits.new_empty(score.shape)
        z=p.new_empty(absent.shape)
        mod('chess_role',z.numel(),score.contiguous(),absent.contiguous(),mask,live,logits,p,z)
        ctx.save_for_backward(p,z,mask)
        ctx.mod=mod
        return logits,p
    @staticmethod
    def backward(ctx,dl,dp):
        p,z,mask=ctx.saved_tensors
        assert dl.dtype==dp.dtype==torch.float32
        ds=p.new_empty(p.shape,dtype=torch.bfloat16)
        dn=ds.new_empty(z.shape)
        ctx.mod('chess_role_grad',z.numel(),dl.contiguous(),dp.contiguous(),p,z,mask,ds,dn)
        return ds,dn,None,None,None

def check(mod):
    results=[]
    for h,m in [(4,40),(6,56),(6,128),(4,128)]:
        shape=(8,h,m)
        def sample(s):return torch.randn(s,device='cuda',dtype=torch.bfloat16,requires_grad=True)
        x=sample((*shape,64));z=sample(shape)
        mask=torch.rand((8,h,64),device='cuda')>.6;mask[0]=False
        live=torch.rand((8,m),device='cuda')>.3;live[0]=True
        a,b=Roles.apply(x,z,mask,live,mod)
        u=torch.cat([x.float().masked_fill(~mask[:,:,None],-1e4),z.float()[...,None]],-1)
        v=u.softmax(-1)[...,:64]*live[:,None,:,None]
        assert torch.equal(a,u)
        torch.testing.assert_close(b,v,rtol=2e-6,atol=2e-7)
        delta=(torch.randn_like(a)*.01,torch.randn_like(b))
        got=torch.autograd.grad((a,b),(x,z),delta)
        ref=torch.autograd.grad((u,v),(x,z),delta)
        errors=[((i.float()-j.float()).norm()/j.float().norm()).item() for i,j in zip(got,ref)]
        assert max(errors)<.001,errors
        results.append(errors)
    return results

from tempo import associations,pick
def assign(self,b,state,z,mask,valid,mod,bits):
    n,m=state.shape[:2]
    # Four distributions, computed together. No ordered decoding.
    # Original enemy at risk, original friendly at risk, friendly piece
    # carrying the plan and its focal square. Last slot means absent.
    q=self.questions(state).reshape(n,m,4,16).transpose(1,2)
    key=self.keys(z).reshape(n,64,4,16).transpose(1,2)
    import packed
    prior=packed.prior(bits,self.incident.weight,mod) if getattr(mod,'incident',False) else self.incident(mask.transpose(2,3)).permute(0,3,1,2)
    if getattr(mod,'square12',False):
        import move12
        logits,alpha=move12.Square.apply(q@key.mT,prior,self.absent(state),b,valid,mod)
    else:
        logits=(q@key.mT*.25+prior)
        support=torch.stack([(b>6)&(b<12),(b>0)&(b<6),(b>0)&(b<=6),torch.ones_like(b,dtype=torch.bool)],1)
        logits,alpha=Roles.apply(logits,self.absent(state).transpose(1,2),support,valid,mod)
    pooled=(alpha.flatten(1,2)@self.payload(z)).view(n,4,m,16) if getattr(mod,'flat',False) else alpha@self.payload(z)[:,None]
    # Aggregate competing claims about the SAME original square, then read
    # back the difference from each action's own state. Exclude self exactly.
    # The nonnegative affinity is a dot product of square distributions.
    agreement=(alpha@alpha.mT).float()
    agreement=agreement.masked_fill(torch.eye(m,device=b.device,dtype=torch.bool),0)
    message=agreement@state.reshape(n,m,4,16).transpose(1,2)
    message=message.float()/(1+agreement.sum(-1,keepdim=True))
    return logits.transpose(1,2),pooled.transpose(1,2).reshape(n,m,64),message.transpose(1,2).reshape(n,m,64),alpha


from tempo import associations,pick
def continuity(self,b,z,state,index,links,valid,roles,r,mod):
    n,m=valid.shape
    q=self.trace_query(state).reshape(n,m,6,8).transpose(1,2)
    key=self.trace_key(z).reshape(n,64,6,8).transpose(1,2)
    import packed
    prior=packed.Projection.apply(links,self.trace_prior.weight,mod).transpose(1,2) if getattr(mod,'planes',False) else self.trace_prior(links.transpose(2,3)).permute(0,3,1,2)
    if getattr(mod,'square12',False):
        import move12
        raw,p=move12.Square.apply(q@key.mT,prior,self.null(state),b,valid,mod)
    else:
        raw=(q@key.mT*(8**-.5)+prior)
        any_square=torch.ones_like(b,dtype=torch.bool)
        support=torch.stack([b>6,(b>0)&(b<6),b>0,any_square,any_square,(b>6)&(b<12)],1)
        raw,p=Roles.apply(raw,self.null(state).transpose(1,2),support,valid,mod)

    if self.mode=='no_finish':
        p=torch.cat([p[:,:2],p[:,2:4]*0,p[:,4:]],1)
    import cue
    cues=cue.Cue.apply(r,p,index,b,mod) if hasattr(mod,'widths') else associations(r,p,index,b)
    if self.mode=='no_relation':cues=cues*0
    content=(p.flatten(1,2)@self.payload(z)).view(n,6,m,16) if getattr(mod,'flat',False) else p@self.payload(z)[:,None]
    content=content.transpose(1,2).reshape(n,m,96)
    left,right=self.binding(z).float().chunk(2,-1)
    now=pick(left,index//64)*pick(right,index%64)
    later=(r[:,2]@left)*(r[:,3]@right)
    if self.mode=='no_link':later=later*0
    if self.mode=='no_return':
        # Remove new evidence of the reply square and immediate payoff,
        # while keeping the original Crown representation intact.
        content=torch.cat([content[:,:,:64],content[:,:,64:]*0],-1)
        cues=cues*0;later=later*0
    h=self.context(torch.cat([state,content,cues,now,later],-1))
    return h,self.events(h).float(),raw.transpose(1,2),now,later

