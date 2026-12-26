from pathlib import Path
import shutil
base=Path(__file__).resolve().parent
def apply(d,edit,i):
    shutil.copyfile(base/'move12.py',d/'move12.py')
    code=(base/'readout.cu').read_text()
    names=[]
    def add(name,args,body):
        nonlocal code
        names.append(name)
        code+=f'\nextern "C" __global__ void {name}(int n,{args})'+'{move12::'+body+';}\n'
    for m in [40,56,128]:
        for h in [4,6]:
            add(f'chess_sq{h}_{m}','const bf* x,const bf* w,const bf* z,const long long* b,const bool* v,float* l,float* p,float* q',
                f'assign<{h},{m}>(n,x,w,z,b,v,l,p,q)')
            add(f'chess_dsq{h}_{m}','const float* l,const float* g,const float* p,const float* q,const long long* b,bf* dx,bf* dw,bf* dz',
                f'grad<{h},{m}>(n,l,g,p,q,b,dx,dw,dz)')
        add(f'vote{m}','const bf* x,const bf* s,const bool* v,float* p,bf* y',f'vote<{m},false>(n,x,s,v,p,y,nullptr,nullptr,nullptr)')
        add(f'dvote{m}','const bf* x,const bool* v,float* p,const bf* dy,bf* dx,bf* ds',f'vote<{m},true>(n,x,nullptr,v,p,nullptr,dy,dx,ds)')
    with (d/'fast.cu').open('a') as f:f.write('\n'+code)
    key="'swiglu','reverse_swiglu'"
    edit(d,'driver.py',key,','.join(map(repr,names))+','+key)
    def section(file,first,last,flag,replacement):
        s=(d/file).read_text()
        a=s.index('    '+first);b=s.index('\n',s.index(last,a))
        old=s[a:b]
        edit(d,file,old,f"    if getattr(mod,'{flag}',False):\n        import move12\n        "+replacement+'\n    else:\n'+'\n'.join('    '+line for line in old.splitlines()))
    section('moves.py','logits=(q@','logits,alpha=Roles','square12','logits,alpha=move12.Square.apply(q@key.mT,prior,self.absent(state),b,valid,mod)')
    section('moves.py','raw=(q@','raw,p=Roles','square12','raw,p=move12.Square.apply(q@key.mT,prior,self.null(state),b,valid,mod)')
    section('fast_readout.py','vote=self.vote','h=h+F.silu(self.fusion','vote12','h=h+F.silu(self.fusion(move12.Vote.apply(h,self.vote(self.norm_edge(h)),valid,mod)))')
    if i>=3:
        shutil.copyfile(base/'affinity.py',d/'affinity.py')
        init=len(code)
        names=['chess_vectors12']
        # Use separate wrappers because the packed width is a compile-time constant.
        for m in (40,56,128):
            names.extend([f'aff12_{m}',f'daff12_{m}'])
            code+=f'''
extern "C" __global__ void aff12_{m}(int n,const bf* d,const long long* i,const bool* l,const bf* w,bf* f,bf* y){{
    affinity12::project<{m}>(n,d,i,l,w,f,y);
}}
extern "C" __global__ void daff12_{m}(int n,const bf* dy,const bf* f,float* p){{
    affinity12::reduce<{m}>(n,dy,f,p);
}}
'''
        with (d/'fast.cu').open('a') as f:f.write('\n'+(base/'affinity.cu').read_text()+code[init:])
        edit(d,'driver.py',key,','.join(map(repr,names))+','+key)
        section('fast_readout.py','shared=relation','else None','affinity12','import affinity\n        shared=affinity.Bias.apply(bits,index,valid,self.affinity,mod)')
    if i>=4:
        shutil.copyfile(base/'ledger12.py',d/'ledger12.py')
        code=(base/'ledger12.cu').read_text()
        names=[]
        for m in (40,56,128):
            for name,fn in [('chess_mom','fwd'),('chess_dmom','bwd')]:
                names.append(name+str(m))
                code+=f'\nextern "C" __global__ void {name}{m}(int n,const unsigned char* b,const bf* x,const bf* y,bf* u,bf* v){{ledger12::{fn}<{m}>(n,b,x,y,u,v);}}\n'
        with (d/'fast.cu').open('a') as f:f.write('\n'+code)
        edit(d,'driver.py',key,','.join(map(repr,names))+','+key)
        section('fast_readout.py','mask,links=packed','decode(mod,bits)','ledger12',"""assert mod.planes and mod.incident and mod.roles and mod.affinity12 and self.mode=='full'
        mask,links=None,bits""")
        section('fast_readout.py','total=(mask','squares=(mask', 'ledger12',"""import ledger12
        total,squares=ledger12.Moments.apply(bits,role,role.square(),mod)
        total,squares=total.float(),squares.float()""")
    if i>=5:
        # CUDA autocast may evaluate square in FP32. Match the original bmm
        # boundary and let autograd undo these casts outside the custom op.
        edit(d,'fast_readout.py','ledger12.Moments.apply(bits,role,role.square(),mod)','ledger12.Moments.apply(bits,role.bfloat16(),role.square().bfloat16(),mod)')
