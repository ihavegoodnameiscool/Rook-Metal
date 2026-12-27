// Consume the 448-byte legal-action record directly. The 24 incidence
// planes are used for role pooling, the 32 link planes for a linear prior.
// Each thread writes an aligned group of eight exact BF16 zeros or ones.
extern "C" __global__ void expand_bits(int n,const unsigned char* bits,bf* mask,bf* links){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int m=i/448,j=i%448;
    if(j<192){
        unsigned a=bits[i];
        unsigned v[4];
        #pragma unroll
        for(int k=0;k<4;k++)v[k]=((a>>(2*k))&1)*0x3f80u+((a>>(2*k+1))&1)*0x3f800000u;
        *reinterpret_cast<uint4*>(mask+(m*192+j)*8)=make_uint4(v[0],v[1],v[2],v[3]);
    }else{
        // Four threads per square. Write in the order needed by trace_prior.
        int out=j-192,s=out/4,k=(out%4)*8;
        unsigned v[4];
        #pragma unroll
        for(int t=0;t<4;t++){
            int off=m*448+192+(k+2*t)*8+s/8;
            unsigned a=(bits[off]>>(s%8))&1,b=(bits[off+8]>>(s%8))&1;
            v[t]=a*0x3f80u+b*0x3f800000u;
        }
        *reinterpret_cast<uint4*>(links+(m*256+out)*8)=make_uint4(v[0],v[1],v[2],v[3]);
    }
}
// A single binary relation per head. Avoid a full FP32 scaled edge tensor per call.
extern "C" __global__ void edge_bias(int n,const bf* bias,const unsigned char* edges,const float* gain,bf* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=pack(fp(bias[i])+fp(pack(edges[i]*gain[(i>>12)&3])));
}
extern "C" __global__ void edge_grad(int n,const bf* dy,const unsigned char* edges,float* tmp){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float s=sum32(i<n?fp(dy[i])*edges[i]:0.f);
    if(i<n && !(i&31))tmp[i>>5]=s;
}
// A head has 24 features. One warp owns all four heads at a given square.
extern "C" __global__ void norm_pool(int n,const float* x,const float* weight,float* y,float* means,float* inv){
    int t=blockIdx.x*blockDim.x+threadIdx.x,row=t/32,j=t&31;
    if(row>=n)return;
    float vals[4],ss=0;
    #pragma unroll
    for(int h=0;h<4;h++){
        float v=j<24?x[row*96+h*24+j]:0.f;
        vals[h]=v;ss+=v*v;
    }
    float s=rsqrtf(sum32(ss)/96.f+1.e-5f);
    if(!j)inv[row]=s;
    #pragma unroll
    for(int h=0;h<4;h++){
        int k=h*24+j;
        float z=j<24?vals[h]*s*weight[k]:0.f;
        if(j<24)y[row*96+k]=z;
        float avg=sum32(z)/24.f;
        if(!j)means[row*4+h]=avg;
    }
}
extern "C" __global__ void norm_pool_grad(int n,const float* x,const float* weight,const float* inv,
        const float* dy,const float* dm,float* dx,float* dw){
    int t=blockIdx.x*blockDim.x+threadIdx.x,row=t/32,j=t&31;
    if(row>=n)return;
    float s=inv[row],a[4],g[4],p=0.f;
    #pragma unroll
    for(int h=0;h<4;h++)if(j<24){
        int k=h*24+j,i=row*96+k;
        float d=dy[i]+dm[row*4+h]/24.f;
        a[h]=x[i]*s;g[h]=d*weight[k];dw[i]=a[h]*d;
        p+=a[h]*g[h];
    }
    p=sum32(p)/96.f;
    #pragma unroll
    for(int h=0;h<4;h++)if(j<24)dx[row*96+h*24+j]=s*(g[h]-a[h]*p);
}

// One independent thread per float. The permutation is bijective, so its
// transpose needs no atomics. Width/stride are inferred from the array size.
template<bool reverse,bool masked,bool moves>
__device__ void merge_rows(int n, const long long *inverse, float *a,float *b,float *c,float *full){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int stride=n/500, row=i/stride, j=i%stride;
    int rank=(int)inverse[row];
    int width=rank<352?40:(rank<492?56:128);
    int local=moves?(stride/128)*width:stride;
    if(j>=local){
        if(!reverse)full[i]=masked?-10000.f:0.f;
        return;
    }
    float* ptr=rank<352?a+rank*local:(rank<492?b+(rank-352)*local:c+(rank-492)*local);
    if(reverse)ptr[j]=full[i];
    else full[i]=ptr[j];
}
#define MERGE(name,r,m,w) extern "C" __global__ void name(int n,const long long* inv,float* a,float* b,float* c,float* y){merge_rows<r,m,w>(n,inv,a,b,c,y);}
MERGE(restore_moves,false,false,true)
MERGE(restore_logits,false,true,true)
MERGE(restore_rows,false,false,false)
MERGE(split_moves,true,false,true)
MERGE(split_rows,true,false,false)

extern "C" __global__ void token_qkv(int heads,const bf* x,const float* qw,
        const float* kw,bf* q,bf* k,bf* v,float* inv){
    int t=blockIdx.x*blockDim.x+threadIdx.x,h=t>>5,j=t&31;
    if(h>=heads)return;
    int src=(h>>2)*288+(h&3)*24+j;
    int dst=h*24+j;
    float a=j<24?fp(x[src]):0.f,b=j<24?fp(x[src+96]):0.f;
    float u=rsqrtf(sum32(a*a)/24.f+1.e-5f),w=rsqrtf(sum32(b*b)/24.f+1.e-5f);
    if(!j){inv[h*2]=u;inv[h*2+1]=w;}
    if(j<24){
        q[dst]=pack(a*u*qw[j]);k[dst]=pack(b*w*kw[j]);v[dst]=x[src+192];
    }
}
extern "C" __global__ void token_reverse_qkv(int heads,const bf* x,const float* qw,
        const float* kw,const bf* dq,const bf* dk,const bf* dv,const float* inv,bf* dx,float* partial){
    int t=blockIdx.x*blockDim.x+threadIdx.x,h=t>>5,j=t&31;
    __shared__ float part[8][48];
    int warp=threadIdx.x>>5;
    int src=(h>>2)*288+(h&3)*24+j;
    int dst=h*24+j;
    float u=inv[h*2],w=inv[h*2+1];
    float a=0,b=0,r=0,s=0;
    if(j<24){
        a=fp(x[src])*u;b=fp(x[src+96])*w;
        float g=fp(dq[dst]),f=fp(dk[dst]);
        r=g*qw[j];s=f*kw[j];
        part[warp][j]=a*g;part[warp][24+j]=b*f;
        dx[src+192]=dv[dst];
    }
    float da=sum32(r*a)/24.f,db=sum32(s*b)/24.f;
    if(j<24){dx[src]=pack(u*(r-a*da));dx[src+96]=pack(w*(s-b*db));}
    __syncthreads();
    if(threadIdx.x<48){
        float accum=0.f;
        #pragma unroll
        for(int i=0;i<8;i++)accum+=part[i][threadIdx.x];
        partial[blockIdx.x*48+threadIdx.x]=accum;
    }
}

extern "C" __global__ void residual_cast(int rows,const float* x,const bf* update,
        const float* w,float* y,bf* z,float* inv){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t/32;
    if(r>=rows)return;
    int j=t&31,i=r*96+j;
    float a=x[i]+fp(update[i]),b=x[i+32]+fp(update[i+32]),c=x[i+64]+fp(update[i+64]);
    float s=rsqrtf(sum32(a*a+b*b+c*c)/96.f+1.e-5f);
    if(!j)inv[r]=s;
    y[i]=a;y[i+32]=b;y[i+64]=c;
    z[i]=pack(a*s*w[j]);z[i+32]=pack(b*s*w[j+32]);z[i+64]=pack(c*s*w[j+64]);
}
extern "C" __global__ void residual_cast_grad(int rows,const float* y,const float* inv,const float* w,
        const float* dy,const bf* dz,float* dx,bf* du,float* dw){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t/32;
    if(r>=rows)return;
    int j=t&31,i=r*96+j;
    float s=inv[r],a[3],g[3],sum=0;
    #pragma unroll
    for(int k=0;k<3;k++){
        int p=i+32*k;
        a[k]=y[p]*s;g[k]=fp(dz[p])*w[j+32*k];sum+=g[k]*a[k];dw[p]=fp(dz[p])*a[k];
    }
    sum=sum32(sum)/96.f;
    #pragma unroll
    for(int k=0;k<3;k++){
        int p=i+32*k;
        float d=dy[p]+s*(g[k]-sum*a[k]);
        dx[p]=d;du[p]=pack(d);
    }
}

extern "C" __global__ void norm_pool_cast(int n,const float* x,const float* weight,bf* y,float* means,float* inv){
    int t=blockIdx.x*blockDim.x+threadIdx.x,row=t/32,j=t&31;
    if(row>=n)return;
    float vals[4],ss=0;
    #pragma unroll
    for(int h=0;h<4;h++){
        float v=j<24?x[row*96+h*24+j]:0.f;
        vals[h]=v;ss+=v*v;
    }
    float s=rsqrtf(sum32(ss)/96.f+1.e-5f);
    if(!j)inv[row]=s;
    #pragma unroll
    for(int h=0;h<4;h++){
        int k=h*24+j;
        float z=j<24?vals[h]*s*weight[k]:0.f;
        if(j<24)y[row*96+k]=pack(z);
        float avg=sum32(z)/24.f;
        if(!j)means[row*4+h]=avg;
    }
}
extern "C" __global__ void norm_pool_cast_grad(int n,const float* x,const float* weight,const float* inv,
        const bf* dy,const float* dm,float* dx,float* dw){
    int t=blockIdx.x*blockDim.x+threadIdx.x,row=t/32,j=t&31;
    if(row>=n)return;
    float s=inv[row],a[4],g[4],p=0.f;
    #pragma unroll
    for(int h=0;h<4;h++)if(j<24){
        int k=h*24+j,i=row*96+k;
        float d=fp(dy[i])+dm[row*4+h]/24.f;
        a[h]=x[i]*s;g[h]=d*weight[k];dw[i]=a[h]*d;
        p+=a[h]*g[h];
    }
    p=sum32(p)/96.f;
    #pragma unroll
    for(int h=0;h<4;h++)if(j<24)dx[row*96+h*24+j]=s*(g[h]-a[h]*p);
}


// One warp per (board,head,move). Keep null probability for its derivative.
extern "C" __global__ void chess_role(int rows,const bf* score,const bf* absent,
 const bool* support,const bool* live,float* logits,float* probs,float* nullp){
    int t=blockIdx.x*blockDim.x+threadIdx.x, r=t>>5, j=t&31;
    if(r>=rows)return;
    // Masks and null logits are contiguous in the same flattened order.
    int i=r*64+j;
    float x=support[i]?fp(score[i]):-10000.f,y=support[i+32]?fp(score[i+32]):-10000.f,z=fp(absent[r]);
    logits[r*65+j]=x; logits[r*65+j+32]=y;
    if(!j)logits[r*65+64]=z;
    float m=fmaxf(fmaxf(x,y),z);
    #pragma unroll
    for(int k=16;k;k>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,k));
    x=expf(x-m);y=expf(y-m);z=expf(z-m);
    float s=float(live[r])/(sum32(x+y)+z);
    probs[i]=x*s;probs[i+32]=y*s;
    if(!j)nullp[r]=z*s;
}
extern "C" __global__ void chess_role_grad(int rows,const float* dl,const float* dp,
 const float* p,const float* nullp,const bool* support,bf* ds,bf* dn){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t>>5,j=t&31;
    if(r>=rows)return;
    int i=r*64+j;
    float dot=sum32(dp[i]*p[i]+dp[i+32]*p[i+32]);
    ds[i]=support[i]?pack(dl[r*65+j]+p[i]*(dp[i]-dot)):0;
    ds[i+32]=support[i+32]?pack(dl[r*65+j+32]+p[i+32]*(dp[i+32]-dot)):0;
    if(!j)dn[r]=pack(dl[r*65+64]-nullp[r]*dot);
}

// A block owns one 64x64 attention head. Four warps cover 16 queries each.
// Each warp owns two rows per four-lane group and all eight key tiles.
namespace rook64 {
using U=unsigned;
__device__ __forceinline__ U pair(const bf *p){return *reinterpret_cast<const U*>(p);}
__device__ __forceinline__ U join(bf x,bf y){return U(x)|(U(y)<<16);}
__device__ __forceinline__ void mma(float *d,U a,U b,U c,U e,U f,U g){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
       : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
       : "r"(a),"r"(b),"r"(c),"r"(e),"r"(f),"r"(g));
}
// The global layout is [board,square,head,24].
__device__ __forceinline__ void scores(float (&out)[8][4],const bf *q,const bf *k,int row,int lane){
    U qa[3],qb[3];
    #pragma unroll
    for(int j=0;j<3;j++){
        qa[j]=pair(q+row*96+lane*2+8*j);
        qb[j]=pair(q+(row+8)*96+lane*2+8*j);
    }
    #pragma unroll
    for(int j=0;j<8;j++){
        const bf* b=k+(j*8+((threadIdx.x>>2)&7))*96+lane*2;
        mma(out[j],qa[0],qb[0],qa[1],qb[1],pair(b),pair(b+8));
        mma(out[j],qa[2],qb[2],0,0,pair(b+16),0);
    }
}
constexpr int STR=68;
template<bool T> __device__ __forceinline__ U weight(const bf* p,int r,int k){
    if(T)return join(p[k*STR+r],p[(k+1)*STR+r]);
    return pair(p+r*STR+k);
}
template<bool T> __device__ __forceinline__ void project(const bf *a,const bf *b,bf *y,int row,int lane){
    float d[3][4]={};
    #pragma unroll
    for(int k=0;k<64;k+=16){
        int col=k+2*lane;
        U x=weight<T>(a,row,col),z=weight<T>(a,row+8,col);
        U u=weight<T>(a,row,col+8),v=weight<T>(a,row+8,col+8);
        #pragma unroll
        for(int j=0;j<3;j++){
            const bf* p=b+col*96+8*j+((threadIdx.x>>2)&7);
            mma(d[j],x,z,u,v,join(p[0],p[96]),join(p[8*96],p[9*96]));
        }
    }
    #pragma unroll
    for(int j=0;j<3;j++){
        bf* dst=y+row*96+8*j+2*lane;
        *reinterpret_cast<U*>(dst)=join(pack(d[j][0]),pack(d[j][1]));
        *reinterpret_cast<U*>(dst+8*96)=join(pack(d[j][2]),pack(d[j][3]));
    }
}
template<bool grad> __device__ __forceinline__ void run(const bf *q,const bf *k,const bf *v,const bf *bias,
        const bf *dy,bf *out,bf *dk,bf *dv,bf *db){
    __shared__ bf p[64*STR],ds[grad?64*STR:1];
    int head=blockIdx.x,base=(head>>2)*6144+(head&3)*24;
    int lane=threadIdx.x&3,row=(threadIdx.x>>5)*16+((threadIdx.x>>2)&7);
    float s[8][4]={},dp[8][4]={};
    scores(s,q+base,k+base,row,lane);
    if(grad)scores(dp,dy+base,v+base,row,lane);
    #pragma unroll
    for(int t=0;t<2;t++){
        int r=row+t*8,offset=head*4096+r*64+2*lane;
        float mx=-3.402823e38f;
        #pragma unroll
        for(int j=0;j<8;j++){
            U b=pair(bias+offset+j*8);
            #pragma unroll
            for(int l=0;l<2;l++){
                float &a=s[j][2*t+l];
                a=a*0.2041241452319315f+fp(bf(b>>(16*l)));mx=fmaxf(mx,a);
            }
        }
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));
        float sum=0,dot=0;
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int l=0;l<2;l++){
                float &a=s[j][2*t+l];a=__expf(a-mx);sum+=a;
                if(grad)dot+=dp[j][2*t+l]*a;
            }
        }
        sum+=__shfl_xor_sync(0xffffffff,sum,1);sum+=__shfl_xor_sync(0xffffffff,sum,2);
        float inv=1.f/sum;
        if(grad){
            dot+=__shfl_xor_sync(0xffffffff,dot,1);dot+=__shfl_xor_sync(0xffffffff,dot,2);
            dot*=inv;
        }
        #pragma unroll
        for(int j=0;j<8;j++){
            int i=r*STR+2*lane+j*8;
            float a=s[j][2*t]*inv,b=s[j][2*t+1]*inv;
            *reinterpret_cast<U*>(p+i)=join(pack(a),pack(b));
            if(grad){
                float x=a*(dp[j][2*t]-dot),y=b*(dp[j][2*t+1]-dot);
                *reinterpret_cast<U*>(db+offset+j*8)=join(pack(x),pack(y));
                *reinterpret_cast<U*>(ds+i)=join(pack(x*0.2041241452319315f),pack(y*0.2041241452319315f));
            }
        }
    }
    __syncthreads();
    if(grad){
        project<false>(ds,k+base,out+base,row,lane);
        project<true>(ds,q+base,dk+base,row,lane);
        project<true>(p,dy+base,dv+base,row,lane);
    }else project<false>(p,v+base,out+base,row,lane);
}
}
extern "C" __global__ void rook_attn(int n,const bf* q,const bf* k,const bf* v,const bf* b,bf* y){
    rook64::run<false>(q,k,v,b,nullptr,y,nullptr,nullptr,nullptr);
}
extern "C" __global__ void rook_back(int n,const bf* q,const bf* k,const bf* v,const bf* b,const bf* dy,bf* dq,bf* dk,bf* dv,bf* db){
    rook64::run<true>(q,k,v,b,dy,dq,dk,dv,db);
}

// One warp per move. There are no cross-move writes or atomic reductions.
extern "C" __global__ void chess_cue(int n,const float* roles,const float* p,const long long* ids,
 const long long* board,float* out,const int* width){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t>>5,j=t&31;
    if(r>=n)return;
    int m=*width,b=r/m,i=r%m,src=ids[r]/64,dst=ids[r]%64;
    const float* a=roles+(b*4*m+i)*64;
    const float* z=p+(b*6*m+i)*64;
    int s=m*64;
    float h[10]={};
    #pragma unroll
    for(int l=j;l<64;l+=32){
        float foe=a[l],own=a[l+s],actor=a[l+2*s],site=a[l+3*s];
        float reply=z[l],lost=z[l+s],end=z[l+2*s],goal=z[l+3*s],contact=z[l+4*s],caught=z[l+5*s];
        h[0]+=actor*end;h[1]+=site*goal;h[2]+=caught*foe;h[3]+=lost*own;
        h[4]+=reply*caught;h[5]+=contact*site;h[6]+=lost*actor;h[7]+=reply*(board[b*64+l]==12);
        h[8]+=caught;h[9]+=lost;
    }
    out+=16*r;
    #pragma unroll
    for(int k=0;k<10;k++){
        float v=sum32(h[k]);
        if(!j)out[k<8?k:k+6]=v;
    }
    if(!j){
        out[8]=a[src+2*s];out[9]=z[src+s];out[10]=a[dst+3*s];out[11]=z[dst+4*s];
        out[12]=a[src+3*s];out[13]=z[dst+3*s];
    }
}
extern "C" __global__ void chess_cue_grad(int n,const float* roles,const float* p,const long long* ids,
 const long long* board,const float* g,float* dr,float* dp,const int* width){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t>>5,j=t&31;
    if(r>=n)return;
    int m=*width,b=r/m,i=r%m,src=ids[r]/64,dst=ids[r]%64;
    int u=(b*4*m+i)*64,v=(b*6*m+i)*64,s=m*64;
    roles+=u;dr+=u;p+=v;dp+=v;g+=r*16;
    #pragma unroll
    for(int l=j;l<64;l+=32){
        float x=l==src,y=l==dst;
        dr[l]=g[2]*p[l+5*s];
        dr[l+s]=g[3]*p[l+s];
        dr[l+2*s]=g[0]*p[l+2*s]+g[6]*p[l+s]+x*g[8];
        dr[l+3*s]=g[1]*p[l+3*s]+g[5]*p[l+4*s]+y*g[10]+x*g[12];
        dp[l]=g[4]*p[l+5*s]+g[7]*(board[b*64+l]==12);
        dp[l+s]=g[3]*roles[l+s]+g[6]*roles[l+2*s]+x*g[9]+g[15];
        dp[l+2*s]=g[0]*roles[l+2*s];
        dp[l+3*s]=g[1]*roles[l+3*s]+y*g[13];
        dp[l+4*s]=g[5]*roles[l+3*s]+y*g[11];
        dp[l+5*s]=g[2]*roles[l]+g[4]*p[l]+g[14];
    }
}

#undef MERGE
template<bool reverse,bool masked,bool moves>
__device__ void merge_rows80(int n, const long long *inverse, float *a,float *b,float *c,float *full){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int stride=n/500, row=i/stride, j=i%stride;
    int rank=(int)inverse[row];
    int width=rank<192?32:(rank<464?48:80);
    int local=moves?(stride/80)*width:stride;
    if(j>=local){
        if(!reverse)full[i]=masked?-10000.f:0.f;
        return;
    }
    float* ptr=rank<192?a+rank*local:(rank<464?b+(rank-192)*local:c+(rank-464)*local);
    if(reverse)ptr[j]=full[i];
    else full[i]=ptr[j];
}
#define MERGE(name,r,m,w) extern "C" __global__ void name(int n,const long long* inv,float* a,float* b,float* c,float* y){merge_rows80<r,m,w>(n,inv,a,b,c,y);}
MERGE(restore_moves80,false,false,true)
MERGE(restore_logits80,false,true,true)
MERGE(restore_rows80,false,false,false)
MERGE(split_moves80,true,false,true)
MERGE(split_rows80,true,false,false)


#undef MERGE
template<bool reverse,bool masked,bool moves>
__device__ void merge_rows96(int n, const long long *inverse, float *a,float *b,float *c,float *full){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int stride=n/500, row=i/stride, j=i%stride;
    int rank=(int)inverse[row];
    int width=rank<352?40:(rank<492?56:96);
    int local=moves?(stride/96)*width:stride;
    if(j>=local){
        if(!reverse)full[i]=masked?-10000.f:0.f;
        return;
    }
    float* ptr=rank<352?a+rank*local:(rank<492?b+(rank-352)*local:c+(rank-492)*local);
    if(reverse)ptr[j]=full[i];
    else full[i]=ptr[j];
}
#define MERGE(name,r,m,w) extern "C" __global__ void name(int n,const long long* inv,float* a,float* b,float* c,float* y){merge_rows96<r,m,w>(n,inv,a,b,c,y);}
MERGE(restore_moves96,false,false,true)
MERGE(restore_logits96,false,true,true)
MERGE(restore_rows96,false,false,false)
MERGE(split_moves96,true,false,true)
MERGE(split_rows96,true,false,false)


// Pick only directly supervised outputs. Missing labels select slot zero,
// just like the reference argmax. Repeated slots accumulate in backward.
template<bool backward> __device__ void panel(int n,const long long* inverse,const long long* slot,
 const int* dims,float* a,float* b,float* c,float* target){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int stride=dims[0],offset=dims[1],channels=dims[2],count=dims[3];
    int at=i/channels,j=i%channels,rank=inverse[at/count],col=slot[at];
    int w=rank<352?40:rank<492?56:128;
    int row=rank<352?rank:rank<492?rank-352:rank-492;
    float* x=rank<352?a:rank<492?b:c;
    if(col<0||col>=w){if(!backward)target[i]=0;return;}
    int pos=(row*w+col)*stride+offset+j;
    if(backward)atomicAdd(x+pos,target[i]);else target[i]=x[pos];
}
#define PANEL(fn,bw) extern "C" __global__ void fn(int n,const long long* inv,const long long* s,const int* dims,float* a,float* b,float* c,float* y){panel<bw>(n,inv,s,dims,a,b,c,y);}
PANEL(panel_read,false)
PANEL(panel_write,true)

// A block owns one 64x64 attention head. Four warps cover 16 queries each.
// Each warp owns two rows per four-lane group and all eight key tiles.
namespace edge64 {
using U=unsigned;
__device__ __forceinline__ U pair(const bf *p){return *reinterpret_cast<const U*>(p);}
__device__ __forceinline__ U join(bf x,bf y){return U(x)|(U(y)<<16);}
__device__ __forceinline__ void mma(float *d,U a,U b,U c,U e,U f,U g){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
       : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
       : "r"(a),"r"(b),"r"(c),"r"(e),"r"(f),"r"(g));
}
// The global layout is [board,square,head,24].
__device__ __forceinline__ void scores(float (&out)[8][4],const bf *q,const bf *k,int row,int lane){
    U qa[3],qb[3];
    #pragma unroll
    for(int j=0;j<3;j++){
        qa[j]=pair(q+row*96+lane*2+8*j);
        qb[j]=pair(q+(row+8)*96+lane*2+8*j);
    }
    #pragma unroll
    for(int j=0;j<8;j++){
        const bf* b=k+(j*8+((threadIdx.x>>2)&7))*96+lane*2;
        mma(out[j],qa[0],qb[0],qa[1],qb[1],pair(b),pair(b+8));
        mma(out[j],qa[2],qb[2],0,0,pair(b+16),0);
    }
}
constexpr int STR=68;
template<bool T> __device__ __forceinline__ U weight(const bf* p,int r,int k){
    if(T)return join(p[k*STR+r],p[(k+1)*STR+r]);
    return pair(p+r*STR+k);
}
template<bool T> __device__ __forceinline__ void project(const bf *a,const bf *b,bf *y,int row,int lane){
    float d[3][4]={};
    #pragma unroll
    for(int k=0;k<64;k+=16){
        int col=k+2*lane;
        U x=weight<T>(a,row,col),z=weight<T>(a,row+8,col);
        U u=weight<T>(a,row,col+8),v=weight<T>(a,row+8,col+8);
        #pragma unroll
        for(int j=0;j<3;j++){
            const bf* p=b+col*96+8*j+((threadIdx.x>>2)&7);
            mma(d[j],x,z,u,v,join(p[0],p[96]),join(p[8*96],p[9*96]));
        }
    }
    #pragma unroll
    for(int j=0;j<3;j++){
        bf* dst=y+row*96+8*j+2*lane;
        *reinterpret_cast<U*>(dst)=join(pack(d[j][0]),pack(d[j][1]));
        *reinterpret_cast<U*>(dst+8*96)=join(pack(d[j][2]),pack(d[j][3]));
    }
}
template<bool grad> __device__ __forceinline__ void run(const bf *q,const bf *k,const bf *v,const bf *bias,
        const bf *dy,bf *out,bf *dk,bf *dv,bf *db,const unsigned char* edge,const float* gain,float* dg){
    float partial=0.f;
    __shared__ bf p[64*STR],ds[grad?64*STR:1];
    int head=blockIdx.x,base=(head>>2)*6144+(head&3)*24;
    int lane=threadIdx.x&3,row=(threadIdx.x>>5)*16+((threadIdx.x>>2)&7);
    float s[8][4]={},dp[8][4]={};
    scores(s,q+base,k+base,row,lane);
    if(grad)scores(dp,dy+base,v+base,row,lane);
    #pragma unroll
    for(int t=0;t<2;t++){
        int r=row+t*8,offset=head*4096+r*64+2*lane;
        float mx=-3.402823e38f;
        #pragma unroll
        for(int j=0;j<8;j++){
            U b=pair(bias+offset+j*8);
            #pragma unroll
            for(int l=0;l<2;l++){
                float &a=s[j][2*t+l];
                float eb=fp(pack(fp(bf(b>>(16*l)))+fp(pack(gain[head&3]*edge[offset+j*8+l]))));
                a=a*0.2041241452319315f+eb;mx=fmaxf(mx,a);
            }
        }
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));
        float sum=0,dot=0;
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int l=0;l<2;l++){
                float &a=s[j][2*t+l];a=__expf(a-mx);sum+=a;
                if(grad)dot+=dp[j][2*t+l]*a;
            }
        }
        sum+=__shfl_xor_sync(0xffffffff,sum,1);sum+=__shfl_xor_sync(0xffffffff,sum,2);
        float inv=1.f/sum;
        if(grad){
            dot+=__shfl_xor_sync(0xffffffff,dot,1);dot+=__shfl_xor_sync(0xffffffff,dot,2);
            dot*=inv;
        }
        #pragma unroll
        for(int j=0;j<8;j++){
            int i=r*STR+2*lane+j*8;
            float a=s[j][2*t]*inv,b=s[j][2*t+1]*inv;
            *reinterpret_cast<U*>(p+i)=join(pack(a),pack(b));
            if(grad){
                float x=a*(dp[j][2*t]-dot),y=b*(dp[j][2*t+1]-dot);
                bf gx=pack(x),gy=pack(y);
                *reinterpret_cast<U*>(db+offset+j*8)=join(gx,gy);
                partial+=fp(gx)*edge[offset+j*8]+fp(gy)*edge[offset+j*8+1];
                *reinterpret_cast<U*>(ds+i)=join(pack(x*0.2041241452319315f),pack(y*0.2041241452319315f));
            }
        }
    }
    __syncthreads();
    if(grad){
        project<false>(ds,k+base,out+base,row,lane);
        project<true>(ds,q+base,dk+base,row,lane);
        project<true>(p,dy+base,dv+base,row,lane);
        float value=sum32(partial);
        if((threadIdx.x&31)==0)dg[head*4+threadIdx.x/32]=value;
    }else project<false>(p,v+base,out+base,row,lane);
}
}

extern "C" __global__ void edge_fwd(int n,const bf* q,const bf* k,const bf* v,const bf* b,const unsigned char* e,const float* g,bf* y){
    edge64::run<false>(q,k,v,b,nullptr,y,nullptr,nullptr,nullptr,e,g,nullptr);
}
extern "C" __global__ void edge_bwd(int n,const bf* q,const bf* k,const bf* v,const bf* b,const unsigned char* e,const float* g,const bf* dy,bf* dq,bf* dk,bf* dv,bf* db,float* dg){
    edge64::run<true>(q,k,v,b,dy,dq,dk,dv,db,e,g,dg);
}

extern "C" __global__ void residual_short_grad(int rows,const float* y,const float* inv,const float* w,
        const float* dy,const bf* dz,float* dx,bf* du,float* dw){
    __shared__ float tmp[8*96];
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t/32;
    if(r>=rows)return;
    int j=t&31,i=r*96+j;
    float s=inv[r],a[3],g[3],sum=0;
    #pragma unroll
    for(int k=0;k<3;k++){
        int p=i+32*k;
        a[k]=y[p]*s;g[k]=fp(dz[p])*w[j+32*k];sum+=g[k]*a[k];tmp[(threadIdx.x/32)*96+j+32*k]=fp(dz[p])*a[k];
    }
    sum=sum32(sum)/96.f;
    #pragma unroll
    for(int k=0;k<3;k++){
        int p=i+32*k;
        float d=dy[p]+s*(g[k]-sum*a[k]);
        dx[p]=d;du[p]=pack(d);
    }

    __syncthreads();
    if(threadIdx.x<96){
        float z=0.f;
        #pragma unroll
        for(int i=0;i<8;i++)z+=tmp[i*96+threadIdx.x];
        dw[blockIdx.x*96+threadIdx.x]=z;
    }
}
extern "C" __global__ void norm_pool_short_grad(int n,const float* x,const float* weight,const float* inv,
        const bf* dy,const float* dm,float* dx,float* dw){
    __shared__ float tmp[8*96];
    int t=blockIdx.x*blockDim.x+threadIdx.x,row=t/32,j=t&31;
    if(row>=n)return;
    float s=inv[row],a[4],g[4],p=0.f;
    #pragma unroll
    for(int h=0;h<4;h++)if(j<24){
        int k=h*24+j,i=row*96+k;
        float d=fp(dy[i])+dm[row*4+h]/24.f;
        a[h]=x[i]*s;g[h]=d*weight[k];tmp[(threadIdx.x/32)*96+k]=a[h]*d;
        p+=a[h]*g[h];
    }
    p=sum32(p)/96.f;
    #pragma unroll
    for(int h=0;h<4;h++)if(j<24)dx[row*96+h*24+j]=s*(g[h]-a[h]*p);

    __syncthreads();
    if(threadIdx.x<96){
        float z=0.f;
        #pragma unroll
        for(int i=0;i<8;i++)z+=tmp[i*96+threadIdx.x];
        dw[blockIdx.x*96+threadIdx.x]=z;
    }
}

// One warp per move. The input planes are 32 bitboards, 8 bytes each.
// Use the same m16n8k16 BF16 instruction and register layout as edge64.
namespace planes {
using namespace edge64;
__device__ __forceinline__ U binary(unsigned bits) {
    return (bits&1u)*0x3f80u + (bits&2u)*0x1fc00000u;
}
__device__ __forceinline__ U col(const unsigned char* p,int f,int s) {
    const unsigned char* x=p+8*f+(s>>3);
    return binary(((x[0]>>(s&7))&1u)|(((x[8]>>(s&7))&1u)<<1));
}
__device__ __forceinline__ U row(const unsigned char* p,int f,int s) {
    return binary(p[8*f+(s>>3)]>>(s&7));
}
}
extern "C" __global__ void chess_planes(int n,const unsigned char* bits,const bf* w,bf* y){
    using namespace planes;
    int id=blockIdx.x*8+threadIdx.x/32;
    if(id>=n)return;
    int g=(threadIdx.x>>2)&7,l=(threadIdx.x&3)*2;
    const unsigned char* p=bits+id*448+192;
    #pragma unroll
    for(int s=0;s<64;s+=16){
        float v[4]={};
        #pragma unroll
        for(int k=0;k<32;k+=16){
            int j=k+l;
            mma(v,col(p,j,s+g),col(p,j,s+g+8),col(p,j+8,s+g),col(p,j+8,s+g+8),
                g<6?pair(w+32*g+j):0,g<6?pair(w+32*g+j+8):0);
        }
        if(l<6){
            bf* dst=y+id*384+l*64+s+g;
            dst[0]=pack(v[0]);dst[64]=pack(v[1]);
            dst[8]=pack(v[2]);dst[72]=pack(v[3]);
        }
    }
}
// dW = planes[32,64] x dY.T[64,6]. Reduce eight warps before global storage.
extern "C" __global__ void chess_planes_grad(int n,const unsigned char* bits,const bf* dy,float* partial){
    using namespace planes;
    __shared__ float tmp[8][192];
    int warp=threadIdx.x/32,id=blockIdx.x*8+warp;
    int g=(threadIdx.x>>2)&7,l=(threadIdx.x&3)*2;
    #pragma unroll
    for(int f=0;f<32;f+=16){
        float v[4]={};
        if(id<n){
            const unsigned char* p=bits+id*448+192;
            #pragma unroll
            for(int k=0;k<64;k+=16){
                int j=k+l;
                mma(v,row(p,f+g,j),row(p,f+g+8,j),row(p,f+g,j+8),row(p,f+g+8,j+8),
                    g<6?pair(dy+id*384+g*64+j):0,g<6?pair(dy+id*384+g*64+j+8):0);
            }
        }
        if(l<6){
            float* d=tmp[warp]+l*32+f+g;
            d[0]=v[0];d[32]=v[1];d[8]=v[2];d[40]=v[3];
        }
    }
    __syncthreads();
    if(threadIdx.x<192){
        float sum=0;
        #pragma unroll
        for(int k=0;k<8;k++)sum+=tmp[k][threadIdx.x];
        partial[192*blockIdx.x+threadIdx.x]=sum;
    }
}
extern "C" __global__ void mask_only(int n,const unsigned char* bits,bf* mask){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n)return;
    unsigned x=bits[(i/192)*448+i%192];
    reinterpret_cast<uint4*>(mask)[i]=make_uint4(planes::binary(x),planes::binary(x>>2),planes::binary(x>>4),planes::binary(x>>6));
}
extern "C" __global__ void facts_cast(int n,const unsigned char* x,const bf* lut,bf* y){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n)return;
    unsigned a=reinterpret_cast<const unsigned*>(x)[i];
    reinterpret_cast<uint2*>(y)[i]=make_uint2(edge64::join(lut[a&255],lut[(a>>8)&255]),edge64::join(lut[(a>>16)&255],lut[a>>24]));
}

// Per token: detached input scale, normalized anchor, two gates and final RMS.
// Each lane handles dimensions j,j+32,j+64. All reductions run in FP32.
extern "C" __global__ void chess_anchor(int n,const float* x,const float* a,const float* u,
 const float* recall,const float* phase,const float* gate,float* y,float* scale){
 int r=blockIdx.x*8+(threadIdx.x>>5),j=threadIdx.x&31;
 if(r>=n)return;
 float xx[3],aa[3],ss=0,tt=0;
 #pragma unroll
 for(int k=0;k<3;k++){
    int i=r*96+j+32*k;
    xx[k]=x[i];aa[k]=a[i];
    ss+=xx[k]*xx[k];tt+=aa[k]*aa[k];
 }
 float rms=sqrtf(sum32(ss)/96.f+1.e-5f),inv=rsqrtf(sum32(tt)/96.f+1.e-5f);
 float z[3],norm=0;
 #pragma unroll
 for(int k=0;k<3;k++){
    int c=j+32*k;
    z[k]=xx[k]/rms+aa[k]*inv*recall[c]+phase[c]+gate[c]*u[96*r+c];
    norm+=z[k]*z[k];
 }
 float v=rsqrtf(sum32(norm)/96.f+1.e-5f);
 if(!j){scale[r*3]=rms;scale[r*3+1]=inv;scale[r*3+2]=v;}
 #pragma unroll
 for(int k=0;k<3;k++)y[r*96+j+k*32]=rms*(v*z[k]);
}
extern "C" __global__ void chess_anchor_grad(int n,const float* dy,const float* y,const float* a,
 const float* u,const float* recall,const float* gate,const float* scale,
 float* dx,float* da,float* du,float* part){
 __shared__ float tmp[8][288];
 int warp=threadIdx.x/32,r=blockIdx.x*8+warp,j=threadIdx.x&31;
 // Only used on whole boards, hence all blocks have eight valid warps.
 float rms=scale[r*3],inv=scale[r*3+1],v=scale[r*3+2];
 float z[3],d[3],h[3],g[3],s=0,t=0;
 #pragma unroll
 for(int k=0;k<3;k++){
    int i=r*96+j+32*k;
    z[k]=y[i]/rms;d[k]=dy[i];h[k]=a[i]*inv;
    s+=z[k]*d[k];
 }
 s=sum32(s)/96.f;
 #pragma unroll
 for(int k=0;k<3;k++){
    int c=j+32*k,i=r*96+c;
    float dz=(d[k]-s*z[k])*v,dr=rms*dz;
    dx[i]=dz;du[i]=dr*gate[c];
    tmp[warp][c]=dr*h[k];tmp[warp][96+c]=dr;tmp[warp][192+c]=dr*u[i];
    g[k]=dr*recall[c];t+=g[k]*h[k];
 }
 t=sum32(t)/96.f;
 #pragma unroll
 for(int k=0;k<3;k++)da[r*96+j+32*k]=inv*(g[k]-h[k]*t);
 __syncthreads();
 for(int c=threadIdx.x;c<288;c+=256){
    float acc=0.f;
    #pragma unroll
    for(int w=0;w<8;w++)acc+=tmp[w][c];
    part[288*blockIdx.x+c]=acc;
 }
}

extern "C" __global__ void chess_incident(int n,const unsigned char* bits,const bf* w,bf* y){
    using namespace planes;
    int id=blockIdx.x*8+threadIdx.x/32;
    if(id>=n)return;
    int g=(threadIdx.x>>2)&7,l=(threadIdx.x&3)*2;
    const unsigned char* p=bits+id*448;
    #pragma unroll
    for(int s=0;s<64;s+=16){
        float v[4]={};
        #pragma unroll
        for(int k=0;k<32;k+=16){
            int j=k+l;
            mma(v,col(p,j,s+g),col(p,j,s+g+8),col(p,j+8,s+g),col(p,j+8,s+g+8),
                g<4?pair(w+32*g+j):0,g<4?pair(w+32*g+j+8):0);
        }
        if(l<4){
            bf* dst=y+id*256+l*64+s+g;
            dst[0]=pack(v[0]);dst[64]=pack(v[1]);
            dst[8]=pack(v[2]);dst[72]=pack(v[3]);
        }
    }
}
// dW = planes[32,64] x dY.T[64,6]. Reduce eight warps before global storage.
extern "C" __global__ void chess_incident_grad(int n,const unsigned char* bits,const bf* dy,float* partial){
    using namespace planes;
    __shared__ float tmp[8][128];
    int warp=threadIdx.x/32,id=blockIdx.x*8+warp;
    int g=(threadIdx.x>>2)&7,l=(threadIdx.x&3)*2;
    #pragma unroll
    for(int f=0;f<32;f+=16){
        float v[4]={};
        if(id<n){
            const unsigned char* p=bits+id*448;
            #pragma unroll
            for(int k=0;k<64;k+=16){
                int j=k+l;
                mma(v,row(p,f+g,j),row(p,f+g+8,j),row(p,f+g,j+8),row(p,f+g+8,j+8),
                    g<4?pair(dy+id*256+g*64+j):0,g<4?pair(dy+id*256+g*64+j+8):0);
            }
        }
        if(l<4){
            float* d=tmp[warp]+l*32+f+g;
            d[0]=v[0];d[32]=v[1];d[8]=v[2];d[40]=v[3];
        }
    }
    __syncthreads();
    if(threadIdx.x<128){
        float sum=0;
        #pragma unroll
        for(int k=0;k<8;k++)sum+=tmp[k][threadIdx.x];
        partial[128*blockIdx.x+threadIdx.x]=sum;
    }
}

// One warp owns 64 squares plus the null class. Preserve each BF16 rounding
// boundary of the scale, bias and gradient, even when those tensors disappear.
namespace move12 {
template<int H> __device__ bool legal(int h,int v) {
    if(H==4)return h==0?(v>6&&v<12):h==1?(v>0&&v<6):h==2?(v>0&&v<=6):true;
    return h==0?v>6:h==1?(v>0&&v<6):h==2?v>0:h==5?(v>6&&v<12):true;
}
template<int H,int M> __device__ void assign(int rows,const bf* dot,const bf* prior,
 const bf* absent,const long long* board,const bool* valid,float* logits,float* p,float* nullp){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t>>5,j=t&31;
    if(r>=rows)return;
    int b=r/(M*H),h=r/M%H,a=r%M,i=r*64+j,k=(b*M+a)*H+h;
    constexpr float scale=H==4?.25f:.3535533905932738f;
    float x[2],z=fp(absent[k]);
    #pragma unroll
    for(int s=0;s<2;s++){
        float u=fp(pack(fp(dot[i+s*32])*scale));
        x[s]=legal<H>(h,board[b*64+j+s*32])?fp(pack(u+fp(prior[k*64+j+s*32]))):-10000.f;
        logits[r*65+j+s*32]=x[s];
    }
    if(!j)logits[r*65+64]=z;
    float mx=fmaxf(z,fmaxf(x[0],x[1]));
    #pragma unroll
    for(int step=16;step;step>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,step));
    float u=expf(x[0]-mx),v=expf(x[1]-mx),w=expf(z-mx);
    float inv=float(valid[b*M+a])/(sum32(u+v)+w);
    p[i]=u*inv;p[i+32]=v*inv;
    if(!j)nullp[r]=w*inv;
}
template<int H,int M> __device__ void grad(int rows,const float* dl,const float* dp,
 const float* p,const float* nullp,const long long* board,bf* dq,bf* dw,bf* dn){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t>>5,j=t&31;
    if(r>=rows)return;
    int b=r/(M*H),h=r/M%H,i=r*64+j,k=(b*M+r%M)*H+h;
    constexpr float scale=H==4?.25f:.3535533905932738f;
    float dot=sum32(dp[i]*p[i]+dp[i+32]*p[i+32]);
    #pragma unroll
    for(int s=0;s<2;s++){
        int a=i+s*32;
        bf v=legal<H>(h,board[b*64+j+s*32])?pack(dl[r*65+j+s*32]+p[a]*(dp[a]-dot)):0;
        dw[k*64+j+s*32]=v;
        dq[a]=pack(fp(v)*scale);
    }
    if(!j)dn[k]=pack(dl[r*65+64]-nullp[r]*dot);
}
// Parallelize over board and channel. Eight warps reduce the legal moves
// of one board in stripes. Each warp processes 32 independent channels.
template<int M,bool reverse> __device__ void vote(int n,const bf* h,const bf* raw,
 const bool* live,float* p,bf* pair,const bf* dy,bf* dh,bf* dr){
    __shared__ float partial[8][32];
    int lane=threadIdx.x%32,w=threadIdx.x/32,b=blockIdx.x/2,c=blockIdx.x%2*32+lane;
    int base=b*M*64+c;
    float a=reverse?0.f:-10000.f;
    #pragma unroll
    for(int m=w;m<M;m+=8){
        int i=base+m*64;
        if(reverse)a-=fp(dy[i/64*128+c+64]);
        else a=fmaxf(a,live[b*M+m]?fp(raw[i]):-10000.f);
    }
    partial[w][lane]=a;
    __syncthreads();
    a=partial[0][lane];
    #pragma unroll
    for(int j=1;j<8;j++)a=reverse?a+partial[j][lane]:fmaxf(a,partial[j][lane]);
    __syncthreads();
    float e[M/8],sum=0.f,weighted=0.f;
    #pragma unroll
    for(int m=w;m<M;m+=8){
        int i=base+m*64;
        e[m/8]=reverse?p[i]:expf((live[b*M+m]?fp(raw[i]):-10000.f)-a);
        sum+=e[m/8];weighted+=e[m/8]*fp(h[i]);
    }
    __shared__ float totals[8][32];
    partial[w][lane]=weighted;totals[w][lane]=sum;
    __syncthreads();
    weighted=0.f;sum=0.f;
    #pragma unroll
    for(int j=0;j<8;j++){weighted+=partial[j][lane];sum+=totals[j][lane];}
    float center=reverse?weighted:weighted/sum;
    #pragma unroll
    for(int m=w;m<M;m+=8){
        int i=base+m*64,k=i/64*128+c;
        if(reverse){
            float prob=e[m/8];
            dr[i]=live[b*M+m]?pack(prob*a*(fp(h[i])-center)):0;
            dh[i]=pack(fp(dy[k])+fp(dy[k+64])+prob*a);
        }else{
            p[i]=e[m/8]/sum;pair[k]=h[i];pair[k+64]=pack(fp(h[i])-center);
        }
    }
}
}

extern "C" __global__ void chess_sq4_40(int n,const bf* x,const bf* w,const bf* z,const long long* b,const bool* v,float* l,float* p,float* q){move12::assign<4,40>(n,x,w,z,b,v,l,p,q);}

extern "C" __global__ void chess_dsq4_40(int n,const float* l,const float* g,const float* p,const float* q,const long long* b,bf* dx,bf* dw,bf* dz){move12::grad<4,40>(n,l,g,p,q,b,dx,dw,dz);}

extern "C" __global__ void chess_sq6_40(int n,const bf* x,const bf* w,const bf* z,const long long* b,const bool* v,float* l,float* p,float* q){move12::assign<6,40>(n,x,w,z,b,v,l,p,q);}

extern "C" __global__ void chess_dsq6_40(int n,const float* l,const float* g,const float* p,const float* q,const long long* b,bf* dx,bf* dw,bf* dz){move12::grad<6,40>(n,l,g,p,q,b,dx,dw,dz);}

extern "C" __global__ void vote40(int n,const bf* x,const bf* s,const bool* v,float* p,bf* y){move12::vote<40,false>(n,x,s,v,p,y,nullptr,nullptr,nullptr);}

extern "C" __global__ void dvote40(int n,const bf* x,const bool* v,float* p,const bf* dy,bf* dx,bf* ds){move12::vote<40,true>(n,x,nullptr,v,p,nullptr,dy,dx,ds);}

extern "C" __global__ void chess_sq4_56(int n,const bf* x,const bf* w,const bf* z,const long long* b,const bool* v,float* l,float* p,float* q){move12::assign<4,56>(n,x,w,z,b,v,l,p,q);}

extern "C" __global__ void chess_dsq4_56(int n,const float* l,const float* g,const float* p,const float* q,const long long* b,bf* dx,bf* dw,bf* dz){move12::grad<4,56>(n,l,g,p,q,b,dx,dw,dz);}

extern "C" __global__ void chess_sq6_56(int n,const bf* x,const bf* w,const bf* z,const long long* b,const bool* v,float* l,float* p,float* q){move12::assign<6,56>(n,x,w,z,b,v,l,p,q);}

extern "C" __global__ void chess_dsq6_56(int n,const float* l,const float* g,const float* p,const float* q,const long long* b,bf* dx,bf* dw,bf* dz){move12::grad<6,56>(n,l,g,p,q,b,dx,dw,dz);}

extern "C" __global__ void vote56(int n,const bf* x,const bf* s,const bool* v,float* p,bf* y){move12::vote<56,false>(n,x,s,v,p,y,nullptr,nullptr,nullptr);}

extern "C" __global__ void dvote56(int n,const bf* x,const bool* v,float* p,const bf* dy,bf* dx,bf* ds){move12::vote<56,true>(n,x,nullptr,v,p,nullptr,dy,dx,ds);}

extern "C" __global__ void chess_sq4_128(int n,const bf* x,const bf* w,const bf* z,const long long* b,const bool* v,float* l,float* p,float* q){move12::assign<4,128>(n,x,w,z,b,v,l,p,q);}

extern "C" __global__ void chess_dsq4_128(int n,const float* l,const float* g,const float* p,const float* q,const long long* b,bf* dx,bf* dw,bf* dz){move12::grad<4,128>(n,l,g,p,q,b,dx,dw,dz);}

extern "C" __global__ void chess_sq6_128(int n,const bf* x,const bf* w,const bf* z,const long long* b,const bool* v,float* l,float* p,float* q){move12::assign<6,128>(n,x,w,z,b,v,l,p,q);}

extern "C" __global__ void chess_dsq6_128(int n,const float* l,const float* g,const float* p,const float* q,const long long* b,bf* dx,bf* dw,bf* dz){move12::grad<6,128>(n,l,g,p,q,b,dx,dw,dz);}

extern "C" __global__ void vote128(int n,const bf* x,const bf* s,const bool* v,float* p,bf* y){move12::vote<128,false>(n,x,s,v,p,y,nullptr,nullptr,nullptr);}

extern "C" __global__ void dvote128(int n,const bf* x,const bool* v,float* p,const bf* dy,bf* dx,bf* ds){move12::vote<128,true>(n,x,nullptr,v,p,nullptr,dy,dx,ds);}

// The original bit planes already encode each square's membership.
// One warp builds both L2-normalized overlap vectors for a move.
namespace affinity12 {
__device__ int value(const unsigned char* bits,int plane,int s){
    return (bits[plane*8+s/8]>>(s%8))&1;
}
}
extern "C" __global__ void chess_vectors12(int n,const unsigned char* bits,bf* dst){
    int t=blockIdx.x*256+threadIdx.x,r=t/32,j=t%32;
    if(r>=n)return;
    const unsigned char* p=bits+448*r;
    float a[2],b[2];
    #pragma unroll
    for(int k=0;k<2;k++){
        using affinity12::value;
        int s=j+32*k;
        a[k]=value(p,3,s)+value(p,11,s)+value(p,8,s);
        b[k]=value(p,4,s)+value(p,7,s)+value(p,10,s)+value(p,13,s);
    }
    float u=rsqrtf(fmaxf(1.f,sum32(a[0]*a[0]+a[1]*a[1])));
    float v=rsqrtf(fmaxf(1.f,sum32(b[0]*b[0]+b[1]*b[1])));
    #pragma unroll
    for(int k=0;k<2;k++){
        dst[r*64+j+32*k]=pack(a[k]*u);
        dst[(n+r)*64+j+32*k]=pack(b[k]*v);
    }
}
namespace affinity12 {
template<int M> __device__ void project(int n,const bf* dots,const long long* ids,const bool* live,
 const bf* w,bf* features,bf* bias){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n)return;
    int board=i/(M*M),row=i/M%M,col=i%M;
    int a=ids[board*M+row],b=ids[board*M+col];
    bool valid=row!=col&&live[board*M+col];
    float f0=(a>>6)==(b>>6),f1=(a&63)==(b&63),f2=fp(dots[i]),f3=fp(dots[n+i]);
    // Store zero features for masked pairs. This also masks the weight gradient.
    features[i*4]=valid?pack(f0):0;features[i*4+1]=valid?pack(f1):0;
    features[i*4+2]=valid?dots[i]:0;features[i*4+3]=valid?dots[n+i]:0;
    #pragma unroll
    for(int h=0;h<4;h++){
        float score=f0*fp(w[h*4])+f1*fp(w[h*4+1])+f2*fp(w[h*4+2])+f3*fp(w[h*4+3]);
        bias[((board*4+h)*M+row)*M+col]=valid?pack(score):pack(-10000.f);
    }
}
// Reduce directly in FP32, avoiding a transpose and flattened temporary.
template<int M> __device__ void reduce(int n,const bf* dy,const bf* features,float* parts){
    int i=blockIdx.x*256+threadIdx.x,j=threadIdx.x%32;
    int board=i/(M*M),pair=i%(M*M);
    float g[4];
    #pragma unroll
    for(int h=0;h<4;h++)g[h]=i<n?fp(dy[(board*4+h)*M*M+pair]):0.f;
    #pragma unroll
    for(int f=0;f<4;f++){
        float x=i<n?fp(features[4*i+f]):0.f;
        #pragma unroll
        for(int h=0;h<4;h++){
            float s=sum32(g[h]*x);
            if(!j&&i<n)parts[(i/32)*16+h*4+f]=s;
        }
    }
}
}

extern "C" __global__ void aff12_40(int n,const bf* d,const long long* i,const bool* l,const bf* w,bf* f,bf* y){
    affinity12::project<40>(n,d,i,l,w,f,y);
}
extern "C" __global__ void daff12_40(int n,const bf* dy,const bf* f,float* p){
    affinity12::reduce<40>(n,dy,f,p);
}

extern "C" __global__ void aff12_56(int n,const bf* d,const long long* i,const bool* l,const bf* w,bf* f,bf* y){
    affinity12::project<56>(n,d,i,l,w,f,y);
}
extern "C" __global__ void daff12_56(int n,const bf* dy,const bf* f,float* p){
    affinity12::reduce<56>(n,dy,f,p);
}

extern "C" __global__ void aff12_128(int n,const bf* d,const long long* i,const bool* l,const bf* w,bf* f,bf* y){
    affinity12::project<128>(n,d,i,l,w,f,y);
}
extern "C" __global__ void daff12_128(int n,const bf* dy,const bf* f,float* p){
    affinity12::reduce<128>(n,dy,f,p);
}

// Multiply 24 bitboards by 64x12 piece embeddings without materializing a
// [moves,24,64] matrix. The second moment only uses planes zero and four.
namespace ledger12 {
using namespace planes;
__device__ __forceinline__ U rhs(const bf* x,int r,int c){
    return c<12?join(x[r*12+c],x[(r+1)*12+c]):0;
}
template<int F> __device__ void project(const unsigned char* p,const bf* x,bf* y){
    int g=(threadIdx.x>>2)&7,l=2*(threadIdx.x&3);
    #pragma unroll
    for(int f=0;f<F;f+=16){
        float v[2][4]={};
        #pragma unroll
        for(int k=0;k<64;k+=16){
            int j=k+l,a=F==2?g*4:f+g;
            U u=g+f<F?row(p,a,j):0,w=g+f<F?row(p,a,j+8):0;
            U t=g+f+8<F?row(p,a+8,j):0,z=g+f+8<F?row(p,a+8,j+8):0;
            #pragma unroll
            for(int h=0;h<2;h++)mma(v[h],u,t,w,z,rhs(x,j,h*8+g),rhs(x,j+8,h*8+g));
        }
        #pragma unroll
        for(int h=0;h<2;h++){
            int c=h*8+l;
            if(c<12&&f+g<F){
                bf* d=y+(f+g)*12+c;
                d[0]=pack(v[h][0]);d[1]=pack(v[h][1]);
                if(f+g+8<F){d[96]=pack(v[h][2]);d[97]=pack(v[h][3]);}
            }
        }
    }
}
template<int F> __device__ __forceinline__ U column(const unsigned char* bits,int k,int s){
    const unsigned char* p=bits+448*(k/F);
    if(F==24)return col(p,k%24,s);
    return binary(((p[s/8]>>(s%8))&1)|(((p[32+s/8]>>(s%8))&1)<<1));
}
// Widen the accumulator to FP32 for the entire board. The transpose is
// implicit in column(). Each warp writes a disjoint 16-square tile.
template<int F,int M> __device__ void transpose(const unsigned char* bits,const bf* dy,int start,bf* dx){
    int g=(threadIdx.x>>2)&7,l=2*(threadIdx.x&3),s=start+g;
    float v[2][4]={};
    #pragma unroll 2
    for(int k=0;k<F*M;k+=16){
        int j=k+l;
        U a=column<F>(bits,j,s),b=column<F>(bits,j,s+8);
        U c=column<F>(bits,j+8,s),d=column<F>(bits,j+8,s+8);
        #pragma unroll
        for(int h=0;h<2;h++)mma(v[h],a,b,c,d,rhs(dy,j,h*8+g),rhs(dy,j+8,h*8+g));
    }
    #pragma unroll
    for(int h=0;h<2;h++){
        int c=8*h+l;
        if(c<12){
            bf* y=dx+s*12+c;
            y[0]=pack(v[h][0]);y[1]=pack(v[h][1]);y[96]=pack(v[h][2]);y[97]=pack(v[h][3]);
        }
    }
}
template<int M> __device__ void fwd(int n,const unsigned char* bits,const bf* x,const bf* x2,bf* y,bf* y2){
    int r=blockIdx.x*8+threadIdx.x/32;
    if(r>=n)return;
    int off=r/M*768;
    project<24>(bits+448*r,x+off,y+288*r);
    project<2>(bits+448*r,x2+off,y2+24*r);
}
template<int M> __device__ void bwd(int n,const unsigned char* bits,const bf* dy,const bf* dy2,bf* dx,bf* dx2){
    int r=blockIdx.x*8+threadIdx.x/32;
    if(r>=n)return;
    int b=r/4,s=(r%4)*16;
    transpose<24,M>(bits+b*M*448,dy+288*b*M,s,dx+b*768);
    transpose<2,M>(bits+b*M*448,dy2+24*b*M,s,dx2+b*768);
}
}

extern "C" __global__ void chess_mom40(int n,const unsigned char* b,const bf* x,const bf* y,bf* u,bf* v){ledger12::fwd<40>(n,b,x,y,u,v);}

extern "C" __global__ void chess_dmom40(int n,const unsigned char* b,const bf* x,const bf* y,bf* u,bf* v){ledger12::bwd<40>(n,b,x,y,u,v);}

extern "C" __global__ void chess_mom56(int n,const unsigned char* b,const bf* x,const bf* y,bf* u,bf* v){ledger12::fwd<56>(n,b,x,y,u,v);}

extern "C" __global__ void chess_dmom56(int n,const unsigned char* b,const bf* x,const bf* y,bf* u,bf* v){ledger12::bwd<56>(n,b,x,y,u,v);}

extern "C" __global__ void chess_mom128(int n,const unsigned char* b,const bf* x,const bf* y,bf* u,bf* v){ledger12::fwd<128>(n,b,x,y,u,v);}

extern "C" __global__ void chess_dmom128(int n,const unsigned char* b,const bf* x,const bf* y,bf* u,bf* v){ledger12::bwd<128>(n,b,x,y,u,v);}

// Rook Metal 13. Recover inverse RMS in the same warp that consumes it.
// A block processes eight complete rows. Host validation excludes partial blocks.
extern "C" __global__ void residual13(int n,const float* x,const float* w,
        const float* skip,const bf* dy,float* dx,bf* du,float* dw){
    __shared__ float part[8][96];
    int row=blockIdx.x*8+(threadIdx.x>>5), lane=threadIdx.x&31;
    float a[3],d[3],ss=0,dot=0;
    #pragma unroll
    for(int k=0;k<3;k++){
        int j=lane+32*k,i=row*96+j;
        a[k]=x[i];d[k]=fp(dy[i])*w[j];
        ss+=a[k]*a[k];dot+=a[k]*d[k];
    }
    float inv=rsqrtf(sum32(ss)/96.f+1.e-5f);
    dot=sum32(dot)*inv*inv/96.f;
    #pragma unroll
    for(int k=0;k<3;k++){
        int j=lane+32*k,i=row*96+j;
        part[threadIdx.x>>5][j]=fp(dy[i])*a[k]*inv;
        float v=skip[i]+inv*(d[k]-a[k]*dot);
        dx[i]=v;du[i]=pack(v);
    }
    __syncthreads();
    if(threadIdx.x<96){
        float v=0;
        #pragma unroll
        for(int k=0;k<8;k++)v+=part[k][threadIdx.x];
        dw[blockIdx.x*96+threadIdx.x]=v;
    }
}
extern "C" __global__ void norm_pool13(int n,const float* x,const float* w,
        const bf* dy,const float* dm,float* dx,float* dw){
    __shared__ float part[8][96];
    int row=blockIdx.x*8+(threadIdx.x>>5),lane=threadIdx.x&31;
    float a[3],d[3],ss=0,dot=0;
    #pragma unroll
    for(int k=0;k<3;k++){
        int j=lane+32*k,i=row*96+j;
        float g=fp(dy[i])+dm[row*4+j/24]/24.f;
        a[k]=x[i];d[k]=g*w[j];
        ss+=a[k]*a[k];dot+=a[k]*d[k];
        part[threadIdx.x>>5][j]=g*a[k];
    }
    float inv=rsqrtf(sum32(ss)/96.f+1.e-5f);
    dot=sum32(dot)*inv*inv/96.f;
    #pragma unroll
    for(int k=0;k<3;k++){
        int j=lane+32*k;
        part[threadIdx.x>>5][j]*=inv;
        dx[row*96+j]=inv*(d[k]-a[k]*dot);
    }
    __syncthreads();
    if(threadIdx.x<96){
        float v=0;
        #pragma unroll
        for(int k=0;k<8;k++)v+=part[k][threadIdx.x];
        dw[blockIdx.x*96+threadIdx.x]=v;
    }
}
extern "C" __global__ void token_qkv13(int n,const bf* x,const float* qw,const float* kw,
        const bf* dq,const bf* dk,const bf* dv,bf* dx,float* dw){
    __shared__ float part[8][48];
    int warp=threadIdx.x>>5,h=blockIdx.x*8+warp,j=threadIdx.x&31;
    int src=(h>>2)*288+(h&3)*24+j,dst=h*24+j;
    float a=0,b=0,g=0,f=0;
    if(j<24){a=fp(x[src]);b=fp(x[src+96]);g=fp(dq[dst]);f=fp(dk[dst]);}
    float r=j<24?g*qw[j]:0,s=j<24?f*kw[j]:0;
    float u=rsqrtf(sum32(a*a)/24.f+1.e-5f),v=rsqrtf(sum32(b*b)/24.f+1.e-5f);
    float da=sum32(r*a)*u*u/24.f,db=sum32(s*b)*v*v/24.f;
    if(j<24){
        dx[src]=pack(u*(r-a*da));dx[src+96]=pack(v*(s-b*db));dx[src+192]=dv[dst];
        part[warp][j]=g*a*u;part[warp][j+24]=f*b*v;
    }
    __syncthreads();
    if(threadIdx.x<48){
        float v=0;
        #pragma unroll
        for(int i=0;i<8;i++)v+=part[i][threadIdx.x];
        dw[blockIdx.x*48+threadIdx.x]=v;
    }
}
