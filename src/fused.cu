// Rook Metal BF16 reference kernels for the 96-wide, four-head Hinge transformer.
// NVRTC, no toolkit headers. FP32 reductions and round-to-nearest-even BF16.
using bf = unsigned short;
__device__ __forceinline__ float fp(bf a){return __uint_as_float(unsigned(a)<<16);}
__device__ __forceinline__ bf pack(float f){
    bf a;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(a) : "f"(f));
    return a;
}
__device__ __forceinline__ float sum32(float a){
    #pragma unroll
    for(int offset=16;offset;offset>>=1)a+=__shfl_xor_sync(0xffffffff,a,offset);
    return a;
}
// One warp handles a 24-channel head. Eight inactive lanes still participate
// in all warp reductions. Output order is [board,head,square,channel].
extern "C" __global__ void normalize_qkv(int heads,const bf* x,const float* qw,
        const float* kw,bf* q,bf* k,bf* v,float* inv){
    int t=blockIdx.x*blockDim.x+threadIdx.x,h=t>>5,j=t&31;
    if(h>=heads)return;
    int src=(h>>2)*288+(h&3)*24+j;
    int dst=((h>>8)*256+(h&3)*64+((h>>2)&63))*24+j;
    float a=j<24?fp(x[src]):0.f,b=j<24?fp(x[src+96]):0.f;
    float u=rsqrtf(sum32(a*a)/24.f+1.e-5f),w=rsqrtf(sum32(b*b)/24.f+1.e-5f);
    if(!j){inv[h*2]=u;inv[h*2+1]=w;}
    if(j<24){
        q[dst]=pack(a*u*qw[j]);k[dst]=pack(b*w*kw[j]);v[dst]=x[src+192];
    }
}
extern "C" __global__ void reverse_qkv(int heads,const bf* x,const float* qw,
        const float* kw,const bf* dq,const bf* dk,const bf* dv,const float* inv,bf* dx,float* partial){
    int t=blockIdx.x*blockDim.x+threadIdx.x,h=t>>5,j=t&31;
    if(h>=heads)return;
    int src=(h>>2)*288+(h&3)*24+j;
    int dst=((h>>8)*256+(h&3)*64+((h>>2)&63))*24+j;
    float u=inv[h*2],w=inv[h*2+1];
    float a=0,b=0,r=0,s=0;
    if(j<24){
        a=fp(x[src])*u;b=fp(x[src+96])*w;
        float g=fp(dq[dst]),f=fp(dk[dst]);
        r=g*qw[j];s=f*kw[j];
        partial[h*48+j]=a*g;partial[h*48+24+j]=b*f;
        dx[src+192]=dv[dst];
    }
    float da=sum32(r*a)/24.f,db=sum32(s*b)/24.f;
    if(j<24){dx[src]=pack(u*(r-a*da));dx[src+96]=pack(w*(s-b*db));}
}
// Keep the intermediate BF16 rounding of PyTorch silu(g) * u.
extern "C" __global__ void swiglu(int n,const bf* x,bf* y){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int j=i+i/192*192;
    float g=fp(x[j]),s=1.f/(1.f+expf(-g));
    y[i]=pack(fp(pack(g*s))*fp(x[j+192]));
}
extern "C" __global__ void reverse_swiglu(int n,const bf* x,const bf* dy,bf* dx){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int j=i+i/192*192;
    float g=fp(x[j]),s=1.f/(1.f+expf(-g)),d=fp(dy[i]);
    dx[j]=pack(fp(pack(d*fp(x[j+192])))*s*(1.f+g*(1.f-s)));
    dx[j+192]=pack(d*fp(pack(g*s)));
}
