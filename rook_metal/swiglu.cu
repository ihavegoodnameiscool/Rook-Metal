// Variable-width adaptation of src/fused.cu.
using bf = unsigned short;
__device__ __forceinline__ float fp(bf a){return __uint_as_float(unsigned(a)<<16);}
__device__ __forceinline__ bf pack(float f){
    bf a;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(a) : "f"(f));
    return a;
}
// Keep the intermediate BF16 rounding of PyTorch silu(g) * u.
extern "C" __global__ void swiglu(int n,int width,const bf* x,bf* y){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int j=i+i/width*width;
    float g=fp(x[j]),s=1.f/(1.f+expf(-g));
    y[i]=pack(fp(pack(g*s))*fp(x[j+width]));
}
extern "C" __global__ void reverse_swiglu(int n,int width,const bf* x,const bf* dy,bf* dx){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int j=i+i/width*width;
    float g=fp(x[j]),s=1.f/(1.f+expf(-g)),d=fp(dy[i]);
    dx[j]=pack(fp(pack(d*fp(x[j+width])))*s*(1.f+g*(1.f-s)));
    dx[j+width]=pack(d*fp(pack(g*s)));
}
