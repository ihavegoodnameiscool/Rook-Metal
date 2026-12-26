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
