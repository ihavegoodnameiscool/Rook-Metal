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
