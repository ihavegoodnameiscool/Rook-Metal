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
