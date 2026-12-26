// One warp per 64-square attention row. Preserve the two BF16 bias roundings.
extern "C" __global__ void chess_prob(int rows,const float* score,const bf* board,
       const float* edges,bf* prob,float* full){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t/32;
    if(r>=rows)return;
    int i=r*64+(t&31);
    float a=score[i]*0.20412414523f+fp(pack(fp(board[i])+fp(pack(edges[i]))));
    float b=score[i+32]*0.20412414523f+fp(pack(fp(board[i+32])+fp(pack(edges[i+32]))));
    float mx=fmaxf(a,b);
    #pragma unroll
    for(int k=16;k;k/=2)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,k));
    a=expf(a-mx); b=expf(b-mx);
    float s=1.f/sum32(a+b);
    full[i]=a*s;full[i+32]=b*s;
    prob[i]=pack(a*s);prob[i+32]=pack(b*s);
}
extern "C" __global__ void chess_grad(int rows,const float* p,const float* dp,
        bf* ds,bf* db,float* de){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t/32;
    if(r>=rows)return;
    int i=r*64+(t&31);
    float avg=sum32(p[i]*dp[i]+p[i+32]*dp[i+32]);
    #pragma unroll
    for(int j=i;j<=i+32;j+=32){
        float g=p[j]*(dp[j]-avg);
        db[j]=pack(g);de[j]=fp(db[j]);ds[j]=pack(g*0.20412414523f);
    }
}
extern "C" __global__ void bias_only(int n,const bf* board,const float* edge,bf* bias){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)bias[i]=pack(fp(board[i])+fp(pack(edge[i])));
}
// Fuse the residual addition and pre-FFN RMSNorm. Three attributes per lane.
extern "C" __global__ void residual(int rows,const float* x,const bf* update,
        const float* w,float* y,float* z,float* inv){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t/32;
    if(r>=rows)return;
    int j=t&31,i=r*96+j;
    float a=x[i]+fp(update[i]),b=x[i+32]+fp(update[i+32]),c=x[i+64]+fp(update[i+64]);
    float s=rsqrtf(sum32(a*a+b*b+c*c)/96.f+1.e-5f);
    if(!j)inv[r]=s;
    y[i]=a;y[i+32]=b;y[i+64]=c;
    z[i]=a*s*w[j];z[i+32]=b*s*w[j+32];z[i+64]=c*s*w[j+64];
}
extern "C" __global__ void residual_grad(int rows,const float* y,const float* inv,const float* w,
        const float* dy,const float* dz,float* dx,bf* du,float* dw){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t/32;
    if(r>=rows)return;
    int j=t&31,i=r*96+j;
    float s=inv[r],a[3],g[3],sum=0;
    #pragma unroll
    for(int k=0;k<3;k++){
        int p=i+32*k;
        a[k]=y[p]*s;g[k]=dz[p]*w[j+32*k];sum+=g[k]*a[k];dw[p]=dz[p]*a[k];
    }
    sum=sum32(sum)/96.f;
    #pragma unroll
    for(int k=0;k<3;k++){
        int p=i+32*k;
        float d=dy[p]+s*(g[k]-sum*a[k]);
        dx[p]=d;du[p]=pack(d);
    }
}
