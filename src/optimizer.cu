// Momentum, Nesterov and BF16 cast in one pass over packed matrix gradients.
extern "C" __global__ void momentum(int n,const float* g,float* buf,bf* update){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float v=fmaf(.05f,g[i]-buf[i],buf[i]);
    buf[i]=v;
    update[i]=pack(fmaf(.95f-1.f,v-g[i],v));
}
extern "C" __global__ void apply_muon(int n,float* params,const bf* direction,
        const float* factor,const float* lr){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)params[i]=fmaf(-lr[0]*factor[i],fp(direction[i]),params[i]);
}
