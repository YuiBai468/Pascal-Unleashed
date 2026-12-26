// Plain symmetric W8A8. Each block processes one row, with no calibration or correction.
extern "C" __global__ void quant(const float* x, signed char* q, float* scales, int k, int pitch, int rows){
    const int row=blockIdx.x, lane=threadIdx.x;
    float a=0;
    if(row<rows) for(int i=lane;i<k;i+=256) a=fmaxf(a,fabsf(x[row*k+i]));
    __shared__ float peak[8],scale;
    for(int d=16;d>0;d/=2) a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,d));
    if((lane&31)==0) peak[lane>>5]=a;
    __syncthreads();
    if(lane<32){
        a=lane<8?peak[lane]:0;
        for(int d=4;d>0;d/=2) a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,d));
        if(!lane) scales[row]=scale=(a>0?a/127.f:1.f);
    }
    __syncthreads();
    for(int i=lane;i<pitch;i+=256){
        float f=(row<rows && i<k)?x[row*k+i]/scale:0.f;
        q[row*pitch+i]=(signed char)__float2int_rn(fminf(127.f,fmaxf(-127.f,f)));
    }
}
extern "C" __global__ void unpack(const int* dots,const float* xs,const float* ws,const float* bias,float* out,int m,int n,int pitch){
    int j=blockIdx.x*256+threadIdx.x;
    if(j>=n)return;
    for (int i=blockIdx.y;i<m;i+=gridDim.y)
        out[i*n+j]=float(dots[i*pitch+j])*(xs[i]*ws[j])+(bias?bias[j]:0.f);
}
