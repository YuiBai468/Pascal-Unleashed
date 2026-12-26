// One block per padded row. B is packed first so only its outlier mask is persistent.
// Input strides are in elements. Zero padding participates in the group identities.
template<int Segments>
__device__ void rect_pack(const void *src, unsigned long long rs, unsigned long long cs,
    int type,int rows,int k,int pitch,unsigned *hi,unsigned *lo,float2 *scale,float *coeff,
    unsigned *bmask,unsigned *bad,int side,const unsigned short *book,int last,float gain) {
    const int t=threadIdx.x, row=blockIdx.x, lane=t&31, groups=pitch/64;
    float raw[Segments][4],data[Segments][4], mins[Segments],maxs[Segments],sums[Segments];
    float radius=0,energy=0;
    // Complete 2048-coordinate blocks get a second orthogonal stage across
    // the 32 groups. Stride 65 avoids bank aliasing on the transposed read.
    __shared__ float mix[32][65];
    #pragma unroll
    for(int z=0;z<Segments;z++){
        int start=4*t+2048*z;
        #pragma unroll
        for(int j=0;j<4;j++){
            float x=(row<rows && start+j<k)?pu_read(src,row*rs+(start+j)*cs,type):0.f;
            if(!isfinite(x) || fabsf(x)>65504.f){atomicOr(bad,1u); x=0;}
            raw[z][j]=x;
            energy=fmaf(x,x,energy);
            data[z][j]=(pu_hash(start+j+71429u)&1u)?x:-x;
        }
        // Both operands use the same signed orthogonal 64-point Hadamard.
        // Inline the first two butterflies and shuffle only within a 16-lane group.
        float p=data[z][0]+data[z][1],q=data[z][0]-data[z][1];
        float u=data[z][2]+data[z][3],v=data[z][2]-data[z][3];
        data[z][0]=p+u;data[z][1]=q+v;data[z][2]=p-u;data[z][3]=q-v;
        #pragma unroll
        for(int j=0;j<4;j++){
            float x=data[z][j];
            #pragma unroll
            for(int d=1;d<16;d*=2){
                const float other=__shfl_xor_sync(0xffffffff,x,d);
                x=other+((t&d)?-x:x);
            }
            x*=.125f;
            // A very short tail would repeat a few quantization errors across
            // all 64 coordinates. Use identity on this final partial group.
            data[z][j]=(k-(start&~63)<16)?raw[z][j]:x;
        }
    }
    if (pitch==2048*Segments) {
        #pragma unroll
        for(int z=0;z<Segments;z++){
            __syncthreads();
            #pragma unroll
            for(int j=0;j<4;j++) mix[t/16][(t%16)*4+j]=data[z][j];
            __syncthreads();
            #pragma unroll
            for(int j=0;j<4;j++){
                float x=mix[lane][t/32+16*j];
                #pragma unroll
                for(int d=1;d<32;d*=2){
                    const float y=__shfl_xor_sync(0xffffffff,x,d);
                    x=y+((lane&d)?-x:x);
                }
                data[z][j]=x*0.1767766952966369f;
            }
        }
        #pragma unroll
        for (int d=1;d<Segments;d*=2) {
            #pragma unroll
            for(int z=0;z<Segments;z++) if(!(z&d)){
                #pragma unroll
                for(int j=0;j<4;j++){
                    float a=data[z][j],b=data[z+d][j];
                    data[z][j]=(a+b)*.7071067811865475f;
                    data[z+d][j]=(a-b)*.7071067811865475f;
                }
            }
        }
    }
    #pragma unroll
    for(int z=0;z<Segments;z++){
        float a=1e30f,b=-1e30f,sum=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            float x=data[z][j];
            a=fminf(a,x);b=fmaxf(b,x);sum+=x;
        }
        #pragma unroll
        for(int d=8;d;d>>=1){
            a=fminf(a,__shfl_xor_sync(0xffffffff,a,d));
            b=fmaxf(b,__shfl_xor_sync(0xffffffff,b,d));
            sum+=__shfl_xor_sync(0xffffffff,sum,d);
        }
        mins[z]=a; maxs[z]=b; sums[z]=sum; radius=fmaxf(radius,.5f*(b-a));
    }
    radius=fmaxf(radius,__shfl_xor_sync(0xffffffff,radius,16));
    for(int d=16;d;d>>=1) energy+=__shfl_down_sync(0xffffffff,energy,d);
    __shared__ float2 totals[16];
    __shared__ float range,limit,inv;
    if(!lane) totals[t/32]=make_float2(radius,energy);
    __syncthreads();
    if(t<32){
        radius=t<16?totals[t].x:0;
        energy=t<16?totals[t].y:0;
        for(int d=8;d;d>>=1){
            radius=fmaxf(radius,__shfl_down_sync(0xffffffff,radius,d));
            energy+=__shfl_down_sync(0xffffffff,energy,d);
        }
        if(!t){
            const float rms=sqrtf(energy/k);
            range=radius; limit=7.9999f*rms;
            if(radius>4.5f*rms) atomicOr(bad,16u);
            float s=radius>0?radius*(1.f/127):1.f;
            scale[row]=make_float2(s,0);
            inv=gain/s;
        }
    }
    __syncthreads();
    #pragma unroll
    for(int z=0;z<Segments;z++){
        int start=4*t+2048*z;
        if(start>=pitch) continue;
        float center=fmaxf(maxs[z]-range,fminf(0.f,mins[z]+range));
        if(!(t&15)){
            float sum=fmaf(-32.f,center,sums[z]);
            int at=row*groups*2+start/64;
            coeff[at]=side==1?center:sum;
            coeff[at+groups]=side==1?sum:center;
        }
        unsigned h=0,g=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            float v=data[z][j];
            if(fabsf(raw[z][j])>limit){
                if(side==2) atomicOr(bmask+start+j,2u);
                else if(bmask[start+j]) atomicOr(bad,8u);
            }
            float x=v-center;
            const int digit=__float2int_rn(fminf(last,fabsf(x)*inv));
            const int delta=__ldg(reinterpret_cast<const unsigned char*>(book)+digit);
            const int coarse=(digit+128)>>8;
            const unsigned short q=(((delta&3)+coarse-1)&255) | ((((delta>>2)+coarse-20)&255)<<8);
            const int sign=x<0?-1:1;
            h|=(unsigned(sign*int((signed char)q))&255u)<<(8*j);
            g|=(unsigned(sign*int((signed char)(q>>8)))&255u)<<(8*j);
        }
        hi[(row*pitch+start)/4]=h;
        lo[(row*pitch+start)/4]=g;
    }
}
#define PU_RECT_PACK(S) extern "C" __global__ __launch_bounds__(512) void rect_pack_##S( \
 const void *src,unsigned long long rs,unsigned long long cs,int type,int rows,int k,int pitch, \
 unsigned *hi,unsigned *lo,float2 *scale,float *coeff,unsigned *mask,unsigned *bad,int side, \
 const unsigned short *book,int last,float gain){ \
 rect_pack<S>(src,rs,cs,type,rows,k,pitch,hi,lo,scale,coeff,mask,bad,side,book,last,gain); }
PU_RECT_PACK(1)
PU_RECT_PACK(2)
PU_RECT_PACK(4)

// The K loop must use bounded prefetch: bitmask wrap only works for powers of two.
extern "C" __global__ __launch_bounds__(256,2)
void rect_dense(const int *ah,const int *ag,const int *bh,const int *bg,const float2 *sa,
    const float2 *sb,float *out,int n,int stride,int ratio,float weight){
    using Store=WeightedStoreOperation<true,32>;
    const int i=blockIdx.y*gridDim.x+blockIdx.x;
    const int tile=blockIdx.y<gridDim.y/4*4?
        (blockIdx.y/4*4+i%4)*gridDim.x+(i/4)%gridDim.x:i;
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,1,0,Store,2,true,4,WeightedInit,
         0,0,true,0,0,0,1,1,32,0,2>(ah,ag,bh,bg,sa,sb,out,n,stride,ratio,weight,{},Store{},WeightedInit{},tile);
}

// Use the same vector encoder for all M and N at common K widths.
#define PU_FAST_RECT(K,T) extern "C" __global__ __launch_bounds__(512) void fast_rect_##K( \
 const unsigned short* in, signed char* out,float* scales,const float* bp,const float* bt, \
 const unsigned short* lp,const unsigned short* lt,unsigned* bad,int margin,float p,float t){ \
 pack_sliding_row<T,4,0,false,512,true,K>(in,out,scales,bp,bt,lp,lt,bad,margin,p,t); }
PU_FAST_RECT(1024,192)
PU_FAST_RECT(1536,288)
PU_FAST_RECT(2048,384)
PU_FAST_RECT(2560,480)
PU_FAST_RECT(3072,576)
PU_FAST_RECT(3584,672)
PU_FAST_RECT(5120,832)
PU_FAST_RECT(6144,896)
PU_FAST_RECT(8192,1024)


// A single DP4A plane consumes B in the encoder's row layout, fusing FP32 recovery.
struct FastRowStore {
    const float *sa,*sb;
    __device__ __forceinline__ void operator()(const int (&acc)[8][8],const float2*,const float2*,
            float *out,int n,int r,int col,float) const {
        float bs[8];
        #pragma unroll
        for(int j=0;j<8;j++) bs[j]=__ldg(sb+weighted_output_column<32,8>(col,j));
        #pragma unroll
        for(int i=0;i<8;i++){
            float a=__ldg(sa+r+i);
            #pragma unroll
            for(int j=0;j<8;j+=4){
                int x=weighted_output_column<32,8>(col,j);
                *reinterpret_cast<float4*>(out+(size_t)(r+i)*n+x)=make_float4(
                   (a*bs[j])*acc[i][j],(a*bs[j+1])*acc[i][j+1],
                   (a*bs[j+2])*acc[i][j+2],(a*bs[j+3])*acc[i][j+3]);
            }
        }
    }
};

extern "C" __global__ __launch_bounds__(256,2)
void fast_square(const int* a,const int* b,const float* sa,const float* sb,float *out,
               int n,int words,const unsigned* bad){
    if(*bad) return;
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,FastRowStore,2,true,4,WeightedInit,
        0,0,true,0,0,0,1,1,32,32,2,true>(a,nullptr,b,nullptr,nullptr,nullptr,out,4096,1440,1,1.f,{},FastRowStore{sa,sb});
}


// Four-row bands increase reuse of B. For incomplete bands the final rows
// traverse normally; the grid always contains exactly ceil(M/128)*ceil(N/128) tiles.
extern "C" __global__ __launch_bounds__(256,2)
void fast_bands(const int* a,const int* b,const float* sa,const float* sb,float *out,
               int n,int words,const unsigned* bad){
    if(*bad) return;
    const int i=blockIdx.y*gridDim.x+blockIdx.x;
    const int tile=blockIdx.y<gridDim.y/4*4?
        (blockIdx.y/4*4+i%4)*gridDim.x+(i/4)%gridDim.x:i;
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,1,0,FastRowStore,2,true,4,WeightedInit,
        0,0,true,0,0,0,1,1,32,0,2,true>(a,nullptr,b,nullptr,nullptr,nullptr,out,n,words,1,1.f,{},FastRowStore{sa,sb},WeightedInit{},tile);
}

