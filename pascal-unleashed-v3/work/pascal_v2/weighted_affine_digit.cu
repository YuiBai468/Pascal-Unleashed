#ifndef PU_AFFINE_SEED_RUNTIME
extern "C" __global__ __launch_bounds__(128) void affine_coefficients_to_digits(const float* input,
    signed char* high,signed char* mixed,float* scale,const unsigned short* lookup,
    int last,float inverse_step,float balance,int side,unsigned int* invalid) {
    if (*invalid) return;
    constexpr int size=128;
    __shared__ float peaks[4],gain;
    const int id=threadIdx.x,row=blockIdx.x,at=row*size+id,lane=id%32,warp=id/32;
    const float value=__ldg(input+at)*(((id<size/2)==(side==1))?balance:__frcp_rn(balance));
    float peak=fabsf(value);
    #pragma unroll
    for (int distance=16;distance;distance>>=1) peak=fmaxf(peak,__shfl_down_sync(0xffffffff,peak,distance));
    if (!lane) peaks[warp]=peak;
    __syncthreads();
    if (!id) {
        peak=fmaxf(fmaxf(peaks[0],peaks[1]),fmaxf(peaks[2],peaks[3]));
        const float row_scale=peak>0.f?peak*(1.f/127.f):1.f;
        scale[row]=row_scale;
        gain=inverse_step*__frcp_rn(row_scale);
    }
    __syncthreads();
    const int digit=__float2int_rn(fminf(last,fabsf(value)*gain));
    const unsigned short pair=__ldg(lookup+digit);
    const int sign=value<0.f?-1:1;
    high[at]=sign*static_cast<signed char>(pair);
    mixed[at]=sign*static_cast<signed char>(pair>>8);
}
#endif

#ifdef PU_AFFINE_CORRECTION_WARP
struct CorrectionSide {
    const float4* input;
    unsigned int *high,*mixed;
    float* scale;
    const unsigned short* lookup;
    const float2* dense_scale;
};

template<int Warps,bool StoreFactors=false,bool StoreRawScale=true,int Layout=0>
__device__ __forceinline__ void pack_correction_warp(CorrectionSide side,int last,float inverse_step,float balance,
    int operand,unsigned int* invalid,float* factors=nullptr,float fold_weight=1.f) {
    const int lane=threadIdx.x%32,row=blockIdx.x*Warps+threadIdx.x/32,at=row*32+lane;
    // A different warp can set the guard while this row is being packed.
    const unsigned int flag=!lane?*invalid:0;
    if (__shfl_sync(0xffffffff,flag,0)) return;
    const float factor=((lane<16)==(operand==1))?balance:__frcp_rn(balance);
    const float4 v=__ldg(side.input+at);
    const float value[4]={v.x*factor,v.y*factor,v.z*factor,v.w*factor};
    float peak=fmaxf(fmaxf(fabsf(value[0]),fabsf(value[1])),fmaxf(fabsf(value[2]),fabsf(value[3])));
    #pragma unroll
    for (int distance=16;distance;distance>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,distance));
    const float scale=peak>0.f?peak*(1.f/127.f):1.f;
    if (!lane) {
        const float raw_scale=peak>0.f?scale:0.f;
        if (StoreRawScale) side.scale[row]=raw_scale;
        const float dense_scale=__ldg(&side.dense_scale[row].x);
        if (peak>0.f && scale>PU_AFFINE_SEED_SCALE_LIMIT*dense_scale) atomicOr(invalid,32u);
        if (StoreFactors) {
            // Preserve the order of multiplications used by the seed on each side.
            const float side_scale=operand==1?fold_weight*raw_scale:raw_scale;
            factors[row]=side_scale*__frcp_rn(dense_scale);
        }
    }
    const float gain=inverse_step*__frcp_rn(scale);
    unsigned int high=0,mixed=0;
    #pragma unroll
    for (int i=0;i<4;++i) {
        const int digit=__float2int_rn(fminf(last,fabsf(value[i])*gain));
        const unsigned short pair=__ldg(side.lookup+digit);
        const int sign=value[i]<0.f?-1:1;
        high|=(sign*static_cast<signed char>(pair)&255u)<<(8*i);
        mixed|=(sign*static_cast<signed char>(pair>>8)&255u)<<(8*i);
    }
    const int destination=Layout==1?(row&~3)*32+4*lane+row%4:
                          Layout==2?(row&~127)*32+128*lane+row%128:at;
    side.high[destination]=high;
    side.mixed[destination]=mixed;
}

#define AFFINE_WARP_CORRECTION(name,warps) \
extern "C" __global__ __launch_bounds__(warps*32) void name(const float4* a,const float4* b, \
    unsigned int* ah,unsigned int* ag,unsigned int* bh,unsigned int* bg,float* cas,float* cbs, \
    const unsigned short* book_a,const unsigned short* book_b,const float2* sa,const float2* sb, \
    int last,float gain,float balance,unsigned int* invalid) { \
    const CorrectionSide side=blockIdx.y?CorrectionSide{b,bh,bg,cbs,book_b,sb}:CorrectionSide{a,ah,ag,cas,book_a,sa}; \
    pack_correction_warp<warps>(side,last,gain,balance,blockIdx.y+1,invalid); \
}
AFFINE_WARP_CORRECTION(affine_correction_warp8,8)
#ifdef PU_AFFINE_SCALE_FACTORS
extern "C" __global__ __launch_bounds__(256) void affine_correction_warp8_factors(
    const float4* a,const float4* b,unsigned int* ah,unsigned int* ag,unsigned int* bh,unsigned int* bg,
    float* cas,float* cbs,const unsigned short* book_a,const unsigned short* book_b,
    const float2* sa,const float2* sb,int last,float gain,float balance,unsigned int* invalid,
    float* factors_a,float* factors_b,float dense_ratio,float dense_weight,float correction_weight) {
    const bool right=blockIdx.y!=0;
    const CorrectionSide side=right?CorrectionSide{b,bh,bg,cbs,book_b,sb}:CorrectionSide{a,ah,ag,cas,book_a,sa};
#ifdef PU_AFFINE_SEED_RUNTIME
    constexpr bool store_raw_scale=false;
#else
    constexpr bool store_raw_scale=true;
#endif
    pack_correction_warp<8,true,store_raw_scale>(side,last,gain,balance,right?2:1,invalid,right?factors_b:factors_a,
                                               correction_weight/(dense_ratio*dense_weight));
}
#ifdef PU_AFFINE_CORRECTION_LAYOUT
#define AFFINE_CORRECTION_LAYOUT(name,layout) \
extern "C" __global__ __launch_bounds__(256) void affine_correction_warp8_factors_##name( \
    const float4* a,const float4* b,unsigned int* ah,unsigned int* ag,unsigned int* bh,unsigned int* bg, \
    float* cas,float* cbs,const unsigned short* book_a,const unsigned short* book_b, \
    const float2* sa,const float2* sb,int last,float gain,float balance,unsigned int* invalid, \
    float* factors_a,float* factors_b,float dense_ratio,float dense_weight,float correction_weight) { \
    const bool right=blockIdx.y!=0; \
    const CorrectionSide side=right?CorrectionSide{b,bh,bg,cbs,book_b,sb}:CorrectionSide{a,ah,ag,cas,book_a,sa}; \
    pack_correction_warp<8,true,true,layout>(side,last,gain,balance,right?2:1,invalid,right?factors_b:factors_a, \
                                           correction_weight/(dense_ratio*dense_weight)); \
}
AFFINE_CORRECTION_LAYOUT(interleaved,1)
AFFINE_CORRECTION_LAYOUT(panel,2)
#endif
#endif
#ifndef PU_AFFINE_SEED_RUNTIME
AFFINE_WARP_CORRECTION(affine_correction_warp2,2)
AFFINE_WARP_CORRECTION(affine_correction_warp4,4)
#endif
#endif

#ifndef PU_AFFINE_SEED_RUNTIME
template<int Shift,int CorrectionWords=8,int CorrectionUnroll=2>
struct AffineDigitInit {
    const int *ah,*ag,*bh,*bg;
    unsigned int* partial;
    int ratio;

    __device__ __forceinline__ void operator()(int (&left)[2][8][128],int (&right)[2][8][128],
        int tid,int r,int c,int first_row,int first_col,int (&)[8][8]) const {
        constexpr int words=CorrectionWords, rows=16, cols=16, width=8, threads=256, depth_words=32;
        // Larger correction panels borrow the partial tile until the integer product is ready.
        auto& panels=*reinterpret_cast<int (*)[2][words][128]>(partial);
        auto& tile_a=words==8?*reinterpret_cast<int (*)[words][128]>(left[0]):panels[0];
        auto& tile_b=words==8?*reinterpret_cast<int (*)[words][128]>(right[0]):panels[1];
        int result[width][width]{};
        #pragma unroll 1
        for (int plane=0;plane<2;++plane) {
            const int* a=plane?ag:ah;
            const int* b=plane?bg:bh;
            int4 av[words/8],bv[words/8];
            #pragma unroll 1
            for (int start=0;start<depth_words;start+=words) {
                fetch_weighted<rows,width,words,threads>(a,first_row,start,depth_words,tid,av);
                fetch_weighted<cols,width,words,threads>(b,first_col,start,depth_words,tid,bv);
                stage_weighted<rows,width,words,threads,Shift>(tile_a,tid,av);
                stage_weighted<cols,width,words,threads,Shift>(tile_b,tid,bv);
                __syncthreads();
                #pragma unroll CorrectionUnroll
                for (int word=0;word<words;++word) {
                    int x[width],y[width];
                    read_weighted<rows,width,words,Shift>(tile_a,word,r,x);
                    read_weighted<cols,width,words,Shift>(tile_b,word,c,y);
                    accumulate_word(x,y,result);
                }
                __syncthreads();
            }
            if (!plane) {
                #pragma unroll
                for (int i=0;i<width;++i) {
                    #pragma unroll
                    for (int j=0;j<width;++j) result[i][j]*=ratio;
                }
            }
        }
        #pragma unroll
        for (int i=0;i<width;++i) {
            #pragma unroll
            for (int j=0;j<width;j+=2) {
                // The fixed scale keeps even the largest possible correction digit sum in binary16 range.
                const auto lo=encode_affine_half(result[i][j]*(1.f/1024.f));
                const auto hi=encode_affine_half(result[i][j+1]*(1.f/1024.f));
                partial[(4*i+j/2)*threads+tid]=static_cast<unsigned int>(lo)|(static_cast<unsigned int>(hi)<<16);
            }
        }
    }
};

struct AffineDigitStore {
    const unsigned int* partial;
    const float *as,*bs;
    float weight;

    template<int RV,int CV>
    __device__ __forceinline__ void operator()(const int (&accum)[RV][CV],const float2* sa,const float2* sb,
        float* out,int n,int first_row,int col,float main_weight) const {
        constexpr int threads=256;
        float col_scale[CV],adjust[CV];
        #pragma unroll
        for (int j=0;j<CV;++j) {
            col_scale[j]=__ldg(&sb[col+j].x);
            adjust[j]=__ldg(bs+col+j);
        }
        #pragma unroll
        for (int i=0;i<RV;++i) {
            const int row=first_row+i;
            const float scale=__ldg(&sa[row].x)*main_weight;
            const float correction=__ldg(as+row)*(weight*1024.f);
            #pragma unroll
            for (int j=0;j<CV;j+=4) {
                const unsigned int x=partial[(4*i+j/2)*threads+threadIdx.x];
                const unsigned int y=partial[(4*i+j/2+1)*threads+threadIdx.x];
                const float4 value=make_float4(
                    fmaf(scale*col_scale[j],accum[i][j],correction*adjust[j]*decode_plane_half(x)),
                    fmaf(scale*col_scale[j+1],accum[i][j+1],correction*adjust[j+1]*decode_plane_half(x>>16)),
                    fmaf(scale*col_scale[j+2],accum[i][j+2],correction*adjust[j+2]*decode_plane_half(y)),
                    fmaf(scale*col_scale[j+3],accum[i][j+3],correction*adjust[j+3]*decode_plane_half(y>>16)));
                *reinterpret_cast<float4*>(out+static_cast<size_t>(row)*n+col+j)=value;
            }
        }
    }
};

#define AFFINE_DIGIT_FUSED(name,shift,warp,by_row,unroll,correction_words,correction_unroll) \
extern "C" __global__ __launch_bounds__(256,2) void name(const int* ah,const int* ag,const int* bh,const int* bg, \
    const float2* sa,const float2* sb,float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    if (*invalid) return; \
    __shared__ __align__(16) unsigned int partial[8192]; \
    const AffineDigitInit<shift,correction_words,correction_unroll> init{cah,cag,cbh,cbg,partial,ratio}; \
    const AffineDigitStore store{partial,cas,cbs,weight}; \
    serial_weighted_dot<16,16,8,8,8,1,true,0,shift,4,0,AffineDigitStore,warp,by_row,unroll,decltype(init)>( \
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},store,init); \
}

AFFINE_DIGIT_FUSED(weighted_affine_digit_r16,2,16,false,2,8,2)
AFFINE_DIGIT_FUSED(weighted_affine_digit_r2,2,2,true,2,8,2)
AFFINE_DIGIT_FUSED(weighted_affine_digit_r4,2,4,false,2,8,2)
AFFINE_DIGIT_FUSED(weighted_affine_digit_r16_k64,2,16,false,2,16,2)
AFFINE_DIGIT_FUSED(weighted_affine_digit_r16_k128,2,16,false,2,32,2)
AFFINE_DIGIT_FUSED(weighted_affine_digit_r16_k128_u4,2,16,false,2,32,4)
AFFINE_DIGIT_FUSED(weighted_affine_digit_r2_k128,2,2,true,2,32,2)
#endif
