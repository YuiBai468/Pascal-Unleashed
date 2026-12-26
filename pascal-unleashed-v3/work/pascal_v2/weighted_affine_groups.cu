__device__ __forceinline__ unsigned short encode_affine_half(float value) {
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

template<bool Half>
__device__ __forceinline__ void store_affine(void* destination,int index,float value) {
    if (Half) static_cast<unsigned short*>(destination)[index]=encode_affine_half(value);
    else static_cast<float*>(destination)[index]=value;
}

struct AffineCorrectionDigits {
    signed char *high,*mixed;
    float* ratios;
    const unsigned short* lookup;
    int last;
    float inverse_step,balance;
    float fold_weight=1.f;
};

__device__ __forceinline__ void store_affine_digits(AffineCorrectionDigits correction,int index,float value,float gain) {
    const int digit=__float2int_rn(fminf(correction.last,fabsf(value)*gain));
    const unsigned short pair=__ldg(correction.lookup+digit);
    const int sign=value<0.f?-1:1;
    correction.high[index]=sign*static_cast<signed char>(pair);
    correction.mixed[index]=sign*static_cast<signed char>(pair>>8);
}

enum AffinePackOptions { AffineInterval=32768, AffineRareTail=1, AffineHalfPairs=2, AffineBytePermute=4, AffineSignedLookup=8,
                         AffineSlabOutput=16, AffinePanelOutput=32, AffineDeltaLookup=64, AffineDeltaScalar=128,
                         AffinePackedSign=256, AffinePackedSignBits=512, AffinePackedSignColumns=1024
#ifdef PU_AFFINE_PACK_CACHE
                         ,AffineInputCG=2048, AffineInputCS=4096, AffineDigitsCG=8192, AffineDigitsCS=16384
#endif
                       };

#ifdef PU_AFFINE_PACK_CACHE
template<int Options>
__device__ __forceinline__ uint4 load_affine_input(const uint4* source) {
    if (Options&(AffineInputCG|AffineInputCS)) {
        const int4 packed=load_weighted_vector<(Options&AffineInputCG)?1:3>(reinterpret_cast<const int4*>(source));
        return make_uint4(packed.x,packed.y,packed.z,packed.w);
    }
    return __ldg(source);
}

template<int Options>
__device__ __forceinline__ void store_affine_pack(uint2* output,uint2 value) {
    if (Options&AffineDigitsCS) {
        asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(output),"r"(value.x),"r"(value.y) : "memory");
    } else if (Options&AffineDigitsCG) {
        asm volatile("st.global.cg.v2.u32 [%0], {%1,%2};" :: "l"(output),"r"(value.x),"r"(value.y) : "memory");
    } else {
        *output=value;
    }
}
#endif

#ifdef PU_AFFINE_FOLDED_PREPARE
__device__ __forceinline__ void fold_affine_row(AffineCorrectionDigits correction,const float* source,
    int lane,int row,unsigned int side,float dense_scale,unsigned int* invalid) {
    const float balance=((lane<16)==(side==1))?correction.balance:__frcp_rn(correction.balance);
    const float4 entry=*reinterpret_cast<const float4*>(source+4*lane);
    const float values[4]={entry.x*balance,entry.y*balance,entry.z*balance,entry.w*balance};
    float peak=fmaxf(fmaxf(fabsf(values[0]),fabsf(values[1])),fmaxf(fabsf(values[2]),fabsf(values[3])));
    #pragma unroll
    for (int d=16;d>0;d>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    const float scale=peak>0.f?peak*(1.f/127.f):1.f;
    if (!lane) {
        const float raw_scale=peak>0.f?scale:0.f;
        if (peak>0.f && scale>5.f*dense_scale) atomicOr(invalid,32u);
        const float weighted=side==1?correction.fold_weight*raw_scale:raw_scale;
        correction.ratios[row]=weighted*__frcp_rn(dense_scale);
    }
    const float gain=correction.inverse_step*__frcp_rn(scale);
    unsigned high=0,mixed=0;
    #pragma unroll
    for (int i=0;i<4;++i) {
        const int digit=__float2int_rn(fminf(correction.last,fabsf(values[i])*gain));
        const unsigned short pair=__ldg(correction.lookup+digit);
        const int sign=values[i]<0.f?-1:1;
        high|=(sign*static_cast<signed char>(pair)&255u)<<(8*i);
        mixed|=(sign*static_cast<signed char>(pair>>8)&255u)<<(8*i);
    }
    reinterpret_cast<unsigned*>(correction.high)[row*32+lane]=high;
    reinterpret_cast<unsigned*>(correction.mixed)[row*32+lane]=mixed;
}
#endif

template<int Width,bool Minimal,bool Half,bool FusedCorrection=false,bool PrecomputeRatio=true,int PackOptions=0,
         int FoldedCorrection=0
#ifdef PU_AFFINE_PADDED_ROWS
         ,int RowPadA=0,int RowPadB=0
#endif
#ifdef PU_AFFINE_SWIZZLED_ROWS
         ,int XorA=0,int XorB=0
#endif
         >
__device__ void pack_affine_groups(const uint4* input,uint2* high,uint2* mixed,float2* scales,
    void* coefficients,const unsigned short* lookup,int last,float inverse_step,
    unsigned int* marks,unsigned int* invalid,unsigned int side,AffineCorrectionDigits correction={},
    int row=blockIdx.x) {
    constexpr int size=4096, groups=size/Width, lanes=Width/8;
    const int thread=threadIdx.x, lane=thread%32, warp=thread/32;
    const int offset=row*(size/8)+thread;
#ifdef PU_AFFINE_PACK_CACHE
    const uint4 words=load_affine_input<PackOptions>(input+offset);
#else
    const uint4 words=__ldg(input+offset);
#endif
    unsigned int packed[4]={words.x,words.y,words.z,words.w};
    if ((PackOptions&AffineHalfPairs) && !(PackOptions&AffineInterval)) {
        // Neither lane can carry into its neighbor. Bit 15 becomes set for inf and NaN.
        unsigned int nonfinite[4],any=0;
        #pragma unroll
        for (int i=0;i<4;++i) {
            nonfinite[i]=((packed[i]&0x7fff7fffu)+0x04000400u)&0x80008000u;
            any|=nonfinite[i];
        }
        if (any) {
            atomicOr(invalid,1u);
            #pragma unroll
            for (int i=0;i<4;++i) {
                if (nonfinite[i]&0x8000u) packed[i]&=0xffff0000u;
                if (nonfinite[i]&0x80000000u) packed[i]&=0xffffu;
            }
        }
    }
    float values[8],lo=1e30f,hi=-1e30f,sum=0.f,energy=0.f;
    #pragma unroll
    for (int j=0;j<8;++j) {
        unsigned short bits=static_cast<unsigned short>(packed[j/2]>>(16*(j%2)));
        if (!(PackOptions&AffineHalfPairs) && (bits&0x7fffu)>=0x7c00u) {
            atomicOr(invalid,1u);
            bits=0;
        }
        const float x=decode_plane_half(bits);
        values[j]=x;
        lo=fminf(lo,x);
        hi=fmaxf(hi,x);
        sum+=x;
        energy=fmaf(x,x,energy);
    }
    const float thread_peak=fmaxf(-lo,hi);
    float sum_group=sum;
    #pragma unroll
    for (int d=lanes/2;d>0;d>>=1) {
        lo=fminf(lo,__shfl_xor_sync(0xffffffff,lo,d));
        hi=fmaxf(hi,__shfl_xor_sync(0xffffffff,hi,d));
        sum_group+=__shfl_xor_sync(0xffffffff,sum_group,d);
    }
    float peak=.5f*(hi-lo);
    #pragma unroll
    for (int d=16;d>0;d>>=1) {
        energy+=__shfl_down_sync(0xffffffff,energy,d);
        if (d>=lanes) peak=fmaxf(peak,__shfl_down_sync(0xffffffff,peak,d));
    }
    __shared__ float2 summaries[16];
    __shared__ float row_peak,guard_limit,lookup_gain;
    if (!lane) summaries[warp]=make_float2(peak,energy);
    __syncthreads();
    if (!warp) {
        peak=lane<16?summaries[lane].x:0.f;
        energy=lane<16?summaries[lane].y:0.f;
        #pragma unroll
        for (int d=8;d>0;d>>=1) {
            peak=fmaxf(peak,__shfl_down_sync(0xffffffff,peak,d));
            energy+=__shfl_down_sync(0xffffffff,energy,d);
        }
        if (!lane) {
            row_peak=peak;
            // Each input is squared into energy. Finite FP16 values cannot
            // overflow this FP32 sum (4096 * 65504^2). NaN and Inf propagate
            // through the warp and block sums, independent of the extrema.
            if ((PackOptions&AffineInterval) && !isfinite(energy)) {
                atomicOr(invalid,1u);
                row_peak=-1.f;
            }
            const float scale=peak>0.f?peak*(1.f/127.f):1.f;
            lookup_gain=inverse_step*__frcp_rn(scale);
            const float rms=sqrtf(energy*(1.f/size));
            guard_limit=7.9999f*rms;
#ifdef PU_AFFINE_4096_RUNTIME
            // The row-shared codebook loses precision as its radius grows relative to RMS.
            // Let the clipped weighted path handle rows outside the measured range.
            if (peak>4.5f*rms) atomicOr(invalid,16u);
#else
            if (FusedCorrection && peak>4.5f*rms) atomicOr(invalid,16u);
#endif
            scales[row]=make_float2(scale,0.f);
        }
    }
    __syncthreads();
    // All lanes see the same row sentinel after the barrier. Do not
    // convert any invalid coordinate to an address in the interval table.
    if ((PackOptions&AffineInterval) && row_peak<0.f) return;
    const float center=Minimal?fmaxf(hi-row_peak,fminf(0.f,lo+row_peak)):.5f*(hi+lo);
    const float adjusted=fmaf(-.5f*Width,center,sum_group);
    #ifdef PU_AFFINE_FOLDED_PREPARE
    __shared__ __align__(16) float shared_coefficients[FoldedCorrection==1?128:1];
    static_assert(!FoldedCorrection || (Width==64 && !Half),"Folded preparation writes FP32 group coefficients");
    #endif
    if ((!FusedCorrection || FoldedCorrection) && thread%lanes==0) {
        const int group=thread/lanes;
        const int index=row*(2*groups)+group;
        store_affine<Half>(coefficients,index,side==1?center:adjusted);
        store_affine<Half>(coefficients,index+groups,side==1?adjusted:center);
        #ifdef PU_AFFINE_FOLDED_PREPARE
        if (FoldedCorrection==1) {
            shared_coefficients[group]=side==1?center:adjusted;
            shared_coefficients[group+groups]=side==1?adjusted:center;
        }
        #endif
    }
    if ((PackOptions&AffineRareTail) && thread_peak>guard_limit) {
        #pragma unroll
        for (int j=0;j<8;++j) {
            if (fabsf(values[j])>guard_limit) {
                const unsigned int previous=atomicOr(marks+8*thread+j,side);
                if (previous&(3u^side)) atomicOr(invalid,8u);
            }
        }
    }
    unsigned int h[2]{},g[2]{},pairs[4]{};
    #pragma unroll
    for (int j=0;j<8;++j) {
        if (!(PackOptions&AffineRareTail) && fabsf(values[j])>guard_limit) {
            const unsigned int previous=atomicOr(marks+8*thread+j,side);
            if (previous&(3u^side)) atomicOr(invalid,8u);
        }
        const float x=values[j]-center;
        if (PackOptions&AffineInterval) {
            // One uint32 holds the base, a signed jump and its threshold.
            // Low byte is biased by 128. Negating both lanes is one subtraction.
            constexpr int bound=127*640;
            const int digit=__float2int_rn(fminf(float(bound),fabsf(x)*lookup_gain));
            const unsigned rec=__ldg(reinterpret_cast<const unsigned*>(lookup)+(digit>>5));
            const int delta=int(rec<<5)>>21;
            const unsigned pos=rec+(((digit&31)>=(rec>>27))?delta:0);
            const unsigned code=x<0?256u-pos:pos;
            pairs[j/2]|=(code&65535u)<<(16*(j%2));
        } else if (PackOptions&AffineDeltaLookup) {
            const int digit=__float2int_rn(fminf(last,fmaxf(-last,x*lookup_gain)));
            const unsigned int packed=__ldg(reinterpret_cast<const unsigned char*>(lookup)+last+digit);
            const int coarse=(digit+64)>>7;
            if (PackOptions&AffineDeltaScalar) {
                const int a=coarse+static_cast<int>(packed&3u)-1;
                const int b=coarse+static_cast<int>(packed>>2)-19;
                h[j/4]|=(a&255u)<<(8*(j%4));
                g[j/4]|=(b&255u)<<(8*(j%4));
            } else {
                const unsigned int digits=((packed&3u)|((packed&252u)<<6))+coarse*257+28031;
                pairs[j/2]|=(digits^0x8080u)<<(16*(j%2));
            }
        } else if (PackOptions&AffineSignedLookup) {
            const int digit=__float2int_rn(fminf(last,fmaxf(-last,x*lookup_gain)));
            pairs[j/2]|=static_cast<unsigned int>(__ldg(lookup+last+digit))<<(16*(j%2));
        } else {
            const int digit=__float2int_rn(fminf(last,fabsf(x)*lookup_gain));
            const unsigned int delta=__ldg(reinterpret_cast<const unsigned char*>(lookup)+digit);
            const unsigned int coarse=(digit+128)>>8;
            // Add 128 to each residual independently, avoiding inter-byte carry.
            const unsigned short pair=(((delta&3u)|((delta&252u)<<6))+coarse*257u+27775u)^0x8080u;
            if (PackOptions&(AffinePackedSign|AffinePackedSignBits|AffinePackedSignColumns)) {
                // Negate the two signed bytes independently, including a zero low byte.
                const unsigned negated=(PackOptions&AffinePackedSignBits)
                    ? ((0u-pair)&255u)|((0u-(pair&0xff00u))&0xff00u)
                    : __vsub4(0u,pair);
                const unsigned digits=x<0.f?negated:pair;
                if (PackOptions&AffinePackedSignColumns) {
                    h[j/4]|=(digits&255u)<<(8*(j%4));
                    g[j/4]|=((digits>>8)&255u)<<(8*(j%4));
                } else {
                    pairs[j/2]|=(digits&0xffffu)<<(16*(j%2));
                }
            } else {
                const int sign=x<0.f?-1:1;
                const int a=sign*static_cast<signed char>(pair);
                const int b=sign*static_cast<signed char>(pair>>8);
                if (PackOptions&AffineBytePermute) pairs[j/2]|=((a&255u)|((b&255u)<<8))<<(16*(j%2));
                else {
                    h[j/4]|=(a&255u)<<(8*(j%4));
                    g[j/4]|=(b&255u)<<(8*(j%4));
                }
            }
        }
    }
    if ((PackOptions&(AffineBytePermute|AffineSignedLookup|AffineDeltaLookup|AffinePackedSign|AffinePackedSignBits))
        && !(PackOptions&(AffineDeltaScalar|AffinePackedSignColumns))) {
        h[0]=__byte_perm(pairs[0],pairs[1],0x6420);
        h[1]=__byte_perm(pairs[2],pairs[3],0x6420);
        g[0]=__byte_perm(pairs[0],pairs[1],0x7531);
        g[1]=__byte_perm(pairs[2],pairs[3],0x7531);
    }
    if (PackOptions&AffineInterval) {
        h[0]=__byte_perm(pairs[0],pairs[1],0x7531);
        h[1]=__byte_perm(pairs[2],pairs[3],0x7531);
        g[0]=__byte_perm(pairs[0],pairs[1],0x6420)^0x80808080u;
        g[1]=__byte_perm(pairs[2],pairs[3],0x6420)^0x80808080u;
    }
    if (PackOptions&AffinePanelOutput) {
        const int local=row%128, group=local/8;
        const int slot=4*((local&4)?16+(group+2)%16:group)+local%4;
        const int index=(row/128*(size/4)+2*thread)*128+slot;
        auto* panel_h=reinterpret_cast<unsigned int*>(high);
        auto* panel_g=reinterpret_cast<unsigned int*>(mixed);
        panel_h[index]=h[0]; panel_h[index+128]=h[1];
        panel_g[index]=g[0]; panel_g[index+128]=g[1];
    } else {
        int destination=(PackOptions&AffineSlabOutput)
            ? ((row/128*(size/8)+thread/4*4)*128+row%128*4+thread%4)
            : offset;
#ifdef PU_AFFINE_PADDED_ROWS
        destination+=row*(side==1?RowPadA:RowPadB);
#endif
#ifdef PU_AFFINE_SWIZZLED_ROWS
        if (XorA || XorB) {
            static_assert(!(PackOptions&(AffinePanelOutput|AffineSlabOutput)),"XOR assumes row-major output");
            const int word=side==1?swizzled_dense_word<XorA>(row,2*thread):swizzled_dense_word<XorB>(row,2*thread);
            destination=row*(size/8)+word/2;
        }
#endif
#ifdef PU_AFFINE_PACK_CACHE
        store_affine_pack<PackOptions>(high+destination,make_uint2(h[0],h[1]));
        store_affine_pack<PackOptions>(mixed+destination,make_uint2(g[0],g[1]));
#else
        high[destination]=make_uint2(h[0],h[1]);
        mixed[destination]=make_uint2(g[0],g[1]);
#endif
    }
    #ifdef PU_AFFINE_FOLDED_PREPARE
    if (FoldedCorrection) {
        __syncthreads();
        if (!warp) {
            const float* source=FoldedCorrection==1?shared_coefficients:
                                static_cast<const float*>(coefficients)+row*128;
            const float scale=row_peak>0.f?row_peak*(1.f/127.f):1.f;
            fold_affine_row(correction,source,lane,row,side,scale,invalid);
        }
    }
    #endif
    if (FusedCorrection && !FoldedCorrection) {
        __shared__ float correction_gain;
        const float balanced_center=center*correction.balance;
        const float balanced_adjusted=adjusted*__frcp_rn(correction.balance);
        float correction_peak=fmaxf(fabsf(balanced_center),fabsf(balanced_adjusted));
        #pragma unroll
        for (int d=16;d>=lanes;d>>=1) correction_peak=fmaxf(correction_peak,__shfl_down_sync(0xffffffff,correction_peak,d));
        if (!lane) summaries[warp].x=correction_peak;
        __syncthreads();
        if (!warp) {
            correction_peak=lane<16?summaries[lane].x:0.f;
            #pragma unroll
            for (int d=8;d>0;d>>=1) correction_peak=fmaxf(correction_peak,__shfl_down_sync(0xffffffff,correction_peak,d));
            if (!lane) {
                const float correction_scale=correction_peak>0.f?correction_peak*(1.f/127.f):1.f;
                const float ratio=correction_peak>0.f?correction_scale*__frcp_rn(scales[row].x):0.f;
                correction_gain=correction.inverse_step*__frcp_rn(correction_scale);
                correction.ratios[row]=correction_peak>0.f?(PrecomputeRatio?ratio:correction_scale):0.f;
                // For the 14:1 dense and 13:1 correction codebooks, a ratio of five on each side
                // keeps the seeded 4096 dot strictly inside signed 32-bit range.
                if (ratio>5.f && correction_peak>0.f) atomicOr(invalid,32u);
            }
        }
        __syncthreads();
        if (thread%lanes==0) {
            const int index=row*(2*groups)+thread/lanes;
            store_affine_digits(correction,index,side==1?balanced_center:balanced_adjusted,correction_gain);
            store_affine_digits(correction,index+groups,side==1?balanced_adjusted:balanced_center,correction_gain);
        }
    }
}

#define AFFINE_GROUPS(name,width,minimal,half) \
extern "C" __global__ __launch_bounds__(512) void name(const uint4* input,uint2* high,uint2* mixed, \
    float2* scales,void* coefficients,const unsigned short* lookup,int last,float inverse_step, \
    unsigned int* marks,unsigned int* invalid,unsigned int side) { \
    pack_affine_groups<width,minimal,half>(input,high,mixed,scales,coefficients,lookup,last, \
                                         inverse_step,marks,invalid,side); \
}

AFFINE_GROUPS(affine_64_minimal_f32,64,true,false)
#ifdef PU_AFFINE_DUAL_PREPARE
struct AffinePrepareSide {
    const uint4* input;
    uint2 *high,*mixed;
    float2* scales;
    void* coefficients;
    const unsigned short* lookup;
};

template<int Group,int Options,int RowPadA=0,int RowPadB=0,int XorA=0,int XorB=0>
__device__ __forceinline__ void prepare_affine_sides(AffinePrepareSide a,AffinePrepareSide b,
    int last,float gain,unsigned int* marks,unsigned int* invalid
#ifdef PU_AFFINE_EARLY_TAIL
    ,int packed_index=-1
#endif
    ) {
    int index=blockIdx.y*4096+blockIdx.x;
#ifdef PU_AFFINE_EARLY_TAIL
    if (packed_index>=0) index=packed_index;
#endif
    const bool right=(index/Group)%2;
    const int row=(index/(2*Group))*Group+index%Group;
    const AffinePrepareSide input=right?b:a;
    pack_affine_groups<64,true,false,false,true,Options,0
#ifdef PU_AFFINE_PADDED_ROWS
                       ,RowPadA,RowPadB
#endif
#ifdef PU_AFFINE_SWIZZLED_ROWS
                       ,XorA,XorB
#endif
                       >(input.input,input.high,input.mixed,input.scales,
        input.coefficients,input.lookup,last,gain,marks,invalid,right?2:1,{},row);
}

#define AFFINE_DUAL(name,group,options) \
extern "C" __global__ __launch_bounds__(512) void name(const uint4* a,const uint4* b, \
    uint2 *ah,uint2 *ag,uint2 *bh,uint2 *bg,float2* sa,float2* sb,void* ca,void* cb, \
    const unsigned short* book_a,const unsigned short* book_b,int last,float gain, \
    unsigned int* marks,unsigned int* invalid) { \
    prepare_affine_sides<group,options>({a,ah,ag,sa,ca,book_a},{b,bh,bg,sb,cb,book_b},last,gain,marks,invalid); \
}
AFFINE_DUAL(affine_64_dual_rare8,8,AffineRareTail|AffineHalfPairs|AffineInterval)
#ifdef PU_AFFINE_EARLY_TAIL
// The early batch is A[3584:4096] and B[3968:4096]. The second batch owns all other rows.
#define AFFINE_TAIL_PACK(name,early) \
extern "C" __global__ __launch_bounds__(512) void affine_64_dual_tail_##name( \
    const uint4* a,const uint4* b,uint2* ah,uint2* ag,uint2* bh,uint2* bg, \
    float2* sa,float2* sb,void* ca,void* cb,const unsigned short* book_a,const unsigned short* book_b, \
    int last,float gain,unsigned int* marks,unsigned int* invalid) { \
    constexpr int lower=2*3584,middle=3968-3584,upper=2*3968; \
    const int lane=blockIdx.x; \
    int index; \
    if (early) { \
        index=lane<middle?lower+16*(lane/8)+lane%8:upper+(lane-middle); \
    } else { \
        const int tail=lane-lower; \
        index=tail<0?lane:lower+16*(tail/8)+8+tail%8; \
    } \
    prepare_affine_sides<8,AffineRareTail>({a,ah,ag,sa,ca,book_a},{b,bh,bg,sb,cb,book_b}, \
                                          last,gain,marks,invalid,index); \
}
AFFINE_TAIL_PACK(early,true)
AFFINE_TAIL_PACK(bulk,false)
#undef AFFINE_TAIL_PACK
#endif
#ifdef PU_AFFINE_PACK_CACHE
AFFINE_DUAL(affine_64_dual_load_cg,8,AffineRareTail|AffineInputCG)
AFFINE_DUAL(affine_64_dual_load_cs,8,AffineRareTail|AffineInputCS)
AFFINE_DUAL(affine_64_dual_store_cg,8,AffineRareTail|AffineDigitsCG)
AFFINE_DUAL(affine_64_dual_store_cs,8,AffineRareTail|AffineDigitsCS)
AFFINE_DUAL(affine_64_dual_load_cs_store_cs,8,AffineRareTail|AffineInputCS|AffineDigitsCS)
AFFINE_DUAL(affine_64_dual_load_cg_store_cs,8,AffineRareTail|AffineInputCG|AffineDigitsCS)
#endif
#ifdef PU_AFFINE_SWIZZLED_ROWS
#define AFFINE_DUAL_XOR(name,left,right) \
extern "C" __global__ __launch_bounds__(512) void affine_64_dual_##name(const uint4* a,const uint4* b, \
    uint2 *ah,uint2 *ag,uint2 *bh,uint2 *bg,float2* sa,float2* sb,void* ca,void* cb, \
    const unsigned short* book_a,const unsigned short* book_b,int last,float gain, \
    unsigned int* marks,unsigned int* invalid) { \
    prepare_affine_sides<8,AffineRareTail,0,0,left,right>( \
        {a,ah,ag,sa,ca,book_a},{b,bh,bg,sb,cb,book_b},last,gain,marks,invalid); \
}
AFFINE_DUAL_XOR(xor3,3,3)
AFFINE_DUAL_XOR(xor5,5,5)
AFFINE_DUAL_XOR(xor7,7,7)
AFFINE_DUAL_XOR(xor5_a,5,0)
AFFINE_DUAL_XOR(xor5_b,0,5)
AFFINE_DUAL_XOR(xor5_7,5,7)
#undef AFFINE_DUAL_XOR
#endif
#ifdef PU_AFFINE_PADDED_ROWS
#define AFFINE_DUAL_PAD(name,left_pad,right_pad) \
extern "C" __global__ __launch_bounds__(512) void affine_64_dual_##name(const uint4* a,const uint4* b, \
    uint2 *ah,uint2 *ag,uint2 *bh,uint2 *bg,float2* sa,float2* sb,void* ca,void* cb, \
    const unsigned short* book_a,const unsigned short* book_b,int last,float gain, \
    unsigned int* marks,unsigned int* invalid) { \
    prepare_affine_sides<8,AffineRareTail,left_pad,right_pad>( \
        {a,ah,ag,sa,ca,book_a},{b,bh,bg,sb,cb,book_b},last,gain,marks,invalid); \
}
AFFINE_DUAL_PAD(pad32,4,4)
AFFINE_DUAL_PAD(pad32_a,4,0)
AFFINE_DUAL_PAD(pad32_b,0,4)
AFFINE_DUAL_PAD(pad64,8,8)
AFFINE_DUAL_PAD(pad128,16,16)
#undef AFFINE_DUAL_PAD
#endif
#ifdef PU_AFFINE_FOLDED_PREPARE
template<int Layout>
__device__ __forceinline__ void prepare_affine_folded(AffinePrepareSide a,AffinePrepareSide b,
    int last,float gain,unsigned* marks,unsigned* invalid,AffineCorrectionDigits ca,AffineCorrectionDigits cb) {
    const int index=blockIdx.y*4096+blockIdx.x;
    const bool right=(index/8)%2;
    const int row=(index/16)*8+index%8;
    const AffinePrepareSide input=right?b:a;
    pack_affine_groups<64,true,false,false,true,AffineRareTail,Layout>(input.input,input.high,input.mixed,input.scales,
        input.coefficients,input.lookup,last,gain,marks,invalid,right?2:1,right?cb:ca,row);
}

#define AFFINE_FOLDED(name,layout) \
extern "C" __global__ __launch_bounds__(512) void affine_64_dual_folded_##name(const uint4* a,const uint4* b, \
    uint2* ah,uint2* ag,uint2* bh,uint2* bg,float2* sa,float2* sb,void* ca,void* cb, \
    const unsigned short* book_a,const unsigned short* book_b,int last,float gain,unsigned* marks,unsigned* invalid, \
    signed char* cah,signed char* cag,signed char* cbh,signed char* cbg,float* cas,float* cbs, \
    const unsigned short* correction_a,const unsigned short* correction_b,int correction_last,float correction_gain, \
    float balance,float dense_ratio,float dense_weight,float correction_weight) { \
    const AffineCorrectionDigits left{cah,cag,cas,correction_a,correction_last,correction_gain,balance, \
        correction_weight/(dense_ratio*dense_weight)}; \
    const AffineCorrectionDigits right{cbh,cbg,cbs,correction_b,correction_last,correction_gain,balance,1.f}; \
    prepare_affine_folded<layout>({a,ah,ag,sa,ca,book_a},{b,bh,bg,sb,cb,book_b},last,gain,marks,invalid,left,right); \
}
AFFINE_FOLDED(shared,1)
AFFINE_FOLDED(global,2)
#endif
#ifdef PU_AFFINE_ROW_PACK_SCAN
AFFINE_DUAL(affine_64_dual_pairs8,8,AffineRareTail|AffineHalfPairs)
AFFINE_DUAL(affine_64_dual_permute8,8,AffineRareTail|AffineBytePermute)
AFFINE_DUAL(affine_64_dual_pairs_permute8,8,AffineRareTail|AffineHalfPairs|AffineBytePermute)
AFFINE_DUAL(affine_64_dual_sign_vsub,8,AffineRareTail|AffinePackedSign)
AFFINE_DUAL(affine_64_dual_sign_bits,8,AffineRareTail|AffinePackedSignBits)
AFFINE_DUAL(affine_64_dual_sign_columns,8,AffineRareTail|AffinePackedSignColumns)
#endif
#ifndef PU_AFFINE_SEED_RUNTIME
AFFINE_DUAL(affine_64_dual_ends,4096,0)
AFFINE_DUAL(affine_64_dual_32,32,0)
AFFINE_DUAL(affine_64_dual_alternate,1,0)
AFFINE_DUAL(affine_64_dual_rare,32,AffineRareTail)
AFFINE_DUAL(affine_64_dual_rare128,128,AffineRareTail)
AFFINE_DUAL(affine_64_dual_rare512,512,AffineRareTail)
AFFINE_DUAL(affine_64_dual_rare_ends,4096,AffineRareTail)
AFFINE_DUAL(affine_64_dual_delta,8,AffineRareTail|AffineDeltaLookup)
AFFINE_DUAL(affine_64_dual_delta_scalar,8,AffineRareTail|AffineDeltaLookup|AffineDeltaScalar)
AFFINE_DUAL(affine_64_dual_delta_ends,4096,AffineRareTail|AffineDeltaLookup)
#endif
#endif
#ifdef PU_AFFINE_PACK_SCAN
#define AFFINE_GROUP_OPTIONS(name,options) \
extern "C" __global__ __launch_bounds__(512) void name(const uint4* input,uint2* high,uint2* mixed, \
    float2* scales,void* coefficients,const unsigned short* lookup,int last,float inverse_step, \
    unsigned int* marks,unsigned int* invalid,unsigned int side) { \
    pack_affine_groups<64,true,false,false,true,options>(input,high,mixed,scales,coefficients,lookup,last, \
        inverse_step,marks,invalid,side); \
}
AFFINE_GROUP_OPTIONS(affine_pack_rare,AffineRareTail)
AFFINE_GROUP_OPTIONS(affine_pack_half_pairs,AffineRareTail|AffineHalfPairs)
AFFINE_GROUP_OPTIONS(affine_pack_permute,AffineRareTail|AffineBytePermute)
AFFINE_GROUP_OPTIONS(affine_pack_signed,AffineSignedLookup)
AFFINE_GROUP_OPTIONS(affine_pack_signed_rare,AffineSignedLookup|AffineRareTail)
AFFINE_GROUP_OPTIONS(affine_pack_signed_pairs,AffineSignedLookup|AffineRareTail|AffineHalfPairs)
AFFINE_GROUP_OPTIONS(affine_pack_slabs,AffineSlabOutput)
AFFINE_GROUP_OPTIONS(affine_pack_panels,AffinePanelOutput)
#endif
#ifdef PU_AFFINE_SEED
#define AFFINE_CORRECTION_PREPARE(name,precompute) \
extern "C" __global__ __launch_bounds__(512) void name(const uint4* input,uint2* high,uint2* mixed, \
    float2* scales,const unsigned short* lookup,int last,float inverse_step,unsigned int* marks,unsigned int* invalid, \
    unsigned int side,signed char* ch,signed char* cg,float* ratios, \
    const unsigned short* correction_lookup,int correction_last,float correction_gain,float balance) { \
    const AffineCorrectionDigits params{ch,cg,ratios,correction_lookup,correction_last,correction_gain,balance}; \
    pack_affine_groups<64,true,false,true,precompute>(input,high,mixed,scales,nullptr,lookup,last,inverse_step,marks,invalid,side,params); \
}
AFFINE_CORRECTION_PREPARE(affine_64_seed_prepare,true)
AFFINE_CORRECTION_PREPARE(affine_64_seed_prepare_raw,false)
#endif
#ifndef PU_AFFINE_4096_RUNTIME
AFFINE_GROUPS(affine_16_midrange_f32,16,false,false)
AFFINE_GROUPS(affine_16_midrange_f16,16,false,true)
AFFINE_GROUPS(affine_32_midrange_f32,32,false,false)
AFFINE_GROUPS(affine_32_midrange_f16,32,false,true)
AFFINE_GROUPS(affine_16_minimal_f32,16,true,false)
AFFINE_GROUPS(affine_16_minimal_f16,16,true,true)
AFFINE_GROUPS(affine_32_minimal_f32,32,true,false)
AFFINE_GROUPS(affine_32_minimal_f16,32,true,true)
AFFINE_GROUPS(affine_64_minimal_f16,64,true,true)
#endif
