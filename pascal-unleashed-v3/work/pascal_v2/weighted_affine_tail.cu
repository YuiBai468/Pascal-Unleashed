// Divide the four tiles beyond 17 waves of 60 CTAs into shorter depth slices.
template<int ColumnStripe>
struct AffineTailSeed {
    AffineSeed<8,4,false,false,true,false,0,ColumnStripe> seed;
    bool first_slice;

    template<typename Left,typename Right,typename Accum>
    __device__ __forceinline__ void operator()(Left& left,Right& right,int tid,int r,int c,
        int row,int col,Accum& accum) const {
        if (first_slice) seed(left,right,tid,r,c,row,col,accum);
    }
};

template<int ColumnStripe
#ifdef PU_AFFINE_TAIL_LAST_BLOCK
         ,bool Publish=false
#endif
         >
struct AffineTailStore {
    int* partial;

    __device__ __forceinline__ void operator()(const int (&accum)[8][8],const float2* sa,const float2* sb,
                                               float* out,int n,int row,int col,float weight) const {
        if (
#ifdef PU_AFFINE_TAIL_LAST_BLOCK
            !Publish &&
#endif
            !partial) {
            WeightedStoreOperation<false,ColumnStripe>{}(accum,sa,sb,out,n,row,col,weight);
            return;
        }
        #pragma unroll
        for (int i=0;i<8;++i) {
            #pragma unroll
            for (int j=0;j<8;j+=4) {
                const int x=weighted_column<ColumnStripe>(col%128,j);
                auto* slot=reinterpret_cast<int4*>(partial+((row+i)%128)*128+x);
#ifdef PU_AFFINE_TAIL_LAST_BLOCK
                if (Publish) {
                    asm volatile("st.global.cg.v4.s32 [%0], {%1,%2,%3,%4};" ::
                        "l"(slot),"r"(accum[i][j]),"r"(accum[i][j+1]),"r"(accum[i][j+2]),"r"(accum[i][j+3]) : "memory");
                } else
#endif
                *slot=make_int4(accum[i][j],accum[i][j+1],accum[i][j+2],accum[i][j+3]);
            }
        }
    }
};

template<int Parts,int ColumnStripe,bool SeparatePath,bool Detached=false,int RowPadA=0,int RowPadB=0,
         int XorA=0,int XorB=0
#ifdef PU_AFFINE_TAIL_LAST_BLOCK
         ,bool Publish=false
#endif
#ifdef PU_AFFINE_GRAPH_ORDER
         ,int Order=0
#endif
         >
__device__ __forceinline__ void launch_affine_tail(const int* ah,const int* ag,const int* bh,const int* bg,
    const float2* sa,const float2* sb,float* out,float ratio,float weight,const int* cah,const int* cag,
    const int* cbh,const int* cbg,const float* cas,const float* cbs,int correction_ratio,int* partial
#ifdef PU_AFFINE_EARLY_TAIL
    ,int first_block=0
#endif
    ) {
    constexpr int main_tiles=1020,k_words=1024,tile_elements=128*128;
    static_assert(Parts>1 && (Parts&(Parts-1))==0 && k_words/Parts%8==0,"Split K uses complete panels");
#ifdef PU_AFFINE_EARLY_TAIL
    const int index=blockIdx.x+first_block;
#else
    const int index=blockIdx.x;
#endif
#ifdef PU_AFFINE_GRAPH_ORDER
    static_assert(!Order || (Detached && Parts==8),"Tail CTA ordering requires eight detached slices");
    int ordered=index;
    if (Order==1) ordered=(index%Parts)*4+index/Parts;
    if (Order==2) ordered=4*Parts-1-index;
    if (Order==3) ordered=index^3;
    if (Order==4) ordered=index^(2*Parts);
    const int block=ordered+(Detached?main_tiles:0);
#else
    const int block=index+(Detached?main_tiles:0);
#endif
    const bool tail=Detached || block>=main_tiles;
    if (SeparatePath && !tail) {
        using Store=WeightedStoreOperation<false,ColumnStripe>;
        const AffineSeed<8,4,false,false,true,false,0,ColumnStripe> seed{cah,cag,cbh,cbg,sa,sb,cas,cbs,
                                                                      correction_ratio,1.f};
        serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,Store,2,true,2,decltype(seed),
                            0,0,true,0,0,0,0,0,ColumnStripe,32>(
            ah,ag,bh,bg,sa,sb,out,4096,k_words,static_cast<int>(ratio),weight,{},Store{},seed);
        return;
    }
    const int tile=tail?(block-main_tiles)%4+main_tiles:block;
    const int slice=tail?(block-main_tiles)/4:0;
    using Store=AffineTailStore<ColumnStripe
#ifdef PU_AFFINE_TAIL_LAST_BLOCK
                               ,Publish
#endif
                               >;
    const AffineTailSeed<ColumnStripe> init{{cah,cag,cbh,cbg,sa,sb,cas,cbs,correction_ratio,1.f},slice==0};
    const Store store{tail?partial+(block-main_tiles)*tile_elements:nullptr};
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,Store,2,true,2,decltype(init),
                        0,0,true,0,0,0,Detached?1:0,Detached?1:0,ColumnStripe,32
#ifndef PU_AFFINE_SEED_RUNTIME
                        ,false,RowPadA,RowPadB
#endif
#ifdef PU_AFFINE_SWIZZLED_ROWS
                        ,0,0,XorA,XorB
#endif
                        >(
        ah,ag,bh,bg,sa,sb,out,4096,k_words,static_cast<int>(ratio),weight,{},store,init,
        tile,slice*(k_words/Parts),(SeparatePath || tail)?k_words/Parts:k_words);
}

template<bool Relocated
#ifdef PU_AFFINE_TAIL_FINISH_SCAN
         ,int Threads=128,int Unroll=1,int LoadPolicy=-1,int StaticParts=0
#endif
         >
__device__ __forceinline__ void finish_affine_tail(
    const int4* partial,const float2* sa,const float2* sb,float* output,float weight,
    const unsigned int* invalid,int parts,int first_tile) {
    if (*invalid) return;
    constexpr int vectors_per_tile=128*32;
#ifdef PU_AFFINE_TAIL_FINISH_SCAN
    const int index=blockIdx.x*Threads+threadIdx.x,tile=blockIdx.y;
#else
    const int index=blockIdx.x*128+threadIdx.x,tile=blockIdx.y;
#endif
    const int output_tile=first_tile+tile;
    const int row=(Relocated?output_tile/128*4+output_tile%4:28+tile)*128+index/32;
    const int col=(Relocated?(output_tile/4)%32:31)*128+4*(index%32);
#ifdef PU_AFFINE_TAIL_FINISH_SCAN
    const int4* start=partial+tile*vectors_per_tile+index;
    int4 accum=*start;
    int count=parts;
    if (LoadPolicy>=0) accum=load_weighted_vector<LoadPolicy>(start);
    if (StaticParts) count=StaticParts;
    #pragma unroll Unroll
    for (int slice=1;slice<count;++slice) {
        const int4* entry=start+4*slice*vectors_per_tile;
        int4 next=*entry;
        if (LoadPolicy>=0) next=load_weighted_vector<LoadPolicy>(entry);
#else
    int4 accum=partial[tile*vectors_per_tile+index];
    #pragma unroll 1
    for (int slice=1;slice<parts;++slice) {
        const int4 next=partial[(4*slice+tile)*vectors_per_tile+index];
#endif
        accum.x+=next.x; accum.y+=next.y; accum.z+=next.z; accum.w+=next.w;
    }
    const float scale=__ldg(&sa[row].x)*weight;
    *reinterpret_cast<float4*>(output+row*4096+col)=make_float4(
        (scale*__ldg(&sb[col].x))*accum.x,(scale*__ldg(&sb[col+1].x))*accum.y,
        (scale*__ldg(&sb[col+2].x))*accum.z,(scale*__ldg(&sb[col+3].x))*accum.w);
}

extern "C" __global__ __launch_bounds__(128) void weighted_affine_tail_finish(
    const int4* partial,const float2* sa,const float2* sb,float* output,float weight,
    const unsigned int* invalid,int parts) {
    finish_affine_tail<false>(partial,sa,sb,output,weight,invalid,parts,1020);
}

#ifdef PU_AFFINE_TAIL_LAST_BLOCK
__device__ __forceinline__ int4 affine_tail_acquire(const int4* slot) {
    int4 value;
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" :
        "=r"(value.x),"=r"(value.y),"=r"(value.z),"=r"(value.w) : "l"(slot) : "memory");
    return value;
}

template<int Unroll>
__device__ __forceinline__ void finish_affine_tail_last_block(
    const int4* partial,const float2* sa,const float2* sb,float* out,float weight,unsigned int* arrivals) {
    constexpr int parts=8,vectors_per_tile=128*32;
    const int tile=blockIdx.x%4;
    // Every thread publishes its slice before the block's single arrival.
    __threadfence();
    __syncthreads();
    __shared__ bool last;
    if (!threadIdx.x) {
        last=atomicAdd(arrivals+tile,1u)==parts-1;
        if (last) __threadfence();
    }
    __syncthreads();
    if (!last) return;
    for (int index=threadIdx.x;index<vectors_per_tile;index+=blockDim.x) {
        const int4* first=partial+tile*vectors_per_tile+index;
        int4 accum=affine_tail_acquire(first);
        #pragma unroll Unroll
        for (int slice=1;slice<parts;++slice) {
            const int4 next=affine_tail_acquire(first+4*slice*vectors_per_tile);
            accum.x+=next.x; accum.y+=next.y; accum.z+=next.z; accum.w+=next.w;
        }
        const int row=(28+tile)*128+index/32,col=31*128+4*(index%32);
        const float scale=__ldg(&sa[row].x)*weight;
        *reinterpret_cast<float4*>(out+row*4096+col)=make_float4(
            (scale*__ldg(&sb[col].x))*accum.x,(scale*__ldg(&sb[col+1].x))*accum.y,
            (scale*__ldg(&sb[col+2].x))*accum.z,(scale*__ldg(&sb[col+3].x))*accum.w);
    }
}

#define AFFINE_TAIL_LAST_BLOCK(name,unroll) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_digit_seed_factors_tail_p8_detached_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight,int* partial,unsigned int* arrivals) { \
    if (*invalid) return; \
    launch_affine_tail<8,32,false,true,0,0,0,0,true>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,cah,cag,cbh,cbg,cas,cbs,ratio,partial); \
    finish_affine_tail_last_block<unroll>(reinterpret_cast<const int4*>(partial),sa,sb,out,w1,arrivals); \
}
AFFINE_TAIL_LAST_BLOCK(last,1)
AFFINE_TAIL_LAST_BLOCK(last_u4,4)
#undef AFFINE_TAIL_LAST_BLOCK
#endif

#ifdef PU_AFFINE_SPATIAL_TAIL
template<typename Seed>
struct AffineSpatialSeed {
    Seed seed;
    bool first_slice;

    template<typename Left,typename Right,typename Accum>
    __device__ __forceinline__ void operator()(Left& left,Right& right,int tid,int r,int c,
        int row,int col,Accum& accum) const {
        if (first_slice) seed(left,right,tid,r,c,row,col,accum);
    }
};

template<int TileRows,int TileColumns,int WarpRows,int Stripe,int PanelWords,int Parts=1>
__device__ __forceinline__ void compute_affine_spatial_tail(
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb,
    float* out,float w0,float w1,const unsigned int* invalid,
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs,
    int ratio,int* partial=nullptr) {
    if (*invalid) return;
    constexpr int rows=TileRows*8,cols=TileColumns*8,grid_columns=4096/cols;
    static_assert(128%rows==0 && 128%cols==0,"Subdivide the original tail tiles");
    constexpr int tail_columns=128/cols,subtiles=512*128/(rows*cols);
    static_assert(Parts==1 || (1024%Parts==0 && (1024/Parts)%PanelWords==0),
                  "Each partial output covers complete panels");
    const int slice=blockIdx.x/subtiles,subtile=blockIdx.x%subtiles;
    // The four tail tiles are the last four rows of tiles in the final column.
    const int row=(28*128)/rows+subtile/tail_columns;
    const int col=(31*128)/cols+subtile%tail_columns;
    const int tile=row*grid_columns+col;
    using Seed=AffineSeed<8,4,false,false,true,false,0,Stripe,0,TileRows,TileColumns,8,8>;
    const Seed seed{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f};
    if (Parts==1) {
        using Store=WeightedStoreOperation<false,Stripe>;
        serial_weighted_dot<TileRows,TileColumns,8,8,PanelWords,1,true,4,2,1,0,Store,
                            WarpRows,true,2,Seed,0,0,true,0,0,0,1,1,Stripe,grid_columns>(
            ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},Store{},seed,tile);
    } else {
        constexpr int words=1024/Parts;
        const int tail=(row*rows-28*128)/128;
        const AffineTailStore<Stripe> store{partial+(4*slice+tail)*128*128};
        const AffineSpatialSeed<Seed> init{seed,slice==0};
        serial_weighted_dot<TileRows,TileColumns,8,8,PanelWords,1,true,4,2,1,0,decltype(store),
                            WarpRows,true,2,decltype(init),0,0,true,0,0,0,1,1,Stripe,grid_columns>(
            ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},store,init,tile,slice*words,words);
    }
}

#define AFFINE_TAIL_SPACE(name,rows,cols,warp_rows,stripe,words) \
extern "C" __global__ __launch_bounds__(rows*cols,2) \
void weighted_affine_digit_seed_factors_tail_p8_detached_space_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    compute_affine_spatial_tail<rows,cols,warp_rows,stripe,words>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio); \
}
AFFINE_TAIL_SPACE(r64_c128,8,16,2,32,8)
AFFINE_TAIL_SPACE(r128_c64,16,8,4,32,8)
AFFINE_TAIL_SPACE(r64_c64,8,8,4,32,8)
AFFINE_TAIL_SPACE(r32_c128,4,16,2,32,8)
AFFINE_TAIL_SPACE(r128_c32,16,4,8,16,8)
AFFINE_TAIL_SPACE(r32_c64,4,8,4,32,8)
AFFINE_TAIL_SPACE(r64_c64_w16,8,8,4,32,16)
#undef AFFINE_TAIL_SPACE

#ifdef PU_AFFINE_SPATIAL_SPLIT
#define AFFINE_TAIL_SPACE_SPLIT(parts,name,rows,cols,warp_rows,stripe,words) \
extern "C" __global__ __launch_bounds__(rows*cols,2) \
void weighted_affine_digit_seed_factors_tail_p##parts##_detached_space_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight,int* partial) { \
    compute_affine_spatial_tail<rows,cols,warp_rows,stripe,words,parts>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio,partial); \
}
AFFINE_TAIL_SPACE_SPLIT(4,r64_c128,8,16,2,32,8)
AFFINE_TAIL_SPACE_SPLIT(4,r128_c64,16,8,4,32,8)
AFFINE_TAIL_SPACE_SPLIT(4,r64_c64,8,8,4,32,8)
AFFINE_TAIL_SPACE_SPLIT(4,r32_c64,4,8,4,32,8)
AFFINE_TAIL_SPACE_SPLIT(8,r64_c128_split,8,16,2,32,8)
AFFINE_TAIL_SPACE_SPLIT(8,r128_c64_split,16,8,4,32,8)
AFFINE_TAIL_SPACE_SPLIT(8,r64_c64_split,8,8,4,32,8)
AFFINE_TAIL_SPACE_SPLIT(8,r64_c64_w16_split,8,8,4,32,16)
#undef AFFINE_TAIL_SPACE_SPLIT
#endif
#endif

#ifdef PU_AFFINE_TAIL_FINISH_SCAN
#define AFFINE_TAIL_FINISH(name,threads,unroll,policy) \
extern "C" __global__ __launch_bounds__(threads) void weighted_affine_tail_finish_##name( \
    const int4* partial,const float2* sa,const float2* sb,float* output,float weight, \
    const unsigned int* invalid,int parts) { \
    finish_affine_tail<false,threads,unroll,policy,16>(partial,sa,sb,output,weight,invalid,parts,1020); \
}
AFFINE_TAIL_FINISH(u4,128,4,0)
AFFINE_TAIL_FINISH(u16,128,16,0)
AFFINE_TAIL_FINISH(w64,64,4,0)
AFFINE_TAIL_FINISH(w256,256,4,0)
AFFINE_TAIL_FINISH(w128_cg,128,4,1)
AFFINE_TAIL_FINISH(w256_cg,256,4,1)
AFFINE_TAIL_FINISH(w128_cs,128,4,3)
#undef AFFINE_TAIL_FINISH
#endif

template<int RowGroup,int Offset,bool Reverse,int CacheB,bool StreamingStore,bool Relocate=false,
         int Words=8,int DepthUnroll=2,bool LookAhead=true,bool PeelLastPanel=false,int PlaneHandoff=0,
         int RowPadA=0,int RowPadB=0,int StageA=0,int StageB=0,int XorA=0,int XorB=0,int TileOrder=0
#ifdef PU_AFFINE_PANEL_ORDER
         ,int LoadBitA=0,int LoadBitB=0
#endif
         >
__device__ __forceinline__ void compute_affine_tail_head(
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb,
    float* out,float w0,float w1,const unsigned int* invalid,
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs,
    int ratio,float weight,int first_tail_tile=1020
#ifdef PU_AFFINE_GRAPH_ORDER
    ,int order_offset=0
#endif
    ) {
    if (*invalid) return;
    using Store=WeightedStoreOperation<false,32,0,StreamingStore>;
    const AffineSeed<8,4,false,false,true,false,0,32> seed{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f};
    const int order=Reverse?1020-1-blockIdx.x:blockIdx.x;
#ifdef PU_AFFINE_GRAPH_ORDER
    const int position=order+Offset+order_offset;
    const int rotated=position>=1020?position-1020:position;
#else
    const int rotated=order+Offset>=1020?order+Offset-1020:order+Offset;
#endif
    int tile=Reverse || Offset?rotated:-1;
    // The auxiliary stream still handles column 31, rows 28 through 31.
    // Those coordinates are interleaved with the main tiles in these two traversals.
    if (RowGroup==1) tile=rotated+(rotated>=927)+(rotated>=958)+(rotated>=989);
    if (RowGroup==2) tile=rotated+2*(rotated>=958);
    if (Relocate && tile>=first_tail_tile) tile+=4;
    static_assert(!TileOrder || (TileOrder>=20 && TileOrder%10>=2 && RowGroup==4 && !Relocate),
                  "Rectangular traversal keeps the last four positions in the same column");
    serial_weighted_dot<16,16,8,8,Words,(LookAhead?1:Words),LookAhead,4,2,RowGroup,0,Store,2,true,DepthUnroll,
                        decltype(seed),TileOrder,0,true,0,PlaneHandoff,0,1,CacheB,32,32
#ifndef PU_AFFINE_SEED_RUNTIME
                        ,PeelLastPanel,RowPadA,RowPadB,StageA,StageB
#endif
#ifdef PU_AFFINE_SWIZZLED_ROWS
                        ,XorA,XorB
#endif
#ifdef PU_AFFINE_PANEL_ORDER
                        ,LoadBitA,LoadBitB
#endif
                        >(
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},Store{},seed,tile);
}

#ifdef PU_AFFINE_GRAPH_ORDER
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_tail_head_runtime_offset(
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb,
    float* out,float w0,float w1,const unsigned int* invalid,
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs,
    int ratio,float weight,int offset) {
    compute_affine_tail_head<4,0,true,1,false>(
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio,weight,1020,offset);
}
#endif

#ifdef PU_AFFINE_WIDE_CORRECTION
template<int Words,int Unroll,bool Ahead,int CorrectionLoad>
__device__ __forceinline__ void compute_affine_head_wide_correction(
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb,
    float* out,float w0,float w1,const unsigned int* invalid,
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs,
    int ratio) {
    if (*invalid) return;
    constexpr int storage=Words/2>8?Words/2:8;
    const AffineSeed<Words,Unroll,Ahead,false,true,false,0,32,0
#if defined(PU_AFFINE_512_THREADS) || defined(PU_AFFINE_SPATIAL_TAIL) || defined(PU_AFFINE_REGISTER_TILE)
                     ,16,16,8,8
#endif
#ifdef PU_AFFINE_PARALLEL_HEAD
                     ,false
#endif
                     ,CorrectionLoad> seed{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f};
    using Store=WeightedStoreOperation<false,32>;
    const int order=1020-1-blockIdx.x+128;
    const int tile=order>=1020?order-1020:order;
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,Store,2,true,2,decltype(seed),0,0,true,0,0,0,1,1,32,32
#ifndef PU_AFFINE_SEED_RUNTIME
                        ,false,0,0,0,0
#endif
#ifdef PU_AFFINE_SWIZZLED_ROWS
                        ,0,0
#endif
#ifdef PU_AFFINE_PANEL_ORDER
                        ,0,0
#endif
                        ,storage>(
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},Store{},seed,tile);
}
#define AFFINE_HEAD_CORRECTION_PANEL(name,words,unroll,ahead,loads) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_tail_head_corr_panel_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    compute_affine_head_wide_correction<words,unroll,ahead,loads>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio); \
}
AFFINE_HEAD_CORRECTION_PANEL(k16_u4,16,4,false,0)
AFFINE_HEAD_CORRECTION_PANEL(k16_u8,16,8,false,0)
AFFINE_HEAD_CORRECTION_PANEL(k32_u2,32,2,false,0)
AFFINE_HEAD_CORRECTION_PANEL(k32_u4,32,4,false,0)
AFFINE_HEAD_CORRECTION_PANEL(k32_u8,32,8,false,0)
AFFINE_HEAD_CORRECTION_PANEL(k16_ahead,16,4,true,0)
AFFINE_HEAD_CORRECTION_PANEL(k16_stream,16,4,false,1)
AFFINE_HEAD_CORRECTION_PANEL(k32_stream,32,4,false,1)
AFFINE_HEAD_CORRECTION_PANEL(k32_stream_cg,32,4,false,2)
AFFINE_HEAD_CORRECTION_PANEL(k32_stream_a_then_b,32,4,false,3)
#undef AFFINE_HEAD_CORRECTION_PANEL
#endif

#ifdef PU_AFFINE_QUAD_PREFETCH
template<int Order>
__device__ __forceinline__ void compute_affine_head_quad_prefetch(
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb,
    float* out,float w0,float w1,const unsigned int* invalid,
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs,
    int ratio) {
    if (*invalid) return;
    const AffineSeed<8,4,false,false,true,false,0,32> seed{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f};
    using Store=WeightedStoreOperation<false,32>;
    const int order=1020-1-blockIdx.x+128;
    const int tile=order>=1020?order-1020:order;
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,Store,2,true,2,decltype(seed),0,0,true,0,0,0,1,1,32,32
#ifndef PU_AFFINE_SEED_RUNTIME
                        ,false,0,0,0,0
#endif
#ifdef PU_AFFINE_SWIZZLED_ROWS
                        ,0,0
#endif
#ifdef PU_AFFINE_PANEL_ORDER
                        ,0,0
#endif
#ifdef PU_AFFINE_WIDE_CORRECTION
                        ,8
#endif
                        ,Order>(
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},Store{},seed,tile);
}
#define AFFINE_HEAD_QUAD_PREFETCH(name,order) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_tail_head_quad_prefetch_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    compute_affine_head_quad_prefetch<order>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio); \
}
AFFINE_HEAD_QUAD_PREFETCH(a,1)
AFFINE_HEAD_QUAD_PREFETCH(b,2)
AFFINE_HEAD_QUAD_PREFETCH(ab,3)
AFFINE_HEAD_QUAD_PREFETCH(a_ptx,4)
AFFINE_HEAD_QUAD_PREFETCH(b_ptx,5)
AFFINE_HEAD_QUAD_PREFETCH(ab_ptx,6)
#undef AFFINE_HEAD_QUAD_PREFETCH
#endif

#if defined(PU_AFFINE_PANEL_ADDRESS) || defined(PU_AFFINE_NARROW_BANDS) || defined(PU_AFFINE_ROW_MAJOR_HEAD)
__device__ __forceinline__ bool affine_planes_page_aligned(
    const int* ah,const int* ag,const int* bh,const int* bg) {
    return !((reinterpret_cast<size_t>(ah)|reinterpret_cast<size_t>(ag)|
              reinterpret_cast<size_t>(bh)|reinterpret_cast<size_t>(bg))&4095u);
}
#endif

#ifdef PU_AFFINE_PANEL_ADDRESS
template<int Mode,int CacheA,int CacheB,int DotOrder=0>
__device__ __forceinline__ void compute_affine_head_panel_address(
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb,
    float* out,float w0,float w1,const unsigned int* invalid,
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs,
    int ratio) {
    if (*invalid) return;
    const AffineSeed<8,4,false,false,true,false,0,32> seed{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f};
    using Store=WeightedStoreOperation<false,32>;
    const int order=1020-1-blockIdx.x+128;
    const int tile=order>=1020?order-1020:order;
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,Store,2,true,2,decltype(seed),0,0,true,0,0,DotOrder,
                        CacheA,CacheB,32,32
#ifndef PU_AFFINE_SEED_RUNTIME
                        ,false,0,0,0,0
#endif
#ifdef PU_AFFINE_SWIZZLED_ROWS
                        ,0,0
#endif
#ifdef PU_AFFINE_PANEL_ORDER
                        ,0,0
#endif
#ifdef PU_AFFINE_WIDE_CORRECTION
                        ,8
#endif
#ifdef PU_AFFINE_QUAD_PREFETCH
                        ,0
#endif
                        ,Mode>(
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},Store{},seed,tile);
}
#define AFFINE_HEAD_PANEL_ADDRESS(name,mode,ca,cb,dot_order) \
extern "C" __global__ __launch_bounds__(256,2) void name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    if (mode>=3 && !affine_planes_page_aligned(ah,ag,bh,bg)) { \
        compute_affine_head_panel_address<2,1,1,dot_order>( \
            ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio); \
        return; \
    } \
    compute_affine_head_panel_address<mode,ca,cb,dot_order>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio); \
}
#ifdef PU_AFFINE_SEED_RUNTIME
#ifndef PU_AFFINE_ROW_MAJOR_HEAD
AFFINE_HEAD_PANEL_ADDRESS(weighted_affine_tail_head,2,1,1,0)
#endif
#else
AFFINE_HEAD_PANEL_ADDRESS(weighted_affine_tail_head_panel_address_cg,1,1,1,0)
AFFINE_HEAD_PANEL_ADDRESS(weighted_affine_tail_head_panel_address_cg_ptx,2,1,1,0)
AFFINE_HEAD_PANEL_ADDRESS(weighted_affine_tail_head_panel_address_bcs,1,1,3,0)
AFFINE_HEAD_PANEL_ADDRESS(weighted_affine_tail_head_panel_address_bldg,1,1,0,0)
#ifdef PU_AFFINE_DOT_ORDER
AFFINE_HEAD_PANEL_ADDRESS(weighted_affine_tail_head_panel_address_column,2,1,1,1)
AFFINE_HEAD_PANEL_ADDRESS(weighted_affine_tail_head_panel_address_quad4,2,1,1,2)
AFFINE_HEAD_PANEL_ADDRESS(weighted_affine_tail_head_panel_address_xor,2,1,1,3)
AFFINE_HEAD_PANEL_ADDRESS(weighted_affine_tail_head_panel_address_snake,2,1,1,4)
AFFINE_HEAD_PANEL_ADDRESS(weighted_affine_tail_head_panel_address_quad2,2,1,1,5)
AFFINE_HEAD_PANEL_ADDRESS(weighted_affine_tail_head_panel_address_exchange,2,1,1,6)
#endif
#ifdef PU_AFFINE_PAGE_ADDRESS
AFFINE_HEAD_PANEL_ADDRESS(weighted_affine_tail_head_panel_address_page_or,3,1,1,0)
AFFINE_HEAD_PANEL_ADDRESS(weighted_affine_tail_head_panel_address_page_add,4,1,1,0)
#endif
#endif
#undef AFFINE_HEAD_PANEL_ADDRESS
#endif

#if defined(PU_AFFINE_NARROW_BANDS) || defined(PU_AFFINE_ROW_MAJOR_HEAD)
template<int Height,bool Snake>
__device__ __forceinline__ int affine_head_band_tile(int position) {
    static_assert(Height>=4 && Height<=7,"Use bands of four to seven output-tile rows");
    constexpr int columns=32,full_rows=28/Height*Height,remaining=28-full_rows;
    constexpr int full=columns*full_rows,before_last=columns*28;
    int first,rows,index;
    if (position<full) {
        const int band=position/(Height*columns);
        first=band*Height;
        rows=Height;
        index=position%(Height*columns);
    } else if (remaining && position<before_last) {
        first=full_rows;
        rows=remaining;
        index=position-full;
    } else {
        first=28;
        rows=4;
        index=position-before_last;
    }
    const int row=first+index%rows;
    int col=index/rows;
    if (Snake && first<28 && (first/Height)%2) col=columns-1-col;
    return 32*row+col;
}

template<int Height,int Rotation,bool Snake,int Anchored>
__device__ __forceinline__ void compute_affine_head_narrow_bands(
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb,
    float* out,float w0,float w1,const unsigned int* invalid,
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs,
    int ratio) {
    if (*invalid) return;
    const AffineSeed<8,4,false,false,true,false,0,32> seed{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f};
    using Store=WeightedStoreOperation<false,32>;
    const int order=1020-1-blockIdx.x+Rotation;
    const int tile=affine_head_band_tile<Height,Snake>(order>=1020?order-1020:order);
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,1,0,Store,2,true,2,decltype(seed),0,0,true,0,0,0,1,1,32,32
#ifndef PU_AFFINE_SEED_RUNTIME
                        ,false,0,0,0,0
#endif
#ifdef PU_AFFINE_SWIZZLED_ROWS
                        ,0,0
#endif
#ifdef PU_AFFINE_PANEL_ORDER
                        ,0,0
#endif
#ifdef PU_AFFINE_WIDE_CORRECTION
                        ,8
#endif
#ifdef PU_AFFINE_QUAD_PREFETCH
                        ,0
#endif
#ifdef PU_AFFINE_PANEL_ADDRESS
                        ,Anchored
#endif
                        >(
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},Store{},seed,tile);
}
#define AFFINE_HEAD_BANDS(name,rows,rotation,snake,address) \
extern "C" __global__ __launch_bounds__(256,2) void name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    if (address>=3 && !affine_planes_page_aligned(ah,ag,bh,bg)) { \
        compute_affine_head_narrow_bands<rows,rotation,snake,2>( \
            ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio); \
        return; \
    } \
    compute_affine_head_narrow_bands<rows,rotation,snake,address>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio); \
}
#ifdef PU_AFFINE_ROW_MAJOR_HEAD
// Keep the four-row traversal. Pass its output tile directly in row-major order.
AFFINE_HEAD_BANDS(weighted_affine_tail_head,4,128,false,4)
#else
AFFINE_HEAD_BANDS(weighted_affine_tail_head_bands_r5,5,128,false,0)
AFFINE_HEAD_BANDS(weighted_affine_tail_head_bands_r6,6,128,false,0)
AFFINE_HEAD_BANDS(weighted_affine_tail_head_bands_r7,7,128,false,0)
AFFINE_HEAD_BANDS(weighted_affine_tail_head_bands_r5_snake,5,128,true,0)
AFFINE_HEAD_BANDS(weighted_affine_tail_head_bands_r6_snake,6,128,true,0)
AFFINE_HEAD_BANDS(weighted_affine_tail_head_bands_r6_unrotated,6,0,false,0)
#ifdef PU_AFFINE_PANEL_ADDRESS
AFFINE_HEAD_BANDS(weighted_affine_tail_head_bands_r4_anchor,4,128,false,2)
AFFINE_HEAD_BANDS(weighted_affine_tail_head_bands_r5_anchor,5,128,false,2)
AFFINE_HEAD_BANDS(weighted_affine_tail_head_bands_r6_anchor,6,128,false,2)
AFFINE_HEAD_BANDS(weighted_affine_tail_head_bands_r7_anchor,7,128,false,2)
#endif
#endif
#undef AFFINE_HEAD_BANDS
#endif

#ifdef PU_AFFINE_SMALL_HEAD
template<int TileRows,int TileColumns,int WarpRows>
__device__ __forceinline__ void compute_affine_small_head(
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb,
    float* out,float w0,float w1,const unsigned int* invalid,
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs,
    int ratio) {
    if (*invalid) return;
    constexpr int rows=8*TileRows,cols=8*TileColumns,columns=4096/cols;
    constexpr int subrows=128/rows,subcols=128/cols,subtiles=subrows*subcols;
    const int position=1020-1-blockIdx.x/subtiles+128;
    const int original=affine_head_band_tile<4,false>(position>=1020?position-1020:position);
    const int subtile=blockIdx.x%subtiles;
    const int row=original/32*subrows+subtile/subcols;
    const int col=original%32*subcols+subtile%subcols;
    constexpr int stripe=32;
    using Seed=AffineSeed<8,4,false,false,true,false,0,stripe,0,TileRows,TileColumns,8,8>;
    using Store=WeightedStoreOperation<false,stripe>;
    const Seed seed{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f};
    serial_weighted_dot<TileRows,TileColumns,8,8,8,1,true,4,2,1,0,Store,WarpRows,true,2,Seed,
                        0,0,true,0,0,0,1,1,stripe,columns>(
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},Store{},seed,row*columns+col);
}

#define AFFINE_SMALL_HEAD(name,rows,cols,warp_rows,residency) \
extern "C" __global__ __launch_bounds__(rows*cols,residency) void weighted_affine_tail_head_small_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    compute_affine_small_head<rows,cols,warp_rows>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio); \
}
AFFINE_SMALL_HEAD(r64_c128_b3,8,16,2,3)
AFFINE_SMALL_HEAD(r64_c128_b4,8,16,2,4)
AFFINE_SMALL_HEAD(r128_c64_b3,16,8,4,3)
AFFINE_SMALL_HEAD(r128_c64_b4,16,8,4,4)
AFFINE_SMALL_HEAD(r64_c64_b5,8,8,4,5)
AFFINE_SMALL_HEAD(r64_c64_b6,8,8,4,6)
#undef AFFINE_SMALL_HEAD
#endif

#define AFFINE_TAIL_HEAD(name,rows,offset,reverse,cache_b,streaming_store) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_tail_head##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    compute_affine_tail_head<rows,offset,reverse,cache_b,streaming_store>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio,weight); \
}
#ifdef PU_AFFINE_SEED_RUNTIME
#ifndef PU_AFFINE_PANEL_ADDRESS
AFFINE_TAIL_HEAD(,4,128,true,1,false)
#endif
#else
AFFINE_TAIL_HEAD(,4,0,false,1,false)
AFFINE_TAIL_HEAD(_group8,8,0,false,1,false)
AFFINE_TAIL_HEAD(_group16,16,0,false,1,false)
AFFINE_TAIL_HEAD(_group32,32,0,false,1,false)
AFFINE_TAIL_HEAD(_group1,1,0,false,1,false)
AFFINE_TAIL_HEAD(_group2,2,0,false,1,false)
AFFINE_TAIL_HEAD(_group1_reverse,1,128,true,1,false)
AFFINE_TAIL_HEAD(_group2_reverse,2,128,true,1,false)
AFFINE_TAIL_HEAD(_reverse,4,0,true,1,false)
AFFINE_TAIL_HEAD(_rotate128,4,128,false,1,false)
AFFINE_TAIL_HEAD(_reverse_rotate128,4,128,true,1,false)
AFFINE_TAIL_HEAD(_reverse_rotate60,4,60,true,1,false)
AFFINE_TAIL_HEAD(_reverse_bcs,4,0,true,3,false)
AFFINE_TAIL_HEAD(_reverse_store,4,0,true,1,true)

#define AFFINE_TAIL_LOOP(name,words,unroll,lookahead,peel,handoff) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_tail_head_loop_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    compute_affine_tail_head<4,128,true,1,false,false,words,unroll,lookahead,peel,handoff>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio,weight); \
}
AFFINE_TAIL_LOOP(peel8,8,2,true,true,0)
AFFINE_TAIL_LOOP(peel8_u1,8,1,true,true,0)
AFFINE_TAIL_LOOP(handoff8,8,2,true,false,1)
AFFINE_TAIL_LOOP(direct8,8,2,false,false,0)
AFFINE_TAIL_LOOP(ahead4,4,2,true,false,0)
AFFINE_TAIL_LOOP(ahead16,16,2,true,false,0)
AFFINE_TAIL_LOOP(ahead16_u1,16,1,true,false,0)
AFFINE_TAIL_LOOP(direct16_u1,16,1,false,false,0)
#ifdef PU_AFFINE_UNROLL_SCAN
AFFINE_TAIL_LOOP(ahead8_u1,8,1,true,false,0)
AFFINE_TAIL_LOOP(ahead8_u4,8,4,true,false,0)
AFFINE_TAIL_LOOP(ahead8_u8,8,8,true,false,0)
#endif
#undef AFFINE_TAIL_LOOP

#define AFFINE_TAIL_STAGE(name,stage_a,stage_b) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_tail_head_stage_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    compute_affine_tail_head<4,128,true,1,false,false,8,2,true,false,0,0,0,stage_a,stage_b>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio,weight); \
}
AFFINE_TAIL_STAGE(a2,2,0)
AFFINE_TAIL_STAGE(a4,4,0)
AFFINE_TAIL_STAGE(b2,0,2)
AFFINE_TAIL_STAGE(b4,0,4)
AFFINE_TAIL_STAGE(a2_b5,2,5)
AFFINE_TAIL_STAGE(a5_b2,5,2)
AFFINE_TAIL_STAGE(a4_b4,4,4)
#undef AFFINE_TAIL_STAGE

#ifdef PU_AFFINE_PANEL_ORDER
#define AFFINE_TAIL_PANEL_ORDER(name,left_bit,right_bit) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_tail_head_panel_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    compute_affine_tail_head<4,128,true,1,false,false,8,2,true,false,0,0,0,0,0,0,0,0,left_bit,right_bit>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio,weight); \
}
AFFINE_TAIL_PANEL_ORDER(w16,4,4)
AFFINE_TAIL_PANEL_ORDER(w32,5,5)
AFFINE_TAIL_PANEL_ORDER(w64,6,6)
AFFINE_TAIL_PANEL_ORDER(w32_a,5,0)
AFFINE_TAIL_PANEL_ORDER(w32_b,0,5)
AFFINE_TAIL_PANEL_ORDER(w16_32,4,5)
#undef AFFINE_TAIL_PANEL_ORDER
#endif

#ifdef PU_AFFINE_512_THREADS
template<int TileRows,int TileColumns,int RowValues,int ColumnValues,int WarpRows,int Stripe,int PanelWords>
__device__ __forceinline__ void compute_affine_head_512(
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb,
    float* out,float w0,float w1,const unsigned int* invalid,
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs,
    int ratio,float weight) {
    if (*invalid) return;
    static_assert(TileRows*TileColumns==512 && TileRows*RowValues==128 && TileColumns*ColumnValues==128,
                  "Only the number of threads in a 128 by 128 tile changes");
    using Store=WeightedStoreOperation<false,Stripe>;
    const AffineSeed<8,4,false,false,true,false,0,Stripe,0,TileRows,TileColumns,RowValues,ColumnValues>
        seed{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f};
    const int order=1020-1-blockIdx.x+128;
    const int tile=order>=1020?order-1020:order;
    serial_weighted_dot<TileRows,TileColumns,RowValues,ColumnValues,PanelWords,1,true,4,2,4,0,Store,
                        WarpRows,true,2,decltype(seed),0,0,true,0,0,0,1,1,Stripe,32>(
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},Store{},seed,tile);
}

#define AFFINE_TAIL_HEAD_512(name,rows,cols,rvalues,cvalues,warp_rows,stripe,words,min_blocks) \
extern "C" __global__ __launch_bounds__(512,min_blocks) void weighted_affine_tail_head_wide_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    compute_affine_head_512<rows,cols,rvalues,cvalues,warp_rows,stripe,words>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio,weight); \
}
AFFINE_TAIL_HEAD_512(r4_c8,32,16,4,8,2,32,8,2)
AFFINE_TAIL_HEAD_512(r4_c8_warp4,32,16,4,8,4,32,8,2)
AFFINE_TAIL_HEAD_512(r4_c8_w16,32,16,4,8,2,32,16,2)
AFFINE_TAIL_HEAD_512(r4_c8_res1,32,16,4,8,2,32,8,1)
AFFINE_TAIL_HEAD_512(r8_c4,16,32,8,4,2,4,8,2)
AFFINE_TAIL_HEAD_512(r8_c4_warp4,16,32,8,4,4,4,8,2)
AFFINE_TAIL_HEAD_512(r8_c4_w16,16,32,8,4,2,4,16,2)
#undef AFFINE_TAIL_HEAD_512
#endif

#ifdef PU_AFFINE_REGISTER_TILE
template<int RowValues,int ColumnValues,int WarpRows,int Stripe,bool RowLanes>
__device__ __forceinline__ void compute_affine_head_register_tile(
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb,
    float* out,float w0,float w1,const unsigned int* invalid,
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs,
    int ratio) {
    if (*invalid) return;
    constexpr int rows=128/RowValues,cols=128/ColumnValues;
    static_assert(rows*cols==256 && cols%(32/WarpRows)==0,"Keep the 256-thread output block");
    using Store=WeightedStoreOperation<false,Stripe>;
    const AffineSeed<8,4,false,false,true,false,0,Stripe,0,rows,cols,RowValues,ColumnValues>
        seed{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f};
    const int order=1020-1-blockIdx.x+128;
    const int tile=order>=1020?order-1020:order;
    serial_weighted_dot<rows,cols,RowValues,ColumnValues,8,1,true,4,2,4,0,Store,
                        WarpRows,RowLanes,2,decltype(seed),0,0,true,0,0,0,1,1,Stripe,32>(
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},Store{},seed,tile);
}

#define AFFINE_HEAD_REGISTER_TILE(name,rv,cv,warp_rows,stripe,row_lanes) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_tail_head_register_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    compute_affine_head_register_tile<rv,cv,warp_rows,stripe,row_lanes>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio); \
}
AFFINE_HEAD_REGISTER_TILE(r4_c16_w4_s32,4,16,4,32,true)
AFFINE_HEAD_REGISTER_TILE(r4_c16_w4_s16,4,16,4,16,true)
AFFINE_HEAD_REGISTER_TILE(r4_c16_w4_s4,4,16,4,4,true)
AFFINE_HEAD_REGISTER_TILE(r4_c16_w8_s16,4,16,8,16,true)
AFFINE_HEAD_REGISTER_TILE(r16_c4_w2_s4,16,4,2,4,true)
AFFINE_HEAD_REGISTER_TILE(r16_c4_w4_s4,16,4,4,4,true)
AFFINE_HEAD_REGISTER_TILE(r16_c4_w4_s4_cols,16,4,4,4,false)
#undef AFFINE_HEAD_REGISTER_TILE
#endif

#ifdef PU_AFFINE_HEAD_TILES
#define AFFINE_TAIL_RECT(name,order,offset) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_tail_head_rect_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    compute_affine_tail_head<4,offset,true,1,false,false,8,2,true,false,0,0,0,0,0,0,0,order>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio,weight); \
}
AFFINE_TAIL_RECT(r4_c4,22,128)
AFFINE_TAIL_RECT(r8_c4,23,128)
AFFINE_TAIL_RECT(r16_c4,24,128)
AFFINE_TAIL_RECT(r4_c8,32,128)
AFFINE_TAIL_RECT(r8_c8,33,128)
AFFINE_TAIL_RECT(r16_c8,34,128)
AFFINE_TAIL_RECT(r8_c16,43,128)
AFFINE_TAIL_RECT(r4_c32_offset256,0,256)
AFFINE_TAIL_RECT(r4_c32_offset512,0,512)
#undef AFFINE_TAIL_RECT
#endif
#endif
#undef AFFINE_TAIL_HEAD

#define AFFINE_TAIL(name,parts,stripe,separate_path,detached) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_digit_seed_factors_tail_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight,int* partial) { \
    if (*invalid) return; \
    launch_affine_tail<parts,stripe,separate_path,detached>(ah,ag,bh,bg,sa,sb,out,w0,w1,cah,cag,cbh,cbg,cas,cbs,ratio,partial); \
}
AFFINE_TAIL(p8_detached,8,32,false,true)
#ifdef PU_AFFINE_EARLY_TAIL
#define AFFINE_TAIL_STAGE_DEPTH(name,first,guard) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_digit_seed_factors_tail_p8_detached_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight,int* partial) { \
    if (guard && *invalid) return; \
    launch_affine_tail<8,32,false,true>(ah,ag,bh,bg,sa,sb,out,w0,w1,cah,cag,cbh,cbg,cas,cbs,ratio,partial,first); \
}
// These seven slices may run while other rows are being encoded. They only write scratch.
AFFINE_TAIL_STAGE_DEPTH(remaining_k,4,false)
AFFINE_TAIL_STAGE_DEPTH(seed_k,0,true)
#undef AFFINE_TAIL_STAGE_DEPTH
#endif
#ifdef PU_AFFINE_GRAPH_ORDER
#ifdef PU_AFFINE_TAIL_LAST_BLOCK
#define AFFINE_TAIL_ORDER_PUBLISH ,false
#else
#define AFFINE_TAIL_ORDER_PUBLISH
#endif
#define AFFINE_TAIL_BLOCK_ORDER(name,order) \
extern "C" __global__ __launch_bounds__(256,2) \
void weighted_affine_digit_seed_factors_tail_p8_detached_order_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight,int* partial) { \
    if (*invalid) return; \
    launch_affine_tail<8,32,false,true,0,0,0,0 AFFINE_TAIL_ORDER_PUBLISH,order>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,cah,cag,cbh,cbg,cas,cbs,ratio,partial); \
}
AFFINE_TAIL_BLOCK_ORDER(tile_major,1)
AFFINE_TAIL_BLOCK_ORDER(reverse,2)
AFFINE_TAIL_BLOCK_ORDER(reverse_tiles,3)
AFFINE_TAIL_BLOCK_ORDER(rotate_half_k,4)
#undef AFFINE_TAIL_ORDER_PUBLISH
#undef AFFINE_TAIL_BLOCK_ORDER
#endif
#ifndef PU_AFFINE_SEED_RUNTIME
AFFINE_TAIL(p16_detached,16,32,false,true)
AFFINE_TAIL(p2,2,4,false,false)
AFFINE_TAIL(p4,4,4,false,false)
AFFINE_TAIL(p8,8,4,false,false)
AFFINE_TAIL(p16,16,4,false,false)
AFFINE_TAIL(p4_stripe32,4,32,false,false)
AFFINE_TAIL(p8_stripe32,8,32,false,false)
AFFINE_TAIL(p4_separate,4,4,true,false)
AFFINE_TAIL(p8_separate,8,4,true,false)
AFFINE_TAIL(p4_separate_stripe32,4,32,true,false)
AFFINE_TAIL(p8_separate_stripe32,8,32,true,false)
AFFINE_TAIL(p2_detached,2,32,false,true)
AFFINE_TAIL(p4_detached,4,32,false,true)
AFFINE_TAIL(p32_detached,32,32,false,true)

extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_tail_head_relocated(
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb,
    float* out,float w0,float w1,const unsigned int* invalid,
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs,
    int ratio,float weight,int first_tail_tile) {
    compute_affine_tail_head<4,128,true,1,false,true>(
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio,weight,first_tail_tile);
}

extern "C" __global__ __launch_bounds__(128) void weighted_affine_tail_finish_relocated(
    const int4* partial,const float2* sa,const float2* sb,float* output,float weight,
    const unsigned int* invalid,int parts,int first_tail_tile) {
    finish_affine_tail<true>(partial,sa,sb,output,weight,invalid,parts,first_tail_tile);
}

template<int Parts,int LongSlices,int LongWords,int ShortWords,bool Wrap>
__device__ __forceinline__ void launch_affine_tail_schedule(
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb,
    float* out,float ratio,float weight,const int* cah,const int* cag,const int* cbh,const int* cbg,
    const float* cas,const float* cbs,int correction_ratio,int* partial,int first_tile) {
    static_assert(LongSlices*LongWords+(Parts-LongSlices)*ShortWords==1024,"Cover the full depth");
    static_assert(LongWords%8==0 && ShortWords%8==0,"Preserve panel alignment");
    const int slice=blockIdx.x/4,tile=first_tile+blockIdx.x%4;
    const bool long_slice=slice<LongSlices;
    const int start=long_slice?slice*LongWords:LongSlices*LongWords+(slice-LongSlices)*ShortWords;
    const int words=long_slice?LongWords:ShortWords;
    const AffineTailSeed<32> seed{{cah,cag,cbh,cbg,sa,sb,cas,cbs,correction_ratio,1.f},slice==0};
    const AffineTailStore<32> store{partial+blockIdx.x*(128*128)};
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,decltype(store),2,true,2,decltype(seed),
                        0,0,Wrap,0,0,0,1,1,32,32>(
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(ratio),weight,{},store,seed,tile,start,words);
}

#define AFFINE_TAIL_SCHEDULE(parts,long_slices,long_words,short_words,wrap) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_digit_seed_factors_tail_p##parts##_scheduled( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight,int* partial,int first_tile) { \
    if (*invalid) return; \
    launch_affine_tail_schedule<parts,long_slices,long_words,short_words,wrap>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,cah,cag,cbh,cbg,cas,cbs,ratio,partial,first_tile); \
}
AFFINE_TAIL_SCHEDULE(12,4,128,64,true)
AFFINE_TAIL_SCHEDULE(15,8,72,64,false)
AFFINE_TAIL_SCHEDULE(16,0,64,64,true)
#undef AFFINE_TAIL_SCHEDULE

#if defined(PU_AFFINE_PADDED_ROWS) || defined(PU_AFFINE_SWIZZLED_ROWS)
#define AFFINE_TAIL_LAYOUT(name,left_pad,right_pad,left_xor,right_xor) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_tail_head_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    compute_affine_tail_head<4,128,true,1,false,false,8,2,true,false,0,left_pad,right_pad,0,0,left_xor,right_xor>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,invalid,cah,cag,cbh,cbg,cas,cbs,ratio,weight); \
} \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_digit_seed_factors_tail_p16_detached_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight,int* partial) { \
    if (*invalid) return; \
    launch_affine_tail<16,32,false,true,left_pad,right_pad,left_xor,right_xor>( \
        ah,ag,bh,bg,sa,sb,out,w0,w1,cah,cag,cbh,cbg,cas,cbs,ratio,partial); \
}
#ifdef PU_AFFINE_PADDED_ROWS
AFFINE_TAIL_LAYOUT(pad32,8,8,0,0)
AFFINE_TAIL_LAYOUT(pad32_a,8,0,0,0)
AFFINE_TAIL_LAYOUT(pad32_b,0,8,0,0)
AFFINE_TAIL_LAYOUT(pad64,16,16,0,0)
AFFINE_TAIL_LAYOUT(pad128,32,32,0,0)
#endif
#ifdef PU_AFFINE_SWIZZLED_ROWS
AFFINE_TAIL_LAYOUT(xor3,0,0,3,3)
AFFINE_TAIL_LAYOUT(xor5,0,0,5,5)
AFFINE_TAIL_LAYOUT(xor7,0,0,7,7)
AFFINE_TAIL_LAYOUT(xor5_a,0,0,5,0)
AFFINE_TAIL_LAYOUT(xor5_b,0,0,0,5)
AFFINE_TAIL_LAYOUT(xor5_7,0,0,5,7)
#endif
#undef AFFINE_TAIL_LAYOUT
#endif
#endif
