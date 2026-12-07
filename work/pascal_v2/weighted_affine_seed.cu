#ifdef PU_AFFINE_CORRECTION_LAYOUT
template<int Layout,int Words,int Pitch>
__device__ __forceinline__ void stage_correction_panel(const int* source,int first,int start,int tid,
                                                      int (&shared)[Words][Pitch]) {
    // Each vector supplies one K word from four adjacent rows.
    #pragma unroll
    for (int i=0;i<(Words+7)/8;++i) {
        const int index=256*i+tid;
        if (Words%8==0 || index<Words*32) {
            const int word=index/32, rows=index%32, group=rows/2;
            const int offset=Layout==1?(first+4*rows)*32+4*(start+word):
                             first*32+128*(start+word)+4*rows;
            const int slot=4*((rows&1)?16+(group+2)%16:group);
            const int4 value=__ldg(reinterpret_cast<const int4*>(source+offset));
            *reinterpret_cast<int4*>(shared[word]+slot)=value;
        }
    }
}
#endif

#ifdef PU_AFFINE_WIDE_CORRECTION
template<int Stripe,int Cache,int Words,int Pitch>
__device__ __forceinline__ void stream_correction_vector(const int* source,int first,int start,int vector,
    int (&tile)[Words][Pitch]) {
    constexpr int vectors_per_row=Words/4;
    const int row=vector/vectors_per_row,word=4*(vector%vectors_per_row);
    int group=(row/(2*Stripe))*(Stripe/4)+(row%Stripe)/4;
    if (row%(2*Stripe)>=Stripe) group=16+(group+2)%16;
    const int slot=4*group+row%4;
    const int4 v=load_weighted_vector<Cache>(reinterpret_cast<const int4*>(source+(first+row)*32+start+word));
    tile[word][slot]=v.x;
    tile[word+1][slot]=v.y;
    tile[word+2][slot]=v.z;
    tile[word+3][slot]=v.w;
}

template<int Mode,int Stripe,int Words,int LeftPitch,int RightPitch>
__device__ __forceinline__ void stream_correction_panels(const int* a,const int* b,int row,int col,int start,int tid,
    int (&lhs)[Words][LeftPitch],int (&rhs)[Words][RightPitch]) {
    constexpr int vectors=Words/8,cache=Mode==2?1:0;
    if (Mode==3) {
        #pragma unroll
        for (int i=0;i<vectors;++i) stream_correction_vector<4,cache>(a,row,start,tid+i*256,lhs);
        #pragma unroll
        for (int i=0;i<vectors;++i) stream_correction_vector<Stripe,cache>(b,col,start,tid+i*256,rhs);
    } else {
        #pragma unroll
        for (int i=0;i<vectors;++i) {
            stream_correction_vector<4,cache>(a,row,start,tid+i*256,lhs);
            stream_correction_vector<Stripe,cache>(b,col,start,tid+i*256,rhs);
        }
    }
}
#endif

template<int Words,int InnerUnroll,bool Ahead,bool PrecomputedRatios,bool FoldedFactors=false,
         bool StageDense=false,int CorrectionLayout=0,int ColumnStripe=4,int ScaleRead=0
#if defined(PU_AFFINE_512_THREADS) || defined(PU_AFFINE_SPATIAL_TAIL) || defined(PU_AFFINE_REGISTER_TILE)
         ,int TileRows=16,int TileColumns=16,int RowValues=8,int ColumnValues=8
#endif
#ifdef PU_AFFINE_PARALLEL_HEAD
         ,bool UpperPlaneOnly=false
#endif
#ifdef PU_AFFINE_WIDE_CORRECTION
         ,int CorrectionLoad=0
#endif
         >
struct AffineSeed {
    const int *ah,*ag,*bh,*bg;
    const float2 *dense_sa,*dense_sb;
    const float *sa,*sb;
    int ratio;
    float weight;
    const int *dense_ah=nullptr,*dense_bh=nullptr;

    template<int DenseWords,int Pitch
#ifdef PU_AFFINE_SPATIAL_TAIL
             ,int RightPitch
#endif
             >
    __device__ __forceinline__ void operator()(int (&left)[2][DenseWords][Pitch],
#ifdef PU_AFFINE_SPATIAL_TAIL
        int (&right)[2][DenseWords][RightPitch],
#else
        int (&right)[2][DenseWords][Pitch],
#endif
        int tid,int r,int c,int first_row,int first_col,
#if defined(PU_AFFINE_512_THREADS) || defined(PU_AFFINE_SPATIAL_TAIL) || defined(PU_AFFINE_REGISTER_TILE)
        int (&result)[RowValues][ColumnValues]) const {
#else
        int (&result)[8][8]) const {
        constexpr int TileRows=16,TileColumns=16,RowValues=8,ColumnValues=8;
#endif
        constexpr int depth_words=32,threads=TileRows*TileColumns,shift=2;
        static_assert((!StageDense && !CorrectionLayout) || (TileRows==16 && TileColumns==16),
                      "Specialized correction layouts assume the original thread tile");
        static_assert(Words<=2*DenseWords,"Correction panels must fit inside the dense panels");
#ifdef PU_AFFINE_WIDE_CORRECTION
        static_assert(!CorrectionLoad || (TileRows==16 && TileColumns==16 && RowValues==8 &&
                      ColumnValues==8 && Words%8==0),"Vector streaming uses the original correction tile");
#endif
        static_assert(!StageDense || (Words==8 && DenseWords==8),"The first dense panel needs the unused second slot");
        auto& lhs=*reinterpret_cast<int (*)[Words][Pitch]>(left);
#ifndef PU_AFFINE_SPATIAL_TAIL
        constexpr int RightPitch=Pitch;
#endif
        auto& rhs=*reinterpret_cast<int (*)[Words][RightPitch]>(right);
        #pragma unroll 1
        for (int plane=0;plane<2;++plane) {
            const int* a=plane?ag:ah;
            const int* b=plane?bg:bh;
            int4 av[(TileRows*RowValues*Words+4*threads-1)/(4*threads)];
            int4 bv[(TileColumns*ColumnValues*Words+4*threads-1)/(4*threads)];
            #pragma unroll 1
            for (int start=0;start<depth_words;start+=Words) {
#ifdef PU_AFFINE_WIDE_CORRECTION
                if (CorrectionLoad) {
                    stream_correction_panels<CorrectionLoad,ColumnStripe>(a,b,first_row,first_col,start,tid,lhs,rhs);
                } else
#endif
                #ifdef PU_AFFINE_CORRECTION_LAYOUT
                if (CorrectionLayout) {
                    stage_correction_panel<CorrectionLayout>(a,first_row,start,tid,lhs);
                    stage_correction_panel<CorrectionLayout>(b,first_col,start,tid,rhs);
                } else
                #endif
                {
                    fetch_weighted<TileRows,RowValues,Words,threads>(a,first_row,start,depth_words,tid,av);
                    fetch_weighted<TileColumns,ColumnValues,Words,threads>(b,first_col,start,depth_words,tid,bv);
                    stage_weighted<TileRows,RowValues,Words,threads,shift>(lhs,tid,av);
                    stage_weighted<TileColumns,ColumnValues,Words,threads,shift,ColumnStripe>(rhs,tid,bv);
                }
#ifdef PU_AFFINE_PARALLEL_HEAD
                if (UpperPlaneOnly) asm volatile("bar.sync 1, 256;" ::: "memory");
                else
#endif
                    __syncthreads();
                if (StageDense) {
                    if (plane && start+Words==depth_words) {
                        // Publish the first dense panel at the barrier after the final correction dot products.
                        int4 dense_left[(DenseWords+7)/8],dense_right[(DenseWords+7)/8];
                        fetch_weighted<16,8,DenseWords,256>(dense_ah,first_row,0,1024,tid,dense_left);
                        fetch_weighted<16,8,DenseWords,256>(dense_bh,first_col,0,1024,tid,dense_right);
                        stage_weighted<16,8,DenseWords,256,shift>(left[1],tid,dense_left);
                        stage_weighted<16,8,DenseWords,256,shift>(right[1],tid,dense_right);
                    }
                }
                if (Ahead) {
                    int x[2][RowValues],y[2][ColumnValues];
                    read_weighted<TileRows,RowValues,Words,shift>(lhs,0,r,x[0]);
                    read_weighted<TileColumns,ColumnValues,Words,shift>(rhs,0,c,y[0]);
                    #pragma unroll
                    for (int word=0;word<Words-1;++word) {
                        read_weighted<TileRows,RowValues,Words,shift>(lhs,word+1,r,x[(word+1)%2]);
                        read_weighted<TileColumns,ColumnValues,Words,shift>(rhs,word+1,c,y[(word+1)%2]);
                        accumulate_word(x[word%2],y[word%2],result);
                    }
                    accumulate_word(x[(Words-1)%2],y[(Words-1)%2],result);
                } else {
                    #pragma unroll InnerUnroll
                    for (int word=0;word<Words;++word) {
                        int x[RowValues],y[ColumnValues];
                        read_weighted<TileRows,RowValues,Words,shift>(lhs,word,r,x);
                        read_weighted<TileColumns,ColumnValues,Words,shift>(rhs,word,c,y);
                        accumulate_word(x,y,result);
                    }
                }
#ifdef PU_AFFINE_PARALLEL_HEAD
                if (UpperPlaneOnly) asm volatile("bar.sync 1, 256;" ::: "memory");
                else
#endif
                    __syncthreads();
            }
            if (!plane) {
                #pragma unroll
                for (int i=0;i<RowValues;++i) {
                    #pragma unroll
                    for (int j=0;j<ColumnValues;++j) result[i][j]*=ratio;
                }
            }
        }
        // Convert correction digits to the units of the first dense integer accumulator.
        const int row=first_row+r*RowValues,col=first_col+c*ColumnValues;
        static_assert(!ScaleRead || FoldedFactors,"Vector correction loads use folded factors");
        float columns[ColumnValues],rows[RowValues];
        if (ScaleRead&1) {
            #pragma unroll
            for (int j=0;j<ColumnValues;j+=4) {
                const int x=weighted_output_column<ColumnStripe,ColumnValues>(col,j);
                const float4 factors=__ldg(reinterpret_cast<const float4*>(sb+x));
                columns[j]=factors.x; columns[j+1]=factors.y;
                columns[j+2]=factors.z; columns[j+3]=factors.w;
            }
        } else {
            #pragma unroll
            for (int j=0;j<ColumnValues;++j) {
                const int x=weighted_output_column<ColumnStripe,ColumnValues>(col,j);
                columns[j]=__ldg(sb+x);
                if (!PrecomputedRatios && !FoldedFactors) columns[j]*=__frcp_rn(__ldg(&dense_sb[x].x));
            }
        }
        if (ScaleRead&2) {
            #pragma unroll
            for (int i=0;i<RowValues;i+=4) {
                const float4 factors=__ldg(reinterpret_cast<const float4*>(sa+row+i));
                rows[i]=factors.x; rows[i+1]=factors.y;
                rows[i+2]=factors.z; rows[i+3]=factors.w;
            }
        }
        #pragma unroll
        for (int i=0;i<RowValues;++i) {
            float row_factor=(ScaleRead&2)?rows[i]:__ldg(sa+row+i);
            if (!FoldedFactors) row_factor*=weight;
            if (!PrecomputedRatios && !FoldedFactors) row_factor*=__frcp_rn(__ldg(&dense_sa[row+i].x));
            #pragma unroll
            for (int j=0;j<ColumnValues;++j) result[i][j]=__float2int_rn(float(result[i][j])*(row_factor*columns[j]));
        }
    }
};

#define AFFINE_SEED_TUNED(name,warp,by_row,unroll,words,inner,ahead,ratios,step,group,shift,residency,dense_ratio,dense_weight,corr_ratio,corr_weight,order) \
extern "C" __global__ __launch_bounds__(256,residency) void name(const int* ah,const int* ag,const int* bh,const int* bg, \
    const float2* sa,const float2* sb,float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    if (*invalid) return; \
    const float scale=(corr_weight)/((dense_ratio)*(dense_weight)); \
    const AffineSeed<words,inner,ahead,ratios> init{cah,cag,cbh,cbg,sa,sb,cas,cbs,corr_ratio,scale}; \
    serial_weighted_dot<16,16,8,8,step,1,true,4,shift,group,0,WeightedStore,warp,by_row,unroll,decltype(init),order>( \
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(dense_ratio),dense_weight,{},WeightedStore{},init); \
}
#define AFFINE_SEED_LAYOUT(name,warp,by_row,unroll,words,inner,ahead,ratios,step,group,shift) \
    AFFINE_SEED_TUNED(name,warp,by_row,unroll,words,inner,ahead,ratios,step,group,shift,2,w0,w1,ratio,weight,0)
#define AFFINE_SEED(name,warp,by_row,unroll,words,inner,ahead,ratios) \
    AFFINE_SEED_LAYOUT(name,warp,by_row,unroll,words,inner,ahead,ratios,8,4,2)

AFFINE_SEED(weighted_affine_digit_seed_r2,2,true,2,8,2,false,false)
#ifdef PU_AFFINE_SCALE_FACTORS
#define AFFINE_FACTORS(name,warp,by_row,unroll,wrap,correction_unroll) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_digit_seed_factors_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    if (*invalid) return; \
    const AffineSeed<8,correction_unroll,false,false,true> init{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f}; \
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,WeightedStore,warp,by_row,unroll,decltype(init),0,0,wrap>( \
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},WeightedStore{},init); \
}
#ifndef PU_AFFINE_SEED_RUNTIME
AFFINE_FACTORS(wrap_u4,2,true,2,true,4)
AFFINE_FACTORS(wrap,2,true,2,true,2)
AFFINE_FACTORS(r2,2,true,2,false,2)
AFFINE_FACTORS(r16,16,false,2,false,2)
AFFINE_FACTORS(u4,2,true,4,false,2)
#endif
#endif
#ifdef PU_AFFINE_BOUNDARY_PREFETCH
#define AFFINE_BOUNDARY(name,start,handoff) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_digit_seed_factors_overlap_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    if (*invalid) return; \
    const AffineSeed<8,2,false,false,true,start==2> init{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f,ah,bh}; \
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,WeightedStore,2,true,2,decltype(init),0,0,true,start,handoff>( \
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},WeightedStore{},init); \
}
AFFINE_BOUNDARY(early,1,0)
AFFINE_BOUNDARY(late,2,0)
AFFINE_BOUNDARY(registers,3,0)
AFFINE_BOUNDARY(handoff,0,1)
AFFINE_BOUNDARY(early_handoff,1,1)
AFFINE_BOUNDARY(late_handoff,2,1)
#endif
#ifdef PU_AFFINE_CORRECTION_LAYOUT
#define AFFINE_CORRECTION_CORE(name,layout,words,unroll,ahead) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_digit_seed_factors_correction_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    if (*invalid) return; \
    const AffineSeed<words,unroll,ahead,false,true,false,layout> init{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f}; \
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,WeightedStore,2,true,2,decltype(init),0,0,true>( \
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},WeightedStore{},init); \
}
AFFINE_CORRECTION_CORE(row_w4,0,4,2,false)
AFFINE_CORRECTION_CORE(row_w16,0,16,2,false)
AFFINE_CORRECTION_CORE(row_w8_u1,0,8,1,false)
AFFINE_CORRECTION_CORE(row_w8_u4,0,8,4,false)
AFFINE_CORRECTION_CORE(row_w8_ahead,0,8,2,true)
AFFINE_CORRECTION_CORE(interleaved_w8,1,8,2,false)
AFFINE_CORRECTION_CORE(interleaved_w16,1,16,2,false)
AFFINE_CORRECTION_CORE(panel_w4,2,4,2,false)
AFFINE_CORRECTION_CORE(panel_w8,2,8,2,false)
AFFINE_CORRECTION_CORE(panel_w16,2,16,2,false)
AFFINE_CORRECTION_CORE(panel_w8_ahead,2,8,2,true)
#endif
#ifdef PU_AFFINE_DENSE_SCHEDULE
#define AFFINE_DENSE_SCHEDULE(name,order,shift,warp,by_row,padding,depth_unroll,correction_unroll) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_digit_seed_factors_schedule_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    if (*invalid) return; \
    const AffineSeed<8,correction_unroll,false,false,true> init{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f}; \
    serial_weighted_dot<16,16,8,8,8,1,true,padding,shift,4,0,WeightedStore,warp,by_row,depth_unroll, \
        decltype(init),0,0,true,0,0,order>(ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},WeightedStore{},init); \
}
AFFINE_DENSE_SCHEDULE(column,1,2,2,true,4,2,4)
AFFINE_DENSE_SCHEDULE(quadrants,2,2,2,true,4,2,4)
AFFINE_DENSE_SCHEDULE(diagonal,3,2,2,true,4,2,4)
AFFINE_DENSE_SCHEDULE(shift4,0,4,2,true,4,2,4)
AFFINE_DENSE_SCHEDULE(shift6,0,6,2,true,4,2,4)
AFFINE_DENSE_SCHEDULE(padding8,0,2,2,true,8,2,4)
AFFINE_DENSE_SCHEDULE(warp4,0,2,4,true,4,2,4)
AFFINE_DENSE_SCHEDULE(warp8,0,2,8,true,4,2,4)
AFFINE_DENSE_SCHEDULE(depth4,0,2,2,true,4,4,4)
AFFINE_DENSE_SCHEDULE(correction8,0,2,2,true,4,2,8)
#endif
#ifdef PU_AFFINE_DENSE_CACHE
#define AFFINE_DENSE_CACHE(name,cache_a,cache_b) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_digit_seed_factors_cache_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    if (*invalid) return; \
    const AffineSeed<8,4,false,false,true> init{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f}; \
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,WeightedStore,2,true,2,decltype(init),0,0,true,0,0,0,cache_a,cache_b>( \
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},WeightedStore{},init); \
}
AFFINE_DENSE_CACHE(cg,1,1)
AFFINE_DENSE_CACHE(cg_a,1,0)
AFFINE_DENSE_CACHE(cg_b,0,1)
AFFINE_DENSE_CACHE(ca,2,2)
AFFINE_DENSE_CACHE(cs,3,3)
AFFINE_DENSE_CACHE(cs_a,3,0)
AFFINE_DENSE_CACHE(cs_b,0,3)
#endif
#if defined(PU_AFFINE_EPILOGUE) || defined(PU_AFFINE_SEED_RUNTIME)
#define AFFINE_EPILOGUE(name,stripe,seed_reads,store_reads,warp,by_row,cache,streaming) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_digit_seed_factors_epilogue_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    if (*invalid) return; \
    using Store=WeightedStoreOperation<false,stripe,store_reads,streaming>; \
    const AffineSeed<8,4,false,false,true,false,0,stripe,seed_reads> init{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,1.f}; \
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,Store,warp,by_row,2,decltype(init),0,0,true,0,0,0,cache,cache,stripe>( \
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},Store{},init); \
}
AFFINE_EPILOGUE(stripe32_cg,32,0,0,2,true,1,false)
#ifdef PU_AFFINE_EPILOGUE
AFFINE_EPILOGUE(seed_cols,4,1,0,2,true,0,false)
AFFINE_EPILOGUE(seed_rows,4,2,0,2,true,0,false)
AFFINE_EPILOGUE(seed_both,4,3,0,2,true,0,false)
AFFINE_EPILOGUE(store_cols,4,0,1,2,true,0,false)
AFFINE_EPILOGUE(store_rows,4,0,2,2,true,0,false)
AFFINE_EPILOGUE(store_both,4,0,3,2,true,0,false)
AFFINE_EPILOGUE(all_vectors,4,3,3,2,true,0,false)
AFFINE_EPILOGUE(stripe8,8,0,0,2,true,0,false)
AFFINE_EPILOGUE(stripe16,16,0,0,2,true,0,false)
AFFINE_EPILOGUE(stripe32,32,0,0,2,true,0,false)
AFFINE_EPILOGUE(stripe64,64,0,0,2,true,0,false)
AFFINE_EPILOGUE(stripe64_vectors,64,3,3,2,true,0,false)
AFFINE_EPILOGUE(stripe8_seed,8,1,0,2,true,0,false)
AFFINE_EPILOGUE(stripe16_seed,16,1,0,2,true,0,false)
AFFINE_EPILOGUE(stripe32_seed,32,1,0,2,true,0,false)
AFFINE_EPILOGUE(stripe32_streaming,32,0,0,2,true,0,true)
AFFINE_EPILOGUE(stripe32_seed_streaming,32,1,0,2,true,0,true)
AFFINE_EPILOGUE(stripe32_seed_cg,32,1,0,2,true,1,false)
AFFINE_EPILOGUE(stripe32_warp4,32,0,0,4,true,0,false)
#endif
#endif
#ifdef PU_AFFINE_WRAP_PREFETCH
#define AFFINE_WRAP(name,words,unroll,ahead,warp,by_row) \
extern "C" __global__ __launch_bounds__(256,2) void weighted_affine_digit_seed_wrap_##name( \
    const int* ah,const int* ag,const int* bh,const int* bg,const float2* sa,const float2* sb, \
    float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    if (*invalid) return; \
    const AffineSeed<8,2,false,false> init{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,weight/(w0*w1)}; \
    serial_weighted_dot<16,16,8,8,words,2,ahead,4,2,4,0,WeightedStore,warp,by_row,unroll,decltype(init),0,0,true>( \
        ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},WeightedStore{},init); \
}
AFFINE_WRAP(w8,8,2,true,2,true)
AFFINE_WRAP(w8_u1,8,1,true,2,true)
AFFINE_WRAP(w8_u4,8,4,true,2,true)
AFFINE_WRAP(w8_direct,8,2,false,2,true)
AFFINE_WRAP(w8_r16,8,2,true,16,false)
AFFINE_WRAP(w4_u4,4,4,true,2,true)
AFFINE_WRAP(w16,16,1,true,2,true)
#endif
#ifdef PU_AFFINE_DIRECT_LAYOUT
#define AFFINE_DIRECT(name,layout,padding,words,warp,by_row,depth_unroll) \
extern "C" __global__ __launch_bounds__(256,2) void name(const int* ah,const int* ag,const int* bh,const int* bg, \
    const float2* sa,const float2* sb,float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    if (*invalid) return; \
    const AffineSeed<8,2,false,false> init{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,weight/(w0*w1)}; \
    serial_weighted_dot<16,16,8,8,words,1,true,padding,2,4,0,WeightedStore,warp,by_row,depth_unroll, \
        decltype(init),0,layout>(ah,ag,bh,bg,sa,sb,out,4096,1024,static_cast<int>(w0),w1,{},WeightedStore{},init); \
}
AFFINE_DIRECT(weighted_affine_digit_seed_slabs_r2,1,4,8,2,true,2)
AFFINE_DIRECT(weighted_affine_digit_seed_slabs_r16,1,4,8,16,false,2)
AFFINE_DIRECT(weighted_affine_digit_seed_panels_r2,2,0,8,2,true,2)
AFFINE_DIRECT(weighted_affine_digit_seed_panels_r16,2,0,8,16,false,2)
AFFINE_DIRECT(weighted_affine_digit_seed_panels_r2_k64,2,0,16,2,true,1)
AFFINE_DIRECT(weighted_affine_digit_seed_panels_r16_k64,2,0,16,16,false,1)
#endif
#ifndef PU_AFFINE_SEED_RUNTIME
AFFINE_SEED(weighted_affine_digit_seed_r16,16,false,2,8,2,false,false)
AFFINE_SEED(weighted_affine_digit_seed_ahead,16,false,2,8,2,true,false)
AFFINE_SEED(weighted_affine_digit_seed_k64,16,false,2,16,2,false,false)
AFFINE_SEED(weighted_affine_digit_seed_k64_r2,2,true,2,16,2,false,false)
AFFINE_SEED(weighted_affine_digit_seed_pack_r16,16,false,2,8,2,false,true)
AFFINE_SEED(weighted_affine_digit_seed_pack_r2,2,true,2,8,2,false,true)
AFFINE_SEED(weighted_affine_digit_seed_pack_r2_u4,2,true,4,8,2,false,true)
AFFINE_SEED_LAYOUT(weighted_affine_digit_seed_layout_g1,2,true,2,8,2,false,false,8,1,2)
AFFINE_SEED_LAYOUT(weighted_affine_digit_seed_layout_g2,2,true,2,8,2,false,false,8,2,2)
AFFINE_SEED_LAYOUT(weighted_affine_digit_seed_layout_g8,2,true,2,8,2,false,false,8,8,2)
AFFINE_SEED_LAYOUT(weighted_affine_digit_seed_layout_s4,2,true,2,8,2,false,false,8,4,4)
AFFINE_SEED_LAYOUT(weighted_affine_digit_seed_layout_s6,2,true,2,8,2,false,false,8,4,6)
AFFINE_SEED_LAYOUT(weighted_affine_digit_seed_layout_u1,2,true,1,8,2,false,false,8,4,2)
AFFINE_SEED_LAYOUT(weighted_affine_digit_seed_layout_u4,2,true,4,8,2,false,false,8,4,2)
AFFINE_SEED_LAYOUT(weighted_affine_digit_seed_layout_k16,2,true,4,8,2,false,false,4,4,2)
AFFINE_SEED_LAYOUT(weighted_affine_digit_seed_layout_k64,2,true,1,8,2,false,false,16,4,2)
AFFINE_SEED_LAYOUT(weighted_affine_digit_seed_layout_r4,4,true,2,8,2,false,false,8,4,2)
AFFINE_SEED_LAYOUT(weighted_affine_digit_seed_layout_r8,8,true,2,8,2,false,false,8,4,2)
#endif

#ifdef PU_AFFINE_SEED_TUNE
AFFINE_SEED_TUNED(weighted_affine_digit_seed_tune_one,2,true,2,8,2,false,false,8,4,2,1,w0,w1,ratio,weight,0)
AFFINE_SEED_TUNED(weighted_affine_digit_seed_tune_one_g8,2,true,2,8,2,false,false,8,8,2,1,w0,w1,ratio,weight,0)
AFFINE_SEED_TUNED(weighted_affine_digit_seed_tune_one_u4,2,true,4,8,2,false,false,8,4,2,1,w0,w1,ratio,weight,0)
AFFINE_SEED_TUNED(weighted_affine_digit_seed_tune_three,2,true,2,8,2,false,false,8,4,2,3,w0,w1,ratio,weight,0)
AFFINE_SEED_TUNED(weighted_affine_digit_seed_tune_static,2,true,2,8,2,false,false,8,4,2,2,PU_DENSE_RATIO,PU_DENSE_WEIGHT,PU_CORR_RATIO,PU_CORR_WEIGHT,0)
AFFINE_SEED_TUNED(weighted_affine_digit_seed_tune_static_one,2,true,2,8,2,false,false,8,4,2,1,PU_DENSE_RATIO,PU_DENSE_WEIGHT,PU_CORR_RATIO,PU_CORR_WEIGHT,0)
AFFINE_SEED_TUNED(weighted_affine_digit_seed_tune_static_ratio,2,true,2,8,2,false,false,8,4,2,2,PU_DENSE_RATIO,w1,PU_CORR_RATIO,weight,0)
AFFINE_SEED_TUNED(weighted_affine_digit_seed_tune_shift1,2,true,2,8,2,false,false,8,4,1,2,w0,w1,ratio,weight,0)
AFFINE_SEED_TUNED(weighted_affine_digit_seed_tune_shift3,2,true,2,8,2,false,false,8,4,3,2,w0,w1,ratio,weight,0)
#endif

#ifdef PU_AFFINE_SEED_TILE_ORDER
#define AFFINE_SEEDED_ORDER(name,order) \
    AFFINE_SEED_TUNED(name,2,true,2,8,2,false,false,8,4,2,2,w0,w1,ratio,weight,order)
AFFINE_SEEDED_ORDER(weighted_affine_digit_seed_order_morton,1)
AFFINE_SEEDED_ORDER(weighted_affine_digit_seed_order_serpentine,2)
AFFINE_SEEDED_ORDER(weighted_affine_digit_seed_order_diagonal,3)
AFFINE_SEEDED_ORDER(weighted_affine_digit_seed_order_4x2,12)
AFFINE_SEEDED_ORDER(weighted_affine_digit_seed_order_2x4,21)
AFFINE_SEEDED_ORDER(weighted_affine_digit_seed_order_4x4,22)
AFFINE_SEEDED_ORDER(weighted_affine_digit_seed_order_4x8,32)
AFFINE_SEEDED_ORDER(weighted_affine_digit_seed_order_8x4,23)
AFFINE_SEEDED_ORDER(weighted_affine_digit_seed_order_8x8,33)
#endif

#ifdef PU_SEEDED_SLAB_ONLY
#define AFFINE_SEED_SLAB(name,warp,by_row,group,unroll,ahead,residency) \
extern "C" __global__ __launch_bounds__(256,residency) void name(const int* ah,const int* ag,const int* bh,const int* bg, \
    const float2* sa,const float2* sb,float* out,float w0,float w1,const unsigned int* invalid, \
    const int* cah,const int* cag,const int* cbh,const int* cbg,const float* cas,const float* cbs, \
    int ratio,float weight) { \
    if (*invalid) return; \
    const AffineSeed<8,2,false,false> init{cah,cag,cbh,cbg,sa,sb,cas,cbs,ratio,weight/(w0*w1)}; \
    weighted_fixed_pipeline<8,warp,by_row,group,unroll,ahead>(ah,ag,bh,bg,sa,sb,out,static_cast<int>(w0),w1,init); \
}
AFFINE_SEED_SLAB(weighted_affine_digit_seed_slab_r2,2,true,4,1,true,2)
AFFINE_SEED_SLAB(weighted_affine_digit_seed_slab_r2_g2,2,true,2,1,true,2)
AFFINE_SEED_SLAB(weighted_affine_digit_seed_slab_r2_g8,2,true,8,1,true,2)
AFFINE_SEED_SLAB(weighted_affine_digit_seed_slab_r2_u3,2,true,4,3,true,2)
AFFINE_SEED_SLAB(weighted_affine_digit_seed_slab_r2_direct,2,true,4,1,false,2)
AFFINE_SEED_SLAB(weighted_affine_digit_seed_slab_r16,16,false,4,1,true,2)
AFFINE_SEED_SLAB(weighted_affine_digit_seed_slab_r4,4,false,4,1,true,2)
AFFINE_SEED_SLAB(weighted_affine_digit_seed_slab_one,2,true,4,1,true,1)
AFFINE_SEED_SLAB(weighted_affine_digit_seed_slab_one_direct,2,true,4,1,false,1)
#endif
