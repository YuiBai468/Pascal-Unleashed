// Two integer products share an output tile. The weighted FP32 epilogue runs
// after both accumulators are complete, without a global INT32 result plane.

template<int Policy>
__device__ __forceinline__ int4 load_weighted_vector(const int4* address) {
    if (Policy==0) return __ldg(address);
    int4 value;
    if (Policy==1) {
        asm("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];"
            : "=r"(value.x),"=r"(value.y),"=r"(value.z),"=r"(value.w) : "l"(address));
    } else if (Policy==2) {
        asm("ld.global.ca.v4.s32 {%0,%1,%2,%3}, [%4];"
            : "=r"(value.x),"=r"(value.y),"=r"(value.z),"=r"(value.w) : "l"(address));
    } else {
        asm("ld.global.cs.v4.s32 {%0,%1,%2,%3}, [%4];"
            : "=r"(value.x),"=r"(value.y),"=r"(value.z),"=r"(value.w) : "l"(address));
    }
    return value;
}

#ifdef PU_AFFINE_SWIZZLED_ROWS
template<int Shift>
__device__ __forceinline__ int swizzled_dense_word(int row,int word) {
    // Preserve each eight-word group and spread adjacent rows across different offsets in K.
    static_assert(!Shift || (Shift>=3 && Shift<=7),"The mask must fit in the 1024-word row");
    return Shift?word^((row&7)<<Shift):word;
}
#endif

template<int Groups,int Values,int Words,int Threads,int Policy=0
#ifdef PU_AFFINE_SWIZZLED_ROWS
         ,int XorShift=0
#endif
         >
__device__ __forceinline__ void fetch_weighted(const int* input, int first, int depth, int stride, int tid,
                                              int4 (&vectors)[(Groups*Values*Words+4*Threads-1)/(4*Threads)]) {
    constexpr int pack_count=Groups*Values*Words/4;
    #pragma unroll
    for (int i=0; i<(pack_count+Threads-1)/Threads; ++i) {
        const int index=tid+i*Threads;
        if (pack_count%Threads==0 || index<pack_count) {
            const int row=index/(Words/4), word=(index%(Words/4))*4;
#ifdef PU_AFFINE_SWIZZLED_ROWS
            const int column=swizzled_dense_word<XorShift>(first+row,depth+word);
            vectors[i]=load_weighted_vector<Policy>(reinterpret_cast<const int4*>(input+(first+row)*stride+column));
#else
            vectors[i]=load_weighted_vector<Policy>(reinterpret_cast<const int4*>(input+(first+row)*stride+depth+word));
#endif
        }
    }
}

template<int Groups, int Values, int Words, int Threads, int HighShift=0, int Stripe=4, int Pitch>
__device__ __forceinline__ void stage_weighted(int (&tile)[Words][Pitch], int tid,
                                              const int4 (&vectors)[(Groups*Values*Words+4*Threads-1)/(4*Threads)]) {
    constexpr int pack_count=Groups*Values*Words/4;
    #pragma unroll
    for (int i=0; i<(pack_count+Threads-1)/Threads; ++i) {
        const int index=tid+i*Threads;
        if (pack_count%Threads==0 || index<pack_count) {
            const int row=index/(Words/4), word=(index%(Words/4))*4;
            int group=row/Values;
            if (Values==8) {
                group=(row/(2*Stripe))*(Stripe/4)+(row%Stripe)/4;
                if (row%(2*Stripe)>=Stripe) group=Groups+(group+HighShift)%Groups;
            }
#ifdef PU_AFFINE_REGISTER_TILE
            if (Values==16) {
                const int part=(row/Stripe)%4;
                const int index=(row/(4*Stripe))*(Stripe/4)+(row%Stripe)/4;
                group=part*Groups+(index+part*HighShift)%Groups;
            }
#endif
            const int slot=4*group+row%4;
            tile[word][slot]=vectors[i].x;
            tile[word+1][slot]=vectors[i].y;
            tile[word+2][slot]=vectors[i].z;
            tile[word+3][slot]=vectors[i].w;
        }
    }
}

template<int Groups, int Values, int Words, int HighShift=0, int Pitch>
__device__ __forceinline__ void read_weighted(const int (&tile)[Words][Pitch], int depth, int group,
                                             int (&values)[Values]) {
    const int4 low=*reinterpret_cast<const int4*>(tile[depth]+4*group);
    values[0]=low.x; values[1]=low.y; values[2]=low.z; values[3]=low.w;
#ifdef PU_AFFINE_REGISTER_TILE
    if (Values==16) {
        #pragma unroll
        for (int part=1;part<4;++part) {
            const int slot=4*(part*Groups+(group+part*HighShift)%Groups);
            const int4 vector=*reinterpret_cast<const int4*>(tile[depth]+slot);
            values[4*part]=vector.x;
            values[4*part+1]=vector.y;
            values[4*part+2]=vector.z;
            values[4*part+3]=vector.w;
        }
    }
#endif
    if (Values==8) {
        const int4 high=*reinterpret_cast<const int4*>(tile[depth]+4*(Groups+(group+HighShift)%Groups));
        values[4]=high.x; values[5]=high.y; values[6]=high.z; values[7]=high.w;
    }
}

template<int R,int C,int RV,int CV,int Words,int Unroll>
__device__ __forceinline__ void weighted_dot(const int* ah,const int* ag,const int* bh,const int* bg,
                                           const float2* sa,const float2* sb,float* out,int n,int stride,
                                           float w0,float w1) {
    constexpr int rows=R*RV, cols=C*CV, threads=R*C;
    struct Panels { int a[2][2][Words][rows]; int b[2][2][Words][cols]; };
    union Space { Panels tile; int output[rows][cols+1]; };
    __shared__ __align__(16) Space shared;
    const int plane=threadIdx.x/threads, tid=threadIdx.x%threads;
    const int lane=tid%32, warp=tid/32;
    const int r=(warp/(C/8))*4+lane/8, c=(warp%(C/8))*8+lane%8;
    const int row0=blockIdx.y*rows, col0=blockIdx.x*cols;
    const int* a=plane?ag:ah;
    const int* b=plane?bg:bh;
    int accum[RV][CV]={};
    int4 av[rows*Words/(4*threads)], bv[cols*Words/(4*threads)];
    fetch_weighted<R,RV,Words,threads>(a,row0,0,stride,tid,av);
    fetch_weighted<C,CV,Words,threads>(b,col0,0,stride,tid,bv);
    stage_weighted<R,RV,Words,threads>(shared.tile.a[plane][0],tid,av);
    stage_weighted<C,CV,Words,threads>(shared.tile.b[plane][0],tid,bv);
    __syncthreads();
    for (int depth=0; depth<stride; depth+=Words) {
        const int slot=(depth/Words)&1;
        if (depth+Words<stride) {
            fetch_weighted<R,RV,Words,threads>(a,row0,depth+Words,stride,tid,av);
            fetch_weighted<C,CV,Words,threads>(b,col0,depth+Words,stride,tid,bv);
        }
        #pragma unroll Unroll
        for (int word=0; word<Words; ++word) {
            int x[RV], y[CV];
            read_weighted<R,RV,Words>(shared.tile.a[plane][slot],word,r,x);
            read_weighted<C,CV,Words>(shared.tile.b[plane][slot],word,c,y);
            #pragma unroll
            for (int i=0; i<RV; ++i) {
                #pragma unroll
                for (int j=0; j<CV; ++j) accum[i][j]=__dp4a(x[i],y[j],accum[i][j]);
            }
        }
        if (depth+Words<stride) {
            stage_weighted<R,RV,Words,threads>(shared.tile.a[plane][slot^1],tid,av);
            stage_weighted<C,CV,Words,threads>(shared.tile.b[plane][slot^1],tid,bv);
            __syncthreads();
        }
    }
    __syncthreads();
    if (!plane) {
        #pragma unroll
        for (int i=0;i<RV;++i) {
            #pragma unroll
            for (int j=0;j<CV;++j) shared.output[r*RV+i][c*CV+j]=accum[i][j];
        }
    }
    __syncthreads();
    if (plane) {
        const int col=col0+c*CV;
        float col_scale[CV];
        #pragma unroll
        for (int j=0;j<CV;++j) col_scale[j]=__ldg(&sb[col+j].x);
        #pragma unroll
        for (int i=0;i<RV;++i) {
            const int row=row0+r*RV+i;
            const float scale=__ldg(&sa[row].x);
            #pragma unroll
            for (int j=0;j<CV;++j) out[row*n+col+j]=(scale*col_scale[j])*
                fmaf(w0,float(shared.output[r*RV+i][c*CV+j]),w1*float(accum[i][j]));
        }
    }
}

#define WEIGHTED(name,r,c,rv,cv,words,u,min_blocks) \
extern "C" __global__ __launch_bounds__(2*r*c,min_blocks) \
void name(const int*ah,const int*ag,const int*bh,const int*bg,const float2*sa,const float2*sb, \
          float* out,int n,int k,float w0,float w1) { \
    weighted_dot<r,c,rv,cv,words,u>(ah,ag,bh,bg,sa,sb,out,n,k/4,w0,w1); \
}
#ifndef PU_WEIGHTED_4096_RUNTIME
WEIGHTED(weighted_128_64_32,16,8,8,8,8,2,2)
WEIGHTED(weighted_128_64_64,16,8,8,8,16,2,2)
WEIGHTED(weighted_64_128_32,8,16,8,8,8,2,2)
WEIGHTED(weighted_64_64_32,8,8,8,8,8,2,3)
WEIGHTED(weighted_64_64_64,8,8,8,8,16,2,3)
#endif

template<int RV,int CV>
__device__ __forceinline__ void accumulate_word(const int (&left)[RV],const int (&right)[CV],
                                                 int (&accum)[RV][CV]) {
    #pragma unroll
    for (int i=0;i<RV;++i) {
        #pragma unroll
        for (int j=0;j<CV;++j) accum[i][j]=__dp4a(left[i],right[j],accum[i][j]);
    }
}

struct WeightedTail {
    const unsigned short *ca,*cb;
    const uint4 *ta,*tb;
    const float *ra,*rb;
    const unsigned int *ac,*bc;
    int capacity;
    float gain_a,gain_b;
    const unsigned short* compact;
};

#ifdef PU_WEIGHTED_CORE_EXPERIMENT
__device__ __forceinline__ float component(float4 value,int index) {
    return index==0?value.x:index==1?value.y:index==2?value.z:value.w;
}

template<int RV,int CV>
__device__ __forceinline__ void weighted_tail_write(const int (&accum)[RV][CV],const float2* sa,const float2* sb,
    float* output,int n,int k,int row,int col,const WeightedTail& tails,float weight) {
    const int pitch=(tails.capacity+3)/4;
    const unsigned int* a=tails.ac+(static_cast<size_t>(row/128)*k)*32+(row%128)/4;
    const unsigned int* b=tails.bc+(static_cast<size_t>(col/128)*k)*32+(col%128)/4;
    #pragma unroll
    for (int i=0;i<RV;i+=4) {
        #pragma unroll
        for (int j=0;j<CV;j+=4) {
            float4 left[4],right[4];
            #pragma unroll
            for (int q=0;q<4;++q) {
                const int r=row+i+q,c=col+j+q;
                left[q]=tail_dot_packets4<2>(tails.ta+r*pitch,__ldg(tails.ca+r),b+j/4,
                                            __ldg(tails.ra+r)*tails.gain_b);
                right[q]=tail_dot_packets4<2>(tails.tb+c*pitch,__ldg(tails.cb+c),a+i/4,
                                             __ldg(tails.rb+c)*tails.gain_a);
            }
            #pragma unroll
            for (int q=0;q<4;++q) {
                const int r=row+i+q;
                const float lhs=__ldg(&sa[r].x);
                float cell[4];
                #pragma unroll
                for (int t=0;t<4;++t) {
                    const float rhs=__ldg(&sb[col+j+t].x);
                    const float other=component(right[t],q);
                    const float tail=fmaf(rhs,component(left[q],t),lhs*other);
                    cell[t]=fmaf(lhs*rhs*weight,static_cast<float>(accum[i+q][j+t]),tail);
                }
                *reinterpret_cast<float4*>(output+static_cast<size_t>(r)*n+col+j)=
                    make_float4(cell[0],cell[1],cell[2],cell[3]);
            }
        }
    }
}

template<int RV,int CV>
__device__ __forceinline__ void weighted_left_write(const int (&accum)[RV][CV],const float2* sa,const float2* sb,
    float* output,int n,int k,int row,int col,const WeightedTail& tails,float weight) {
    const int pitch=(tails.capacity+3)/4;
    const unsigned int* panel=tails.bc+static_cast<size_t>(col/128)*k*32+(col%128)/4;
    float column[CV],right_scale[CV];
    #pragma unroll
    for (int j=0;j<CV;++j) {
        column[j]=__ldg(&sb[col+j].x);
        right_scale[j]=__ldg(tails.rb+col+j)*(32512.f*256.f*tails.gain_a);
    }
    #pragma unroll
    for (int i=0;i<RV;++i) {
        const int r=row+i;
        const float scale=__ldg(&sa[r].x);
        const float residual=__ldg(tails.ra+r)*tails.gain_b;
        const unsigned count=__ldg(tails.ca+r);
        #pragma unroll
        for (int j=0;j<CV;j+=4) {
            const float4 left=tail_dot_packets4<2>(tails.ta+r*pitch,count,panel+j/4,residual);
            const size_t at=static_cast<size_t>(r)*n+col+j;
            const uint2 right=*reinterpret_cast<const uint2*>(tails.compact+at);
            const float4 b=make_float4(
                decode_plane_half(static_cast<unsigned short>(right.x))*right_scale[j]*scale,
                decode_plane_half(static_cast<unsigned short>(right.x>>16))*right_scale[j+1]*scale,
                decode_plane_half(static_cast<unsigned short>(right.y))*right_scale[j+2]*scale,
                decode_plane_half(static_cast<unsigned short>(right.y>>16))*right_scale[j+3]*scale);
            const float combined=weight*scale;
            *reinterpret_cast<float4*>(output+at)=make_float4(
                fmaf(combined*column[j],float(accum[i][j]),fmaf(column[j],left.x,b.x)),
                fmaf(combined*column[j+1],float(accum[i][j+1]),fmaf(column[j+1],left.y,b.y)),
                fmaf(combined*column[j+2],float(accum[i][j+2]),fmaf(column[j+2],left.z,b.z)),
                fmaf(combined*column[j+3],float(accum[i][j+3]),fmaf(column[j+3],left.w,b.w)));
        }
    }
}
#endif

template<int Stripe>
__device__ __forceinline__ int weighted_column(int logical,int offset) {
    return (logical/(2*Stripe))*(2*Stripe)+(logical%(2*Stripe))/2+
           (offset/4)*Stripe+offset%4;
}

template<int Stripe,int Values>
__device__ __forceinline__ int weighted_output_column(int logical,int offset) {
    if (Stripe==4) return logical+offset;
#ifdef PU_AFFINE_REGISTER_TILE
    if (Values==16)
        return (logical/(4*Stripe))*(4*Stripe)+(logical%(4*Stripe))/4+(offset/4)*Stripe+offset%4;
#endif
    return weighted_column<Stripe>(logical,offset);
}

template<bool AddAffine=false,int Stripe=4,int ScaleRead=0,bool StreamingStore=false>
struct WeightedStoreOperation {
    template<int RV,int CV>
    __device__ __forceinline__ void operator()(const int (&accum)[RV][CV],const float2* sa,const float2* sb,
        float* out,int n,int first_row,int col,float weight) const {
        static_assert(Stripe==4 || CV==8 || CV==16,"Striped output requires multiple vectors per thread");
        float col_scale[CV],row_scale[RV];
        if (ScaleRead&1) {
            #pragma unroll
            for (int j=0;j<CV;j+=2) {
                const int x=weighted_output_column<Stripe,CV>(col,j);
                const float4 scales=__ldg(reinterpret_cast<const float4*>(sb+x));
                col_scale[j]=scales.x;
                col_scale[j+1]=scales.z;
            }
        } else {
            #pragma unroll
            for (int j=0;j<CV;++j) col_scale[j]=__ldg(&sb[weighted_output_column<Stripe,CV>(col,j)].x);
        }
        if (ScaleRead&2) {
            #pragma unroll
            for (int i=0;i<RV;i+=2) {
                const float4 scales=__ldg(reinterpret_cast<const float4*>(sa+first_row+i));
                row_scale[i]=scales.x;
                row_scale[i+1]=scales.z;
            }
        }
        #pragma unroll
        for (int i=0;i<RV;++i) {
            const int row=first_row+i;
            const float scale=((ScaleRead&2)?row_scale[i]:__ldg(&sa[row].x))*weight;
            #pragma unroll
            for (int j=0;j<CV;j+=4) {
                float4 value=make_float4((scale*col_scale[j])*accum[i][j],
                    (scale*col_scale[j+1])*accum[i][j+1],(scale*col_scale[j+2])*accum[i][j+2],
                    (scale*col_scale[j+3])*accum[i][j+3]);
                const int x=weighted_output_column<Stripe,CV>(col,j);
                float4* address=reinterpret_cast<float4*>(out+static_cast<size_t>(row)*n+x);
                if (AddAffine) {
                    const float4 correction=*address;
                    value.x+=correction.x;
                    value.y+=correction.y;
                    value.z+=correction.z;
                    value.w+=correction.w;
                }
                if (StreamingStore) {
                    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" ::
                        "l"(address),"f"(value.x),"f"(value.y),"f"(value.z),"f"(value.w) : "memory");
                } else {
                    *address=value;
                }
            }
        }
    }
};

using WeightedStore=WeightedStoreOperation<>;

struct WeightedInit {
    template<typename Left,typename Right,typename Accum>
    __device__ __forceinline__ void operator()(Left&,Right&,int,int,int,int,int,Accum&) const {}
};

template<int Order,int RV,int CV>
__device__ __forceinline__ void accumulate_dense_word(const int (&left)[RV],const int (&right)[CV],
                                                      int (&accum)[RV][CV]) {
    if (Order==0) {
        accumulate_word(left,right,accum);
    } else {
        static_assert(Order==0 || (RV==8 && CV==8),"Dense instruction order variants use eight values per side");
        #pragma unroll
        for (int pair=0;pair<RV*CV;++pair) {
            int i=pair/CV,j=pair%CV;
            if (Order==1) {
                i=pair%RV;
                j=pair/RV;
            } else if (Order==2) {
                i=4*(pair/32)+(pair/4)%4;
                j=4*((pair/16)%2)+pair%4;
            } else if (Order==3) {
                j^=i;
            } else if (Order==4) {
                if (i&1) j=CV-1-j;
            } else if (Order==5) {
                const int quad=pair/4;
                i=2*(quad/(CV/2))+(pair/2)%2;
                j=2*(quad%(CV/2))+pair%2;
            }
            if (Order==6) accum[i][j]=__dp4a(right[j],left[i],accum[i][j]);
            else accum[i][j]=__dp4a(left[i],right[j],accum[i][j]);
        }
    }
}

template<int Layout,int Groups,int Values,int Words,int Threads,int Policy=0
#ifdef PU_AFFINE_SWIZZLED_ROWS
         ,int XorShift=0
#endif
         >
__device__ __forceinline__ void fetch_dense_panel(const int* input,int first,int depth,int stride,int tid,
    int4 (&vectors)[(Groups*Values*Words+4*Threads-1)/(4*Threads)]) {
    if (Layout==0) {
        fetch_weighted<Groups,Values,Words,Threads,Policy
#ifdef PU_AFFINE_SWIZZLED_ROWS
                       ,XorShift
#endif
                       >(input,first,depth,stride,tid,vectors);
    } else {
        constexpr int rows=Groups*Values,packs=rows*Words/4;
        static_assert(Layout==0 || rows==128,"Fixed packed panel width");
        static_assert(Layout!=1 || Words==8,"Slab packing uses eight words");
        const int4* panel=reinterpret_cast<const int4*>(input+first*stride+depth*rows);
        #pragma unroll
        for (int i=0;i<(packs+Threads-1)/Threads;++i) {
            const int index=tid+i*Threads;
            if (packs%Threads==0 || index<packs) vectors[i]=load_weighted_vector<Policy>(panel+index);
        }
    }
}

template<int Layout,int Groups,int Values,int Words,int Threads,int Shift,int Stripe=4,int Pitch>
__device__ __forceinline__ void stage_dense_panel(int (&tile)[Words][Pitch],int tid,
    const int4 (&vectors)[(Groups*Values*Words+4*Threads-1)/(4*Threads)]) {
    if (Layout==2) {
        constexpr int packs=Groups*Values*Words/4;
        static_assert(Pitch==128 || Layout!=2,"Vector shared stores require a contiguous panel");
        auto* destination=reinterpret_cast<int4*>(tile);
        #pragma unroll
        for (int i=0;i<(packs+Threads-1)/Threads;++i) {
            const int index=tid+i*Threads;
            if (packs%Threads==0 || index<packs) destination[index]=vectors[i];
        }
    } else {
        stage_weighted<Groups,Values,Words,Threads,Shift,Stripe>(tile,tid,vectors);
    }
}

template<int Order>
__device__ __forceinline__ int2 weighted_4096_tile(int block) {
    if (Order==1) {
        // Deinterleave five tile-coordinate bits for a Morton traversal.
        int x=block&0x155,y=(block>>1)&0x155;
        x=(x|(x>>1))&0x133;
        y=(y|(y>>1))&0x133;
        x=(x|(x>>2))&0x10f;
        y=(y|(y>>2))&0x10f;
        return make_int2((x|(x>>4))&31,(y|(y>>4))&31);
    }
    if (Order==2) {
        const int x=(block/4)%32,y=block/128;
        return make_int2((y&1)?31-x:x,4*y+block%4);
    }
    if (Order==3) return make_int2(block/32,(block+block/32)%32);
    constexpr int columns=1<<(Order/10),rows=1<<(Order%10),area=rows*columns;
    return make_int2(((block/area)%(32/columns))*columns+(block/rows)%columns,
                     (block/(32*rows))*rows+block%rows);
}

#ifdef PU_AFFINE_PANEL_ORDER
template<int Bit>
__device__ __forceinline__ int dense_panel_thread(int tid) {
    static_assert(Bit>=0 && Bit<=7,"The panel has 256 vector-load threads");
    constexpr int mask=(1<<Bit)-1;
    return (tid&~((1<<(Bit+1))-1))|((tid&mask)<<1)|((tid>>Bit)&1);
}
#endif

#ifdef PU_AFFINE_QUAD_PREFETCH
template<int FirstRow,int Rows,int FirstCol,int Cols>
__device__ __forceinline__ void weighted_dot_quads(const int (&x)[8],const int (&y)[8],int (&accum)[8][8]) {
    #pragma unroll
    for (int i=FirstRow;i<FirstRow+Rows;++i) {
        #pragma unroll
        for (int j=FirstCol;j<FirstCol+Cols;++j) accum[i][j]=__dp4a(x[i],y[j],accum[i][j]);
    }
}

template<int Offset,int Groups,int Shift,bool Explicit,int Words,int Pitch>
__device__ __forceinline__ void prefetch_weighted_quad(const int (&tile)[Words][Pitch],int word,int group,int (&v)[8]) {
    const int slot=Offset?Groups+(group+Shift)%Groups:group;
    const int* address=tile[word]+4*slot;
    int4 loaded;
    if (Explicit) {
        const unsigned int shared_address=static_cast<unsigned int>(__cvta_generic_to_shared(address));
        asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" :
            "=r"(loaded.x),"=r"(loaded.y),"=r"(loaded.z),"=r"(loaded.w) : "r"(shared_address) : "memory");
    } else {
        loaded=*reinterpret_cast<const int4*>(address);
    }
    v[Offset]=loaded.x; v[Offset+1]=loaded.y; v[Offset+2]=loaded.z; v[Offset+3]=loaded.w;
}

template<int Order,int Shift,int Words,int PitchA,int PitchB>
__device__ __forceinline__ void weighted_dot_prefetch_quads(const int (&a)[Words][PitchA],
    const int (&b)[Words][PitchB],int row,int col,int (&accum)[8][8]) {
    constexpr int reuse=Order>3?Order-3:Order;
    constexpr bool explicit_load=Order>3;
    int x[8],y[8];
    read_weighted<16,8,Words,Shift>(a,0,row,x);
    read_weighted<16,8,Words,Shift>(b,0,col,y);
    #pragma unroll
    for (int word=0;word<Words-1;++word) {
        if (reuse==1) {
            int next[8];
            read_weighted<16,8,Words,Shift>(b,word+1,col,next);
            weighted_dot_quads<0,4,0,8>(x,y,accum);
            prefetch_weighted_quad<0,16,Shift,explicit_load>(a,word+1,row,x);
            weighted_dot_quads<4,4,0,8>(x,y,accum);
            prefetch_weighted_quad<4,16,Shift,explicit_load>(a,word+1,row,x);
            #pragma unroll
            for (int j=0;j<8;++j) y[j]=next[j];
        } else if (reuse==2) {
            int next[8];
            read_weighted<16,8,Words,Shift>(a,word+1,row,next);
            weighted_dot_quads<0,8,0,4>(x,y,accum);
            prefetch_weighted_quad<0,16,Shift,explicit_load>(b,word+1,col,y);
            weighted_dot_quads<0,8,4,4>(x,y,accum);
            prefetch_weighted_quad<4,16,Shift,explicit_load>(b,word+1,col,y);
            #pragma unroll
            for (int i=0;i<8;++i) x[i]=next[i];
        } else {
            weighted_dot_quads<0,4,0,4>(x,y,accum);
            weighted_dot_quads<0,4,4,4>(x,y,accum);
            prefetch_weighted_quad<0,16,Shift,explicit_load>(a,word+1,row,x);
            weighted_dot_quads<4,4,0,4>(x,y,accum);
            prefetch_weighted_quad<0,16,Shift,explicit_load>(b,word+1,col,y);
            weighted_dot_quads<4,4,4,4>(x,y,accum);
            prefetch_weighted_quad<4,16,Shift,explicit_load>(a,word+1,row,x);
            prefetch_weighted_quad<4,16,Shift,explicit_load>(b,word+1,col,y);
        }
    }
    accumulate_word(x,y,accum);
}
#endif

#ifdef PU_AFFINE_PANEL_ADDRESS
template<int Mode,int CacheA,int CacheB,int LeftPacks,int RightPacks>
__device__ __forceinline__ void fetch_anchored_panel(const int* a,const int* b,unsigned int next,
    int4 (&av)[LeftPacks],int4 (&bv)[RightPacks]) {
    static_assert(!Mode || (LeftPacks==1 && RightPacks==1),"Each thread owns one vector per operand");
    if (Mode>=2) {
        static_assert(Mode<2 || (CacheA==1 && CacheB==1),"The paired PTX load bypasses L1");
        int4 left,right;
#ifdef PU_AFFINE_PAGE_ADDRESS
        if (Mode>=3) {
            // A row begins on a 4 KiB boundary. Both vector starts stay within that page.
            unsigned int alo,ahi,blo,bhi;
            const unsigned int offset=4*next;
            asm("mov.b64 {%0,%1}, %4; mov.b64 {%2,%3}, %5;" :
                "=r"(alo),"=r"(ahi),"=r"(blo),"=r"(bhi) : "l"(a),"l"(b));
            alo=Mode==3?alo|offset:alo+offset;
            blo=Mode==3?blo|offset:blo+offset;
            asm("{ .reg .u64 aa, bb;\n"
                "mov.b64 aa, {%8,%9}; mov.b64 bb, {%10,%11};\n"
                "ld.global.cg.v4.s32 {%0,%1,%2,%3}, [aa];\n"
                "ld.global.cg.v4.s32 {%4,%5,%6,%7}, [bb]; }" :
                "=r"(left.x),"=r"(left.y),"=r"(left.z),"=r"(left.w),
                "=r"(right.x),"=r"(right.y),"=r"(right.z),"=r"(right.w) :
                "r"(alo),"r"(ahi),"r"(blo),"r"(bhi));
        } else
#endif
        {
            asm("{ .reg .u64 ofs, aa, bb;\n"
                "mul.wide.u32 ofs, %10, 4;\n"
                "add.u64 aa, %8, ofs;\n"
                "add.u64 bb, %9, ofs;\n"
                "ld.global.cg.v4.s32 {%0,%1,%2,%3}, [aa];\n"
                "ld.global.cg.v4.s32 {%4,%5,%6,%7}, [bb]; }" :
                "=r"(left.x),"=r"(left.y),"=r"(left.z),"=r"(left.w),
                "=r"(right.x),"=r"(right.y),"=r"(right.z),"=r"(right.w) :
                "l"(a),"l"(b),"r"(next));
        }
        av[0]=left;
        bv[0]=right;
    } else {
        av[0]=load_weighted_vector<CacheA>(reinterpret_cast<const int4*>(a+next));
        bv[0]=load_weighted_vector<CacheB>(reinterpret_cast<const int4*>(b+next));
    }
}
#endif

template<int R,int C,int RV,int CV,int Words,int Unroll,bool LookAhead=false,int Padding=0,
         int HighShift=0,int RowGroup=1,int ApplyTails=0,typename Store=WeightedStore,
         int WarpRows=4,bool RowLaneContiguous=false,int DepthUnroll=1,typename Init=WeightedInit,int TileOrder=0,
         int DenseLayout=0,bool WrapPrefetch=false,int DenseStart=0,int PlaneHandoff=0,int DotOrder=0,
         int CacheA=0,int CacheB=0,int ColumnStripe=4,int GridColumns=0
#ifndef PU_AFFINE_SEED_RUNTIME
         ,bool PeelLastPanel=false,int RowPadA=0,int RowPadB=0,int StageA=0,int StageB=0
#endif
#ifdef PU_AFFINE_SWIZZLED_ROWS
         ,int XorA=0,int XorB=0
#endif
#ifdef PU_AFFINE_PANEL_ORDER
         ,int LoadBitA=0,int LoadBitB=0
#endif
#ifdef PU_AFFINE_WIDE_CORRECTION
         ,int SeedStorageWords=Words
#endif
#ifdef PU_AFFINE_QUAD_PREFETCH
         ,int QuadPrefetch=0
#endif
#ifdef PU_AFFINE_PANEL_ADDRESS
         ,int AnchoredAddress=0,bool SinglePlane=false
#endif
         >
__device__ __forceinline__ void serial_weighted_dot(const int* ah,const int* ag,const int* bh,const int* bg,
                                                   const float2* sa,const float2* sb,float* out,int n,int stride,
                                                   int high_weight,float weight,WeightedTail tails={},Store store={},
                                                   Init init={},int tile_index=-1,int depth_start=0,int depth_words=0) {
    constexpr int rows=R*RV, cols=C*CV, threads=R*C;
    static_assert(ColumnStripe==4 || ((CV==8 || CV==16) && cols%((CV/4)*ColumnStripe)==0 && DenseLayout==0),
                  "Column striping assumes a complete row-major input tile");
#ifdef PU_AFFINE_WIDE_CORRECTION
    static_assert(SeedStorageWords>=Words,"The correction must leave room for the main product");
    __shared__ __align__(16) int shared_a[2][SeedStorageWords][rows+Padding];
    __shared__ __align__(16) int shared_b[2][SeedStorageWords][cols+Padding];
    auto& tile_a=*reinterpret_cast<int (*)[2][Words][rows+Padding]>(shared_a);
    auto& tile_b=*reinterpret_cast<int (*)[2][Words][cols+Padding]>(shared_b);
#else
    __shared__ __align__(16) int tile_a[2][Words][rows+Padding],tile_b[2][Words][cols+Padding];
#endif
#ifdef PU_AFFINE_QUAD_PREFETCH
    static_assert(!QuadPrefetch || (R==16 && C==16 && RV==8 && CV==8),
                  "Four-value prefetch uses the 8 by 8 register tile");
#endif
    const int tid=threadIdx.x, lane=tid%32, warp=tid/32;
#ifdef PU_AFFINE_PANEL_ORDER
    static_assert((!LoadBitA && !LoadBitB) || (Words==8 && threads==256 && rows==128 && cols==128 && DenseLayout==0),
                  "The thread permutation applies to one vector per thread");
    const int dense_tid_a=dense_panel_thread<LoadBitA>(tid);
    const int dense_tid_b=dense_panel_thread<LoadBitB>(tid);
#else
    const int dense_tid_a=tid,dense_tid_b=tid;
#endif
    constexpr int warp_cols=32/WarpRows;
    const int r=(warp/(C/warp_cols))*WarpRows+(RowLaneContiguous?lane%WarpRows:lane/warp_cols);
    const int c=(warp%(C/warp_cols))*warp_cols+(RowLaneContiguous?lane/WarpRows:lane%warp_cols);
    const int block=tile_index<0?blockIdx.y*gridDim.x+blockIdx.x:tile_index;
    const int grid_columns=GridColumns?GridColumns:gridDim.x;
    const int2 tile=TileOrder?weighted_4096_tile<TileOrder>(block):
        make_int2(block/RowGroup%grid_columns,block/(grid_columns*RowGroup)*RowGroup+block%RowGroup);
    const int row0=tile.y*rows,col0=tile.x*cols;
    const int depth_count=depth_words?depth_words:stride;
#ifdef PU_AFFINE_SEED_RUNTIME
    constexpr bool PeelLastPanel=false;
    constexpr int RowPadA=0,RowPadB=0,StageA=0,StageB=0;
#endif
    const int stride_a=stride+RowPadA,stride_b=stride+RowPadB;
    static_assert((RowPadA%4==0 && RowPadB%4==0) && ((!RowPadA && !RowPadB) || DenseLayout==0),
                  "Padded dense rows require aligned row-major vectors");
    static_assert(!PlaneHandoff || WrapPrefetch,"The next plane needs a final prefetch");
    static_assert(!PeelLastPanel || (WrapPrefetch && !PlaneHandoff),"The peeled panel issues no prefetch");
    static_assert((!StageA && !StageB) ||
                  (LookAhead && WrapPrefetch && !PeelLastPanel && StageA<Words && StageB<Words),
                  "Early staging requires an unconditional next panel");
    int accum[RV][CV]={};
    constexpr int initial_slot=DenseStart==1 || DenseStart==2 ? 1 : 0;
    int4 av[(rows*Words+4*threads-1)/(4*threads)],bv[(cols*Words+4*threads-1)/(4*threads)];
#ifdef PU_AFFINE_SWIZZLED_ROWS
    static_assert((!XorA && !XorB) || (DenseLayout==0 && Words==8),"Swizzle uses eight-word row-major panels");
#define DENSE_READ_A fetch_dense_panel<DenseLayout,R,RV,Words,threads,CacheA,XorA>
#define DENSE_READ_B fetch_dense_panel<DenseLayout,C,CV,Words,threads,CacheB,XorB>
#else
#define DENSE_READ_A fetch_dense_panel<DenseLayout,R,RV,Words,threads,CacheA>
#define DENSE_READ_B fetch_dense_panel<DenseLayout,C,CV,Words,threads,CacheB>
#endif
    if (DenseStart==1 || DenseStart==3) {
        DENSE_READ_A(ah,row0,depth_start,stride_a,dense_tid_a,av);
        DENSE_READ_B(bh,col0,depth_start,stride_b,dense_tid_b,bv);
        if (DenseStart==1) {
            // The correction uses slot zero and its barriers also publish this panel.
            stage_dense_panel<DenseLayout,R,RV,Words,threads,HighShift>(tile_a[1],dense_tid_a,av);
            stage_dense_panel<DenseLayout,C,CV,Words,threads,HighShift,ColumnStripe>(tile_b[1],dense_tid_b,bv);
        }
    }
#ifdef PU_AFFINE_WIDE_CORRECTION
    init(shared_a,shared_b,tid,r,c,row0,col0,accum);
#else
    init(tile_a,tile_b,tid,r,c,row0,col0,accum);
#endif
#ifdef PU_AFFINE_PANEL_ADDRESS
    constexpr int planes=SinglePlane?1:2;
#else
    constexpr int planes=2;
#endif
    for (int plane=0; plane<planes; ++plane) {
        const int* a=plane?ag:ah;
        const int* b=plane?bg:bh;
#ifdef PU_AFFINE_PANEL_ADDRESS
        static_assert(!AnchoredAddress || (Words==8 && DenseLayout==0 && !PlaneHandoff &&
                      rows==128 && cols==128 && threads==256),"Anchors match the standard vector-to-row mapping");
#ifdef PU_AFFINE_PAGE_ADDRESS
        static_assert(AnchoredAddress<3 || (!RowPadA && !RowPadB),"Each encoded row uses exactly 4 KiB");
#endif
        const int* a_anchor=a+(row0+dense_tid_a/2)*stride_a+4*(dense_tid_a%2)+depth_start;
        const int* b_anchor=b+(col0+dense_tid_b/2)*stride_b+4*(dense_tid_b%2)+depth_start;
#endif
        if ((DenseStart!=1 && DenseStart!=2 && !plane) || (!PlaneHandoff && plane)) {
            if (DenseStart!=3 || plane) {
                DENSE_READ_A(a,row0,depth_start,stride_a,dense_tid_a,av);
                DENSE_READ_B(b,col0,depth_start,stride_b,dense_tid_b,bv);
            }
            stage_dense_panel<DenseLayout,R,RV,Words,threads,HighShift>(tile_a[initial_slot],dense_tid_a,av);
            stage_dense_panel<DenseLayout,C,CV,Words,threads,HighShift,ColumnStripe>(tile_b[initial_slot],dense_tid_b,bv);
            __syncthreads();
        }
        const int loop_limit=PeelLastPanel?depth_count-Words:depth_count;
        #pragma unroll DepthUnroll
        for (int depth=0; depth<loop_limit; depth+=Words) {
            const int slot=((depth/Words)&1)^initial_slot;
            // Fixed-size experiments can issue a final, unused prefetch from the beginning of K.
            const int next=WrapPrefetch && !PeelLastPanel?
#ifdef PU_AFFINE_PANEL_ADDRESS
                (SinglePlane || (AnchoredAddress==2 && GridColumns==0))?(depth+Words==depth_count?0:depth+Words):
#endif
                (depth+Words)&(depth_count-1):depth+Words;
            if (WrapPrefetch || next<depth_count) {
                const bool next_plane=PlaneHandoff && !next;
#ifdef PU_AFFINE_PANEL_ADDRESS
                if (AnchoredAddress) {
                    fetch_anchored_panel<AnchoredAddress,CacheA,CacheB>(a_anchor,b_anchor,next,av,bv);
                } else
#endif
                {
                    DENSE_READ_A(next_plane?ag:a,row0,depth_start+next,stride_a,dense_tid_a,av);
                    DENSE_READ_B(next_plane?bg:b,col0,depth_start+next,stride_b,dense_tid_b,bv);
                }
            }
#ifdef PU_AFFINE_QUAD_PREFETCH
            if (QuadPrefetch) {
                auto& accum8=*reinterpret_cast<int (*)[8][8]>(accum);
                weighted_dot_prefetch_quads<QuadPrefetch,HighShift>(tile_a[slot],tile_b[slot],r,c,accum8);
            } else
#endif
            if (LookAhead) {
                int x[2][RV],y[2][CV];
                read_weighted<R,RV,Words,HighShift>(tile_a[slot],0,r,x[0]);
                read_weighted<C,CV,Words,HighShift>(tile_b[slot],0,c,y[0]);
                #pragma unroll
                for (int word=0;word<Words-1;++word) {
                    read_weighted<R,RV,Words,HighShift>(tile_a[slot],word+1,r,x[(word+1)%2]);
                    read_weighted<C,CV,Words,HighShift>(tile_b[slot],word+1,c,y[(word+1)%2]);
                    accumulate_dense_word<DotOrder>(x[word%2],y[word%2],accum);
                    if (StageA && word+1==StageA)
                        stage_dense_panel<DenseLayout,R,RV,Words,threads,HighShift>(tile_a[slot^1],dense_tid_a,av);
                    if (StageB && word+1==StageB)
                        stage_dense_panel<DenseLayout,C,CV,Words,threads,HighShift,ColumnStripe>(tile_b[slot^1],dense_tid_b,bv);
                }
                accumulate_dense_word<DotOrder>(x[(Words-1)%2],y[(Words-1)%2],accum);
            } else {
                #pragma unroll Unroll
                for (int word=0;word<Words;++word) {
                    int x[RV],y[CV];
                    read_weighted<R,RV,Words,HighShift>(tile_a[slot],word,r,x);
                    read_weighted<C,CV,Words,HighShift>(tile_b[slot],word,c,y);
                    accumulate_dense_word<DotOrder>(x,y,accum);
                }
            }
            if (WrapPrefetch || next<depth_count) {
                if (!StageA)
                    stage_dense_panel<DenseLayout,R,RV,Words,threads,HighShift>(tile_a[slot^1],dense_tid_a,av);
                if (!StageB)
                    stage_dense_panel<DenseLayout,C,CV,Words,threads,HighShift,ColumnStripe>(tile_b[slot^1],dense_tid_b,bv);
                __syncthreads();
            }
        }
        if (PeelLastPanel) {
            const int slot=((loop_limit/Words)&1)^initial_slot;
            #pragma unroll
            for (int word=0;word<Words;++word) {
                int x[RV],y[CV];
                read_weighted<R,RV,Words,HighShift>(tile_a[slot],word,r,x);
                read_weighted<C,CV,Words,HighShift>(tile_b[slot],word,c,y);
                accumulate_dense_word<DotOrder>(x,y,accum);
            }
            if (!plane && slot==initial_slot) __syncthreads();
        } else if (!WrapPrefetch) __syncthreads();
        if (planes==2 && !plane) {
            #pragma unroll
            for (int i=0;i<RV;++i) {
                #pragma unroll
                for (int j=0;j<CV;++j) accum[i][j]*=high_weight;
            }
        }
    }
    #ifdef PU_WEIGHTED_CORE_EXPERIMENT
    const int col=col0+c*CV;
    if (ApplyTails==1) {
        weighted_tail_write(accum,sa,sb,out,n,4*stride,row0+r*RV,col,tails,weight);
        return;
    }
    if (ApplyTails==2) {
        weighted_left_write(accum,sa,sb,out,n,4*stride,row0+r*RV,col,tails,weight);
        return;
    }
    #endif
    store(accum,sa,sb,out,n,row0+r*RV,col0+c*CV,weight);
#undef DENSE_READ_A
#undef DENSE_READ_B
}

#define SERIAL_WEIGHTED(name,r,c,rv,cv,words,u,min_blocks) \
extern "C" __global__ __launch_bounds__(r*c,min_blocks) \
void name(const int*ah,const int*ag,const int*bh,const int*bg,const float2*sa,const float2*sb, \
          float* out,int n,int k,float w0,float w1) { \
    serial_weighted_dot<r,c,rv,cv,words,u>(ah,ag,bh,bg,sa,sb,out,n,k/4,static_cast<int>(w0),w1); \
}
#ifndef PU_WEIGHTED_4096_RUNTIME
SERIAL_WEIGHTED(serial_128_64_32,16,8,8,8,8,2,4)
SERIAL_WEIGHTED(serial_128_64_64,16,8,8,8,16,2,4)
SERIAL_WEIGHTED(serial_64_128_32,8,16,8,8,8,2,4)
SERIAL_WEIGHTED(serial_64_64_32,8,16,8,4,8,2,4)
SERIAL_WEIGHTED(serial_128_128_32,16,16,8,8,8,2,2)
SERIAL_WEIGHTED(serial_128_128_64,16,16,8,8,16,2,2)
#endif

#define LOOK_AHEAD(name,r,c,rv,cv,words,min_blocks,padding,shift) \
LOOK_AHEAD_GROUP(name,r,c,rv,cv,words,min_blocks,padding,shift,1)
#define LOOK_AHEAD_GROUP(name,r,c,rv,cv,words,min_blocks,padding,shift,group) \
extern "C" __global__ __launch_bounds__(r*c,min_blocks) \
void name(const int*ah,const int*ag,const int*bh,const int*bg,const float2*sa,const float2*sb, \
          float* out,int n,int k,float w0,float w1) { \
    serial_weighted_dot<r,c,rv,cv,words,1,true,padding,shift,group>(ah,ag,bh,bg,sa,sb,out,n,k/4,static_cast<int>(w0),w1); \
}
#ifndef PU_WEIGHTED_4096_RUNTIME
LOOK_AHEAD(ahead_128_64_32,16,8,8,8,8,4,0,0)
LOOK_AHEAD(ahead_64_128_32,8,16,8,8,8,4,0,0)
LOOK_AHEAD(ahead_128_128_32,16,16,8,8,8,2,0,0)
LOOK_AHEAD(ahead_128_128_64,16,16,8,8,16,2,0,0)
LOOK_AHEAD(ahead_128_64_32_pad4,16,8,8,8,8,4,4,0)
LOOK_AHEAD(ahead_128_128_32_pad4,16,16,8,8,8,2,4,0)
LOOK_AHEAD(ahead_128_128_32_pad8,16,16,8,8,8,2,8,0)
LOOK_AHEAD(ahead_128_64_32_shift,16,8,8,8,8,4,4,2)
LOOK_AHEAD(ahead_128_128_32_shift,16,16,8,8,8,2,4,2)
LOOK_AHEAD(ahead_128_128_64_shift,16,16,8,8,16,2,4,1)
LOOK_AHEAD(ahead_128_128_64_pad4,16,16,8,8,16,2,4,0)
LOOK_AHEAD(ahead_64_64_32_shift,8,8,8,8,8,8,4,2)
LOOK_AHEAD(ahead_128_64_32_lowreg,16,16,8,4,8,3,4,2)
LOOK_AHEAD(ahead_64_128_32_lowreg,16,16,4,8,8,3,4,2)
LOOK_AHEAD(ahead_128_64_16_shift,16,8,8,8,4,4,4,2)
LOOK_AHEAD(ahead_128_128_16_shift,16,16,8,8,4,2,4,2)
LOOK_AHEAD(ahead_128_128_32_shift4,16,16,8,8,8,2,4,4)
LOOK_AHEAD_GROUP(ahead_128_128_32_group2,16,16,8,8,8,2,4,2,2)
LOOK_AHEAD_GROUP(ahead_128_128_32_group8,16,16,8,8,8,2,4,2,8)
LOOK_AHEAD_GROUP(ahead_128_64_32_group4,16,8,8,8,8,4,4,0,4)
LOOK_AHEAD_GROUP(ahead_128_128_32_group4,16,16,8,8,8,2,4,2,4)
#endif

#ifdef PU_WEIGHTED_4096_RUNTIME
extern "C" __global__ __launch_bounds__(256,2)
void weighted_4096_guarded(const int* ah,const int* ag,const int* bh,const int* bg,
    const float2* sa,const float2* sb,float* out,float w0,float w1,const unsigned int* invalid) {
    if (*invalid) return;
    constexpr int size=4096;
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,WeightedStore,16,false,2>(ah,ag,bh,bg,sa,sb,out,size,size/4,
        static_cast<int>(w0),w1);
}

extern "C" __global__ __launch_bounds__(256,2)
void weighted_4096_add_affine(const int* ah,const int* ag,const int* bh,const int* bg,
    const float2* sa,const float2* sb,float* out,float w0,float w1,const unsigned int* invalid) {
    if (*invalid) return;
    constexpr int size=4096;
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,0,WeightedStoreOperation<true>,16,false,2>(
        ah,ag,bh,bg,sa,sb,out,size,size/4,static_cast<int>(w0),w1);
}
#endif

#ifdef PU_WEIGHTED_CORE_EXPERIMENT
extern "C" __global__ __launch_bounds__(256,2)
void ahead_128_128_32_fused_tails(const int* ah,const int* ag,const int* bh,const int* bg,
    const float2* sa,const float2* sb,float* out,int n,int k,float w0,float w1,
    const unsigned short* ca,const unsigned short* cb,const uint4* ta,const uint4* tb,
    const float* ra,const float* rb,const unsigned int* ac,const unsigned int* bc,
    int capacity,float gain_a,float gain_b) {
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,2,true>(ah,ag,bh,bg,sa,sb,out,n,k/4,
        static_cast<int>(w0),w1,WeightedTail{ca,cb,ta,tb,ra,rb,ac,bc,capacity,gain_a,gain_b,nullptr});
}

extern "C" __global__ __launch_bounds__(256,2)
void ahead_128_128_32_fused_left(const int* ah,const int* ag,const int* bh,const int* bg,
    const float2* sa,const float2* sb,float* out,int n,int k,float w0,float w1,
    const unsigned short* ca,const uint4* ta,const float* ra,const float* rb,const unsigned int* bc,
    int capacity,float gain_a,float gain_b,const unsigned short* compact) {
    serial_weighted_dot<16,16,8,8,8,1,true,4,2,4,2>(ah,ag,bh,bg,sa,sb,out,n,k/4,
        static_cast<int>(w0),w1,WeightedTail{ca,nullptr,ta,nullptr,ra,rb,nullptr,bc,capacity,gain_a,gain_b,compact});
}
#endif
