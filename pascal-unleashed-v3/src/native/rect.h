// Separate B representation from clipped slow, even with identical dimensions.
// The signed accumulator bound is Kpad * 127^2 * (14+1) < INT32_MAX at Kpad <= 8192.
// Offset products stay in FP32; no integer seed is added on this route.
static int rect_affine(PuContext *ctx,H stream,const PuGemm *q,D *result,int *pitch){
    int rc,m=round_to(q->m,128),n=round_to(q->n,128),k=round_to(q->k,64);
    int depth=k/32, words=k/4, ratio=(int)affine_ratio;
    const uint64_t mk=(uint64_t)m*k,nk=(uint64_t)n*k;
    int direct=!(q->c.data&15) && contiguous(q->c,q->m,q->n,m,n,PU_F32) && q->alpha==1 && q->beta==0;
    Arena side={0},plan={0};
    D bh=block(&side,nk),bg=block(&side,nk),sb=block(&side,8ULL*n);
    D cb=block(&side,4ULL*n*depth),mask=block(&side,4ULL*k);
    D ah=block(&plan,mk),ag=block(&plan,mk),sa=block(&plan,8ULL*m);
    D ca=block(&plan,4ULL*m*depth),bad=block(&plan,4);
    D out=direct?0:block(&plan,4ULL*m*n),backup=block(&plan,side.used);
    if((rc=reserve(ctx,plan.used))) return rc;
    enum { RECT_AFFINE_CACHE=103 };
    Cache *cached=cache_find(ctx,q,RECT_AFFINE_CACHE);
    Cache *slot=cached?cached:cache_add(ctx,q,RECT_AFFINE_CACHE,side.used);
    D base=ctx->workspace,right=slot?slot->data:base+backup;
    ah+=base;ag+=base;sa+=base;ca+=base;bad+=base;
    bh+=right;bg+=right;sb+=right;cb+=right;mask+=right;
    out=direct?q->c.data:base+out;
    const char* kernel=k<=2048?"rect_pack_1":k<=4096?"rect_pack_2":"rect_pack_4";
    int digits=affine_digits;
    float gain=affine_gain,weight=affine_weight;
    PuMatrix a=q->a,b=q->b;
    int left=1,rhs=2,ra=q->m,rb=q->n,rk=q->k;
    if((rc=cuMemsetD32Async(bad,0,1,stream))) return rc;
    if(!cached){
        if((rc=cuMemsetD32Async(mask,0,k,stream))) return rc;
        RUN(kernel,n,1,512,1,&b.data,&b.row,&b.col,&b.type,&rb,&rk,&k,&bh,&bg,&sb,&cb,&mask,&bad,&rhs,
            &ctx->tables[AFFINE_TABLE+1],&digits,&gain);
    }
    RUN(kernel,m,1,512,1,&a.data,&a.row,&a.col,&a.type,&ra,&rk,&k,&ah,&ag,&sa,&ca,&mask,&bad,&left,
        &ctx->tables[AFFINE_TABLE],&digits,&gain);
    // Do not submit SGEMM or touch caller output until the two-input guard passes.
    if((rc=cuMemcpyDtoHAsync_v2(ctx->flag,bad,4,stream)) || (rc=cuStreamSynchronize(stream))) return rc;
    if(*ctx->flag){
        if(!cached) cache_forget(ctx,slot);
        return -1;
    }
    const float one=1.f,zero=0.f;
    rc=ctx->sgemm(ctx->blas,1,0,n,m,depth,&one,cb,depth,ca,depth,&zero,out,n);
    if(rc) return rc+1000;
    RUN("rect_dense",n/128,m/128,256,1,&ah,&ag,&bh,&bg,&sa,&sb,&out,&n,&words,&ratio,&weight);
    *result=out; *pitch=n;
    return 0;
}
