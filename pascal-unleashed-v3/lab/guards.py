"""Guard and writeback tests on strided rectangular operands on a non-default stream."""
import torch
from pascal_unleashed import *
from pascal_unleashed.torch import Engine
import json
from pathlib import Path
torch.manual_seed(20261226)
assert torch.cuda.get_device_name()=='Tesla P40'
stream=torch.cuda.Stream()
checks={}
with torch.cuda.stream(stream),torch.no_grad(),Context(0) as ctx:
    for mode in ('fast','slow'):
        errors=[]
        for m,n,k in [(385,771,1023),(640,769,2048),(899,512,4096),(723,512,3072),(640,512,2048),(384,384,1024)]:
            a=torch.randn((k,m),device='cuda',dtype=torch.float16).T
            b=torch.randn((n,k+8),device='cuda',dtype=torch.float16)[:,2:2+k]
            base=torch.full((m,n+6),1.25,device='cuda')
            dest=base[:,3:3+n]
            call=Gemm(*map(Engine._descriptor,(a,b,dest)),m,n,k,1,1.5,.25,MODES[mode],OUTLIER_GUARD|FALLBACK,0,0,stream.cuda_stream,0)
            result=ctx.gemm(call)
            gold=1.5*(a.double()@b.double().T)+.3125
            error=float((dest-gold).norm()/gold.norm())
            assert (base[:,:3]==1.25).all() and (base[:,n+3:]==1.25).all()
            assert error<(.0053 if mode=='fast' else .0012), (m,n,k,error)
            errors.append(dict(m=m,n=n,k=k,error=error,reason=result.reason))
        checks[mode]=errors
    # Build valid cached B, then introduce a conflicting outlier only in A.
    m,n,k=513,713,2048
    a=torch.ones((m,k),device='cuda')
    b=torch.randn((n,k),device='cuda')
    b[0,9]=32
    y=torch.zeros((m,n),device='cuda')
    call=Gemm(*map(Engine._descriptor,(a,b,y)),m,n,k,1,1.,0.,3,OUTLIER_GUARD|CAST_FP32|CACHE_WEIGHTS,0.,0,stream.cuda_stream,7)
    r=ctx.gemm(call)
    assert r.accelerated
    a[1,9]=1000; y.fill_(37)
    try:ctx.gemm(call)
    except Error:pass
    else:raise AssertionError('missed collision')
    assert (y==37).all()
    call.flags|=FALLBACK
    r=ctx.gemm(call)
    assert r.reason==3 and r.native
    torch.testing.assert_close(y,a@b.T,rtol=.0001,atol=.001)
    checks['cached_conflict']='rejected, sentinel preserved, native matches'
    a.zero_()
    r=ctx.gemm(call)
    assert r.accelerated and y.count_nonzero()==0
    checks['reuse']='passed'
    stream.synchronize()
print(checks)
(Path(__file__).resolve().parents[1]/'results/guards-dev2.json').write_text(json.dumps(checks,indent=2))

