"""P40 shape sweep. CUDA device events and independent FP64 on a rectangular output subset."""
import torch, json, os, statistics, sys
from pathlib import Path
from pascal_unleashed.torch import Engine
from pascal_unleashed import Error
torch.manual_seed(17889)
assert torch.cuda.get_device_name()=='Tesla P40'
root=Path(__file__).resolve().parents[1]
out=[]
def event():return torch.cuda.Event(enable_timing=True)
def timeit(f, rep=13):
    for _ in range(3): f()
    torch.cuda.synchronize()
    times=[]
    for i in range(rep):
        s,e=event(),event()
        s.record(); y=f(); e.record(); e.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times),y
with torch.no_grad():
    for mode in ['slow','fast']:
        eng=Engine(mode,cast_fp32=True)
        for m,n,k in [(4096,2048,2048),(4096,8192,2048),(4096,2048,8192),(512,2048,1024),(512,768,1536),(1024,2560,2560),(2048,3072,3072),(1024,3584,3584),(2031,2049,4096),(4096,4096,4096),(768,1792,5120),(512,1536,6144),(509,701,1037),(257,389,3071),(503,517,4097),(1024,1024,11008)]:
            a=torch.randn(m,k,device='cuda');b=torch.randn(n,k,device='cuda')
            y=torch.empty(m,n,device='cuda')
            native,_=timeit(lambda:a@b.T)
            ms,_=timeit(lambda:eng._run(a,b,y))
            reason=eng.metrics['reason']
            ref=a[:512].double()@b[:512].double().T
            error=float((ref-y[:512,:512]).norm()/ref.norm())
            assert torch.isfinite(y).all() and error<(.002 if mode=='slow' else .009)
            row=dict(m=m,n=n,k=k,mode=mode,ms=ms,fp32_ms=native,speedup=native/ms,reason=reason,relative_subset=error)
            print(mode,m,n,k,round(native,3),round(ms,3),round(native/ms,3),reason,round(error*100,5),flush=True)
            out.append(row)
        eng.close()
    for mode in ['slow','fast']:
        engine=Engine(mode,cache=True,cast_fp32=True,fallback=False)
        b=torch.randn(4096,4096,device='cuda',dtype=torch.float16)
        for m in (4096,271,2048,4096):
            a=torch.randn(4096,m,device='cuda',dtype=b.dtype).T
            y=torch.empty(m,4096,device='cuda')
            engine._run(a,b,y,b)
            ref=a[:128].double()@b[:128].double().T
            assert (ref-y[:128,:128]).norm()/ref.norm()<(.0015 if mode=='slow' else .006)
        b.zero_()
        engine._run(a,b,y,b)
        assert y.count_nonzero()==0
        b[0,0]=float('nan'); y.fill_(55)
        try: engine._run(a,b,y,b)
        except Error: pass
        else: raise AssertionError("Nonfinite input accepted")
        assert (y==55).all()
        engine.close()
(root/'results'/sys.argv[1]).write_text(json.dumps(dict(results=out,cache_and_sentinel='pass'),indent=2))

