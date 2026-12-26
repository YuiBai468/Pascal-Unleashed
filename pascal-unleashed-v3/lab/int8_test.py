import json,torch,torch.nn.functional as F
from pathlib import Path
from pascal_unleashed.w8a8 import W8A8
from pascal_unleashed.torch import Engine
torch.manual_seed(4673)
assert torch.cuda.get_device_name(0)=='Tesla P40'
records=[]
with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
    engine=Engine('int8',cache=True,immutable_weights=True)
    e=engine._context(torch.device('cuda:0'))
    e.select()
    for m,n,k in [(1,11,9),(43,117,65),(512,640,640),(4096,2048,2048)]:
        x=torch.randn(k,m,device='cuda').T;w=torch.randn((n,k),device='cuda')
        b=torch.randn(n,device='cuda')
        if m>1:x[0].zero_()
        w[-1].zero_()
        y=engine.linear(F.linear,x,w,b)
        q,s=e.pack(x,m);wt,sw=e.pack(w,(n+3)//4*4)
        z=e.gemm(q,wt.T.contiguous())[:,:n]
        def ref(v):
            s=v.abs().amax(1)/127
            s[s==0]=1
            return (v/s[:,None]).round().clamp(-127,127).to(torch.int8),s
        a,sa=ref(x);c,sc=ref(w)
        assert torch.equal(q[:,:k],a) and torch.equal(wt[:n,:k],c)
        expected=a.double()@c.double().T
        assert torch.equal(z,expected.int())
        gold=expected.float()*(sa[:,None]*sc)+b
        torch.testing.assert_close(y,gold,atol=2e-5,rtol=1e-5)
        assert torch.equal(y,engine.linear(F.linear,x,w,b))
        fp=x@w.T+b
        row=dict(m=m,n=n,k=k,exact_int32=int(z.numel()),max_abs_vs_quant_ref=(y-gold).abs().max().item(),rel_vs_fp32=((y-fp).norm()/fp.norm()).item())
        print(row,flush=True);records.append(row)
    assert engine.metrics['hits']==4
    engine.close()
(Path(__file__).resolve().parents[1]/'results/w8a8-check.json').write_text(json.dumps(records,indent=2))


# Reuse a versioned tensor, then invalidate on an in-place write and a stream switch.
engine = Engine('int8', cache=True)
try:
    x = torch.randn(2, 5, 13, device='cuda')
    w = torch.randn(17, 13, device='cuda')
    y = engine.linear(F.linear, x, w)
    assert torch.equal(y, engine.linear(F.linear, x, w))
    w.zero_()
    assert engine.linear(F.linear, x, w).count_nonzero() == 0
    assert engine.metrics['hits'] == 1 and engine.metrics['packed'] == 2
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        assert engine.linear(F.linear, x, w).count_nonzero() == 0
    assert engine.metrics['packed'] == 3
    assert engine.matmul(x[0], w.T).shape == (5,17)
    engine.clear()
    assert not engine.contexts[0].cache
    x.requires_grad_(True)
    engine.linear(F.linear, x, w).sum().backward()
    assert x.grad is not None and engine.metrics['native'] == 1
    assert torch.equal(engine.linear(F.linear, x.detach().cpu(), w.cpu()), y.cpu().zero_())
    print('Weight version, stream, matmul, clear, autograd and CPU fallback passed')
finally:
    engine.close()
