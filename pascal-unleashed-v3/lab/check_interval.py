"""Exercise every warp and half in the 4096 interval kernel, without fallback."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import numpy as np
from pascal_unleashed import Context, OUTLIER_GUARD, Error

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'work/pascal_v2'))
from weighted_native_fixed_regression import setup, upload, download, input_pair, SIZE

records=[]
with ExitStack() as stack:
    ctx=stack.enter_context(Context(0))
    q=setup(ctx,stack)
    q.flags=OUTLIER_GUARD
    a,b=input_pair(92701)
    upload(ctx,q.a,a)
    upload(ctx,q.b,b)
    out=np.empty((SIZE,SIZE),'f4')
    assert ctx.gemm(q).accelerated==1
    download(ctx,q,out)
    prior=out.copy()
    out.fill(-77.25)
    upload(ctx,q.c,out)
    # Spread individual corruptions over all warps, including first/last lane.
    specials=(0x7c00,0xfc00,0x7e01,0x7c01,0xffff)
    for side,mat,host in [('a',q.a,a),('b',q.b,b)]:
        for i in range(32):
            r=(i*4095)//31
            col=(i%16)*256+(31 if i>=16 else 0)*8+(i%8)
            addr=mat.data+2*(SIZE*r+col)
            bits=specials[i%len(specials)]
            data=np.array([bits],'u2')
            ctx.upload(addr,data.ctypes.data,2)
            try:
                ctx.gemm(q)
            except Error as err:
                assert err.status==4,err
            else:
                raise AssertionError((side,r,col,bits))
            download(ctx,q,out)
            assert (out==-77.25).all()
            ctx.upload(addr,host.ctypes.data+2*(SIZE*r+col),2)
            records.append(dict(operand=side,row=r,column=col,bits=hex(bits)))
    assert ctx.gemm(q).accelerated==1
    download(ctx,q,out)
    np.testing.assert_array_equal(out,prior)
print(len(records),'nonfinite cases rejected, output preserved, valid replay identical')
(root/'results/interval-guards.json').write_text(json.dumps(dict(
    nonfinite=records,guard_reject=True,sentinel_preserved=True,replay_identical=True),indent=2))

