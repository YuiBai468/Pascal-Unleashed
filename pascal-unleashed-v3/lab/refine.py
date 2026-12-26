"""Refine a fixed-ratio product-error table on independent normal samples. CPU only."""
from pathlib import Path
import argparse, numpy as np, json
p=argparse.ArgumentParser()
p.add_argument('--bins',type=int,default=256)
p.add_argument('--out',type=Path,required=True)
opt=p.parse_args()
assets=Path(__file__).resolve().parents[1]/'src/native/assets'
prior=np.load(assets/'affine-g64-r14.npz')
grid=np.arange(127*opt.bins+1)/opt.bins
rng=np.random.default_rng(915781)
def masses():
    counts=np.zeros(len(grid))
    for _ in range(16):
        x=rng.standard_normal((128,64,64),dtype=np.float32).astype('f2').astype('f4')
        hi=x.max(2);lo=x.min(2);peak=.5*(hi-lo).max(1,keepdims=True)
        center=np.maximum(hi-peak,np.minimum(0,lo+peak))
        z=np.abs(x-center[:,:,None])*(127*opt.bins/peak[:,:,None])
        idx=np.rint(z).astype('i4').clip(0,len(grid)-1)
        counts+=np.bincount(idx.ravel(),weights=np.broadcast_to(peak[:,:,None]**2,x.shape).ravel(),minlength=len(grid))
    return counts/counts.sum()
def moments(table,hist):
    return table.T@(table*hist[:,None]),table.T@(grid*hist)
def fit(other,hist,w):
    cov,cross=moments(other,hist)
    mat=cov*np.outer(w,w)
    target=np.linalg.solve(mat,w*cross)
    ans=np.empty((len(grid),2),np.int8)
    # At each candidate high byte choose the optimal low byte analytically.
    for i in range(0,len(grid),512):
        x=grid[i:i+512,None]
        h=np.arange(-127,128)
        dx=h-target[0]*x
        l=np.rint(target[1]*x-(mat[0,1]/mat[1,1])*dx).clip(-127,127)
        dy=l-target[1]*x
        cost=mat[0,0]*dx*dx+(2*mat[0,1]*dx+mat[1,1]*dy)*dy
        j=cost.argmin(1)
        ans[i:i+len(x),0]=h[j]
        ans[i:i+len(x),1]=l[np.arange(len(x)),j]
    return ans
pa,pb=masses(),masses()
b=prior['b'][np.rint(grid/prior['step']).astype(int)]
w=prior['weights']
ratio=np.array([14.,1.])
for _ in range(4):
    a=fit(b,pb,w);b=fit(a,pa,w)
    ma,ca=moments(a,pa);mb,cb=moments(b,pb)
    w=ratio*((ratio@(ca*cb))/(ratio@(ma*mb)@ratio))
    print(w)
assert not np.any(a[0]) and not np.any(b[0])
np.savez(opt.out,a=a,b=b,weights=w,step=1/opt.bins,metadata=json.dumps(dict(width=64,ratio=14,centering="minimal",bins=opt.bins)))

