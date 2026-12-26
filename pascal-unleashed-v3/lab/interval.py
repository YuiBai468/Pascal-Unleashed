"""Pack the two-level approximation minimizing expected dot-product residual."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
book=np.load(root/'src/native/assets/refined.npz')
weights=book['weights']
rng=np.random.default_rng(915781)
def moments(q):
    x=rng.standard_normal((2048,64,64),dtype='f4').astype('f2').astype('f4')
    hi=x.max(2); lo=x.min(2)
    peak=.5*(hi-lo).max(1,keepdims=True)
    center=np.maximum(hi-peak,np.minimum(0,lo+peak))
    normalized=np.abs(x-center[:,:,None])*(127/peak[:,:,None])
    hist=np.bincount(np.rint(normalized*256).astype(int).ravel(),weights=np.broadcast_to(peak[:,:,None]**2,x.shape).ravel(),minlength=len(q))
    hist/=hist.sum()
    m=q.T@(q*hist[:,None])
    target=np.linalg.solve(m, q.T@(np.arange(len(q))/256*hist))/weights
    return m*np.outer(weights,weights),target
def optimal(x,m,t):
    h=np.rint(t[0]*x)[...,None]+np.arange(-2,3)
    h=np.clip(h,-127,127)
    dh=h-t[0]*x[...,None]
    g=np.rint(t[1]*x[...,None]-m[0,1]/m[1,1]*dh).clip(-127,127)
    dg=g-t[1]*x[...,None]
    cost=m[0,0]*dh**2+2*m[0,1]*dh*dg+m[1,1]*dg**2
    idx=cost.argmin(-1)[...,None]
    def get(y):return np.take_along_axis(y,idx,-1)[...,0]
    return get(cost),get(h).astype(int)*256+get(g).astype(int)+128
def make(m,t,bins):
    shift=5
    size=1<<shift
    n=127*bins//size
    start=(np.arange(n)[:,None]*size-.5)/bins
    b=np.arange(size)/size
    left,p=optimal(start+b*size/(2*bins),m,t)
    right,q=optimal(start+(1+b)*size/(2*bins),m,t)
    cost=left*b+right*(1-b)+(b**3+(1-b)**3)*(t@m@t)*(size/bins)**2/12
    best=cost.argmin(1)
    a=np.arange(n)
    p=p[a,best];q=q[a,best];p[best==0]=q[best==0]
    diff=q-p
    assert abs(diff).max()<1024
    packed=((best<<27)|((diff&2047)<<16)|(p&65535)).astype('u4')
    # Each interval has one initial signed high/biased low pair,
    # an 11-bit signed jump, and the 5-bit index of the first new pair.
    return np.r_[packed, np.uint32(127*256+255)]
tables={}
for side,other in [('a','b'),('b','a')]:
    m,t=moments(book[other].astype(float))
    print(side,m,t)
    tables[side]=make(m,t,640)
np.savez(root/'src/native/assets/interval.npz',**tables)
