"""Per-device CUDA 12 W8A8 kernels for FP32 inference on the current PyTorch stream."""
import ctypes as c
from pathlib import Path
import torch
P,I=c.c_void_p,c.c_int
def api(dll,key,*args):
    f=getattr(dll,key)
    f.argtypes=args;f.restype=I
    def call(*x):
        rc=f(*x)
        if rc:raise RuntimeError((key,rc))
    return call
class W8A8:
    def __init__(self, algo=1):
        self.device = torch.cuda.current_device()
        torch.cuda.current_stream()
        dr=c.WinDLL("nvcuda.dll")
        bl=c.WinDLL(str(Path(torch.__file__).resolve().parent/'lib/cublas64_12.dll'))
        mod=P();ptx=(Path(__file__).resolve().parents[2] / 'build/bin/plain.ptx').read_bytes()
        api(dr,'cuModuleLoadData',P,P)(c.byref(mod),ptx)
        self.mod=mod
        self.unload=api(dr,'cuModuleUnload',P)
        self.quant=P();self.unpack=P()
        for name,ptr in [(b'quant',self.quant),(b'unpack',self.unpack)]:
            api(dr,'cuModuleGetFunction',P,P,c.c_char_p)(c.byref(ptr),mod,name)
        self.launch=api(dr,'cuLaunchKernel',P,I,I,I,I,I,I,I,P,P,P)
        self.handle=P()
        api(bl,'cublasCreate_v2',P)(c.byref(self.handle))
        self.destroy=api(bl,'cublasDestroy_v2',P)
        self.setstream=api(bl,'cublasSetStream_v2',P,P)
        self.mm=api(bl,'cublasGemmEx',P,I,I,I,I,I,P,P,I,I,P,I,I,P,P,I,I,I,I)
        self.one=I(1);self.zero=I(0);self.algo=algo
        self.stream=None
        self.cache={}
        self.cache_bytes = 0

    def clear_cache(self):
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            self.cache.clear()
            self.cache_bytes = 0

    def close(self):
        with torch.cuda.device(self.device):
            self.clear_cache()
            try:
                self.destroy(self.handle)
            finally:
                self.unload(self.mod)

    def kernel(self,fn,gx,gy,*args):
        a=[I(t) if isinstance(t,int) else P(t.data_ptr() if t is not None else 0) for t in args]
        self.launch(fn,gx,gy,1,256,1,1,0,self.stream,(P*len(a))(*(c.addressof(x) for x in a)),None)
    def select(self):
        st=torch.cuda.current_stream().cuda_stream
        if st!=self.stream:
            if self.stream is not None:
                self.clear_cache()  # Never consume a pending pack on a different stream.
            self.setstream(self.handle,st)
            self.stream=st
    def pack(self,x,rows):
        k=x.shape[1];pitch=(k+3)//4*4
        q=torch.empty((rows,pitch),device=x.device,dtype=torch.int8)
        s=torch.empty(rows,device=x.device,dtype=torch.float32)
        self.kernel(self.quant,rows,1,x.contiguous(),q,s,k,pitch,x.shape[0])
        return q,s
    def gemm(self,q,bt):
        m,k=q.shape;n=bt.shape[1]
        assert k<=131072 and not (n%4 or k%4)
        out=torch.empty((m,n),device=q.device,dtype=torch.int32)
        # CUDA_R_8I=3, CUDA_R_32I=10, CUBLAS_COMPUTE_32I=72.
        self.mm(self.handle,0,0,n,m,k,c.byref(self.one),bt.data_ptr(),3,n,q.data_ptr(),3,k,c.byref(self.zero),out.data_ptr(),10,n,72,self.algo)
        return out

    def linear(self, x, w, bias, token, metrics):
        self.select()
        n, k = w.shape
        m = x.numel() // k
        npad = (n + 3) // 4 * 4
        key = (w.data_ptr(), w.shape, w.stride())
        hit = self.cache.get(key) if token else None
        if hit is not None and hit[0] == token:
            _, bt, sw = hit
            metrics['hits'] = metrics.get('hits', 0) + 1
        else:
            qw, sw = self.pack(w, npad)
            bt = qw.t().contiguous()
            del qw
            metrics['packed'] = metrics.get('packed', 0) + 1
            size = bt.numel() + 4 * sw.numel()
            if token and (hit is not None or self.cache_bytes + size <= 3 * 1024**3):
                # Version tokens and weak references prevent stale pointer reuse.
                self.cache[key] = (token, bt, sw)
                if hit is None:
                    self.cache_bytes += size
        metrics['cache_bytes'] = self.cache_bytes
        q, sx = self.pack(x.reshape(m, k), m)
        dots = self.gemm(q, bt)
        y = torch.empty((*x.shape[:-1], n), device=x.device, dtype=torch.float32)
        self.kernel(self.unpack, (n+255)//256, min(m,65535), dots, sx, sw,
                    None if bias is None else bias.contiguous(), y, m, n, npad)
        metrics['accelerated'] += 1
        metrics['logical_ops'] += 2*m*n*k
        metrics['actual'] = 'int8'
        return y
