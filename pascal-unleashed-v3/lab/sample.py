"""Run the installed ComfyUI loaders and sampler in-process, with no server or disk images."""
import sys, os, time, json, argparse, collections, pathlib, logging
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("model",choices=["turbo","xxx"])
p.add_argument("label")
p.add_argument("modes",nargs="+")
p.add_argument("--profile",action="store_true")
p.add_argument("--steps",type=int)
p.add_argument("--comfy",type=Path,required=True)
args=p.parse_args()
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(args.comfy))
sys.argv=[str(args.comfy/'main.py'),'--gpu-only','--disable-pinned-memory','--force-fp32','--use-pytorch-cross-attention','--disable-all-custom-nodes']
import comfy.options
comfy.options.enable_args_parsing()
import torch, torch.nn.functional as F
import nodes, comfy.model_management as mm
from pascal_unleashed.torch import Engine
assert torch.cuda.get_device_name(0)=='Tesla P40'
logging.basicConfig(level=logging.INFO)
torch.set_num_threads(2)
# Stream validated tensor slices straight to GPU on low-RAM Windows hosts.
import comfy.utils, safetensors, math
original_load=comfy.utils.load_torch_file
def stream_load(ckpt,safe_load=False,device=None,return_metadata=False,**kw):
    if not str(ckpt).endswith(".safetensors"):
        return original_load(ckpt,safe_load,device,return_metadata,**kw)
    print("stream",ckpt,flush=True)
    with open(ckpt,'rb') as f:
        size=int.from_bytes(f.read(8),"little")
        assert 0<size<100_000_000
        header=json.loads(f.read(size))
        metadata=header.pop('__metadata__',{})
        keys=set(header)
        offset=0
        for start,end in sorted(s['data_offsets'] for s in header.values()):
            assert start==offset and end>=start
            offset=end
        assert offset+8+size==os.fstat(f.fileno()).st_size
        sd={}
        if args.model=='xxx':
            import mmap
            view=memoryview(mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ))
        for name in sorted(keys,key=lambda x:header[x]['data_offsets'][0]):
            spec=header[name]; start,end=spec['data_offsets']
            typ=comfy.utils._TYPES[spec['dtype']]
            assert math.prod(spec['shape'])*typ.itemsize==end-start
            if args.model=='xxx' and end>start:
                sd[name]=torch.frombuffer(view[8+size+start:8+size+end],dtype=typ).reshape(spec['shape'])
                continue
            f.seek(8+size+start)
            buf=bytearray(end-start)
            if f.readinto(buf)!=len(buf):raise EOFError(ckpt)
            tensor=torch.frombuffer(buf,dtype=typ) if buf else torch.empty(0,dtype=typ)
            sd[name]=tensor.reshape(spec['shape']).to("cuda:0")
    return (sd,metadata or {}) if return_metadata else sd
comfy.utils.load_torch_file=stream_load
native=F.linear
@torch.inference_mode()
def main():
    if args.model=='turbo':
        with torch.device("cuda:0"): model,=nodes.UNETLoader().load_unet('anima-turbo-v1.1-fp32.safetensors','default')
        clip,=nodes.CLIPLoader().load_clip('qwen_3_06b_base-fp32.safetensors','stable_diffusion')
        vae,=nodes.VAELoader().load_vae('qwen_image_vae-fp32.safetensors')
        w,h,seed,steps,cfg,sampler,scheduler=1024,1024,182542122411276,8,1.0,'euler','simple'
    else:
        with torch.device("cuda:0"): model,clip,vae=nodes.CheckpointLoaderSimple().load_checkpoint('XXX-Ray-v1.1-DMD2-fp32.safetensors')
        w,h,seed,steps,cfg,sampler,scheduler=896,1152,249841237248077,10,1.2,'lcm','exponential'
    steps=args.steps or steps
    pos,=nodes.CLIPTextEncode().encode(clip,'A red lighthouse on a rocky island, clear blue sky, sea foam, sunset light, seagulls, detailed landscape illustration, no people')
    neg,=nodes.CLIPTextEncode().encode(clip,'blurry, text, watermark')
    latent,=nodes.EmptyLatentImage().generate(w,h,1)
    def sample(num):
        torch.manual_seed(seed)
        return nodes.common_ksampler(model,seed,num,cfg,sampler,scheduler,pos,neg,latent)[0]
    print('warmup',flush=True)
    sample(2)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    ref=None
    for i,mode in enumerate(args.modes):
        eng=None if mode=='fp32' else Engine(mode.split('-')[0],guard=True,cache='cache' in mode or mode=='int8',immutable_weights=mode=='int8',cast_fp32=True)
        if eng and 'cache' in mode: os.environ['PU_IMMUTABLE_WEIGHTS']='1'
        if eng:
            # PTX JIT and DLL load are process startup costs, not denoising.
            init=time.perf_counter()
            eng._context(torch.device('cuda:0'))
            init=time.perf_counter()-init
        else: init=0.
        records=[]; reasons=collections.Counter()
        def linear(input,weight,bias=None):
            if args.profile:
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                before=eng.metrics['accelerated'] if eng else 0
                tick=time.perf_counter()
            out=eng.linear(native,input,weight,bias) if eng else native(input,weight,bias)
            if eng: reasons[(input.numel()//weight.shape[1],*weight.shape,eng.metrics.get('reason',-1))]+=1
            if args.profile:
                end.record()
                path='fp32' if not eng else 'gpu' if eng.metrics['accelerated']>before else 'native'
                records.append(((input.numel()//weight.shape[1],*weight.shape,str(input.dtype),path),start,end,1000*(time.perf_counter()-tick)))
            return out
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        F.linear=linear if args.profile or eng else native
        t=time.perf_counter()
        try:
            samples=sample(steps)
            torch.cuda.synchronize()
            seconds=time.perf_counter()-t
        finally:
            F.linear=native
        peak=torch.cuda.max_memory_allocated()
        metrics=eng.metrics.copy() if eng else {}
        if eng: eng.close()
        groups=collections.defaultdict(lambda:[0,0.,0.])
        for key,s,e,cpu in records:
            a=groups[key];a[0]+=1;a[1]+=s.elapsed_time(e);a[2]+=cpu
        rows=[dict(m=k[0],n=k[1],k=k[2],dtype=k[3],path=k[4],calls=v[0],ms=v[1],host_ms=v[2]) for k,v in groups.items()]
        rows.sort(key=lambda r:-r['ms'])
        print(mode,seconds,metrics,rows[:6],flush=True)
        decoded=vae.decode(samples['samples']).float().cpu()
        assert decoded.isfinite().all()
        if ref is None and mode=='fp32':ref=decoded
        mse=((decoded-ref)**2).mean().item() if ref is not None else None
        result=dict(model=args.model,seed=seed,steps=steps,width=w,height=h,cfg=cfg,sampler=sampler,scheduler=scheduler,profile=args.profile,mode=mode,seconds=seconds,peak_torch_bytes=peak,metrics=metrics,init_seconds=init,linear=rows,mse=mse,reasons=[[*key,count] for key,count in reasons.items()])
        path=root/'results'/f'{args.label}-{args.model}-{i}-{mode}.json'
        path.write_text(json.dumps(result,indent=2))
        print(path,mse,flush=True)
main()





