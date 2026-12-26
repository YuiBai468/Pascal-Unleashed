"""P40 release ComfyUI comparison. Use only trusted local model weights."""
import numpy as np, hashlib
from PIL import Image
import sys, os, time, json, argparse, collections, pathlib, logging
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("model",choices=["turbo","xxx"])
p.add_argument("--comfy",type=Path,required=True)
args=p.parse_args()
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(args.comfy))
sys.argv=[str(args.comfy/'main.py'),'--gpu-only','--disable-pinned-memory','--force-fp32','--use-pytorch-cross-attention','--disable-all-custom-nodes']
import comfy.options
comfy.options.enable_args_parsing()
import torch, torch.nn.functional as F
import nodes, comfy.model_management as mm
sys.path.insert(0,str(root/'custom_nodes'))
from pascal_v3 import PascalV3Sampler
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


    import contextlib

    scenes={
      'lighthouse':('A red lighthouse on a rocky island, clear blue sky, sea foam, sunset light, seagulls, detailed landscape illustration, no people',seed),
      'cat':('Close-up portrait of a fluffy orange tabby cat with green eyes sitting beside a small brass alarm clock and a fern on a wooden windowsill, rainy street beyond the window, soft natural window light, intricate whiskers and detailed fur, no people',4830210573)}
    negative='blurry, text, watermark'
    neg,=nodes.CLIPTextEncode().encode(clip,negative)
    positives={k:nodes.CLIPTextEncode().encode(clip,v[0])[0] for k,v in scenes.items()}
    latent,=nodes.EmptyLatentImage().generate(w,h,1)
    def sample(num,scene):
        sd=scenes[scene][1]
        torch.manual_seed(sd)
        return nodes.common_ksampler(model,sd,num,cfg,sampler,scheduler,positives[scene],neg,latent)[0]
    print('warmup',flush=True)
    warm=sample(2,'lighthouse')
    vae.decode(warm['samples']).float().cpu()
    del warm
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    records=[]
    for mode in ['int8','fast','slow','native']:
        scene='lighthouse'
        sd=scenes[scene][1]
        torch.manual_seed(sd)
        start=time.perf_counter()
        samples=PascalV3Sampler().sample(model,sd,steps,cfg,sampler,scheduler,positives[scene],neg,latent,backend=mode)[0]
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        assert F.linear is native
        decoded=vae.decode(samples['samples']).float().cpu()
        assert decoded.isfinite().all()
        buf=np.clip(255*decoded.reshape(h,w,3).numpy(),0,255).astype(np.uint8)
        digest=hashlib.sha256(buf.tobytes()).hexdigest()
        reference=root/'results'/'comparison'/f"{args.model}-1-{'fp32' if mode=='native' else mode}.json"
        same=digest==json.loads(reference.read_text())['pixel_hash']
        print('RESULT',mode,round(seconds,3),digest,same,flush=True)
        records.append(dict(mode=mode,seconds=seconds,pixel_hash=digest,matches_reference=same))
        (root/'results'/f'release-{args.model}.json').write_text(json.dumps(records,indent=2))
        del samples,decoded
    assert all(r['matches_reference'] for r in records)
main()
