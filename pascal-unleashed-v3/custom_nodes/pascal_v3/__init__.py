"""ComfyUI sampler for the Pascal Unleashed v3 release."""
import importlib.util
import logging
from pathlib import Path
import sys
import time
import nodes
import torch

# A separate package key and explicit DLL location allow the v2 node to coexist.
root=Path(__file__).resolve().parents[2]
name='_pascal_v3_local'
if name not in sys.modules:
    spec=importlib.util.spec_from_file_location(name,root/'src/python/pascal_unleashed/__init__.py')
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
from _pascal_v3_local.torch import Engine, patch_linear

class PascalV3Sampler(nodes.KSampler):
    @classmethod
    def INPUT_TYPES(cls):
        types=super().INPUT_TYPES()
        types['required']['backend']=(['native','fast','slow','int8'],)
        return types
    CATEGORY='sampling/Pascal v3'
    FUNCTION='sample'
    def sample(self,model,seed,steps,cfg,sampler_name,scheduler,positive,negative,latent_image,
               denoise=1.0,backend='native'):
        args=(model,seed,steps,cfg,sampler_name,scheduler,positive,negative,latent_image,denoise)
        if backend=='native':
            return super().sample(*args)
        if backend not in ('fast', 'slow', 'int8'):
            raise ValueError(f'Unknown Pascal v3 backend {backend!r}')
        engine=Engine(backend, guard=True, cache=backend=='int8', cast_fp32=True,
                      adaptive=True, immutable_weights=backend=='int8')
        start=time.perf_counter()
        try:
            with patch_linear(engine):
                result=super().sample(*args)
            for device in engine.contexts:
                torch.cuda.synchronize(device)
            logging.info("Pascal v3 sampler %.3f s (includes DLL setup), %s",time.perf_counter()-start,engine.metrics)
            return result
        finally:
            engine.close()

NODE_CLASS_MAPPINGS={'PascalV3Sampler':PascalV3Sampler}
NODE_DISPLAY_NAME_MAPPINGS={'PascalV3Sampler':'Pascal v3 · Adaptive KSampler'}


