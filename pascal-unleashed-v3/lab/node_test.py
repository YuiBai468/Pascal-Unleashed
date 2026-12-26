"""Verify Comfy node coexistence without starting a listener or changing installed files."""
import sys,os,json,importlib.util,pathlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
ci=Path(sys.argv[1])
sys.path.insert(0,str(ci))
sys.argv=[str(ci/'main.py')]
import nodes,torch
from utils.extra_config import load_extra_path_config
import folder_paths
load_extra_path_config(str(root/'comfy-paths.yaml'))
assert str(root/'custom_nodes') in folder_paths.get_folder_paths('custom_nodes')
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path/'__init__.py')
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module
old=ci/'custom_nodes/pascal_ab_test'
if old.exists(): load('original_node',old)
env=os.environ.get('PASCAL_UNLEASHED_DLL')
mod=load('node_v3',root/'custom_nodes/pascal_v3')
from _pascal_v3_local import load as dll
assert dll().pu_version()==b'3.0.0'
assert os.environ.get('PASCAL_UNLEASHED_DLL')==env
node=mod.NODE_CLASS_MAPPINGS['PascalV3Sampler']
for w in (root/'workflows').glob('*.json'):
    graph=json.loads(w.read_text(encoding='utf8'))
    sampler,=[n for n in graph['nodes'] if n['type']=='PascalV3Sampler']
    assert sampler['widgets_values'][-1] in node.INPUT_TYPES()['required']['backend'][0]
    assert all(n['type'] in nodes.NODE_CLASS_MAPPINGS or n['type']=='PascalV3Sampler' for n in graph['nodes'])
    print('OK',w.name)
saved=nodes.KSampler.sample
original=torch.nn.functional.linear
try:
    def smoke(self,*args):
        x=torch.ones((4,5),device='cuda')
        torch.testing.assert_close(torch.nn.functional.linear(x,x), x.new_full((4,4),5))
        return (None,)
    nodes.KSampler.sample=smoke
    for backend in ['fast','slow','int8','native']:
        node().sample(None,1,1,1,'euler','simple',None,None,None,backend=backend)
        assert torch.nn.functional.linear is original
    def fail(self, *args):
        raise InterruptedError("cancelled")
    nodes.KSampler.sample=fail
    for backend in ['slow','fast','int8']:
        try:
            node().sample(None,1,1,1,'euler','simple',None,None,None,backend=backend)
        except InterruptedError:
            assert torch.nn.functional.linear is original
        else:
            raise AssertionError('Cancellation was swallowed')
finally:
    nodes.KSampler.sample=saved
print('v3 isolated DLL, both workflows and sampler restoration passed')

