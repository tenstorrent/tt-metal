import json,os,time,torch
from pathlib import Path
from safetensors import safe_open
import ttnn as tt
HALF=os.getenv('HALF')=='1'
if HALF:
    from head2 import PairHead as BlazeHead
    from sample4 import MeshSampler
else:
    from head8 import BlazeHead
    from sample8 import MeshSampler

o=Path(os.environ['O'])
root=Path(os.environ['R'])
class Score:
    def memory(self):
        m=tt.get_memory_view(self.device,tt.BufferType.L1)
        return dict(allocated=m.total_bytes_allocated_per_bank,free=m.largest_contiguous_bytes_free_per_bank)
    def upload(self,x):
        return tt.from_torch(x,device=self.device,dtype=tt.bfloat16,layout=tt.TILE_LAYOUT,mesh_mapper=self.repeat)
    def __init__(self,mesh,sampler_cls=MeshSampler):
        self.device=mesh
        self.params=0
        self.repeat=tt.replicate_tensor_to_mesh_mapper(mesh)
        self.join=tt.concat_mesh_to_tensor_composer(mesh,1)
        with safe_open(os.environ['MODEL']+'/model.safetensors',framework='pt') as f:
            self.head=BlazeHead(self,f.get_tensor("model.embed_tokens.weight"))
            self.gamma=self.upload(f.get_tensor("model.norm.weight").view(1,2048))
        self.sampler=sampler_cls(mesh)
        self.g=torch.Generator().manual_seed(9257)
    def __call__(self,hidden,check=False,stats=False):
        n,d=hidden.shape
        assert d==2048 and 0<n<=32 and torch.isfinite(hidden).all()
        h=self.upload(torch.nn.functional.pad(hidden,(0,0,0,32-n)))
        squares=tt.multiply(h,h)
        inv=tt.rsqrt(tt.add(tt.mean(squares,dim=-1,keepdim=True),1e-5))
        scores=self.head.project_device(tt.multiply(tt.multiply(h,inv),self.gamma))
        a,p=self.sampler(scores,n,self.g)
        if check:
            full=tt.to_torch(scores,mesh_composer=self.join)[:n,:128256].float().contiguous()
            assert full.shape==(n,128256)
            error=(p.double()-(full.double()/self.sampler.temperature).log_softmax(-1).gather(1,a)).abs().max().item()
            print('sample error',error)
            assert error<1e-4
            return a,p,full
        if stats:
            # The vocabulary tail is zero-padded, so the mean over 128256 needs no masking.
            full=tt.to_torch(scores,mesh_composer=self.join)[:n,:128256]
            return a,p,full.abs().mean(dim=1,dtype=torch.float32)
        return a,p
def run(mesh):
    head=Score(mesh)
    hot=torch.full((32,131072),-64.,dtype=torch.bfloat16)
    hot[:,128256:]=96
    tokens=torch.arange(32)*4096+111
    tokens[-1]=128255
    hot[torch.arange(32),tokens]=64
    x=tt.from_torch(hot,device=mesh,dtype=tt.bfloat16,layout=tt.TILE_LAYOUT,mesh_mapper=tt.shard_tensor_to_mesh_mapper(mesh,1))
    a,p=head.sampler(x,32,head.g)
    assert torch.equal(a,tokens[:,None].expand(32,4)) and p.abs().max()<1e-5
    print('shard tests passed')
    src=root/('results-'+os.environ['RING_JOB'])
    if os.getenv('RING_FALLBACK') and not (src/'hidden-32.pt').exists():src=root/('results-'+os.environ['RING_FALLBACK'])
    files=sorted(src.glob('hidden-*.pt'))
    assert files
    for path in files:
        batch=torch.load(path,weights_only=True,map_location='cpu')
        a,p,logits=head(batch['hidden'],True)
        times=[]
        for _ in range(5):
            t=time.perf_counter()
            head(batch['hidden'])
            times.append(time.perf_counter()-t)
        print('head+sampler',path,times)
        torch.save(dict(ids=batch['ids'],logits=logits,actions=a,old=p,times=times),o/path.name.replace('hidden','logits'))
if __name__=='__main__':
    tt.set_fabric_config(tt.FabricConfig.FABRIC_2D)
    with tt.create_mesh_device(mesh_shape=tt.MeshShape(2 if HALF else 4,2)) as mesh:run(mesh)
