# R13 debug: does the exact (hi/lo) combine matter for bf16 / bf8b input? Tail pilot (+3 sigma) at mean 0, and N(0,1)
# with the natural pilot. R13 commit (no split, _gn_r13_commit) vs current (hi/lo), vs fp64 GroupNorm of the quantized x.
import torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b as cur
from ttnn.operations._gn_r13_commit import groupnorm_sc_N_1_HW_C_b as r13c
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config
device = ttnn.open_device(device_id=0)
def rrms(a, b): return ((a.double()-b.double()).pow(2).mean().sqrt()/b.double().std()).item()
def ref(x, G): return torch.nn.functional.group_norm(x.double().squeeze(1).permute(0,2,1), G, eps=1e-5).permute(0,2,1).unsqueeze(1)
T, RMl = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
cases = [((1,1,32,128),4,T,None), ((1,1,4096,320),32,T,None), ((2,1,1024,640),32,RMl,None),
         ((1,1,4096,640),32,RMl,(8,8)), ((1,1,1024,1280),32,T,(8,8))]
try:
    for dt in (ttnn.bfloat16, ttnn.bfloat8_b):
        for shape, G, lay, grid in cases:
            if dt == ttnn.bfloat8_b and (lay == RMl or grid is not None): continue
            N, _, HW, C = shape; Cg = C // G
            for tail in (True, False):
                torch.manual_seed(1)
                x = torch.randn(shape)
                if tail:
                    for n in range(N):
                        for g in range(G): x[n, 0, 0, g*Cg] = 3.0
                xq = ttnn.to_torch(ttnn.from_torch(x, dtype=dt, layout=T)).float()
                r = ref(xq, G)
                # floor: the exact result rounded to the output dtype
                fl = rrms(ttnn.to_torch(ttnn.from_torch(r.float(), dtype=dt, layout=T)).float(), r)
                res = []
                for fn in (r13c, cur):
                    mem = ttnn.DRAM_MEMORY_CONFIG if grid is None else block_shard_memory_config(shape, grid, layout=lay, dtype=dt, device=device)
                    xt = ttnn.from_torch(xq, dtype=dt, layout=lay, device=device, memory_config=mem)
                    res.append(rrms(ttnn.to_torch(fn(xt, G)).float(), r))
                print(f"case {str(dt):22s} {shape} G{G} {lay} {grid} tail={tail}: floor {fl:.5f}  r13c {res[0]:.5f}  cur {res[1]:.5f}")
finally:
    ttnn.close_device(device)
