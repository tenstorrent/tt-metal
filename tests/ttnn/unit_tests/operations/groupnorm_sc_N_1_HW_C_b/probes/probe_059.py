# R13 debug: fp32 tail-pilot precision, gather_rows 2 (hi + lo) vs 1 (folded) on several paths.
import torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import TUNING_OVERRIDES, groupnorm_sc_N_1_HW_C_b
import ttnn.operations.groupnorm_sc_N_1_HW_C_b.groupnorm_sc_N_1_HW_C_b_program_descriptor as pd
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config
device = ttnn.open_device(device_id=0)
def rrms(a, b): return ((a.double()-b.double()).pow(2).mean().sqrt()/b.double().std()).item()
def ref(x, G):
    return torch.nn.functional.group_norm(x.double().squeeze(1).permute(0,2,1), G, eps=1e-5).permute(0,2,1).unsqueeze(1)
cases = [((1,1,4096,320),32,ttnn.TILE_LAYOUT,(2,8)), ((1,1,4096,640),32,ttnn.ROW_MAJOR_LAYOUT,(4,8)), ((1,1,1024,128),4,ttnn.TILE_LAYOUT,None)]
         ((2,1,1024,640),32,ttnn.ROW_MAJOR_LAYOUT,None), ((1,1,4096,320),32,ttnn.TILE_LAYOUT,(2,8)),
try:
    for shape, G, lay, grid in cases:
        N, _, HW, C = shape; Cg = C // G
        torch.manual_seed(1)
        x = torch.randn(shape)
        # tail pilot: the sample the op takes as k (image row 0, first channel of each group) at +3 sigma
        for n in range(N):
            for g in range(G):
                x[n, 0, 0, g*Cg] = 3.0
        r = ref(x, G)
        res = []
        for gr in (2, 1):
            mem = ttnn.DRAM_MEMORY_CONFIG if grid is None else block_shard_memory_config(shape, grid, layout=lay, dtype=ttnn.float32, device=device)
            xt = ttnn.from_torch(x, dtype=ttnn.float32, layout=lay, device=device, memory_config=mem)
            saved = dict(TUNING_OVERRIDES); TUNING_OVERRIDES["gather_rows"] = gr
            try:
                p = pd.plan_or_raise(xt, G, has_gamma=False, has_beta=False, fmt=pd.formats_of(xt))
                out = ttnn.to_torch(groupnorm_sc_N_1_HW_C_b(xt, G)).float()
            finally:
                TUNING_OVERRIDES.clear(); TUNING_OVERRIDES.update(saved)
            res.append((gr, p.cpi, p.R, rrms(out, r)))
        print("case", shape, G, lay, grid, " ".join(f"gr={a} cpi={b} R={c} rms={d:.6f}" for a,b,c,d in res))
finally:
    ttnn.close_device(device)
