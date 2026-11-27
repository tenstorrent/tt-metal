import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD
import dataclasses

device = ttnn.open_device(device_id=0)
orig_geom = PD._geometry


def geom_dl4(*a, **k):
    g = orig_geom(*a, **k)
    return dataclasses.replace(g, dest_limit=4)


def run(tag, M, K, N, dt, fid, seed):
    torch.manual_seed(seed)
    a = torch.randn(M, K)
    b = torch.randn(K, N)
    ref = a @ b
    ta = ttnn.from_torch(a, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = fid
    cfg.fp32_dest_acc_en = False
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg)).float()
    return ((ref - o).pow(2).mean().sqrt() / ref.std()).item()


for dt in [ttnn.bfloat8_b, ttnn.bfloat16, ttnn.bfloat4_b]:
    for M, K, N in [(512, 512, 512), (512, 1024, 512), (1024, 2048, 1024)]:
        res = {}
        for tag in ["base", "dl4", "mk4", "both"]:
            PD._geometry = geom_dl4 if tag in ("dl4", "both") else orig_geom
            PD.DEST16_BLOCK_K_MAX = 4 if tag in ("mk4", "both") else 8
            res[tag] = [round(run(tag, M, K, N, dt, ttnn.MathFidelity.HiFi2, s), 4) for s in range(3)]
        PD._geometry = orig_geom
        PD.DEST16_BLOCK_K_MAX = 8
        print("R", dt, M, K, N, res)
ttnn.close_device(device)
