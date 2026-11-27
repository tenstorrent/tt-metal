import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
orig_cs = PD.choose_subblock


def run(M, K, N, dt, seed):
    torch.manual_seed(seed)
    a = torch.randn(M, K)
    b = torch.randn(K, N)
    ref = a @ b
    ta = ttnn.from_torch(a, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi2
    cfg.fp32_dest_acc_en = False
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg)).float()
    return ((ref - o).pow(2).mean().sqrt() / ref.std()).item()


for dt in [ttnn.bfloat8_b, ttnn.bfloat16]:
    for M, K, N in [(512, 512, 512), (512, 1024, 512), (1024, 2048, 1024), (256, 1024, 4096)]:
        res = {}
        for tag in ["base", "dl4", "mk4", "both"]:
            PD.choose_subblock = (
                (lambda bm, bn, dl, geom=None: orig_cs(bm, bn, min(dl, 4), geom)) if tag in ("dl4", "both") else orig_cs
            )
            PD.DEST16_BLOCK_K_MAX = 4 if tag in ("mk4", "both") else 8
            res[tag] = [round(run(M, K, N, dt, s), 4) for s in range(2)]
        PD.choose_subblock = orig_cs
        PD.DEST16_BLOCK_K_MAX = 8
        print("R", dt, M, K, N, res)
ttnn.close_device(device)
