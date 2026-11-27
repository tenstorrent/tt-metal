import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
orig_cs = PD.choose_subblock


def run(M, K, N, dt, seed, od=None):
    torch.manual_seed(seed)
    a = torch.randn(M, K)
    b = torch.randn(K, N)
    ref = a @ b
    ta = ttnn.from_torch(a, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi2
    cfg.fp32_dest_acc_en = False
    outt = ttnn.allocate_tensor_on_device(
        ttnn.Shape([M, N]), od or dt, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    g, grid, blk, _ = PD.plan(ta, tb, outt, False, device)
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od)).float()
    return round(((ref - o).pow(2).mean().sqrt() / ref.std()).item(), 4), (blk.sb_h, blk.sb_w, blk.block_k_tiles)


for clear in [False, True]:
    for dt in [ttnn.bfloat8_b]:
        for M, K, N in [(512, 512, 512), (512, 1024, 512)]:
            res = {}
            for tag in ["base", "dl4", "mk4", "both", "base"]:
                if clear:
                    device.disable_and_clear_program_cache()
                    device.enable_program_cache()
                PD.choose_subblock = (
                    (lambda bm, bn, dl, geom=None: orig_cs(bm, bn, min(dl, 4), geom))
                    if tag in ("dl4", "both")
                    else orig_cs
                )
                PD.DEST16_BLOCK_K_MAX = 4 if tag in ("mk4", "both") else 8
                res[tag + str(len(res))] = run(M, K, N, dt, 0)
            PD.choose_subblock = orig_cs
            PD.DEST16_BLOCK_K_MAX = 8
            print("R clear", clear, dt, M, K, N, res)
ttnn.close_device(device)
