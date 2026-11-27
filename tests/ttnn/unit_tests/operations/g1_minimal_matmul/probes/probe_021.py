import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
orig_cs = PD.choose_subblock


def run(M, K, N, dt, fid, sb, od=ttnn.float32):
    torch.manual_seed(0)
    a = torch.randn(M, K)
    b = torch.randn(K, N)
    ta = ttnn.from_torch(a, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    refq = ttnn.to_torch(ta).float() @ ttnn.to_torch(tb).float()
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = fid
    cfg.fp32_dest_acc_en = False
    PD.choose_subblock = (
        lambda bm, bn, dl, geom=None: sb
        if (bm % sb[0] == 0 and bn % sb[1] == 0)
        else orig_cs(bm, bn, min(dl, sb[0] * sb[1]), geom)
    )
    outt = ttnn.allocate_tensor_on_device(ttnn.Shape([M, N]), od, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    g, grid, blk, _ = PD.plan(ta, tb, outt, False, device)
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od)).float()
    PD.choose_subblock = orig_cs
    return round(((refq - o).pow(2).mean().sqrt() / refq.std()).item(), 5), (
        blk.sb_h,
        blk.sb_w,
        blk.block_k_tiles,
        blk.num_k_blocks,
    )


F = ttnn.MathFidelity
for dt in [ttnn.bfloat8_b, ttnn.bfloat16]:
    for M, K, N in [(512, 256, 512), (512, 512, 512)]:
        for sb in [(4, 2), (2, 2), (4, 1)]:
            print("R", dt, M, K, N, sb, {f.name: run(M, K, N, dt, f, sb) for f in [F.LoFi, F.HiFi2, F.HiFi3, F.HiFi4]})
ttnn.close_device(device)
