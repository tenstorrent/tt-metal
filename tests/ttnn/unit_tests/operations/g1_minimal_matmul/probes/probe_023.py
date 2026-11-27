import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)


def run(M, K, N, dt, fid, kmax, od=ttnn.float32):
    PD.DEST16_BLOCK_K_MAX = kmax
    torch.manual_seed(0)
    a = torch.randn(M, K)
    b = torch.randn(K, N)
    ta = ttnn.from_torch(a, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    refq = ttnn.to_torch(ta).float() @ ttnn.to_torch(tb).float()
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = fid
    cfg.fp32_dest_acc_en = False
    outt = ttnn.allocate_tensor_on_device(ttnn.Shape([M, N]), od, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    g, grid, blk, _ = PD.plan(ta, tb, outt, False, device)
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od)).float()
    PD.DEST16_BLOCK_K_MAX = 8
    return round(((refq - o).pow(2).mean().sqrt() / refq.std()).item(), 5), (
        blk.sb_h,
        blk.sb_w,
        blk.block_k_tiles,
        blk.num_k_blocks,
    )


F = ttnn.MathFidelity
device.disable_and_clear_program_cache()
for dt in [ttnn.bfloat8_b, ttnn.bfloat16]:
    for K in [256, 512]:
        for kmax in [4, 8, 16]:
            print("R", dt, K, kmax, {f.name: run(512, K, 512, dt, f, kmax) for f in [F.HiFi2, F.HiFi4]})
ttnn.close_device(device)
