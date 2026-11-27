import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)


def run(a, b, dt, fid, mode, od=ttnn.float32):
    device.disable_and_clear_program_cache()
    PD.DEST16_BLOCK_K_MAX = 16 if mode == "single" else 8
    PD.SINGLE_WALK_K_BLOCKS = 1 if mode == "single" else 2
    PD.NONE_RAW_WALK = mode == "raw"
    PD.NONE_RAW_WALK_MIN_RATIO = 0.0
    ta = ttnn.from_torch(a, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = fid
    cfg.fp32_dest_acc_en = False
    outt = ttnn.allocate_tensor_on_device(
        ttnn.Shape([a.shape[0], b.shape[1]]), od, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    g, grid, blk, _ = PD.plan(ta, tb, outt, False, device)
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od)).double()
    PD.NONE_RAW_WALK = True
    PD.NONE_RAW_WALK_MIN_RATIO = 1.25
    PD.DEST16_BLOCK_K_MAX = 8
    PD.SINGLE_WALK_K_BLOCKS = 2
    return o, (grid.grid_m, grid.grid_n, blk.sb_h, blk.sb_w, blk.block_k_tiles, blk.num_k_blocks)


F = ttnn.MathFidelity
M, K, N = 32, 512, 32
for bval in [1.015625, 1.0625, 1.5]:
    A = torch.ones(M, K)
    B = torch.full((K, N), bval)
    for dt in [ttnn.bfloat8_b, ttnn.bfloat16]:
        for fid in [F.LoFi, F.HiFi2, F.HiFi4]:
            res = {}
            for mode in ["single", "raw", "helper"]:
                o, p = run(A, B, dt, fid, mode)
                res[mode] = (sorted(set(o.flatten().tolist())), p)
            print("R b", bval, str(dt)[9:], fid.name, "exact", K * bval, res)
ttnn.close_device(device)
