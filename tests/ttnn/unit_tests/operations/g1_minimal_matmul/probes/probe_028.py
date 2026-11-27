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
    return sorted(set(o.flatten().tolist())), (
        grid.grid_m,
        grid.grid_n,
        blk.sb_h,
        blk.sb_w,
        blk.block_k_tiles,
        blk.num_k_blocks,
    )


F = ttnn.MathFidelity
dt = ttnn.bfloat8_b
for bval in [1.0625, 1.1875]:
    chainv = []
    for n in range(1, 17):
        A = torch.ones(32, 32 * n)
        B = torch.full((32 * n, 32), bval)
        v, p = run(A, B, dt, F.HiFi2, "single")
        chainv.append((n, v, p[4:]))
    print("R b", bval, "single chain per K-tiles", chainv)
    A = torch.ones(32, 512)
    B = torch.full((512, 32), bval)
    print("R b", bval, "K512 helper", run(A, B, dt, F.HiFi2, "helper"), "raw", run(A, B, dt, F.HiFi2, "raw"))
ttnn.close_device(device)
