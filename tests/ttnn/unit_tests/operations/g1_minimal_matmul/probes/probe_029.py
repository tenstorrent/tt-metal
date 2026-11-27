import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
orig_cs = PD.choose_subblock


def run(a, b, dt, fid, mode, sb=None, od=ttnn.float32):
    device.disable_and_clear_program_cache()
    if sb:
        PD.choose_subblock = lambda bm, bn, dl, geom=None: sb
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
    PD.choose_subblock = orig_cs
    PD.NONE_RAW_WALK = True
    PD.NONE_RAW_WALK_MIN_RATIO = 1.25
    PD.DEST16_BLOCK_K_MAX = 8
    PD.SINGLE_WALK_K_BLOCKS = 2
    r = ttnn.to_torch(ta).double() @ ttnn.to_torch(tb).double()
    return (
        o,
        r,
        (
            grid.grid_m,
            grid.grid_n,
            blk.block_m_tiles,
            blk.block_n_tiles,
            blk.sb_h,
            blk.sb_w,
            blk.block_k_tiles,
            blk.num_k_blocks,
        ),
    )


def st(o, r):
    m = r.abs() > 0.5 * r.std()
    return f"rel {((o - r).pow(2).mean().sqrt() / r.std()).item():.5f} bias {((o - r)[m] / r[m]).mean().item():+.5f}"


F = ttnn.MathFidelity
torch.manual_seed(0)
A = torch.randn(512, 512)
B = torch.randn(512, 512)
for sb in [(2, 2), (4, 2)]:
    res = {m: run(A, B, ttnn.bfloat8_b, F.HiFi2, m, sb) for m in ["single", "raw", "helper"]}
    for m, (o, r, p) in res.items():
        print("R", sb, m, p, st(o, r))
    print(
        "R",
        sb,
        "single==raw",
        torch.equal(res["single"][0], res["raw"][0]),
        "single==helper",
        torch.equal(res["single"][0], res["helper"][0]),
    )
ttnn.close_device(device)
