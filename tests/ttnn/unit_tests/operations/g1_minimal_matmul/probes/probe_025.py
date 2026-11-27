import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
orig_cs = PD.choose_subblock


def run(a, b, dt, fid, sb=None, raw=None, kmax=8, swk=2, od=ttnn.float32):
    device.disable_and_clear_program_cache()
    if sb:
        PD.choose_subblock = lambda bm, bn, dl, geom=None: sb
    PD.DEST16_BLOCK_K_MAX = kmax
    PD.SINGLE_WALK_K_BLOCKS = swk
    if raw is not None:
        PD.NONE_RAW_WALK = raw
        PD.NONE_RAW_WALK_MIN_RATIO = 0.0 if raw else 1.25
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
    return o, (blk.sb_h, blk.sb_w, blk.block_k_tiles, blk.num_k_blocks), r


def stats(o, r):
    rel = ((o - r).pow(2).mean().sqrt() / r.std()).item()
    m = r.abs() > 0.5 * r.std()
    bias = ((o - r)[m] / r[m]).mean().item()  # signed relative error: < 0 => shrink toward zero
    return f"rel {rel:.5f} bias {bias:+.5f}"


F = ttnn.MathFidelity
torch.manual_seed(0)
A = torch.randn(512, 512)
B = torch.randn(512, 512)
for dt in [ttnn.bfloat8_b, ttnn.bfloat16]:
    for fid in [F.HiFi2, F.HiFi4]:
        for sb, raw in [((4, 2), None), ((2, 2), False), ((2, 2), True)]:
            o, p, r = run(A, B, dt, fid, sb, raw)
            print("R", dt, fid.name, sb, "raw" if raw else "helper/default", p, stats(o, r))
        o, p, r = run(A, B, dt, fid, (4, 2), None, kmax=16, swk=1)
        print("R", dt, fid.name, "single16", p, stats(o, r))
        o, p, r = run(A[:, :256].contiguous(), B[:256].contiguous(), dt, fid, (4, 2), None)
        print("R", dt, fid.name, "K256 single8", p, stats(o, r))
ttnn.close_device(device)
