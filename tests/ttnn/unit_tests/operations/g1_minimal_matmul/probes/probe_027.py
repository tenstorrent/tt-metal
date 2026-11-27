import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
orig_cs = PD.choose_subblock


def run(a, b, dta, dtb, fid, sb, raw, od=ttnn.float32):
    device.disable_and_clear_program_cache()
    PD.choose_subblock = lambda bm, bn, dl, geom=None: sb
    PD.NONE_RAW_WALK = raw
    PD.NONE_RAW_WALK_MIN_RATIO = 0.0
    ta = ttnn.from_torch(a, dtype=dta, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=dtb, layout=ttnn.TILE_LAYOUT, device=device)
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
    r = ttnn.to_torch(ta).double() @ ttnn.to_torch(tb).double()
    m = r.abs() > 0.5 * r.std()
    return f"rel {((o - r).pow(2).mean().sqrt() / r.std()).item():.5f} bias {((o - r)[m] / r[m]).mean().item():+.5f}", (
        blk.sb_h,
        blk.sb_w,
        blk.block_k_tiles,
        blk.num_k_blocks,
    )


F = ttnn.MathFidelity
torch.manual_seed(0)
A = torch.randn(512, 512)
B = torch.randn(512, 512)
bf8, bf16 = ttnn.bfloat8_b, ttnn.bfloat16
for dta, dtb in [(bf8, bf8), (bf16, bf16), (bf8, bf16), (bf16, bf8)]:
    for raw in [False, True]:
        try:
            print(
                "R A",
                str(dta)[9:],
                "B",
                str(dtb)[9:],
                "raw" if raw else "helper",
                run(A, B, dta, dtb, F.HiFi2, (2, 2), raw),
            )
        except Exception as e:
            print("R A", dta, "B", dtb, raw, "Error", str(e)[:200])
ttnn.close_device(device)
