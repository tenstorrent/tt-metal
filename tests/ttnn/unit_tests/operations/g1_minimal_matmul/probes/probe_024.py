import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
orig_cs = PD.choose_subblock


def run(a, b, dt, fid, sb=None, od=ttnn.float32):
    if sb:
        PD.choose_subblock = lambda bm, bn, dl, geom=None: sb
    ta = ttnn.from_torch(a, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = fid
    cfg.fp32_dest_acc_en = False
    outt = ttnn.allocate_tensor_on_device(
        ttnn.Shape([a.shape[0], b.shape[1]]), od, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    g, grid, blk, _ = PD.plan(ta, tb, outt, False, device)
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od)).float()
    PD.choose_subblock = orig_cs
    return (
        o,
        (blk.sb_h, blk.sb_w, blk.block_k_tiles, blk.num_k_blocks),
        ttnn.to_torch(ta).float() @ ttnn.to_torch(tb).float(),
    )


def rel(x, y):
    return round(((x - y).pow(2).mean().sqrt() / y.std()).item(), 5)


F = ttnn.MathFidelity
torch.manual_seed(0)
A = torch.randn(512, 512)
B = torch.randn(512, 512)
for dt in [ttnn.bfloat8_b, ttnn.bfloat16]:
    for fid in [F.HiFi2, F.HiFi4]:
        for sb in [None, (2, 2)]:
            A1 = A.clone()
            A1[:, 256:] = 0
            A2 = A.clone()
            A2[:, :256] = 0
            o_full, p_full, r_full = run(A, B, dt, fid, sb)
            o1, p1, r1 = run(A1, B, dt, fid, sb)
            o1s, p1s, r1s = run(A[:, :256].contiguous(), B[:256].contiguous(), dt, fid, sb)
            o2, p2, r2 = run(A2, B, dt, fid, sb)
            o2s, p2s, r2s = run(A[:, 256:].contiguous(), B[256:].contiguous(), dt, fid, sb)
            # sum of the two single-K-block outputs (each a bf16 DEST value) vs full
            print(
                "R",
                dt,
                fid.name,
                sb,
                p_full,
                p1s,
                "full",
                rel(o_full, r_full),
                "E1 kb1zero vs single0: maxdiff",
                (o1 - o1s).abs().max().item(),
                "rel",
                rel(o1, o1s),
                "err",
                rel(o1, r1),
                rel(o1s, r1s),
                "| E2 kb0zero vs single1: maxdiff",
                (o2 - o2s).abs().max().item(),
                "rel",
                rel(o2, o2s),
                "err",
                rel(o2, r2),
                rel(o2s, r2s),
                "| full vs o1s+o2s",
                rel(o_full, o1s + o2s),
                "sum err",
                rel(o1s + o2s, r_full),
            )
ttnn.close_device(device)
