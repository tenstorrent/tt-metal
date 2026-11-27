import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
torch.manual_seed(0)
M = K = N = 512
a = torch.randn(M, K)
b = torch.randn(K, N)
orig_cs = PD.choose_subblock


def run(adt, bdt, tag, od=None, acc=False):
    ta = ttnn.from_torch(a, dtype=adt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=bdt, layout=ttnn.TILE_LAYOUT, device=device)
    aq = ttnn.to_torch(ta).float()
    bq = ttnn.to_torch(tb).float()
    refq = aq @ bq
    ref = a @ b
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = acc
    outt = g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od)
    o = ttnn.to_torch(outt).float()
    print(
        "R",
        tag,
        adt,
        bdt,
        outt.dtype,
        acc,
        "rel",
        round(((ref - o).pow(2).mean().sqrt() / ref.std()).item(), 5),
        "vsq",
        round(((refq - o).pow(2).mean().sqrt() / refq.std()).item(), 5),
        "q(refq)",
        round(
            (
                (refq - ttnn.to_torch(ttnn.from_torch(refq, dtype=outt.dtype, layout=ttnn.TILE_LAYOUT)).float())
                .pow(2)
                .mean()
                .sqrt()
                / refq.std()
            ).item(),
            5,
        ),
    )


for sb in [None, (4, 2), (2, 4), (4, 1), (2, 2), (1, 2), (8, 1), (1, 8)]:
    if sb:
        PD.choose_subblock = (
            lambda bm, bn, dl, geom=None, sb=sb: sb
            if (bm % sb[0] == 0 and bn % sb[1] == 0)
            else orig_cs(bm, bn, dl, geom)
        )
    run(ttnn.bfloat8_b, ttnn.bfloat8_b, f"sb{sb}")
    run(ttnn.bfloat8_b, ttnn.bfloat8_b, f"sb{sb}", od=ttnn.bfloat16)
    run(ttnn.bfloat16, ttnn.bfloat16, f"sb{sb}", od=ttnn.bfloat8_b)
    PD.choose_subblock = orig_cs
ttnn.close_device(device)
