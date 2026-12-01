# R13 after fix (pass-1 shift correction + gated centred pass 2): attribute the large-mean error. y = a*x - b' per channel exactly, so a per-channel
# least-squares fit of y on x splits the error into slope (rstd / variance), the value at the group mean
# (mean / b' precision) and the residual (pass-2 multiply precision + bf16 output rounding).
import torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config

dev = ttnn.open_device(device_id=0)


def run(shape, G, mean, std, layout, grid, in_place, eps):
    torch.manual_seed(0)
    N, _, HW, C = shape
    x = (torch.randn(shape) * std + mean).to(torch.bfloat16)
    g = torch.randn(1, 1, 1, C).to(torch.bfloat16)
    b = torch.randn(1, 1, 1, C).to(torch.bfloat16)
    mem = (
        block_shard_memory_config(shape, grid, layout=layout, dtype=ttnn.bfloat16, device=dev)
        if grid
        else ttnn.DRAM_MEMORY_CONFIG
    )
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=dev, memory_config=mem)
    tg = ttnn.from_torch(g, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    tb = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    y = ttnn.to_torch(groupnorm_sc_N_1_HW_C_b(tx, G, gamma=tg, beta=tb, eps=eps, in_place=in_place)).double()
    xd = x.double()
    Cg = C // G
    xg = xd.reshape(N, HW, G, Cg)
    m = xg.mean(dim=(1, 3), keepdim=True)
    v = xg.var(dim=(1, 3), unbiased=False, keepdim=True)
    rstd = 1.0 / torch.sqrt(v + eps)
    gd, bd = g.double().reshape(1, 1, G, Cg), b.double().reshape(1, 1, G, Cg)
    ref = ((xg - m) * rstd * gd + bd).reshape(N, 1, HW, C)
    sd = ref.std()
    err = y - ref
    # per-channel fit (over HW) of y = s*x + t
    X = xd.reshape(N, HW, C)
    Y = y.reshape(N, HW, C)
    xm = X.mean(1, keepdim=True)
    ym = Y.mean(1, keepdim=True)
    s = ((X - xm) * (Y - ym)).sum(1, keepdim=True) / ((X - xm) ** 2).sum(1, keepdim=True).clamp_min(1e-300)
    t = ym - s * xm
    fit = s * X + t
    a_ex = (rstd * gd).reshape(N, 1, C)
    mean_c = m.expand(N, 1, G, Cg).reshape(N, 1, C)
    b_ex = bd.reshape(1, 1, C) - mean_c * a_ex
    exact = a_ex * X + b_ex
    # slope part: (s - a) * (x - mean); value-at-mean part: (s*mean + t) - (a*mean + b)
    slope_part = (s - a_ex) * (X - mean_c)
    mean_part = (s * mean_c + t) - (a_ex * mean_c + b_ex)
    resid = Y - fit
    rr = lambda d: (d.pow(2).mean().sqrt() / sd).item()
    rel_rstd = (s / gd.reshape(1, 1, C)) / (rstd.expand(N, 1, G, Cg).reshape(N, 1, C)) - 1
    print(
        f"CASE {shape} mean={mean} std={std} {'sh' if grid else 'dram'} {'RM' if layout == ttnn.ROW_MAJOR_LAYOUT else 'TILE'} ip={in_place}"
    )
    print(
        f"  total rel-RMS {rr(err):.5f}   slope(var) {rr(slope_part):.5f}   at-mean {rr(mean_part):.5f}   residual {rr(resid):.5f}   bf16 ref floor {rr(ref.to(torch.bfloat16).double() - ref):.5f}"
    )
    print(
        f"  rstd rel err (gamma-normalized slope): median |.| {rel_rstd.abs().median().item():.2e} max {rel_rstd.abs().max().item():.2e}"
    )


try:
    for mean in [0.0, 10.0, 100.0, 1000.0]:
        run((1, 1, 512, 768), 32, mean, 1.0, ttnn.TILE_LAYOUT, None, False, 1e-6)
    for mean in [0.0, 100.0, 1000.0]:
        run((1, 1, 4096, 640), 32, mean, 1.0, ttnn.ROW_MAJOR_LAYOUT, (8, 8), True, 1e-5)
    run((1, 1, 16384, 512), 32, 3e4, 4e3, ttnn.TILE_LAYOUT, (8, 8), False, 1e-6)
    run((1, 1, 16384, 512), 32, 100.0, 1.0, ttnn.TILE_LAYOUT, (8, 8), False, 1e-6)
finally:
    ttnn.close_device(dev)
