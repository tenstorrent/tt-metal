# jw: fused mHC mix + collapse vs the stacked ttnn path and an fp64 torch reference; also device-loop timing.
import time
import pytest
import torch
import ttnn
from models.demos.deepseek_v3_d_p.tt.v4 import mhc_math as M
from models.demos.deepseek_v3_d_p.tt.v41 import jw_mhc_bf as F

HC = M.HC


def _sel(cols, width):
    m = torch.zeros(1, 1, width, len(cols))
    for j, c in enumerate(cols):
        m[0, 0, c, j] = 1.0
    return m


def _wsum_ref(W, X, cfg):
    w = ttnn.permute(W, (0, 3, 2, 1))
    prod = ttnn.multiply(X, w)
    acc = ttnn.experimental.fast_reduce_nc(prod, dims=[1], output=None, compute_kernel_config=cfg)
    return ttnn.typecast(acc, ttnn.bfloat16)


def ref_mix(Xf, y, rows, sel, cfg):
    X5 = ttnn.concat([Xf, ttnn.typecast(y, ttnn.float32)], dim=1)
    W = ttnn.matmul(rows, sel, dtype=ttnn.float32, compute_kernel_config=cfg)
    return [_wsum_ref(ttnn.slice(W, [0, 0, 0, k * (HC + 1)], [1, 1, W.shape[2], (k + 1) * (HC + 1)]), X5, cfg) for k in range(HC)]


def ref_collapse(Xf, pre, sel, cfg):
    return [_wsum_ref(ttnn.matmul(pre, sel, dtype=ttnn.float32, compute_kernel_config=cfg), Xf, cfg)]


@pytest.mark.parametrize("S,D", [(512, 1280)])
def test_jw_mhc_bf(device, S, D):
    torch.manual_seed(0)
    xs = [torch.randn(1, 1, S, D).bfloat16() * (1 + 3 * i) for i in range(HC)]
    yb = torch.randn(1, 1, S, D).bfloat16() * 2
    comb = torch.zeros(1, 1, S, M.ROW)
    post = torch.zeros(1, 1, S, M.ROW)
    pre = torch.zeros(1, 1, S, M.ROW)
    comb[..., M.COMB0 : M.COMB0 + HC * HC] = torch.rand(1, 1, S, HC * HC)
    post[..., M.POST0 : M.POST0 + HC] = 2 * torch.rand(1, 1, S, HC)
    pre[..., M.PRE0 : M.PRE0 + HC] = torch.rand(1, 1, S, HC)

    def dev(t, dt, mem=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(t, device=device, dtype=dt, layout=ttnn.TILE_LAYOUT, memory_config=mem)

    Xf = dev(torch.cat([x.float() for x in xs], dim=1), ttnn.float32, ttnn.L1_MEMORY_CONFIG)
    y = dev(yb, ttnn.bfloat16)
    xd = [dev(x, ttnn.bfloat16) for x in xs]
    rows = dev(torch.cat([comb, post], dim=3), ttnn.float32)
    pre_d = dev(pre, ttnn.float32)
    mcols = []
    for k in range(HC):
        mcols += [M.comb_index(j, k) for j in range(HC)] + [M.ROW + M.POST0 + k]
    msel = dev(_sel(mcols, 2 * M.ROW), ttnn.float32)
    csel = dev(_sel(list(range(M.PRE0, M.PRE0 + HC)), M.ROW), ttnn.float32)
    mE = dev(F.mix_expand(), ttnn.float32)
    cE = dev(F.collapse_expand(), ttnn.float32)
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    D_ = ttnn.DRAM_MEMORY_CONFIG
    runs = {
        "mix_ref": lambda: ref_mix(Xf, y, rows, msel, cfg),
        "mix_fused": lambda: F.fused_wsum_bf(device, xd + [y], rows, mE, HC, ttnn.bfloat16, D_, cfg),
        "mixw16_ref": lambda: ref_mix(Xf, y, rows, msel, cfg),
        "mixw16_fused": lambda: F.fused_wsum_bf(device, xd + [y], rows, mE, HC, ttnn.bfloat16, D_, cfg, w_dtype=ttnn.bfloat16),
        "col_ref": lambda: ref_collapse(Xf, pre_d, csel, cfg),
        "col_fused": lambda: F.fused_wsum_bf(device, xd, pre_d, cE, 1, ttnn.bfloat16, D_, cfg),
    }
    res = {k: [ttnn.to_torch(o).float() for o in f()] for k, f in runs.items()}
    X64 = [x.double() for x in xs]
    golds = {"mix": [], "col": [], "mixw16": []}
    for k in range(HC):
        g = post[..., M.POST0 + k : M.POST0 + k + 1].double() * yb.double()
        for j in range(HC):
            g = g + comb[..., M.comb_index(j, k) : M.comb_index(j, k) + 1].double() * X64[j]
        golds["mix"].append(g)
        golds["mixw16"].append(g)
    g = 0
    for j in range(HC):
        g = g + pre[..., M.PRE0 + j : M.PRE0 + j + 1].double() * X64[j]
    golds["col"].append(g)
    fails = []
    for site in ("mixw16", "mix", "col"):
        for k, gold in enumerate(golds[site]):
            er = (res[site + "_ref"][k].double() - gold).abs().mean().item()
            ef = (res[site + "_fused"][k].double() - gold).abs().mean().item()
            print(f"JWBF {site} k={k} mean_err ref {er:.4e} fused {ef:.4e} frac!=ref {(res[site+'_ref'][k] != res[site+'_fused'][k]).float().mean():.4f}")
            fails.append(ef > 1.05 * er + 1e-6) if site != "mixw16" else None
    assert not any(fails)
    # wall-clock of a device-bound loop (both paths, synchronized)
    for name, f in runs.items():
        for _ in range(3):
            [ttnn.deallocate(o) for o in f()]
        ttnn.synchronize_device(device)
        t0 = time.perf_counter()
        for _ in range(50):
            [ttnn.deallocate(o) for o in f()]
        ttnn.synchronize_device(device)
        print(f"JWBF_TIME {name} {(time.perf_counter() - t0) / 50 * 1e6:.1f} us/call (host+device, eager)")
