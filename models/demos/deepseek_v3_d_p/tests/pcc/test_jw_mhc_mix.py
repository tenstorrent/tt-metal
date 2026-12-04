# jw: standalone check of the fused mHC mix vs the stacked ttnn path (bit compare) and an fp64 torch reference.
import os
import pytest
import torch
import ttnn
from models.demos.deepseek_v3_d_p.tt.v4 import mhc_math as M
from models.demos.deepseek_v3_d_p.tt.v41 import jw_mhc_mix as F

HC = M.HC


def _ref_ttnn(Xf, y, rows, sel, cfg):
    """The V41_MHC_L1 stacked path: X5 concat, selection matmul, per-k slice/permute/multiply/reduce/typecast."""
    yf = ttnn.typecast(y, ttnn.float32)
    X5 = ttnn.concat([Xf, yf], dim=1)
    W = ttnn.matmul(rows, sel, dtype=ttnn.float32, compute_kernel_config=cfg)
    out = []
    for k in range(HC):
        wk = ttnn.slice(W, [0, 0, 0, k * (HC + 1)], [1, 1, W.shape[2], (k + 1) * (HC + 1)])
        w = ttnn.permute(wk, (0, 3, 2, 1))
        prod = ttnn.multiply(Xf if False else X5, w)
        acc = ttnn.experimental.fast_reduce_nc(prod, dims=[1], output=None, compute_kernel_config=cfg)
        out.append(ttnn.typecast(acc, ttnn.bfloat16))
    return out


@pytest.mark.parametrize("S,D", [(512, 1280), (256, 1024)])
def test_jw_mhc_mix(device, S, D):
    torch.manual_seed(0)
    xs = [torch.randn(1, 1, S, D).bfloat16() * (1 + 3 * i) for i in range(HC)]
    yb = torch.randn(1, 1, S, D).bfloat16() * 2
    comb = torch.zeros(1, 1, S, M.ROW)
    post = torch.zeros(1, 1, S, M.ROW)
    comb[..., M.COMB0 : M.COMB0 + HC * HC] = torch.rand(1, 1, S, HC * HC)
    post[..., M.POST0 : M.POST0 + HC] = 2 * torch.rand(1, 1, S, HC)
    rows_t = torch.cat([comb, post], dim=3)

    def dev(t, dt):
        return ttnn.from_torch(t, device=device, dtype=dt, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    Xf = dev(torch.cat([x.float() for x in xs], dim=1), ttnn.float32)
    y = dev(yb, ttnn.bfloat16)
    rows = dev(rows_t, ttnn.float32)
    cols = []
    for k in range(HC):
        cols += [M.comb_index(j, k) for j in range(HC)] + [M.ROW + M.POST0 + k]
    sel_t = torch.zeros(1, 1, 2 * M.ROW, len(cols))
    for j, c in enumerate(cols):
        sel_t[0, 0, c, j] = 1.0
    sel = dev(sel_t, ttnn.float32)
    E = dev(F.expand_matrix(), ttnn.float32)
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    ref = [ttnn.to_torch(o).float() for o in _ref_ttnn(Xf, y, rows, sel, cfg)]
    got = [ttnn.to_torch(o).float() for o in F.fused_mix(device, Xf, y, rows, E, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, cfg)]
    X64 = [x.double() for x in xs]
    for k in range(HC):
        gold = post[..., M.POST0 + k : M.POST0 + k + 1].double() * yb.double()
        for j in range(HC):
            gold = gold + comb[..., M.comb_index(j, k) : M.comb_index(j, k) + 1].double() * X64[j]
        e_ref = (ref[k].double() - gold).abs()
        e_got = (got[k].double() - gold).abs()
        neq = (ref[k] != got[k]).float().mean().item()
        print(
            f"JWMIX S={S} D={D} k={k} ref_err max {e_ref.max():.3e} mean {e_ref.mean():.3e} | fused max {e_got.max():.3e} "
            f"mean {e_got.mean():.3e} | frac!=ref {neq:.4f} | maxdiff {(ref[k]-got[k]).abs().max():.3e}"
        )
        assert e_got.mean() <= 1.5 * e_ref.mean() + 1e-6
