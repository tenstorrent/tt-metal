# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul's decode MLP (amm.mlp: y = (silu(x @ W_gate) * (x @ W_up)) @ W_down), fused into one program
(plan="fused", _mlp._run_fused) and split into two matmuls, with the output in DRAM and in L1. The fused program's
phase B is program5's down projection: with a DRAM output written on NoC1 it carries astream_out's write-VC split
(AMM_OUT_WVC, phase-local in mlp_astream.cpp as AMMB_OUT_WVC); BSM3 found the forced fused path with a DRAM output
refused that define (CPP, 2026-11-27). Checks: fp32 reference PCC, the fused program actually ran, and repeated calls
bit-identical (a race in the hidden barrier would differ)."""
import math

import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
DT = {"bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
# K, hidden n, gate/up dtype, down dtype, fidelity: F3's "small" and "fn" (Flash-Next shared expert) shapes
SHAPES = {"small": (1024, 512, "bf8", "bf8", "LoFi"), "fn": (2560, 160, "bf8", "bf8", "HiFi2")}


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


@pytest.mark.parametrize("shape", ["small", "fn"])
@pytest.mark.parametrize("M", [8, 32])
@pytest.mark.parametrize("out", ["dram", "l1"])
@pytest.mark.parametrize("plan", ["fused", "split"])
def test_mlp_out(device, shape, M, out, plan):
    K, n, dgu, ddn, fid = SHAPES[shape]
    torch.manual_seed(0)
    Wg, Wu, Wd = torch.randn(K, n) / math.sqrt(K), torch.randn(K, n) / math.sqrt(K), torch.randn(n, K) / math.sqrt(n)
    X = torch.randn(1, 1, M, K) * 0.5
    wm = amm.prepare_mlp(device, Wg, Wu, Wd, dtype=DT[dgu], down_dtype=DT[ddn], math_fidelity=fid)
    x = ttnn.from_torch(X, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=ttnn.L1_MEMORY_CONFIG)
    omc = ttnn.DRAM_MEMORY_CONFIG if out == "dram" else ttnn.L1_MEMORY_CONFIG
    ys = []
    for _ in range(3):
        y = amm.mlp(x, wm, memory_config=omc, plan=plan)
        ys.append(ttnn.to_torch(y).float()[..., :M, :K])
        ttnn.deallocate(y)
    if plan == "fused":
        assert wm.last_info["mode"] == "MLP_FUSED", wm.last_info.get("mode")
    for y in ys[1:]:
        assert torch.equal(y, ys[0]), "repeated calls differ"
    x32 = X[0, 0].double()
    ref = (F.silu(x32 @ Wg.double()) * (x32 @ Wu.double())) @ Wd.double()
    p = pcc(ys[0][0, 0], ref)
    assert p >= 0.99, p


def test_mlp_input_checked(device):
    """FIX-7 (2026-11-27): the fused program read x without automatmul.matmul's checks: a K mismatch is refused before
    either path runs. USE2 (DESIGN.md 2.51): mlp's input goes through matmul's checks and conversions, so a bf8 input
    (native to matmul) now runs the split pair, on either plan, and matches the bf16 result."""
    K, n, dgu, ddn, fid = SHAPES["small"]
    torch.manual_seed(0)
    Wg, Wu, Wd = torch.randn(K, n) / math.sqrt(K), torch.randn(K, n) / math.sqrt(K), torch.randn(n, K) / math.sqrt(n)
    wm = amm.prepare_mlp(device, Wg, Wu, Wd, dtype=DT[dgu], down_dtype=DT[ddn], math_fidelity=fid)
    short = ttnn.from_torch(torch.randn(1, 1, 32, K - 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    bf8 = ttnn.from_torch(torch.randn(1, 1, 32, K), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    ref = None
    for plan in ("fused", "split"):
        with pytest.raises(ValueError, match="does not match"):
            amm.mlp(short, wm, plan=plan)
        y = ttnn.to_torch(amm.mlp(bf8, wm, plan=plan)).float()
        assert wm.last_info["mode"] == "MLP_SPLIT"
        if ref is None:
            ref = y
        assert pcc(y, ref) >= 0.9999
