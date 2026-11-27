# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""perf_experiments/tail_drain_overlap: overlap each block's output drain with the block's own final K-work.

Whole-grid bench: the op's real program (descriptor + kernels), pointed at this dir's kernel copies
(pd.KERNEL_DIR) with the variant's defines appended to every R1-family kernel through pd.ABLATE_DEFINES
("NAME:VALUE", '+'-separated). Variants:
  base      the op's current schedule (ramp heads, 11-wide body, ragged remainder LAST) + the stream_out walk.
  tail1     GM_K_TAIL=1: remainder folded into the head ramp (merged into the last heads when rem < head 0,
            else inserted as its own sorted ramp delivery). Focus: 4 6 7 10 | 15 x 11 (19 deliveries).
  tail2     GM_K_TAIL=2: remainder always inserted sorted into the ramp. Focus: 1 4 6 7 9 | 15 x 11.
  skewN     tail1 + GM_RG_SKEW=N: delivery n-2 runs row groups [0, N) only, then both last slots fronted and
            row group m accumulates (n-2 for m >= N and) n-1 in one DEST pass, streamed out.
Selection: TDO_VARIANTS=base,tail1,...  TDO_CASES=focus,img2048,r1_4096  (the Tracy wrapper mangles -k).
Opt-in: TDO_PERF=1. Correctness gate: PCC > 0.9999 and relRMS < 0.02 vs torch (fp32 of bf16 inputs).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import ttnn

from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as pd

pytestmark = pytest.mark.skipif(os.environ.get("TDO_PERF") != "1", reason="perf experiment: set TDO_PERF=1")

HERE = Path(__file__).parent

VARIANTS = {
    "base": "",
    "tail1": "GM_K_TAIL:1",
    "tail2": "GM_K_TAIL:2",
    "tail3": "GM_K_TAIL:3",
    "skew3": "GM_K_TAIL:1+GM_RG_SKEW:3",
    "skew4": "GM_K_TAIL:1+GM_RG_SKEW:4",
    "skew5": "GM_K_TAIL:1+GM_RG_SKEW:5",
    # the graduation artifact: the op's kernels with graduate/kernels' single-schedule kschedule.hpp (no macro)
    "grad": "",
}

# case -> (A, B, chunks, B scale, kwargs)
CASES = {
    "focus": ((1, 2304, 6144), (6144, 9216), 3, 1 / 80.0, {}),
    "img2048": ((1, 2048, 6144), (6144, 9216), 3, 6144**-0.5, {}),
    "r1_4096": ((1, 4096, 1536), (1536, 5120), 1, 1536**-0.5, {}),
    "mid512": ((1, 512, 5120), (5120, 3072), 3, 5120**-0.5, {}),
    "bias2304": ((1, 2304, 6144), (6144, 9216), 3, 6144**-0.5, {"bias": True}),
    "swiglu2304": ((1, 2304, 6144), (6144, 9216), 3, 6144**-0.5, {"fuse_swiglu": True}),
    "gelu2304": ((1, 2304, 6144), (6144, 9216), 3, 6144**-0.5, {"fused_activation": (ttnn.UnaryOpType.GELU, False)}),
}

if os.environ.get("TDO_VARIANTS"):
    VARIANTS = {v: VARIANTS[v] for v in os.environ["TDO_VARIANTS"].split(",")}
_cases = os.environ.get("TDO_CASES", "focus").split(",")


@pytest.mark.parametrize("case", _cases)
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_tail_drain(device, monkeypatch, variant, case):
    import torch  # lazy: no global torch import under ttnn/

    monkeypatch.setattr(pd, "KERNEL_DIR", HERE / ("graduate/kernels" if variant == "grad" else "kernels"))
    monkeypatch.setattr(
        pd, "ABLATE_DEFINES", "+".join(d for d in (os.environ.get("TDO_EXTRA", ""), VARIANTS[variant]) if d)
    )
    a_shape, b_shape, chunks, scale, kw = CASES[case]
    kw = dict(kw)
    torch.manual_seed(0)
    ta = torch.randn(a_shape)
    tb = torch.randn(b_shape) * scale
    a = ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=True
    )
    tbias = None
    if kw.pop("bias", False):
        tbias = torch.randn(1, b_shape[-1])
        kw["bias_tensor"] = ttnn.from_torch(tbias, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    outs = g1_minimal_matmul_split(a, b, chunks=chunks, compute_kernel_config=cfg, **kw)
    ttnn.synchronize_device(device)
    got = torch.cat([ttnn.to_torch(o).float() for o in outs], -1).flatten().double()
    y = ta.to(torch.bfloat16).float() @ tb.to(torch.bfloat16).float()
    if tbias is not None:
        y = y + tbias.to(torch.bfloat16).float()
    if "fused_activation" in kw:
        y = torch.nn.functional.gelu(y)
    if kw.get("fuse_swiglu"):
        t = y.reshape(*y.shape[:-1], y.shape[-1] // 64, 2, 32)
        y = (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*y.shape[:-1], y.shape[-1] // 2)
    ref = y.flatten().double()
    pcc = torch.corrcoef(torch.stack([got, ref]))[0, 1].item()
    rms = ((got - ref).pow(2).mean().sqrt() / ref.std()).item()
    geom, grid, blk, _ = pd.plan(
        a,
        b,
        outs,
        True,
        device,
        epilogue="swiglu" if kw.get("fuse_swiglu") else ("bias" if tbias is not None else "none"),
        row=kw.get("bias_tensor"),
        math_fidelity=ttnn.MathFidelity.HiFi2,
    )
    print(
        f"TDO {case} {variant}: {pd.regime(geom, grid, blk)} {grid} {blk} "
        f"raw_none={pd.none_raw_walk(geom, grid, blk)} PCC={pcc:.6f} relRMS={rms:.5f}"
    )
    if "ABLATE" not in os.environ.get("TDO_EXTRA", ""):
        assert pcc > 0.9999 and rms < 0.02
