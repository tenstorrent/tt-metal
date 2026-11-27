# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""perf_experiments/warm_block_schedule: a per-block K-delivery schedule.

Block 0 of a core keeps the cold head ramp (gm_ks::Sched); every later (warm) block walks K in wide near-uniform
deliveries (gm_ks::Walk in kernels/g1_minimal_matmul_split_kschedule.hpp): ceil(tk / bk) deliveries, the last a whole
block_k, the rest balanced q / q + 1 wide. Reader, B line, A line (writer) and compute walk the identical per-block
sequence.

Whole-grid bench: the op's real program (descriptor + kernels), pointed at this dir's kernel copies (pd.KERNEL_DIR),
the variant's defines appended to every kernel via pd.ABLATE_DEFINES. Variants:
  op      the op's own kernels dir (sanity: == base)
  base    this dir's kernels, GM_K_WARM=0 (every block the cold schedule == today's op)
  front   GM_K_WARM=1: warm blocks, narrow deliveries first      (focus: 8 x6 | 9 x16)
  spread  GM_K_WARM=2: warm blocks, narrow deliveries spread     (focus: 8 9 9 8 9 9 9 8 ...)
  back    GM_K_WARM=3: warm blocks, narrow deliveries before last (focus: 9 x15 | 8 x6 | 9)
Selection: WBS_VARIANTS=base,front  WBS_CASES=focus,img2048 (the Tracy wrapper mangles -k). Opt-in: WBS_PERF=1.
Correctness gate: PCC > 0.9999 and relRMS < 0.02 vs torch; every variant's output is also saved and compared bitwise
against the base output of the same case (BITEQ line).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import ttnn

from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as pd

pytestmark = pytest.mark.skipif(os.environ.get("WBS_PERF") != "1", reason="perf experiment: set WBS_PERF=1")

HERE = Path(__file__).parent

VARIANTS = {
    "op": "",
    "base": "",
    "front": "GM_K_WARM:1",
    "spread": "GM_K_WARM:2",
    "back": "GM_K_WARM:3",
    "front1": "GM_K_WARM:1+GM_K_WARM_EXTRA:1",
    "allwarm": "GM_K_WARM:1+GM_K_ALLWARM:1",
}

GELU = (ttnn.UnaryOpType.GELU, False)
# case -> (A, B, chunks, bias, kwargs)   (guard-set configs: HiFi2, fp32 DEST, approx)
CASES = {
    "focus": ((1, 2304, 6144), (6144, 9216), 3, False, {}),
    "img2048": ((1, 2048, 6144), (6144, 9216), 3, False, {}),
    "r1_4096": ((1, 4096, 1536), (1536, 5120), 1, False, {}),
    "mid512": ((1, 512, 5120), (5120, 3072), 3, False, {}),
    "prompt256": ((1, 256, 6144), (6144, 9216), 3, False, {}),
    "vae_bias": ((1, 1, 16384, 512), (512, 768), 3, True, {}),
    "bias2304": ((1, 2304, 6144), (6144, 9216), 3, True, {}),
    "swiglu2304": ((1, 2304, 6144), (6144, 9216), 3, False, {"fuse_swiglu": True}),
    "gelu2304": ((1, 2304, 6144), (6144, 9216), 3, False, {"fused_activation": GELU}),
    # more multi-block ramp walks (host probe): raw none rect (bk 12 nkb 11 last 8); split lines + 2x2 raw swiglu
    # walk (A line on the writer; bk 10 nkb 20 last 2); bias raw walk (bk 12 nkb 11 last 8)
    "sq4096": ((1, 4096, 4096), (4096, 4096), 1, False, {}),
    "swiglu_split1024": ((1, 1024, 6144), (6144, 9216), 3, False, {"fuse_swiglu": True}),
    "bias8192": ((1, 8192, 4096), (4096, 2048), 1, True, {}),
}

if os.environ.get("WBS_VARIANTS"):
    VARIANTS = {v: VARIANTS[v] for v in os.environ["WBS_VARIANTS"].split(",")}
_cases = os.environ.get("WBS_CASES", "focus").split(",")


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("case", _cases)
def test_warm_block(device, monkeypatch, case, variant):
    import torch  # lazy: no global torch import under ttnn/

    if variant != "op":
        monkeypatch.setattr(pd, "KERNEL_DIR", HERE / "kernels")
    monkeypatch.setattr(
        pd, "ABLATE_DEFINES", "+".join(d for d in (os.environ.get("WBS_EXTRA", ""), VARIANTS[variant]) if d)
    )
    a_shape, b_shape, chunks, bias, kw = CASES[case]
    kw = dict(kw)
    torch.manual_seed(0)
    ta = torch.randn(a_shape)
    tb = torch.randn(b_shape) / (b_shape[0] ** 0.5)
    a = ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=True
    )
    tbias = None
    if bias:
        tbias = torch.randn(1, b_shape[-1])
        kw["bias_tensor"] = ttnn.from_torch(tbias, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    outs = g1_minimal_matmul_split(a, b, chunks=chunks, compute_kernel_config=cfg, **kw)
    ttnn.synchronize_device(device)
    got_t = torch.cat([ttnn.to_torch(o) for o in outs], -1)
    got = got_t.float().flatten().double()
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
    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    if pcc > 0.9999:  # not the up-front collect pass (fake device, NaN output)
        torch.save(got_t, runs / f"out_{case}_{variant}.pt")
    base_p = runs / f"out_{case}_base.pt"
    biteq = "n/a"
    if variant != "base" and base_p.exists():
        bt = torch.load(base_p)
        biteq = str(bool(torch.equal(bt, got_t)))
        if biteq == "False":
            biteq += f" (max|diff|={(bt.float() - got_t.float()).abs().max().item():.3e}, " + (
                f"ndiff={int((bt != got_t).sum().item())}/{bt.numel()})"
            )
    epi = "swiglu" if kw.get("fuse_swiglu") else ("bias" if tbias is not None else "none")
    geom, grid, blk, _ = pd.plan(
        a, b, outs, True, device, epilogue=epi, row=kw.get("bias_tensor"), math_fidelity=ttnn.MathFidelity.HiFi2
    )
    mode = pd.operand_mode(geom, grid, blk)
    raw_none = pd.none_raw_walk(geom, grid, blk)
    ramp = pd.k_head_ramp(blk, mode, geom.epilogue, split=True, none_raw=raw_none)
    print(
        f"WBS {case} {variant}: {pd.regime(geom, grid, blk)} {grid} {blk} raw_none={raw_none} ramp(split)={ramp} "
        f"PCC={pcc:.7f} relRMS={rms:.7f} BITEQ={biteq}"
    )
    assert pcc > 0.9999 and rms < 0.02
