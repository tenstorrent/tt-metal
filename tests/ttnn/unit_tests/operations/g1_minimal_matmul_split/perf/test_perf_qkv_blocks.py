# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Perf tooling (not a gate), Refinement 3: the perf-flagged single-block QKV (1, 2304, 6144) x (6144, 9216), 3 chunks,
HiFi2, fp32 DEST, run under forced (grid, block) shapes, one dispatch each, for `run_safe_pytest.sh --profile`
(device kernel time per variant in the CSV, in parametrization order). Each non-ablated variant also checks PCC.
Opt-in: G1_MINIMAL_MATMUL_SPLIT_PERF=1 (ablation variants produce wrong output by design).

Measured (p300c, 110 cores, one fresh-cache profiled run each; Refinement 3): default (clip + ramp) 1055.9 us,
no_ramp 1074.8, no_clip 1086.3, phase0 1105.9; abl_dm (compute + output only) 1015.2, abl_compute (data movement
only) 857.4. Forced shapes (before the clip): 7x29 one block 1x1 bk3 1186.6, 7x32 region 2 x 7x16 1x4 bk9 1173.0,
7x32 one block 1x4 bk2 1194.7."""

from __future__ import annotations

import os

import pytest
import torch
import ttnn

from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as pd

pytestmark = pytest.mark.skipif(
    os.environ.get("G1_MINIMAL_MATMUL_SPLIT_PERF") != "1", reason="perf tooling: set G1_MINIMAL_MATMUL_SPLIT_PERF=1"
)

A_SHAPE, B_SHAPE, CHUNKS = (1, 2304, 6144), (6144, 9216), 3
# Guard set (Refinement 3): other shapes the epilogue-none raw walk / ramp / clip reach -> (A, B, chunks, kwargs)
GUARD_CASES = {
    "qkv_img_2048": ((1, 2048, 6144), (6144, 9216), 3, {}),
    "qkv_prompt_256": ((1, 256, 6144), (6144, 9216), 3, {}),
    "qkv_2304_gelu": ((1, 2304, 6144), (6144, 9216), 3, {"fused_activation": (ttnn.UnaryOpType.GELU, False)}),
    "r1_4096x1536x5120": ((1, 4096, 1536), (1536, 5120), 1, {}),
    "mid_512x5120x3072": ((1, 512, 5120), (5120, 3072), 3, {}),
    "qkv_2304_swiglu": ((1, 2304, 6144), (6144, 9216), 3, {"fuse_swiglu": True}),
}
GUARD_VARIANTS = {
    "phase0": {"CLIP_PADDED_COLUMNS": False, "NONE_RAW_WALK_RAMP": False},
    "r3": {},
}

# variant -> (knob overrides, forced (grid_m, grid_n, core_m, core_n, placement, block_m, block_n, block_k, depth) or
# None for the op's own choice)
VARIANTS = {
    "default": ({}, None),
    "no_ramp": ({"NONE_RAW_WALK_RAMP": False}, None),
    "no_clip": ({"CLIP_PADDED_COLUMNS": False}, None),
    "phase0": ({"CLIP_PADDED_COLUMNS": False, "NONE_RAW_WALK_RAMP": False}, None),
    "abl_dm": ({"ABLATE_DEFINES": "GM_ABLATE_DM"}, None),
    "abl_compute": ({"ABLATE_DEFINES": "SKIP_COMPUTE"}, None),
    "r7x29_b7x29_1x1_bk3": ({}, (11, 10, 7, 29, "rect_t", 7, 29, 3, 2)),
    "r7x32_b7x16_1x4_bk9": ({}, (11, 9, 7, 32, "rect_t", 7, 16, 9, 2)),
    "r7x32_b7x32_1x4_bk2": ({}, (11, 9, 7, 32, "rect_t", 7, 32, 2, 2)),
}


def _force(spec):
    gm, gn, cm, cn, placement, bm, bn, bk, depth = spec

    def choose_split(geom, gx, gy, budget):
        grid = pd.GridChoice(gm, gn, cm, cn, 1, placement)
        blk = pd._make_blocking(geom, bm, bn, bk, (depth, depth))
        return grid, blk

    return choose_split


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_qkv_variant(device, monkeypatch, variant):
    knobs, spec = VARIANTS[variant]
    for k, v in knobs.items():
        monkeypatch.setattr(pd, k, v)
    if spec is not None:
        monkeypatch.setattr(pd, "choose_split", _force(spec))
    torch.manual_seed(0)
    ta = torch.randn(A_SHAPE)
    tb = torch.randn(B_SHAPE) / 80.0
    a = ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=True
    )
    outs = g1_minimal_matmul_split(a, b, chunks=CHUNKS, compute_kernel_config=cfg)
    ttnn.synchronize_device(device)
    got = torch.cat([ttnn.to_torch(o).float() for o in outs], -1).flatten()
    ref = (ta.to(torch.bfloat16).float() @ tb.to(torch.bfloat16).float()).flatten()
    pcc = torch.corrcoef(torch.stack([got.double(), ref.double()]))[0, 1].item()
    rms = ((got - ref).pow(2).mean().sqrt() / ref.std()).item()
    geom, grid, blk, _ = pd.plan(a, b, outs, True, device, math_fidelity=ttnn.MathFidelity.HiFi2)
    print(f"VARIANT {variant}: {grid} {blk} PCC={pcc:.6f} relRMS={rms:.5f}")
    if "ABLATE_DEFINES" not in knobs:
        assert pcc > 0.9999 and rms < 0.02


@pytest.mark.parametrize("variant", list(GUARD_VARIANTS))
@pytest.mark.parametrize("case", list(GUARD_CASES))
def test_guard(device, monkeypatch, case, variant):
    for k, v in GUARD_VARIANTS[variant].items():
        monkeypatch.setattr(pd, k, v)
    a_shape, b_shape, chunks, kw = GUARD_CASES[case]
    torch.manual_seed(0)
    ta = torch.randn(a_shape)
    tb = torch.randn(b_shape) / (b_shape[0] ** 0.5)
    a = ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=True
    )
    outs = g1_minimal_matmul_split(a, b, chunks=chunks, compute_kernel_config=cfg, **kw)
    ttnn.synchronize_device(device)
    got = torch.cat([ttnn.to_torch(o).float() for o in outs], -1).flatten().double()
    y = ta.to(torch.bfloat16).float() @ tb.to(torch.bfloat16).float()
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
        epilogue="swiglu" if kw.get("fuse_swiglu") else "none",
        math_fidelity=ttnn.MathFidelity.HiFi2,
    )
    print(f"GUARD {case} {variant}: {pd.regime(geom, grid, blk)} {grid} {blk} PCC={pcc:.6f} relRMS={rms:.5f}")
    assert pcc > 0.9999 and rms < 0.02
