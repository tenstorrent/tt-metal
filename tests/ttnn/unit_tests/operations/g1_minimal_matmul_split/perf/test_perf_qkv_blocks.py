# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Perf tooling (not a gate), Refinement 3: the perf-flagged single-block QKV (1, 2304, 6144) x (6144, 9216), 3 chunks,
HiFi2, fp32 DEST, run under forced (grid, block) shapes, one dispatch each, for `run_safe_pytest.sh --profile`
(device kernel time per variant in the CSV, in parametrization order). Each non-ablated variant also checks PCC.
Opt-in: G1_MINIMAL_MATMUL_SPLIT_PERF=1 (ablation variants produce wrong output by design).

Measured (p300c, 110 cores, one fresh-cache profiled run each; Refinement 3): default (clip + ramp) 1055.9 us,
no_ramp 1074.8, no_clip 1086.3, phase0 1105.9; abl_dm (compute + output only) 1015.2, abl_compute (data movement
only) 857.4. Forced shapes (before the clip): 7x29 one block 1x1 bk3 1186.6, 7x32 region 2 x 7x16 1x4 bk9 1173.0,
7x32 one block 1x4 bk2 1194.7.

Refinement 5 (FOLD_SPLIT): default = the 12 x 9 fold_t (6 x 32 per core, 108 cores, FOLD_EXTRA_CELL "inject") 1037.1 /
1037.5 / 1038.9 us vs r3_nofold 1058.4 / 1059.3 / 1059.9; compute only 965.7, data movement only 884.7. Fold modes:
receive 1043.0 (DM only 952.0), self_read 1100.1 (1060.1); 9 x 12 fold 1044.4. probe_* variants run an 11 x 9 grid of
the fold's region (66 of 72 rows: incomplete output by design, PCC not checked): 1022.6 / compute 960.0 / DM 855.0.
test_fold_guard: every plan the fold changes, FOLD_SPLIT on vs off (numbers in the changelog).

Perf 1 (tournament) cumulative peel, before -> after (whole-block output CB + tail placement + bank-staggered rows):
default 1037.6 -> 969.8, abl_dm (compute + output) 963.9 -> 932.0, abl_out (compute + input) 930.5 -> 923.0, abl_dm_out
(compute only) 900.1 -> 900.0, abl_compute (DM only) 886.7 -> 852.9, abl_compute_out (input only) 784.7 -> 788.3,
abl_all 140.6 -> 160.5.

Perf 2 (tournament round 2; fold + warm-block schedule + dynamic tail split): default 970.2 -> 947.2 (guard-set run
971.0 -> 944.9 / 946.4 / 946.3), abl_dm_out (compute only) 899.9 -> 897.2, abl_dm 934.2 -> 920.4, abl_out 922.9 ->
916.1. The per-delivery compute waits are the permanent `cmp_wait_in` zone (TRISC0)."""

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
    "r3_nofold": ({"FOLD_SPLIT": False}, None),
    "no_ramp": ({"NONE_RAW_WALK_RAMP": False}, None),
    "no_clip": ({"CLIP_PADDED_COLUMNS": False}, None),
    "phase0": ({"CLIP_PADDED_COLUMNS": False, "NONE_RAW_WALK_RAMP": False}, None),
    "abl_dm": ({"ABLATE_DEFINES": "GM_ABLATE_DM"}, None),
    "abl_compute": ({"ABLATE_DEFINES": "SKIP_COMPUTE"}, None),
    # Perf 1 (this op's tournament) cumulative peel: GM_ABLATE_OUT stubs the output tile writes.
    "abl_out": ({"ABLATE_DEFINES": "GM_ABLATE_OUT"}, None),
    "abl_dm_out": ({"ABLATE_DEFINES": "GM_ABLATE_DM+GM_ABLATE_OUT"}, None),
    "abl_compute_out": ({"ABLATE_DEFINES": "SKIP_COMPUTE+GM_ABLATE_OUT"}, None),
    "abl_all": ({"ABLATE_DEFINES": "SKIP_COMPUTE+GM_ABLATE_DM+GM_ABLATE_OUT"}, None),
    "r7x29_b7x29_1x1_bk3": ({}, (11, 10, 7, 29, "rect_t", 7, 29, 3, 2)),
    "r7x32_b7x16_1x4_bk9": ({}, (11, 9, 7, 32, "rect_t", 7, 16, 9, 2)),
    "r7x32_b7x32_1x4_bk2": ({}, (11, 9, 7, 32, "rect_t", 7, 32, 2, 2)),
    # Refinement 5 feasibility (incomplete output by design: 11 x 6 = 66 of 72 rows): the 6 x 32 region the 12 x 9
    # fold gives every core, with the op's own blocking solve.
    "probe_r6x32_11x9": ({}, (11, 9, 6, 32, "rect_t")),
    "probe_r8x24_9x11": ({}, (9, 11, 8, 24, "rect")),
    "probe_r6x32_11x9_abl_dm": ({"ABLATE_DEFINES": "GM_ABLATE_DM"}, (11, 9, 6, 32, "rect_t")),
    "probe_r6x32_11x9_abl_compute": ({"ABLATE_DEFINES": "SKIP_COMPUTE"}, (11, 9, 6, 32, "rect_t")),
    # Refinement 5 folds (FOLD_SPLIT): 108 cores, every core 192 tiles.
    "fold_t_12x9_r6x32": ({}, (12, 9, 6, 32, "fold_t")),
    "fold_9x12_r8x24": ({}, (9, 12, 8, 24, "fold")),
    "fold_t_12x9_inject": ({"FOLD_EXTRA_CELL": "inject"}, (12, 9, 6, 32, "fold_t")),
    "fold_9x12_inject": ({"FOLD_EXTRA_CELL": "inject"}, (9, 12, 8, 24, "fold")),
    "fold_tnc_00": ({"FOLD_EXTRA_CELL": "inject", "TAIL_NC_PCT": 0}, (12, 9, 6, 32, "fold_t")),
    "fold_tnc_20": ({"FOLD_EXTRA_CELL": "inject", "TAIL_NC_PCT": 20}, (12, 9, 6, 32, "fold_t")),
    "fold_tnc_50": ({"FOLD_EXTRA_CELL": "inject", "TAIL_NC_PCT": 50}, (12, 9, 6, 32, "fold_t")),
    "foldb_6x12_bk12": ({"FOLD_EXTRA_CELL": "inject"}, (12, 9, 6, 32, "fold_t", 6, 12, 12, 2)),
    "foldb_6x12_bk14": ({"FOLD_EXTRA_CELL": "inject"}, (12, 9, 6, 32, "fold_t", 6, 12, 14, 2)),
    "fold_t_12x9_inject_abl_compute": (
        {"FOLD_EXTRA_CELL": "inject", "ABLATE_DEFINES": "SKIP_COMPUTE"},
        (12, 9, 6, 32, "fold_t"),
    ),
    "fold_t_12x9_abl_dm": ({"ABLATE_DEFINES": "GM_ABLATE_DM"}, (12, 9, 6, 32, "fold_t")),
    "fold_t_12x9_abl_compute": ({"ABLATE_DEFINES": "SKIP_COMPUTE"}, (12, 9, 6, 32, "fold_t")),
    "fold_9x12_abl_dm": ({"ABLATE_DEFINES": "GM_ABLATE_DM"}, (9, 12, 8, 24, "fold")),
    "fold_9x12_abl_compute": ({"ABLATE_DEFINES": "SKIP_COMPUTE"}, (9, 12, 8, 24, "fold")),
    "probe_r6x32_11x9_split": ({"R1A_SPLIT_MIN_RATIO": 0.0}, (11, 9, 6, 32, "rect_t")),
    "probe_r6x32_11x9_split_abl_dm": (
        {"R1A_SPLIT_MIN_RATIO": 0.0, "ABLATE_DEFINES": "GM_ABLATE_DM"},
        (11, 9, 6, 32, "rect_t"),
    ),
    "probe_r6x32_11x9_split_abl_compute": (
        {"R1A_SPLIT_MIN_RATIO": 0.0, "ABLATE_DEFINES": "SKIP_COMPUTE"},
        (11, 9, 6, 32, "rect_t"),
    ),
    "probe_r6x32_11x9_staged_bk6": ({"R1A_SPLIT_MIN_RATIO": 0.0}, (11, 9, 6, 32, "rect_t", 6, 16, 6, 2, True)),
    "probe_r6x32_11x9_bk6": ({}, (11, 9, 6, 32, "rect_t", 6, 16, 6, 2)),
    "foldblk_6x8_bk16": ({}, (12, 9, 6, 32, "fold_t", 6, 8, 16, 2)),
    "foldblk_6x8_bk24": ({}, (12, 9, 6, 32, "fold_t", 6, 8, 24, 2)),
    "foldblk_6x16_bk11": ({}, (12, 9, 6, 32, "fold_t", 6, 16, 11, 2)),
    "foldblk_3x32_bk11": ({}, (12, 9, 6, 32, "fold_t", 3, 32, 11, 2)),
    "probe_r8x24_9x11_abl_dm": ({"ABLATE_DEFINES": "GM_ABLATE_DM"}, (9, 11, 8, 24, "rect")),
    "probe_r8x24_9x11_abl_compute": ({"ABLATE_DEFINES": "SKIP_COMPUTE"}, (9, 11, 8, 24, "rect")),
}


# Variant selection without a pytest -k expression (the Tracy wrapper mangles spaces / brackets in -k and node ids):
# G1_MMS_VARIANTS=default,abl_dm,... keeps only those, in that order.
if os.environ.get("G1_MMS_VARIANTS"):
    VARIANTS = {v: VARIANTS[v] for v in os.environ["G1_MMS_VARIANTS"].split(",")}


def _force(spec):
    if len(spec) == 5:  # grid only: the op's own blocking solve
        gm, gn, cm, cn, placement = spec

        def choose_split(geom, gx, gy, budget):
            grid = pd.GridChoice(gm, gn, cm, cn, 1, placement)
            return grid, pd.choose_blocking(geom, grid, budget)

        return choose_split
    gm, gn, cm, cn, placement, bm, bn, bk, depth, *staged = spec

    def choose_split(geom, gx, gy, budget):
        grid = pd.GridChoice(gm, gn, cm, cn, 1, placement)
        blk = pd._make_blocking(geom, bm, bn, bk, (depth, depth))
        if staged:  # the R1a split lines' staging buffers
            blk = pd.replace(blk, line_staging=True)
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
    if "ABLATE_DEFINES" not in knobs and not variant.startswith("probe_"):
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


# Refinement 5 guard: the shapes whose plan the fold changes (FOLD_SPLIT on vs off) -> (A, B, chunks, A dtype,
# fidelity, kwargs); bias in B's dtype.
FOLD_GUARD_CASES = {
    "qkv2304_gelu": (
        (1, 2304, 6144),
        (6144, 9216),
        3,
        ttnn.bfloat16,
        "HiFi2",
        {"fused_activation": (ttnn.UnaryOpType.GELU, False)},
    ),
    "qkv2304_swiglu": ((1, 2304, 6144), (6144, 9216), 3, ttnn.bfloat16, "HiFi2", {"fuse_swiglu": True}),
    "qkv2304_bias": ((1, 2304, 6144), (6144, 9216), 3, ttnn.bfloat16, "HiFi2", {"bias": True}),
    "qkv2304_hifi4": ((1, 2304, 6144), (6144, 9216), 3, ttnn.bfloat16, "HiFi4", {}),
    "mid512_fp32a_hifi4": ((1, 512, 5120), (5120, 3072), 3, ttnn.float32, "HiFi4", {}),
    "mid512_swiglu_hifi4": ((1, 512, 5120), (5120, 3072), 3, ttnn.bfloat16, "HiFi4", {"fuse_swiglu": True}),
    "dit384_swiglu_hifi4": ((1, 384, 1536), (1536, 3072), 3, ttnn.bfloat16, "HiFi4", {"fuse_swiglu": True}),
    "vae_qkv_hifi4": ((1, 1, 16384, 512), (512, 768), 3, ttnn.bfloat16, "HiFi4", {"bias": True}),
    "proj512_swiglu_hifi4": ((1, 512, 1024), (1024, 1536), 3, ttnn.bfloat16, "HiFi4", {"fuse_swiglu": True}),
    "mid512_fp32a_bfp8b_hifi4": (
        (1, 512, 5120),
        (5120, 3072),
        3,
        ttnn.float32,
        "HiFi4",
        {"weight_dtype": ttnn.bfloat8_b},
    ),
    "dit384_fp32a_bfp8b_hifi4": (
        (1, 384, 1536),
        (1536, 3072),
        3,
        ttnn.float32,
        "HiFi4",
        {"weight_dtype": ttnn.bfloat8_b},
    ),
    "vae_swiglu_hifi4": ((1, 1, 16384, 512), (512, 768), 3, ttnn.bfloat16, "HiFi4", {"fuse_swiglu": True}),
    "dit384_bfp8b_swiglu_hifi4": (
        (1, 384, 1536),
        (1536, 3072),
        3,
        ttnn.bfloat16,
        "HiFi4",
        {"weight_dtype": ttnn.bfloat8_b, "fuse_swiglu": True},
    ),
    "mid512_bfp8b_swiglu_hifi4": (
        (1, 512, 5120),
        (5120, 3072),
        3,
        ttnn.bfloat16,
        "HiFi4",
        {"weight_dtype": ttnn.bfloat8_b, "fuse_swiglu": True},
    ),
}


@pytest.mark.parametrize("fold", [True, False], ids=["fold", "nofold"])
@pytest.mark.parametrize("case", list(FOLD_GUARD_CASES))
def test_fold_guard(device, monkeypatch, case, fold):
    monkeypatch.setattr(pd, "FOLD_SPLIT", fold)
    a_shape, b_shape, chunks, a_dtype, fid, kw = FOLD_GUARD_CASES[case]
    kw = dict(kw)
    w_dtype = kw.pop("weight_dtype", ttnn.bfloat16)
    torch.manual_seed(0)
    ta = torch.randn(a_shape)
    tb = torch.randn(b_shape) / (b_shape[0] ** 0.5)
    a = ttnn.from_torch(ta, dtype=a_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=w_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.to_torch(b).float()  # the device-held weight values (bfp8 rounding)
    tbias = None
    if kw.pop("bias", False):
        tbias = torch.randn(1, b_shape[-1])
        kw["bias_tensor"] = ttnn.from_torch(tbias, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=getattr(ttnn.MathFidelity, fid), fp32_dest_acc_en=True, math_approx_mode=True
    )
    outs = g1_minimal_matmul_split(a, b, chunks=chunks, compute_kernel_config=cfg, **kw)
    ttnn.synchronize_device(device)
    got = torch.cat([ttnn.to_torch(o).float() for o in outs], -1).flatten().double()
    y = ta.to(torch.bfloat16).float() @ tb.reshape(b_shape).to(torch.bfloat16).float()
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
    print(f"FOLD_GUARD {case} fold={fold}: PCC={pcc:.6f} relRMS={rms:.5f}")
    assert pcc > 0.9999 and rms < 0.02
