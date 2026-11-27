# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Perf experiment (tournament round 2, idea `final_drain`): end the last block's output drain sooner.

Whole-op bench (the final drain is a chip-wide DRAM / NoC contention effect, so it cannot be isolated from the other
107 cores): the real op's host plan, its kernels copied into this dir's kernels/ (variants switch them on with defines
through pd.ABLATE_DEFINES "NAME:value"), host knobs monkeypatched per variant. One dispatch per variant, run under
`scripts/run_safe_pytest.sh --profile --no-py-zones` (device kernel time per variant in the op CSV, in
parametrization order). Every variant is correctness-gated (PCC / relative RMS vs torch).

Select variants with FD_VARIANTS=a,b,... and shapes with FD_SHAPES=focus,img2048,... (the Tracy wrapper mangles -k).
Driver: ./run.sh <tag> <variants> <shapes> (one profiled run; ns appended to runs/results.txt, zone log runs/<tag>.csv).

Measured (p300c, one fresh-cache profiled run each, us; all variants bit-identical output, PCC 0.999994 relRMS 0.00438):
  focus base_exp 969.3-973.6 (median 971.0); recommended dyn_eager_wf_rp 960.7 / 960.9 / 962.8 (-1.0 %).
  Options: eager 967.3, dyn (reader-first, per-unit flush) ~966, dyn_eager 964.1, dyn_eager_wf 962.6, dyn_wf_rp 965.9,
  sub (subblock streamed copy) 969.7, dyn_sub_fine(_norot) 964.7 / 965.7, dyn_eager_norot 964.8, wf_rp_q4 969.5.
  Domain (base -> recommended): img2048 885.9 -> 878.7, 4096x1536x5120 295.9 -> 286.2, VAE bias 193.4 -> 190.4,
  prompt256 260.0 -> 256.7, mid512 144.4 -> 144.3, bias 986.5 -> 982.2, GELU 1332.0 -> 1333.3, swiglu 974.9 -> 973.0,
  focus with a 2-row-group output CB 1009.0 -> 1002.8.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import ttnn

from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as pd

HERE = Path(__file__).parent
EXP_KERNELS = HERE / "kernels"

# shape -> (A, B, chunks, kwargs)
SHAPES = {
    "focus": ((1, 2304, 6144), (6144, 9216), 3, {}),
    "img2048": ((1, 2048, 6144), (6144, 9216), 3, {}),
    "r1_4096": ((1, 4096, 1536), (1536, 5120), 1, {}),
    "vae": ((1, 1, 16384, 512), (512, 768), 3, {"bias": True}),
    "prompt256": ((1, 256, 6144), (6144, 9216), 3, {}),
    "mid512": ((1, 512, 5120), (5120, 3072), 3, {}),
    "bias": ((1, 2304, 6144), (6144, 9216), 3, {"bias": True}),
    "gelu": ((1, 2304, 6144), (6144, 9216), 3, {"fused_activation": "gelu"}),
    "swiglu": ((1, 2304, 6144), (6144, 9216), 3, {"fuse_swiglu": True}),
    # forced plan: the focus fold with a 2-row-group output CB (depth_out 2 < the block's 6 row groups), so the
    # dynamic drain's in-order pops gate compute (robustness of the protocol on a CB smaller than the block)
    "focus_out2": ((1, 2304, 6144), (6144, 9216), 3, {"force": (12, 9, 6, 32, "fold_t", 6, 16, 9, 2)}),
}

# variant -> dict(kernels="op"|"exp", defines="A+B:1", knobs={...})
VARIANTS = {
    "base": {},
    "base_exp": {"kernels": "exp"},
    "base_zones": {"kernels": "exp", "defines": "FD_QUIET+FD_ZONES"},
    # ablation: output writes only (no compute, no operand DM) -- the chip's achievable drain rate for this pattern
    "abl_outonly": {"defines": "SKIP_COMPUTE+GM_ABLATE_DM"},
    "abl_outonly_exp": {"kernels": "exp", "defines": "SKIP_COMPUTE+GM_ABLATE_DM"},
    # (a) dynamic per-core NoC split of the last block (fd_dyn.hpp): unit FD_UNIT tiles per row, reader queue FD_Q
    "dyn_u4q2": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:2"},
    "dyn_u4q2_zones": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+FD_QUIET+FD_ZONES"},
    "dyn_u2q2": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:2+FD_Q:2"},
    "dyn_u8q2": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:8+FD_Q:2"},
    "dyn_u4q3": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:3"},
    # (b') eager last-block copy: each row group of the LAST block leaves for cb_output_tiles right behind its last pass
    "eager": {"kernels": "exp", "defines": "FD_EAGER"},
    "dyn_eager": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+FD_EAGER"},
    "dyn_eager_zones": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+FD_EAGER+FD_QUIET+FD_ZONES"},
    # (b'') subblock-granular streamed copy of the last block (FD_SUB; sb_h == 1, else = FD_EAGER), FD_FINE: the dynamic
    # writer dispatches a unit as soon as its own columns are pushed; FD_TAIL_NOROT: the tail rows unrotated
    "sub": {"kernels": "exp", "defines": "FD_SUB"},
    "dyn_sub": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+FD_SUB"},
    "dyn_sub_fine": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+FD_SUB+FD_FINE"},
    "dyn_sub_fine_norot": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+FD_SUB+FD_FINE+FD_TAIL_NOROT"},
    "dyn_sub_fine_norot_zones": {
        "kernels": "exp",
        "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+FD_SUB+FD_FINE+FD_TAIL_NOROT+FD_QUIET+FD_ZONES",
    },
    "dyn_eager_norot": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+FD_EAGER+FD_TAIL_NOROT"},
    # dispatcher policy: FD_WFIRST (writer's NoC first, reader takes the overflow), FD_RPIPE (reader keeps up to FD_Q
    # units in flight, done by the NIU sent counter instead of a per-unit flush)
    "dyn_eager_rp": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+FD_EAGER+FD_RPIPE"},
    "dyn_eager_wf": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+FD_EAGER+FD_WFIRST"},
    "dyn_eager_wf_rp": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+FD_EAGER+FD_WFIRST+FD_RPIPE"},
    "dyn_eager_wf_rp_q4": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:4+FD_EAGER+FD_WFIRST+FD_RPIPE"},
    "dyn_eager_wf_rp_zones": {
        "kernels": "exp",
        "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+FD_EAGER+FD_WFIRST+FD_RPIPE+FD_QUIET+FD_ZONES",
    },
    "dyn_wf_rp": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+FD_WFIRST+FD_RPIPE"},
    "abl_dyn_u4q2_outonly": {"kernels": "exp", "defines": "FD_DYN+FD_UNIT:4+FD_Q:2+SKIP_COMPUTE+GM_ABLATE_DM"},
}


ORIG_ATTACH_TAIL_SPLIT = pd._attach_tail_split


def _attach_tail_split_dyn(q):
    """FD_DYN: 2 * q more local words (the reader's unit queue: L1 address + unit per entry), FD_SEM_Q0 = the first."""

    def attach(descriptor, readers, writer, core_ranges, *args):
        ORIG_ATTACH_TAIL_SPLIT(descriptor, readers, writer, core_ranges, *args)
        sems = list(descriptor.semaphores)
        sid = max(sm.id for sm in sems) + 1
        for i in range(2 * q):
            sems.append(ttnn.SemaphoreDescriptor(id=sid + i, core_ranges=core_ranges, initial_value=0))
        descriptor.semaphores = sems
        print(f"FD_SEMS {len(sems)} (queue from id {sid})")
        for k in (*readers, writer):
            k.defines = list(k.defines) + [("FD_SEM_Q0", str(sid))]

    return attach


def _apply(monkeypatch, spec):
    if "FD_DYN" in spec.get("defines", ""):
        q = 2
        for d in spec["defines"].split("+"):
            if d.startswith("FD_Q:"):
                q = int(d.split(":")[1])
        monkeypatch.setattr(pd, "_attach_tail_split", _attach_tail_split_dyn(q))
    for k, v in spec.get("knobs", {}).items():
        monkeypatch.setattr(pd, k, v)
    if spec.get("kernels", "op") == "exp":
        monkeypatch.setattr(pd, "KERNEL_DIR", EXP_KERNELS)
    if spec.get("defines"):
        monkeypatch.setattr(pd, "ABLATE_DEFINES", spec["defines"])


def _run(device, shape):
    import torch  # lazy: no global torch import under ttnn/

    a_shape, b_shape, chunks, kw = SHAPES[shape]
    kw = dict(kw)
    force = kw.pop("force", None)
    if force is not None:
        gm, gn, cm, cn, placement, bm, bn, bk, depth = force

        def choose_split(geom, gx, gy, budget):
            return pd.GridChoice(gm, gn, cm, cn, 1, placement), pd._make_blocking(geom, bm, bn, bk, (depth, depth))

        pd_choose = pd.choose_split
        pd.choose_split = choose_split
    torch.manual_seed(0)
    ta = torch.randn(a_shape)
    tb = torch.randn(b_shape) / (b_shape[0] ** 0.5)
    a = ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tbias = None
    if kw.pop("bias", False):
        tbias = torch.randn(1, b_shape[-1])
        kw["bias_tensor"] = ttnn.from_torch(tbias, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    gelu = kw.pop("fused_activation", None) == "gelu"
    if gelu:
        kw["fused_activation"] = (ttnn.UnaryOpType.GELU, False)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=True
    )
    try:
        outs = g1_minimal_matmul_split(a, b, chunks=chunks, compute_kernel_config=cfg, **kw)
        ttnn.synchronize_device(device)
    finally:
        if force is not None:
            pd.choose_split = pd_choose
    got = torch.cat([ttnn.to_torch(o).float() for o in outs], -1).flatten().double()
    y = ta.to(torch.bfloat16).float() @ tb.to(torch.bfloat16).float()
    if tbias is not None:
        y = y + tbias.to(torch.bfloat16).float()
    if gelu:
        y = torch.nn.functional.gelu(y)
    if kw.get("fuse_swiglu"):
        t = y.reshape(*y.shape[:-1], y.shape[-1] // 64, 2, 32)
        y = (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*y.shape[:-1], y.shape[-1] // 2)
    ref = y.flatten().double()
    pcc = torch.corrcoef(torch.stack([got, ref]))[0, 1].item()
    rms = ((got - ref).pow(2).mean().sqrt() / ref.std()).item()
    # bit-level fingerprint of the output (variants of one shape must match: the drain only moves where / when tiles
    # are written)
    raw = torch.cat([ttnn.to_torch(o).flatten() for o in outs]).view(torch.int16).to(torch.int64)
    print(f"FD_HASH {shape} {int((raw * torch.arange(1, raw.numel() + 1) % 1000003).sum())}")
    return pcc, rms


_SEL_V = os.environ.get("FD_VARIANTS")
_SEL_S = os.environ.get("FD_SHAPES", "focus")
CASES = [(s, v) for v in (_SEL_V.split(",") if _SEL_V else list(VARIANTS)) for s in _SEL_S.split(",")]


@pytest.mark.parametrize("shape,variant", CASES, ids=[f"{s}-{v}" for s, v in CASES])
def test_final_drain(device, monkeypatch, shape, variant):
    spec = VARIANTS[variant]
    _apply(monkeypatch, spec)
    pcc, rms = _run(device, shape)
    print(f"FD {shape} {variant}: PCC={pcc:.6f} relRMS={rms:.5f}")
    if "abl_" not in variant:
        assert pcc > 0.9999 and rms < 0.02
