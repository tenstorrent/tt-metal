# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Perf experiment (tournament round 1, idea `drain_noc_balance`): make the output drain faster and balanced.

Whole-op bench (the drain is a chip-wide contention effect): the real op's host plan, its kernels copied into this
dir's kernels/ (variants switch them on with defines through pd.ABLATE_DEFINES "NAME:value"), host knobs and the
per-core tail policy monkeypatched per variant. One dispatch per variant, run under
`scripts/run_safe_pytest.sh --profile --no-py-zones` (device kernel time per variant in the op CSV, in
parametrization order). Every variant is correctness-gated (PCC / relative RMS vs torch).

Select variants with DRAIN_VARIANTS=a,b,... and shapes with DRAIN_SHAPES=focus,img2048,vae (the Tracy wrapper
mangles -k expressions).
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
    "vae": ((1, 1, 16384, 512), (512, 768), 3, {"bias": True}),
    "prompt256": ((1, 256, 6144), (6144, 9216), 3, {}),
    "mid512": ((1, 512, 5120), (5120, 3072), 3, {}),
}


ORIG_BANK_TAIL_POLICY = pd.bank_tail_policy


def bank_mask_policy(rule="hops", torus=(17, 12)):
    """(a') Per-core bank mask for the tail split (GM_DRAIN_BANKMASK): bit b set = this core's tiles in DRAM bank b
    go out on NoC0 (the reader), the rest on NoC1 (the writer). A bank's NoC0 / NoC1 endpoint is approximated as the
    DRAM column just west of its optimal NoC0 / NoC1 worker, in that worker's row (bank_tail_policy's model).
    rule "hops": the NoC with fewer hops (NoC0 east then south, NoC1 north then west; ties NoC1).
    rule "col": horizontal only -- NoC0 iff the bank's DRAM column is nearer eastward than westward."""

    def policy(geom, grid, bank_cols, out):
        if grid.placement == "bank":
            return ORIG_BANK_TAIL_POLICY(geom, grid, bank_cols, out)
        dev = out.device()
        nx, ny = torus
        virt = lambda c: (lambda v: (v.x, v.y))(dev.worker_core_from_logical_core(c))
        w0 = [virt(c) for c in ttnn.get_optimal_dram_bank_to_logical_worker_assignment(dev, ttnn.NOC.NOC_0)]
        w1 = [virt(c) for c in ttnn.get_optimal_dram_bank_to_logical_worker_assignment(dev, ttnn.NOC.NOC_1)]
        cores, _ = pd._logical_cores(grid, dev.compute_with_storage_grid_size().x)
        pol = {}
        for _, _, core in cores:
            cx, cy = virt(core)
            m = 0
            for bnk in range(len(w0)):
                e0 = (w0[bnk][0] - 1, w0[bnk][1])
                e1 = (w1[bnk][0] - 1, w1[bnk][1])
                if rule == "hops":
                    h0 = (e0[0] - cx) % nx + (e0[1] - cy) % ny
                    h1 = (cy - e1[1]) % ny + (cx - e1[0]) % nx
                else:
                    h0 = (e0[0] - cx) % nx
                    h1 = (cx - e1[0]) % nx
                if h0 < h1:
                    m |= 1 << bnk
            pol[(core.x, core.y)] = (m,)
        return pol

    return policy


# variant -> dict(knobs=..., kernels="op"|"exp", defines="A+B:1", policy=callable or None)
VARIANTS = {
    "base": {},
    "base_exp": {"kernels": "exp"},
    # (b) bank-staggered row walk (out_chunks.hpp GM_DRAIN_ROT), both blocks, both RISCs
    "rot1": {"kernels": "exp", "defines": "GM_DRAIN_ROT:1"},
    "rot2": {"kernels": "exp", "defines": "GM_DRAIN_ROT:2"},
    # (a') bank-aware tail ownership (tail_split.hpp GM_DRAIN_BANKMASK): each bank's tiles on the shorter NoC
    "bm_hops": {"kernels": "exp", "defines": "GM_DRAIN_BANKMASK:8", "policy": bank_mask_policy("hops")},
    "bm_col": {"kernels": "exp", "defines": "GM_DRAIN_BANKMASK:8", "policy": bank_mask_policy("col")},
    "bm_hops_rot1": {
        "kernels": "exp",
        "defines": "GM_DRAIN_BANKMASK:8+GM_DRAIN_ROT:1",
        "policy": bank_mask_policy("hops"),
    },
    # (c) both NoCs on every block's drain (the reader serves while it waits on operand reserves)
    "all_pct": {"kernels": "exp", "defines": "GM_DRAIN_ALL"},
    "all_pct_rot1": {"kernels": "exp", "defines": "GM_DRAIN_ALL+GM_DRAIN_ROT:1"},
    "all_rot1_e20": {"kernels": "exp", "defines": "GM_DRAIN_ALL+GM_DRAIN_ROT:1+GM_DRAIN_EARLY_PCT:20"},
    "all_rot1_e50": {"kernels": "exp", "defines": "GM_DRAIN_ALL+GM_DRAIN_ROT:1+GM_DRAIN_EARLY_PCT:50"},
    "idle_pct": {"kernels": "exp", "defines": "GM_DRAIN_ALL+GM_DRAIN_IDLE"},
    "idle_pct_rot1": {"kernels": "exp", "defines": "GM_DRAIN_ALL+GM_DRAIN_IDLE+GM_DRAIN_ROT:1"},
    "late_pct": {"kernels": "exp", "defines": "GM_DRAIN_ALL+GM_DRAIN_IDLE+GM_DRAIN_LATE"},
    "late_pct_rot1": {"kernels": "exp", "defines": "GM_DRAIN_ALL+GM_DRAIN_IDLE+GM_DRAIN_LATE+GM_DRAIN_ROT:1"},
    # Recommended: idle-offer protocol + host GM_DRAIN_BIND (compute-bound walk: every batch offered) + bank-stagger
    # rotation on rows covering every bank.
    "rec": {"kernels": "exp", "rec": True, "defines": "GM_DRAIN_ALL+GM_DRAIN_IDLE+GM_DRAIN_ROT:1+GM_DRAIN_ROT_MIN:8"},
    "all_bm": {"kernels": "exp", "defines": "GM_DRAIN_ALL+GM_DRAIN_BANKMASK:8", "policy": bank_mask_policy("hops")},
    "all_bm_rot1": {
        "kernels": "exp",
        "defines": "GM_DRAIN_ALL+GM_DRAIN_BANKMASK:8+GM_DRAIN_ROT:1",
        "policy": bank_mask_policy("hops"),
    },
}


ORIG_ATTACH_TAIL_SPLIT = pd._attach_tail_split


def _attach_tail_split_idle(descriptor, readers, writer, core_ranges, *args):
    """GM_DRAIN_IDLE: one more local word, the reader's idle flag (TAIL_SEM_IDLE)."""
    ORIG_ATTACH_TAIL_SPLIT(descriptor, readers, writer, core_ranges, *args)
    sems = list(descriptor.semaphores)
    sid = max(sm.id for sm in sems) + 1
    sems.append(ttnn.SemaphoreDescriptor(id=sid, core_ranges=core_ranges, initial_value=0))
    descriptor.semaphores = sems
    for k in (*readers, writer):
        k.defines = list(k.defines) + [("TAIL_SEM_IDLE", str(sid))]


ORIG_PLAN = pd.plan
_LAST_PLAN = {}


def _plan_spy(*a, **k):
    r = ORIG_PLAN(*a, **k)
    _LAST_PLAN["p"] = r
    return r


def _attach_tail_split_rec(descriptor, readers, writer, core_ranges, *args):
    """Recommended: the idle word, plus GM_DRAIN_BIND when the K-walk is the plan's largest cost term (compute-bound:
    the reader has slack during an earlier block's drain)."""
    _attach_tail_split_idle(descriptor, readers, writer, core_ranges, *args)
    geom, grid, blk, _ = _LAST_PLAN["p"]
    t = pd.split_cost_terms(geom, grid, blk)
    bind = int(t[0] >= max(t[1:]))
    print(f"REC_BIND {bind} terms {[round(x) for x in t]} {pd.regime(geom, grid, blk)}")
    for k in (*readers, writer):
        k.defines = list(k.defines) + [("GM_DRAIN_BIND", str(bind))]


def _apply(monkeypatch, spec):
    if spec.get("rec"):
        monkeypatch.setattr(pd, "plan", _plan_spy)
        monkeypatch.setattr(pd, "_attach_tail_split", _attach_tail_split_rec)
    elif "GM_DRAIN_IDLE" in spec.get("defines", ""):
        monkeypatch.setattr(pd, "_attach_tail_split", _attach_tail_split_idle)
    for k, v in spec.get("knobs", {}).items():
        monkeypatch.setattr(pd, k, v)
    if spec.get("kernels", "op") == "exp":
        monkeypatch.setattr(pd, "KERNEL_DIR", EXP_KERNELS)
    if spec.get("defines"):
        monkeypatch.setattr(pd, "ABLATE_DEFINES", spec["defines"])
    if spec.get("policy") is not None:
        monkeypatch.setattr(pd, "bank_tail_policy", spec["policy"])


def _run(device, shape):
    import torch  # lazy: no global torch import under ttnn/

    a_shape, b_shape, chunks, kw = SHAPES[shape]
    kw = dict(kw)
    torch.manual_seed(0)
    ta = torch.randn(a_shape)
    tb = torch.randn(b_shape) / (b_shape[0] ** 0.5)
    a = ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tbias = None
    if kw.pop("bias", False):
        tbias = torch.randn(1, b_shape[-1])
        kw["bias_tensor"] = ttnn.from_torch(tbias, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=True
    )
    outs = g1_minimal_matmul_split(a, b, chunks=chunks, compute_kernel_config=cfg, **kw)
    ttnn.synchronize_device(device)
    got = torch.cat([ttnn.to_torch(o).float() for o in outs], -1).flatten().double()
    y = ta.to(torch.bfloat16).float() @ tb.to(torch.bfloat16).float()
    if tbias is not None:
        y = y + tbias.to(torch.bfloat16).float()
    ref = y.flatten().double()
    pcc = torch.corrcoef(torch.stack([got, ref]))[0, 1].item()
    rms = ((got - ref).pow(2).mean().sqrt() / ref.std()).item()
    geom, grid, blk, _ = pd.plan(a, b, outs, True, device, math_fidelity=ttnn.MathFidelity.HiFi2)
    return pcc, rms, pd.regime(geom, grid, blk), grid, blk


_SEL_V = os.environ.get("DRAIN_VARIANTS")
_SEL_S = os.environ.get("DRAIN_SHAPES", "focus")
CASES = [(s, v) for v in (_SEL_V.split(",") if _SEL_V else list(VARIANTS)) for s in _SEL_S.split(",")]


@pytest.mark.parametrize("shape,variant", CASES, ids=[f"{s}-{v}" for s, v in CASES])
def test_drain(device, monkeypatch, shape, variant):
    _apply(monkeypatch, VARIANTS[variant])
    pcc, rms, reg, grid, blk = _run(device, shape)
    print(f"DRAIN {shape} {variant}: {reg} {grid} {blk} PCC={pcc:.6f} relRMS={rms:.5f}")
    assert pcc > 0.9999 and rms < 0.02


@pytest.mark.skipif(os.environ.get("DRAIN_INFO") != "1", reason="device map dump: DRAIN_INFO=1")
def test_device_map(device):
    g = device.compute_with_storage_grid_size()
    print(f"GRID {g.x} x {g.y}")
    for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1):
        ws = ttnn.get_optimal_dram_bank_to_logical_worker_assignment(device, noc)
        vs = [device.worker_core_from_logical_core(c) for c in ws]
        print(f"{noc}: " + " ".join(f"b{i}:L({c.x},{c.y})V({v.x},{v.y})" for i, (c, v) in enumerate(zip(ws, vs))))
    xs = [device.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x for x in range(g.x)]
    ys = [device.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y for y in range(g.y)]
    print(f"virt x of logical x: {xs}\nvirt y of logical y: {ys}")


@pytest.mark.skipif(os.environ.get("DRAIN_INFO") != "1", reason="cost-term dump: DRAIN_INFO=1")
@pytest.mark.parametrize("shape", list(SHAPES))
def test_cost_terms(device, shape):
    import torch  # lazy: no global torch import under ttnn/

    a_shape, b_shape, chunks, kw = SHAPES[shape]
    a = ttnn.from_torch(torch.zeros(a_shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.zeros(b_shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    n = b_shape[-1] // chunks
    outs = [
        ttnn.from_torch(torch.zeros((*a_shape[:-1], n)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        for _ in range(chunks)
    ]
    epi = "bias" if kw.get("bias") else "none"
    row = None
    if epi == "bias":
        row = ttnn.from_torch(
            torch.zeros((1, b_shape[-1])), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
    geom, grid, blk, _ = pd.plan(a, b, outs, True, device, epilogue=epi, row=row, math_fidelity=ttnn.MathFidelity.HiFi2)
    t = pd.split_cost_terms(geom, grid, blk)
    print(
        f"TERMS {shape}: walk {t[0]:.0f} dram {t[1]:.0f} core_read {t[2]:.0f} core_write {t[3]:.0f} "
        f"walk/core_read {t[0]/max(t[2],1):.2f} {pd.regime(geom, grid, blk)} {grid} {blk}"
    )
