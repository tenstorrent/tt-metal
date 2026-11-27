# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""block_out_buffer (perf tournament round 1): size cb_output_tiles to a whole block so the compute's streamed
identity copy never waits on the writer's drain at a block boundary (block 1's drain gating block 2's K-walk).

Whole-grid bench (the drain is a chip-wide DRAM-write effect): the op runs either as-is ("base") or through
pd_bob.py -- a copy of the op's program descriptor with a per-blocking `depth_out` (cb_output_tiles capacity in
write batches) and an OUT_BLOCK_MODE knob ("off" / "fit" / "price"); the kernels are the op's own, unchanged.

Opt-in: G1_MMS_BOB=1. Select variants with BOB_VARIANTS=a,b,... and guard cases with BOB_CASES=a,b,...
Run: scripts/run_safe_pytest.sh --profile --no-py-zones <this file> --import-mode=prepend  (DEVICE KERNEL DURATION per op in the CSV,
in run order; each run also prints the plan + PCC / relRMS vs torch)."""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import ttnn

from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split

_spec = importlib.util.spec_from_file_location("pd_bob", Path(__file__).parent / "pd_bob.py")
bob = importlib.util.module_from_spec(_spec)
sys.modules["pd_bob"] = bob  # dataclasses resolve annotations through sys.modules
_spec.loader.exec_module(bob)

# the package re-exports the op function under the module's name: take the module itself
op_mod = sys.modules["ttnn.operations.g1_minimal_matmul_split.g1_minimal_matmul_split"]

pytestmark = pytest.mark.skipif(os.environ.get("G1_MMS_BOB") != "1", reason="perf tooling: set G1_MMS_BOB=1")

FOCUS = ((1, 2304, 6144), (6144, 9216), 3, {})
CASES = {
    "focus": FOCUS,
    "img2048": ((1, 2048, 6144), (6144, 9216), 3, {}),
    "r1_4096x1536x5120": ((1, 4096, 1536), (1536, 5120), 1, {}),
    "prompt256": ((1, 256, 6144), (6144, 9216), 3, {}),
    "focus_gelu": ((1, 2304, 6144), (6144, 9216), 3, {"fused_activation": (ttnn.UnaryOpType.GELU, False)}),
    "focus_swiglu": ((1, 2304, 6144), (6144, 9216), 3, {"fuse_swiglu": True}),
    "mid512x5120x3072": ((1, 512, 5120), (5120, 3072), 3, {}),
}

# variant -> (use pd_bob, knob overrides on pd_bob, forced (block_k, depth_act, depth_weight, depth_out) on the op's
# own grid / block or None)
VARIANTS = {
    "base": (False, {}, None),
    "copy_off": (True, {}, None),
    "fit": (True, {"OUT_BLOCK_MODE": "fit"}, None),
    "price": (True, {"OUT_BLOCK_MODE": "price"}, None),
    "f_bk10_o5": (True, {}, (10, 2, 2, 5)),
    "f_bk10_o4": (True, {}, (10, 2, 2, 4)),
    "f_bk9_o6": (True, {}, (9, 2, 2, 6)),
    "f_bk8_o6": (True, {}, (8, 2, 2, 6)),
    "f_bk10_o2": (True, {}, (10, 2, 2, 2)),
    "f_bk9_o2": (True, {}, (9, 2, 2, 2)),
    "f_bk8_o2": (True, {}, (8, 2, 2, 2)),
    "f_bk11_da1_o6": (True, {}, (11, 1, 2, 6)),
    "f_bk11_da1_o2": (True, {}, (11, 1, 2, 2)),
}
if os.environ.get("BOB_VARIANTS"):
    VARIANTS = {v: VARIANTS[v] for v in os.environ["BOB_VARIANTS"].split(",")}
if os.environ.get("BOB_CASES"):
    CASES = {c: CASES[c] for c in os.environ["BOB_CASES"].split(",")}


def _forced(force):
    bk, da, dw, do = force
    orig = bob.choose_split

    def choose_split(geom, gx, gy, budget):
        grid, blk = orig(geom, gx, gy, budget)
        k, nkb, last = bob._k_split(geom.tensor_k_tiles, bk)
        blk = replace(
            blk, block_k_tiles=k, num_k_blocks=nkb, last_block_k_tiles=last, depth_act=da, depth_weight=dw, depth_out=do
        )
        return grid, blk

    return choose_split


def _run(device, monkeypatch, case, variant):
    import torch  # lazy: no global torch import under ttnn/

    use_bob, knobs, force = VARIANTS[variant]
    mod = bob
    if use_bob:
        for k, v in knobs.items():
            monkeypatch.setattr(bob, k, v)
        if force is not None:
            monkeypatch.setattr(bob, "choose_split", _forced(force))
        monkeypatch.setattr(op_mod, "create_program_descriptor", bob.create_program_descriptor)
    else:
        from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as mod
    a_shape, b_shape, chunks, kw = CASES[case]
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
    epi = "swiglu" if kw.get("fuse_swiglu") else "none"
    geom, grid, blk, _ = mod.plan(a, b, outs, True, device, epilogue=epi, math_fidelity=ttnn.MathFidelity.HiFi2)
    budget = mod.l1_cb_budget(device, [a, b, *outs])
    print(
        f"BOB {case} {variant}: {mod.regime(geom, grid, blk)} {grid} {blk} budget={budget} PCC={pcc:.6f} relRMS={rms:.5f}"
    )
    assert pcc > 0.9999 and rms < 0.02


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_focus(device, monkeypatch, variant):
    _run(device, monkeypatch, "focus", variant)


@pytest.mark.parametrize("variant", ["rule", "base"] if os.environ.get("BOB_REVERSE") else ["base", "rule"])
@pytest.mark.parametrize("case", [c for c in CASES if c != "focus" or os.environ.get("BOB_CASES")])
def test_domain(device, monkeypatch, case, variant):
    if variant == "rule":
        VARIANTS["rule"] = (True, {"OUT_BLOCK_MODE": os.environ.get("BOB_RULE", "price")}, None)
    _run(device, monkeypatch, case, variant)
