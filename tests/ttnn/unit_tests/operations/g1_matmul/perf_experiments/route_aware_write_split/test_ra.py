# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""route_aware_write_split bake-off (perf tournament round 1): the whole-walk write split's page -> RISC ownership.

Runs g1_matmul on the PDL-upsample perf cases with the kernels snapshot in
ttnn/ttnn/operations/g1_matmul/perf_experiments/route_aware_write_split/kernels (GM_RA_MODE ownership variants,
tail_split.hpp) instead of the op's kernels/.

Environment:
  G1_MATMUL_KNOBS   as in test_g1_matmul_perf_upsample.py (descriptor knobs)
  G1_MATMUL_NOCHECK =1 skips the accuracy check
  G1_RA_TABLE       path to a JSON variant file ({"mode": 1, "pct": {"x,y": pct}} or
                    {"mode": 2, "bpct": {"x,y": [pct per bank]}, "bstag": k}); absent = baseline (GM_RA_MODE 0)
  G1_RA_OPK=1       use the op's own kernels/ (sanity: the snapshot's baseline == the op)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest
import torch
import ttnn

from eval.golden_tests.g1_matmul.helpers import (
    LOW_FIDELITY_TOLERANCES,
    check_output,
    create_ttnn_input_tensor,
    quantize,
)
from ttnn.operations.g1_matmul import g1_matmul
from ttnn.operations.g1_matmul import g1_matmul_program_descriptor as pd
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "g1_perf_upsample", Path(__file__).resolve().parents[2] / "test_g1_matmul_perf_upsample.py"
)
_up = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_up)
CASES, _knobs = _up.CASES, _up._knobs

EXP = Path(pd.__file__).parent / "perf_experiments" / "route_aware_write_split"


def ra_defines(spec, grid_x, grid_y):
    """The GM_RA_* defines (ABLATE_DEFINES syntax) of a variant spec, tables over the whole logical grid."""
    mode = spec["mode"]
    out = [f"GM_RA_MODE:{mode}", f"GM_RA_GRID_X:{grid_x}"]
    if mode == 1:
        default = spec.get("default", pd.OUT_SPLIT_NC_PCT)
        t = [spec["pct"].get(f"{x},{y}", default) for y in range(grid_y) for x in range(grid_x)]
        out.append("GM_RA_PCT:{" + ",".join(map(str, t)) + "}")
    elif mode in (2, 4):
        if mode == 4:
            out.append(f"GM_RA_P0_PCT:{spec.get('p0_pct', pd.OUT_SPLIT_NC_PCT)}")
        nb = len(next(iter(spec["bpct"].values())))
        default = [spec.get("default", pd.OUT_SPLIT_NC_PCT)] * nb
        t = [v for y in range(grid_y) for x in range(grid_x) for v in spec["bpct"].get(f"{x},{y}", default)]
        out.append("GM_RA_BPCT:{" + ",".join(map(str, t)) + "}")
        out.append(f"GM_RA_BSTAG:{spec.get('bstag', 0)}")
    elif mode == 3:
        out += [f"GM_RA_ROT_A:{spec.get('rot_a', 5)}", f"GM_RA_ROT_B:{spec.get('rot_b', 3)}"]
    return out


def _claim_words(orig):
    """Modes 3 / 4: four more local semaphores on the whole-walk split: the claim frontiers TAIL_SEM_WHI / TAIL_SEM_RLO
    (mode 3), the reader's phase TAIL_SEM_PHASE and the post's phase TAIL_SEM_PPH (mode 4)."""

    def attach(descriptor, readers, writer, core_ranges, blk, geom, out, all_blocks=False):
        orig(descriptor, readers, writer, core_ranges, blk, geom, out, all_blocks=all_blocks)
        if not all_blocks:
            return
        sems = list(descriptor.semaphores)
        base = max(sm.id for sm in sems) + 1
        for i in range(4):
            sems.append(ttnn.SemaphoreDescriptor(id=base + i, core_ranges=core_ranges, initial_value=0))
        descriptor.semaphores = sems
        for k in (*readers, writer):
            k.defines = list(k.defines) + [
                ("TAIL_SEM_WHI", str(base)),
                ("TAIL_SEM_RLO", str(base + 1)),
                ("TAIL_SEM_PHASE", str(base + 2)),
                ("TAIL_SEM_PPH", str(base + 3)),
            ]

    return attach


def apply_variant(monkeypatch, device, spec=None, op_kernels=False):
    if not op_kernels:
        monkeypatch.setattr(pd, "KERNEL_DIR", EXP / "kernels")
    if spec:
        g = device.compute_with_storage_grid_size()
        defs = [d for d in pd.ABLATE_DEFINES.split("+") if d] + ra_defines(spec, g.x, g.y)
        monkeypatch.setattr(pd, "ABLATE_DEFINES", "+".join(defs))
        if spec["mode"] in (3, 4):
            monkeypatch.setattr(pd, "_attach_tail_split", _claim_words(pd._attach_tail_split))


def _spec_from_env():
    path = os.environ.get("G1_RA_TABLE")
    return json.load(open(path)) if path else None


@pytest.fixture(autouse=True)
def _apply_knobs(monkeypatch):
    for name, value in _knobs().items():
        assert hasattr(pd, name), f"unknown knob {name}"
        monkeypatch.setattr(pd, name, value)


def _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc, seed=42):
    torch.manual_seed(seed)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(a_shape[-1])
    ta = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=a_mc)
    tb = create_ttnn_input_tensor(B, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=b_mc)
    return A, B, ta, tb


@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc", CASES, ids=[c[0] for c in CASES])
def test_ra_perf(device, monkeypatch, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc):
    """One op per case (perf under --profile), accuracy-checked unless G1_MATMUL_NOCHECK."""
    apply_variant(monkeypatch, device, _spec_from_env(), os.environ.get("G1_RA_OPK") == "1")
    A, B, ta, tb = _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=False, math_approx_mode=True)
    out = g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg)
    if os.environ.get("G1_MATMUL_NOCHECK"):
        return
    expected = torch.matmul(quantize(A, dtype), quantize(B, dtype))
    check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=LOW_FIDELITY_TOLERANCES[(dtype, False)],
    )


@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc", CASES, ids=[c[0] for c in CASES])
def test_ra_bit_exact(device, monkeypatch, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc):
    """The variant (G1_RA_TABLE) on the snapshot kernels == the op's own kernels, bit for bit, and accurate."""
    A, B, ta, tb = _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=False, math_approx_mode=True)
    ref = ttnn.to_torch(g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg))
    apply_variant(monkeypatch, device, _spec_from_env())
    out = g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg)
    got = ttnn.to_torch(out)
    assert torch.equal(got, ref)
    expected = torch.matmul(quantize(A, dtype), quantize(B, dtype))
    check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=LOW_FIDELITY_TOLERANCES[(dtype, False)],
    )
