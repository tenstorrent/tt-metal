# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""write_split_decouple bake-off: the PDL upsample cells that take the whole-walk write split, run through a SNAPSHOT of
g1_matmul (perf_experiments/write_split_decouple/wsd_op) whose descriptor carries the candidate knobs.

  G1_MATMUL_KNOBS  'NAME=value;...' knobs set on the snapshot descriptor (e.g. "WSD_MODE='static'").
  G1_MATMUL_NOCHECK=1 skips the accuracy check.

test_perf: one op per case (profile it). test_bitexact: baseline knobs vs the env knobs, torch.equal.
"""
from __future__ import annotations

import ast
import math
import os
import sys
from pathlib import Path

import pytest
import torch
import ttnn

ROOT = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(ROOT / "ttnn/ttnn/operations/g1_matmul/perf_experiments/write_split_decouple"))
from wsd_op import g1_matmul  # noqa: E402
from wsd_op import g1_matmul_program_descriptor as pd  # noqa: E402

from eval.golden_tests.g1_matmul.helpers import (  # noqa: E402
    LOW_FIDELITY_TOLERANCES,
    check_output,
    create_ttnn_input_tensor,
    quantize,
)

BF16, BF8 = ttnn.bfloat16, ttnn.bfloat8_b
HIFI2, LOFI = ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG


def _knobs():
    out = {}
    for item in filter(None, os.environ.get("G1_MATMUL_KNOBS", "").split(";")):
        name, _, value = item.partition("=")
        try:
            out[name.strip()] = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            out[name.strip()] = value.strip()
    return out


CASES = [
    ("h_pass", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, DRAM),
    ("h_pass_19ch", (1, 19, 512, 128), (1, 19, 128, 1024), BF8, LOFI, DRAM, DRAM, DRAM),
    ("h_pass_l1_out", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, L1),
    ("h_pass_bf16", (1, 32, 512, 128), (1, 32, 128, 1024), BF16, HIFI2, DRAM, DRAM, DRAM),
    ("w_pass", (1, 32, 128, 256), (1, 1, 256, 1024), BF8, LOFI, L1, DRAM, L1),
    ("w_pass_bf16", (1, 32, 128, 256), (1, 1, 256, 1024), BF16, HIFI2, DRAM, DRAM, DRAM),
    # ragged / multi-K-block / batched walks for bit-exactness (forced split, see test_bitexact)
    ("ragged_batched", (1, 7, 300, 128), (1, 7, 128, 320), BF16, LOFI, DRAM, DRAM, DRAM),
    ("multi_kblock", (1, 2, 256, 2048), (1, 2, 2048, 256), BF8, LOFI, DRAM, DRAM, DRAM),
]
IDS = [c[0] for c in CASES]


def _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc):
    torch.manual_seed(42)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(a_shape[-1])
    ta = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=a_mc)
    tb = create_ttnn_input_tensor(B, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=b_mc)
    return A, B, ta, tb


@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc", CASES, ids=IDS)
def test_perf(device, monkeypatch, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc):
    for k, v in _knobs().items():
        assert hasattr(pd, k), k
        monkeypatch.setattr(pd, k, v)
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


@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc", CASES, ids=IDS)
def test_bitexact(device, monkeypatch, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc):
    """Baseline (today's lockstep split, snapshot defaults) vs the env knobs: torch.equal; plus the accuracy check."""
    A, B, ta, tb = _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=False, math_approx_mode=True)
    monkeypatch.setattr(pd, "OUT_SPLIT_MIN_SHARE", 0.0)  # (the small cells take the split too)
    ref = ttnn.to_torch(g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg))
    for k, v in _knobs().items():
        monkeypatch.setattr(pd, k, v)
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
