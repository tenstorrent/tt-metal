# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""h_write_head_ramp bake-off: start the H pass's output write stream sooner. Runs a SNAPSHOT of g1_matmul
(ttnn/ttnn/operations/g1_matmul/perf_experiments/h_write_head_ramp/hwr_op) whose descriptor carries the candidate knobs.

  G1_MATMUL_KNOBS   'NAME=value;...' knobs set on the snapshot descriptor (e.g. "HWR_ROW_HEAD=1").
  G1_MATMUL_NOCHECK =1 skips the accuracy check.

test_perf: one op per case (profile it). test_bitexact: snapshot defaults (baseline) vs the env knobs, torch.equal,
plus the accuracy check.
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
sys.path.insert(0, str(ROOT / "ttnn/ttnn/operations/g1_matmul/perf_experiments/h_write_head_ramp"))
from hwr_op import g1_matmul  # noqa: E402
from hwr_op import g1_matmul_program_descriptor as pd  # noqa: E402

from eval.golden_tests.g1_matmul.helpers import (  # noqa: E402
    LOW_FIDELITY_TOLERANCES,
    check_output,
    create_ttnn_input_tensor,
    quantize,
)

BF16, BF8 = ttnn.bfloat16, ttnn.bfloat8_b
HIFI2, HIFI4, LOFI = ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.LoFi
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


# (id, A shape, B shape, dtype, fidelity, A / B / out memory, fp32_dest_acc_en)
CASES = [
    ("h_pass", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, DRAM, False),
    ("h_pass_19ch", (1, 19, 512, 128), (1, 19, 128, 1024), BF8, LOFI, DRAM, DRAM, DRAM, False),
    ("h_pass_l1_out", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, L1, False),
    ("h_pass_bf16", (1, 32, 512, 128), (1, 32, 128, 1024), BF16, HIFI2, DRAM, DRAM, DRAM, False),
    ("w_pass", (1, 32, 128, 256), (1, 1, 256, 1024), BF8, LOFI, L1, DRAM, L1, False),
    ("w_pass_bf16", (1, 32, 128, 256), (1, 1, 256, 1024), BF16, HIFI2, DRAM, DRAM, DRAM, False),
    # multi-K-block (non-resident A) walks and a ragged batched resident walk, from the unit suite
    ("multi_kblock", (1, 2, 256, 2048), (1, 2, 2048, 256), BF8, HIFI4, DRAM, DRAM, DRAM, False),
    ("deep_k", (1, 1, 64, 8192), (1, 1, 8192, 256), BF8, HIFI4, DRAM, DRAM, DRAM, False),
    ("ragged_batched", (1, 7, 300, 128), (1, 7, 128, 320), BF16, HIFI4, DRAM, DRAM, DRAM, True),
    ("ragged_batched_l1", (1, 7, 300, 128), (1, 7, 128, 320), BF16, HIFI4, DRAM, DRAM, L1, True),
    ("mid_2d", (1, 1, 512, 1024), (1, 1, 1024, 1024), BF16, HIFI4, DRAM, DRAM, DRAM, True),
]
IDS = [c[0] for c in CASES]


def _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc):
    torch.manual_seed(42)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(a_shape[-1])
    ta = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=a_mc)
    tb = create_ttnn_input_tensor(B, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=b_mc)
    return A, B, ta, tb


def _check(out, A, B, dtype, acc):
    expected = torch.matmul(quantize(A, dtype), quantize(B, dtype))
    check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=LOW_FIDELITY_TOLERANCES[(dtype, acc)] if (dtype, acc) in LOW_FIDELITY_TOLERANCES else None,
    )


@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc,acc", CASES, ids=IDS)
def test_perf(device, monkeypatch, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc, acc):
    for k, v in _knobs().items():
        assert hasattr(pd, k), k
        monkeypatch.setattr(pd, k, v)
    A, B, ta, tb = _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=acc, math_approx_mode=True)
    out = g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg)
    if os.environ.get("G1_MATMUL_NOCHECK"):
        return
    _check(out, A, B, dtype, acc)


@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc,acc", CASES, ids=IDS)
def test_bitexact(device, monkeypatch, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc, acc):
    """Baseline (snapshot defaults) vs the env knobs: torch.equal; plus the accuracy check on the candidate."""
    A, B, ta, tb = _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=acc, math_approx_mode=True)
    ref = ttnn.to_torch(g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg))
    for k, v in _knobs().items():
        monkeypatch.setattr(pd, k, v)
    out = g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg)
    got = ttnn.to_torch(out)
    assert torch.equal(got, ref)
    _check(out, A, B, dtype, acc)


@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc,acc", CASES, ids=IDS)
def test_coverage(device, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc, acc):
    """Which cases take the candidate paths (prints the plan; no assertion)."""
    A, B, ta, tb = _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc)
    O = ttnn.allocate_tensor_on_device(ttnn.Shape([*a_shape[:-1], b_shape[-1]]), dtype, ttnn.TILE_LAYOUT, device, o_mc)
    geom, grid, blk, _ = pd.plan(ta, tb, O, acc, device, math_fidelity=fidelity)
    old = (pd.HWR_ROW_HEAD, pd.HWR_A_WR)
    pd.HWR_ROW_HEAD, pd.HWR_A_WR = 3, False
    rh = pd.hwr_row_head(geom, grid, blk, pd.r1_b_mcast(geom, grid, blk))
    pd.HWR_ROW_HEAD, pd.HWR_A_WR = 0, True
    aw = pd.hwr_a_wr(geom, grid, blk, pd.r1_b_mcast(geom, grid, blk))
    pd.HWR_ROW_HEAD, pd.HWR_A_WR = old
    print(
        f"\nHWR_COVERAGE {name}: mode={pd.operand_mode(geom, grid, blk)} grid={grid} act_res={blk.act_resident} "
        f"nkb={blk.num_k_blocks} bm={blk.block_m_tiles} bn={blk.block_n_tiles} sb={blk.sb_h}x{blk.sb_w} "
        f"row_head={rh} a_wr={aw}"
    )
