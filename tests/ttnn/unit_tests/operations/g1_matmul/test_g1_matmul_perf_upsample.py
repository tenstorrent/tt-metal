# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""PDL bilinear-upsample perf bench + guard (Refinement 3: PERF FOCUS 1, the H pass).

Every case runs the model call at the model's config and checks accuracy (helpers.LOW_FIDELITY_TOLERANCES), so the
file is a correctness test in the normal suite and a perf bench under `scripts/run_safe_pytest.sh --profile`
(device kernel ns in the profiler CSV, one op per case).

Perf tooling (environment):
  G1_MATMUL_KNOBS   'NAME=value;NAME=value' -- program-descriptor module knobs set for the run (values are Python
                    literals, else strings), e.g. "ABLATE_DEFINES='GM_ABLATE_DM+GM_ABLATE_MM';OUT_BANK_RUNS=False".
  G1_MATMUL_NOCHECK =1 skips the accuracy check (ablations produce garbage by design).
"""

from __future__ import annotations

import ast
import math
import os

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


@pytest.fixture(autouse=True)
def _apply_knobs(monkeypatch):
    for name, value in _knobs().items():
        assert hasattr(pd, name), f"unknown knob {name}"
        monkeypatch.setattr(pd, name, value)


# (id, A shape, B shape, dtype, fidelity, A / B / out memory)
CASES = [
    # PERF FOCUS 1 (feature_spec LOOSE_CASES[0]): B (the W pass output) in L1, A and the output in DRAM.
    ("h_pass", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, DRAM),
    ("h_pass_19ch", (1, 19, 512, 128), (1, 19, 128, 1024), BF8, LOFI, DRAM, DRAM, DRAM),
    ("h_pass_l1_out", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, L1),
    ("h_pass_bf16", (1, 32, 512, 128), (1, 32, 128, 1024), BF16, HIFI2, DRAM, DRAM, DRAM),
    ("h_pass_bf16_l1w", (1, 32, 512, 128), (1, 32, 128, 1024), BF16, HIFI2, DRAM, L1, DRAM),
    ("w_pass", (1, 32, 128, 256), (1, 1, 256, 1024), BF8, LOFI, L1, DRAM, L1),
    ("w_pass_bf16", (1, 32, 128, 256), (1, 1, 256, 1024), BF16, HIFI2, DRAM, DRAM, DRAM),
]


@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc", CASES, ids=[c[0] for c in CASES])
def test_pdl_upsample_perf(device, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc):
    torch.manual_seed(42)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(a_shape[-1])
    ta = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=a_mc)
    tb = create_ttnn_input_tensor(B, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=b_mc)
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


# ---------------------------------------------------------------------------------------------------------------
# Refinement 3: the whole-walk write split (OUT_SPLIT_ALL_BLOCKS) beyond the shapes the host gate picks it for
# ---------------------------------------------------------------------------------------------------------------


def test_h_pass_takes_split(device):
    """The flagged H pass runs the whole-walk write split (the plan the perf numbers were measured on)."""
    A = create_ttnn_input_tensor(torch.randn(1, 32, 512, 128), device, dtype=BF8, layout=ttnn.TILE_LAYOUT)
    B = create_ttnn_input_tensor(
        torch.randn(1, 32, 128, 1024), device, dtype=BF8, layout=ttnn.TILE_LAYOUT, memory_config=L1
    )
    O = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 32, 512, 1024]), BF8, ttnn.TILE_LAYOUT, device, DRAM)
    geom, grid, blk, _ = pd.plan(A, B, O, False, device, math_fidelity=LOFI)
    assert pd.out_split_all(geom, grid, blk, O)


@pytest.mark.parametrize("pct", [25, 30, 50])
@pytest.mark.parametrize(
    "a_shape,b_shape,dtype,fp32_acc,fidelity,write_batch,o_mc",
    [
        # batched, ragged M (300 rows: 10 tiles over 2 row regions), A resident over N-blocks; DRAM and L1 output
        ((1, 7, 300, 128), (1, 7, 128, 320), BF16, True, ttnn.MathFidelity.HiFi4, 1, DRAM),
        ((1, 7, 300, 128), (1, 7, 128, 320), BF16, True, ttnn.MathFidelity.HiFi4, 1, L1),
        # multi-K-block walks (partials): 4 K-blocks of a 1x1 block; 8 K-blocks, 3x2 blocks, ragged row region
        ((1, 4, 64, 1024), (1, 4, 1024, 64), BF8, False, ttnn.MathFidelity.HiFi4, 1, DRAM),
        ((1, 2, 256, 2048), (1, 2, 2048, 256), BF8, False, ttnn.MathFidelity.HiFi4, 1, DRAM),
        # the 19-channel H pass with write batching: several row groups per post
        ((1, 19, 512, 128), (1, 19, 128, 1024), BF8, False, LOFI, 4, DRAM),
    ],
    ids=["ragged_batched", "ragged_batched_l1_out", "multi_kblock", "multi_kblock_ragged", "write_batch4"],
)
def test_out_split_all_forced(device, monkeypatch, a_shape, b_shape, dtype, fp32_acc, fidelity, write_batch, o_mc, pct):
    """Forced on (output-share gate off) on R1 / R1d walks with ragged edges, multi-K-block walks, write batching and
    NoC0 shares whose Bresenham period shares factors with the bank count: bit-identical to the tail-only split."""
    torch.manual_seed(7)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(a_shape[-1])
    ta = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    tb = create_ttnn_input_tensor(B, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=fp32_acc, math_approx_mode=True)
    monkeypatch.setattr(pd, "OUT_WRITE_BATCH_ROW_GROUPS", write_batch)
    monkeypatch.setattr(pd, "OUT_SPLIT_ALL_BLOCKS", False)
    ref = ttnn.to_torch(g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg))
    monkeypatch.setattr(pd, "OUT_SPLIT_ALL_BLOCKS", True)
    monkeypatch.setattr(pd, "OUT_SPLIT_MIN_SHARE", 0.0)
    monkeypatch.setattr(pd, "OUT_SPLIT_NC_PCT", pct)
    O = ttnn.allocate_tensor_on_device(ttnn.Shape([*a_shape[:-1], b_shape[-1]]), dtype, ttnn.TILE_LAYOUT, device, o_mc)
    geom, grid, blk, _ = pd.plan(ta, tb, O, fp32_acc, device, math_fidelity=fidelity)
    if not pd.out_split_all(geom, grid, blk, O):
        pytest.skip(f"plan {grid} is not a plain R1 / R1d walk on this grid")
    O.deallocate()
    got = ttnn.to_torch(g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg))
    assert torch.equal(got, ref)


# ---------------------------------------------------------------------------------------------------------------
# Refinement 6: the resident R1a walk's A line read by the injector's writer (R1A_A_WRITER_READS) + the serving
# whole-walk write split (OUT_SPLIT_R1A_WRITER_READS)
# ---------------------------------------------------------------------------------------------------------------


def test_w_pass_takes_writer_reads(device):
    """The flagged W pass runs the writer-read A line and the serving write split (the plan the numbers were measured
    on)."""
    A = create_ttnn_input_tensor(
        torch.randn(1, 32, 128, 256), device, dtype=BF8, layout=ttnn.TILE_LAYOUT, memory_config=L1
    )
    B = create_ttnn_input_tensor(torch.randn(1, 1, 256, 1024), device, dtype=BF8, layout=ttnn.TILE_LAYOUT)
    O = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 32, 128, 1024]), BF8, ttnn.TILE_LAYOUT, device, L1)
    geom, grid, blk, _ = pd.plan(A, B, O, False, device, math_fidelity=LOFI)
    assert blk.act_writer_reads and blk.depth_act == -(-grid.core_m_tiles // blk.block_m_tiles)
    assert pd.out_split_all(geom, grid, blk, O)


@pytest.mark.parametrize(
    "a_shape,b_shape,dtype,a_mc,o_mc",
    [
        # the W pass with ragged rows (M = 4000: the last line and the last M-block short), A / out in L1
        ((1, 32, 125, 256), (1, 1, 256, 1024), BF8, L1, L1),
        # bf16, A / out in DRAM, a narrower N (other split, ragged columns)
        ((1, 16, 128, 256), (1, 1, 256, 704), BF16, DRAM, DRAM),
    ],
    ids=["w_pass_ragged_l1", "bf16_dram_ragged_n"],
)
@pytest.mark.parametrize("split", [True, False], ids=["split", "no_split"])
def test_writer_reads_bit_identical(device, monkeypatch, a_shape, b_shape, dtype, a_mc, o_mc, split):
    """Writer-read A line (with / without the serving write split) == the fixed A injector, bit for bit."""
    torch.manual_seed(11)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(a_shape[-1])
    ta = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=a_mc)
    tb = create_ttnn_input_tensor(B, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=LOFI, fp32_dest_acc_en=False, math_approx_mode=True)
    O = ttnn.allocate_tensor_on_device(ttnn.Shape([*a_shape[:-1], b_shape[-1]]), dtype, ttnn.TILE_LAYOUT, device, o_mc)
    geom, grid, blk, _ = pd.plan(ta, tb, O, False, device, math_fidelity=LOFI)
    O.deallocate()
    if not blk.act_writer_reads:
        pytest.skip(f"plan {grid} is not a resident R1a walk on this grid")
    monkeypatch.setattr(pd, "R1A_A_WRITER_READS", False)
    ref = ttnn.to_torch(g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg))
    monkeypatch.setattr(pd, "R1A_A_WRITER_READS", True)
    monkeypatch.setattr(pd, "OUT_SPLIT_R1A_WRITER_READS", split)
    got = ttnn.to_torch(g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg))
    assert torch.equal(got, ref)
    expected = torch.matmul(quantize(A, dtype), quantize(B, dtype))
    check_output(
        ttnn.from_torch(got, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device),
        expected,
        shape=list(expected.shape),
        dtype=dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=LOW_FIDELITY_TOLERANCES[(dtype, False)],
    )
