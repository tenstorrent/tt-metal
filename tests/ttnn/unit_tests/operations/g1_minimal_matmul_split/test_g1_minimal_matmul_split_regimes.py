# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Regime pinning for g1_minimal_matmul_split (op_design.md, Work Distribution: "Regime-pinned tests").

plan() is the op's own regime selection; these tests assert the regime each acceptance shape class takes, with
expectations that hold on any grid >= 8 x 8 (and any DRAM bank count that divides the shapes' N). The knob-forced
tests run the fallback regimes the cost model does not pick on these shapes (plain R1, flat R1b, R1e) end to end, so
every built path keeps a correctness check.
"""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from eval.metrics import check_output
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as pd

from eval.golden_tests.g1_minimal_matmul_split.helpers import TOLERANCES

TILE = 32


def _grid_ok(device):
    g = device.compute_with_storage_grid_size()
    if g.x < 8 or g.y < 8:
        pytest.skip(f"regime expectations assume a grid >= 8 x 8, got {g.x} x {g.y}")


def _plan(device, a_shape, b_shape, chunks, epilogue="none", bias=None):
    a = ttnn.from_torch(torch.zeros(a_shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.zeros(b_shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    n_out = b_shape[-1] // (2 if epilogue == "swiglu" else 1)
    out_shape = ttnn.Shape(list(a_shape[:-1]) + [n_out // chunks])
    outs = [
        ttnn.allocate_tensor_on_device(out_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
        for _ in range(chunks)
    ]
    row = None
    if epilogue == "bias" or bias:
        row = ttnn.from_torch(torch.zeros(1, b_shape[-1]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    geom, grid, blk, _ = pd.plan(a, b, outs, True, device, epilogue=epilogue, row=row)
    return geom, grid, blk


@pytest.mark.parametrize(
    "a_shape, b_shape, chunks, epilogue, expected",
    [
        ((1, 512, 1024), (1024, 1536), 3, "none", {"R1a"}),  # 16 x 48 output tiles: 2-D line multicast
        ((1, 256, 1536), (1536, 3072), 3, "none", {"R1b-bank"}),  # 8 tile rows: bank-run weight stream
        ((1, 1, 2048), (2048, 2176), 17, "none", {"R1b-bank"}),  # time_mod form: M = 1, 17 chunks
        ((1, 1, 2048), (2048, 2176), 17, "bias", {"R1b-bank"}),
        ((1, 256, 1536), (1536, 3072), 3, "swiglu", {"R1b-bank"}),  # swiglu: the partner exchange
        # tall and narrow: R1e and an R1a rectangle both fit (perf lamp L7: the cost model ranks them)
        ((1, 1, 4096, 256), (256, 384), 3, "bias", {"R1a", "R1e"}),
    ],
    ids=["2d_r1a", "small_m_bank", "m1_17chunks_bank", "m1_17chunks_bias_bank", "small_m_swiglu_xchg", "tall_narrow"],
)
def test_regime(device, a_shape, b_shape, chunks, epilogue, expected):
    _grid_ok(device)
    geom, grid, blk = _plan(device, a_shape, b_shape, chunks, epilogue)
    if "R1b-bank" in expected and not geom.b_banks:
        pytest.skip("B is not bank-run streamable on this device")
    got = pd.regime(geom, grid, blk)
    assert got in expected, f"regime {got}, expected one of {expected} (grid {grid}, blocking {blk})"
    if epilogue == "swiglu" and got == "R1b-bank":
        assert geom.xchg, "a swiglu bank split runs the partner exchange"


def test_deep_k_walks_k_blocks(device):
    """256 K tiles: the K axis is walked in several K-blocks (never split across cores)."""
    _grid_ok(device)
    _, _, blk = _plan(device, (1, 64, 8192), (8192, 256), 1)
    assert blk.num_k_blocks > 1, blk


def _run(device, a_shape, b_shape, chunks, bias=False, swiglu=False, gelu=False):
    torch.manual_seed(7)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(b_shape[-2])
    tt_a = ttnn.from_torch(A, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tt_b = ttnn.from_torch(B, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    kwargs = dict(
        chunks=chunks,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        ),
    )
    y = A.to(torch.bfloat16).float() @ B.to(torch.bfloat16).float()
    if bias:
        row = torch.randn(1, b_shape[-1]) * 0.5
        kwargs["bias_tensor"] = ttnn.from_torch(row, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        y = y + row.to(torch.bfloat16).float().reshape(-1)
    if gelu:
        kwargs["fused_activation"] = (ttnn.UnaryOpType.GELU, False)
        y = torch.nn.functional.gelu(y)  # exact (erf)
    if swiglu:
        kwargs["fuse_swiglu"] = True
        *lead, n = y.shape
        t = y.reshape(*lead, n // (2 * TILE), 2, TILE)
        y = (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*lead, n // 2)
    outs = g1_minimal_matmul_split(tt_a, tt_b, **kwargs)
    for out, exp in zip(outs, torch.chunk(y, chunks, dim=-1)):
        check_output(
            out,
            exp.contiguous(),
            shape=list(exp.shape),
            dtype=ttnn.bfloat16,
            expected_layout=ttnn.TILE_LAYOUT,
            tolerance=TOLERANCES[(ttnn.bfloat16, True)],
        )


# (knobs forced off, shape, chunks, bias, swiglu, the regime the knobs leave)
FORCED = [
    (
        {"OPERAND_MCAST": False, "ACT_STREAM_MCAST": False, "R1_B_MCAST": False},
        (1, 512, 1024),
        (1024, 1536),
        3,
        True,
        False,
        {"R1"},
    ),
    ({"ACT_STREAM_BANK_LOCAL": False}, (1, 256, 1536), (1536, 3072), 3, False, False, {"R1b", "R1"}),
    ({"ACT_STREAM_BANK_LOCAL": False}, (1, 256, 1536), (1536, 3072), 3, False, True, {"R1b", "R1", "R1a"}),
    ({"OPERAND_MCAST": False}, (1, 1, 4096, 256), (256, 384), 3, True, False, {"R1e", "R1"}),
]


@pytest.mark.parametrize(
    "knobs, a_shape, b_shape, chunks, bias, swiglu, expected",
    FORCED,
    ids=["plain_r1_bias", "flat_r1b", "flat_swiglu_pairs", "tall_r1e_bias"],
)
def test_forced_regime(device, monkeypatch, knobs, a_shape, b_shape, chunks, bias, swiglu, expected):
    _grid_ok(device)
    for name, value in knobs.items():
        monkeypatch.setattr(pd, name, value)
    epilogue = "swiglu" if swiglu else ("bias" if bias else "none")
    geom, grid, blk = _plan(device, a_shape, b_shape, chunks, epilogue)
    assert pd.regime(geom, grid, blk) in expected
    _run(device, a_shape, b_shape, chunks, bias=bias, swiglu=swiglu)


# ---------------------------------------------------------------------------
# Refinement 1: the fused epilogue completion (exact GELU; bias with SwiGLU) on every regime / K-walk it rides.
# (knobs forced, shape, chunks, bias, activation, the regimes the plan may take)
# ---------------------------------------------------------------------------
_R1A = ((1, 512, 1024), (1024, 1536), 3)
_BANK = ((1, 256, 1536), (1536, 3072), 3)
_TALL = ((1, 1, 4096, 256), (256, 384), 3)
EPILOGUE_CASES = [
    pytest.param({}, *_R1A, False, "gelu", {"R1a"}, id="r1a_gelu"),
    pytest.param({}, *_R1A, True, "gelu", {"R1a"}, id="r1a_bias_gelu"),
    pytest.param({}, *_R1A, True, "swiglu", {"R1a", "R1b-bank"}, id="r1a_bias_swiglu"),
    pytest.param({}, *_BANK, False, "gelu", {"R1b-bank"}, id="bank_gelu"),
    pytest.param({}, *_BANK, True, "gelu", {"R1b-bank"}, id="bank_bias_gelu"),
    pytest.param({}, *_BANK, True, "swiglu", {"R1b-bank"}, id="bank_bias_swiglu_xchg"),
    pytest.param({}, (1, 1, 2048), (2048, 2176), 17, True, "gelu", {"R1b-bank"}, id="m1_17chunks_bias_gelu"),
    # swiglu pair units (no exchange): the bank-run gate / up halves, and the flat (gate, up) permutation
    pytest.param(
        {"BANK_LOCAL_SWIGLU_XCHG": False, "BANK_LOCAL_SWIGLU": True},
        *_BANK,
        True,
        "swiglu",
        {"R1b-bank"},
        id="bank_pairs_bias_swiglu",
    ),
    pytest.param({"ACT_STREAM_BANK_LOCAL": False}, *_BANK, True, "swiglu", {"R1b", "R1", "R1a"}, id="flat_bias_swiglu"),
    # R1e: B multicast (+ the bias row in its tail)
    pytest.param({"OPERAND_MCAST": False}, *_TALL, False, "gelu", {"R1e", "R1"}, id="tall_r1e_gelu"),
    pytest.param({"OPERAND_MCAST": False}, *_TALL, True, "gelu", {"R1e", "R1"}, id="tall_r1e_bias_gelu"),
    pytest.param({"OPERAND_MCAST": False}, *_TALL, True, "swiglu", {"R1e", "R1"}, id="tall_r1e_bias_swiglu"),
    # deep K, epilogue none: the raw K-walk's streamed identity copy applies the GELU (forced past its cost gate)
    pytest.param(
        {"NONE_RAW_WALK_MIN_RATIO": 0.0}, (1, 64, 8192), (8192, 256), 1, False, "gelu", None, id="deep_k_raw_walk_gelu"
    ),
    pytest.param({"NONE_RAW_WALK": False}, (1, 64, 8192), (8192, 256), 1, False, "gelu", None, id="deep_k_helper_gelu"),
]


@pytest.mark.parametrize("knobs, a_shape, b_shape, chunks, bias, activation, expected", EPILOGUE_CASES)
def test_epilogue_regime(device, monkeypatch, knobs, a_shape, b_shape, chunks, bias, activation, expected):
    _grid_ok(device)
    for name, value in knobs.items():
        monkeypatch.setattr(pd, name, value)
    epilogue = "swiglu" if activation == "swiglu" else ("bias" if bias else "none")
    geom, grid, blk = _plan(device, a_shape, b_shape, chunks, epilogue, bias=bias)
    if expected is not None:
        if "R1b-bank" in expected and not geom.b_banks:
            pytest.skip("B is not bank-run streamable on this device")
        assert pd.regime(geom, grid, blk) in expected, (grid, blk)
        if activation == "swiglu" and pd.regime(geom, grid, blk) == "R1b-bank":
            # the partner exchange (each partner biases its own columns), or the pair-unit bank runs when it is off
            assert geom.xchg == pd.BANK_LOCAL_SWIGLU_XCHG, geom
    if knobs.get("NONE_RAW_WALK_MIN_RATIO") == 0.0:
        assert blk.num_k_blocks > 1 and blk.sb_w >= blk.sb_h, blk  # the raw walk's expressible shape
    _run(device, a_shape, b_shape, chunks, bias=bias, swiglu=activation == "swiglu", gelu=activation == "gelu")
