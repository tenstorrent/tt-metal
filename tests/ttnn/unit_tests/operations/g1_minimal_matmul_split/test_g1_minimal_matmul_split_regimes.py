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


def _plan(device, a_shape, b_shape, chunks, epilogue="none", bias=None, a_dtype=ttnn.bfloat16, b_dtype=ttnn.bfloat16):
    a = ttnn.from_torch(torch.zeros(a_shape), dtype=a_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.zeros(b_shape), dtype=b_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    n_out = b_shape[-1] // (2 if epilogue == "swiglu" else 1)
    out_shape = ttnn.Shape(list(a_shape[:-1]) + [n_out // chunks])
    outs = [
        ttnn.allocate_tensor_on_device(out_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
        for _ in range(chunks)
    ]
    row = None
    if epilogue == "bias" or bias:
        row = ttnn.from_torch(torch.zeros(1, b_shape[-1]), dtype=b_dtype, layout=ttnn.TILE_LAYOUT, device=device)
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


def _ref_cast(x, dtype):
    """The host value a device tensor of `dtype` holds (fp32 stays fp32; bf16 / bfloat8_b references round to bf16)."""
    return x.float() if dtype == ttnn.float32 else x.to(torch.bfloat16).float()


def _run(
    device, a_shape, b_shape, chunks, bias=False, swiglu=False, gelu=False, a_dtype=ttnn.bfloat16, b_dtype=ttnn.bfloat16
):
    torch.manual_seed(7)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(b_shape[-2])
    tt_a = ttnn.from_torch(A, dtype=a_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    tt_b = ttnn.from_torch(B, dtype=b_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    kwargs = dict(
        chunks=chunks,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        ),
    )
    y = _ref_cast(A, a_dtype) @ _ref_cast(B, b_dtype)
    if bias:  # the bias in B's dtype (the golden cartesian's convention)
        row = torch.randn(1, b_shape[-1]) * 0.5
        kwargs["bias_tensor"] = ttnn.from_torch(row, dtype=b_dtype, layout=ttnn.TILE_LAYOUT, device=device)
        y = y + _ref_cast(row, b_dtype).reshape(-1)
    if gelu:
        kwargs["fused_activation"] = (ttnn.UnaryOpType.GELU, False)
        y = torch.nn.functional.gelu(y)  # exact (erf)
    if swiglu:
        kwargs["fuse_swiglu"] = True
        *lead, n = y.shape
        t = y.reshape(*lead, n // (2 * TILE), 2, TILE)
        y = (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*lead, n // 2)
    outs = g1_minimal_matmul_split(tt_a, tt_b, **kwargs)
    assert all(o.dtype == a_dtype for o in outs)
    for out, exp in zip(outs, torch.chunk(y, chunks, dim=-1)):
        check_output(
            out,
            exp.contiguous(),
            shape=list(exp.shape),
            dtype=a_dtype,
            expected_layout=ttnn.TILE_LAYOUT,
            tolerance=TOLERANCES[(a_dtype, True)],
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


# ---------------------------------------------------------------------------
# Refinement 2: fp32 weights and K not tile-aligned. tensor_k_tiles = ceil(K / 32); the padded K tile's A columns and
# B rows are zero (ttnn.from_torch), so it is multiplied as is on every K-walk. fp32 B: cb_weight_tiles in B's format.
# (knobs forced, shape, chunks, bias, activation, A dtype, B dtype, the regimes the plan may take, K-walk check)
# ---------------------------------------------------------------------------
_F32, _BF = ttnn.float32, ttnn.bfloat16
FORMAT_CASES = [
    # K not tile-aligned
    pytest.param({}, (3, 64, 100), (100, 640), 5, True, "none", _BF, _BF, None, "one_k_block", id="k100_one_k_block"),
    pytest.param({}, (1, 512, 1000), (1000, 1536), 3, True, "gelu", _BF, _BF, {"R1a"}, None, id="k1000_r1a_bias_gelu"),
    pytest.param({}, (1, 256, 1500), (1500, 3072), 3, False, "none", _BF, _BF, {"R1b-bank"}, None, id="k1500_bank"),
    pytest.param(
        {}, (1, 256, 1500), (1500, 3072), 3, True, "swiglu", _BF, _BF, {"R1b-bank"}, None, id="k1500_bank_bias_xchg"
    ),
    pytest.param(
        {}, (1, 1, 2040), (2040, 2176), 17, True, "none", _BF, _BF, {"R1b-bank"}, None, id="k2040_m1_17chunks"
    ),
    pytest.param(
        {"OPERAND_MCAST": False},
        (1, 1, 4096, 250),
        (250, 384),
        3,
        True,
        "none",
        _BF,
        _BF,
        {"R1e", "R1"},
        None,
        id="k250_tall_r1e_bias",
    ),
    pytest.param(
        {"NONE_RAW_WALK": False},
        (1, 64, 8180),
        (8180, 256),
        1,
        False,
        "none",
        _BF,
        _BF,
        None,
        "multi_k_block",
        id="k8180_deep_helper_walk",
    ),
    pytest.param(
        {"NONE_RAW_WALK_MIN_RATIO": 0.0},
        (1, 64, 8180),
        (8180, 256),
        1,
        False,
        "none",
        _BF,
        _BF,
        None,
        "multi_k_block",
        id="k8180_deep_raw_walk",
    ),
    # fp32 B (bf16 A, and fp32 A x fp32 B — the stock dtype test)
    # 4 KB B tiles double the weight bytes: the cost model may move this shape to the bank-run stream
    pytest.param(
        {}, (1, 512, 1024), (1024, 1536), 3, True, "none", _BF, _F32, {"R1a", "R1b-bank"}, None, id="fp32b_r1a_bias"
    ),
    pytest.param({}, (1, 512, 1024), (1024, 1536), 3, False, "gelu", _F32, _F32, {"R1a"}, None, id="fp32ab_r1a_gelu"),
    pytest.param({}, (1, 256, 1536), (1536, 3072), 3, False, "none", _BF, _F32, {"R1b-bank"}, None, id="fp32b_bank"),
    pytest.param(
        {}, (1, 256, 1536), (1536, 3072), 3, True, "swiglu", _BF, _F32, {"R1b-bank"}, None, id="fp32b_bank_bias_xchg"
    ),
    pytest.param(
        {}, (1, 1, 2048), (2048, 2176), 17, True, "none", _F32, _F32, {"R1b-bank"}, None, id="fp32ab_m1_17chunks_bias"
    ),
    pytest.param(
        {"OPERAND_MCAST": False},
        (1, 1, 4096, 256),
        (256, 384),
        3,
        True,
        "swiglu",
        _BF,
        _F32,
        {"R1e", "R1"},
        None,
        id="fp32b_tall_r1e_bias_swiglu",
    ),
    pytest.param(
        {"NONE_RAW_WALK_MIN_RATIO": 0.0},
        (1, 64, 8192),
        (8192, 256),
        1,
        False,
        "none",
        _BF,
        _F32,
        None,
        "multi_k_block",
        id="fp32b_deep_raw_walk",
    ),
    # both at once
    pytest.param(
        {},
        (1, 256, 1500),
        (1500, 3072),
        3,
        True,
        "gelu",
        _BF,
        _F32,
        {"R1b-bank"},
        None,
        id="fp32b_k1500_bank_bias_gelu",
    ),
]


@pytest.mark.parametrize(
    "knobs, a_shape, b_shape, chunks, bias, activation, a_dtype, b_dtype, expected, kwalk", FORMAT_CASES
)
def test_format_regime(
    device, monkeypatch, knobs, a_shape, b_shape, chunks, bias, activation, a_dtype, b_dtype, expected, kwalk
):
    _grid_ok(device)
    for name, value in knobs.items():
        monkeypatch.setattr(pd, name, value)
    epilogue = "swiglu" if activation == "swiglu" else ("bias" if bias else "none")
    geom, grid, blk = _plan(device, a_shape, b_shape, chunks, epilogue, bias=bias, a_dtype=a_dtype, b_dtype=b_dtype)
    assert geom.tensor_k_tiles == -(-a_shape[-1] // TILE)
    assert geom.b_tile_bytes == ttnn.tile_size(b_dtype)
    if expected is not None:
        if "R1b-bank" in expected and not geom.b_banks:
            pytest.skip("B is not bank-run streamable on this device")
        assert pd.regime(geom, grid, blk) in expected, (grid, blk)
    if kwalk == "one_k_block":
        assert blk.num_k_blocks == 1, blk
    elif kwalk == "multi_k_block":
        assert blk.num_k_blocks > 1, blk
    _run(
        device,
        a_shape,
        b_shape,
        chunks,
        bias=bias,
        swiglu=activation == "swiglu",
        gelu=activation == "gelu",
        a_dtype=a_dtype,
        b_dtype=b_dtype,
    )


# ---------------------------------------------------------------------------
# Refinement 3: the epilogue-none raw K-walk's column clip (CLIP_PADDED_COLUMNS) and K head ramp
# (NONE_RAW_WALK_RAMP). Forced (grid, block) shapes on a 2 x 2 split (M = 8 tiles, K = 16 tiles in 4 K-blocks) whose
# N-blocks overhang their region: 1 x tail subblocks of every width, a block with zero valid columns (a ragged edge
# region), three N-blocks per region, a multi-row subblock (computes its straddling subblock whole), plain R1.
# (tensor_n_tiles, core_n_tiles, block_n_tiles, sb_h, sb_w, operand_mcast)
# ---------------------------------------------------------------------------
CLIP_CASES = [
    pytest.param(58, 29, 15, 1, 3, True, id="tail2_29in15"),  # the PERF FOCUS shape's 15 + 14 split
    pytest.param(42, 29, 16, 1, 4, True, id="tail1_zero_cols"),  # 16 + 13 / 13 + 0
    pytest.param(54, 27, 16, 1, 4, True, id="tail3"),  # 16 + 11
    pytest.param(58, 29, 12, 1, 4, True, id="three_nblocks"),  # 12 + 12 + 5
    pytest.param(58, 29, 16, 2, 2, True, id="multirow_subblock"),  # 16 + 13: the 2 x 2 straddler runs whole
    pytest.param(50, 29, 16, 1, 4, False, id="plain_r1"),  # per-core block counts (16 + 13 / 16 + 5)
]


@pytest.mark.parametrize("ramp", [True, False], ids=["ramp", "no_ramp"])
@pytest.mark.parametrize("tensor_n, core_n, block_n, sb_h, sb_w, operand_mcast", CLIP_CASES)
def test_column_clip(device, monkeypatch, tensor_n, core_n, block_n, sb_h, sb_w, operand_mcast, ramp):
    _grid_ok(device)
    monkeypatch.setattr(pd, "NONE_RAW_WALK_MIN_RATIO", 0.0)  # the raw walk on this small (stream-bound) shape
    monkeypatch.setattr(pd, "NONE_RAW_WALK_RAMP", ramp)
    monkeypatch.setattr(pd, "OPERAND_MCAST", operand_mcast)
    bk, nkb = 4, 4

    def choose_split(geom, gx, gy, budget):
        grid = pd.GridChoice(2, 2, 4, core_n, 1, "rect")
        return grid, pd.Blocking(4, block_n, bk, nkb, bk, sb_h, sb_w, "none")

    monkeypatch.setattr(pd, "choose_split", choose_split)
    a_shape, b_shape = (1, 8 * TILE, nkb * bk * TILE), (nkb * bk * TILE, tensor_n * TILE)
    geom, grid, blk = _plan(device, a_shape, b_shape, 1)
    assert pd.none_raw_walk(geom, grid, blk)
    assert pd.regime(geom, grid, blk) == ("R1a" if operand_mcast else "R1"), (grid, blk)
    _run(device, a_shape, b_shape, 1)
    # gelu rides the raw walk's streamed copy on the same clipped blocks
    _run(device, a_shape, b_shape, 1, gelu=True)


# Refinement 4: the bank-local "row" placement measures distance EAST (NoC0 delivers a bank's responses east along its
# endpoint's row first), so on a row homing two banks no core of the eastern bank sits west of its home -- its
# responses would wrap round the row through the western bank's first links (prompt-stream QKV: bank 0 was the slow
# bank, 291.7 -> 256.2 us). Host-only: the Blackhole p300c NoC0 homes of the eight banks, an 11 x 10 grid.
_BH_HOMES = ((0, 9), (0, 0), (0, 7), (0, 3), (7, 9), (7, 1), (7, 6), (7, 4))


@pytest.mark.parametrize("tensor_n", [288, 1632, 96])
@pytest.mark.parametrize("swiglu_xchg", [False, True])
def test_bank_row_split_east(monkeypatch, tensor_n, swiglu_xchg):
    monkeypatch.setattr(pd, "BANK_LOCAL_PLACEMENT", "row")
    monkeypatch.setattr(pd, "BANK_LOCAL_ROW_METRIC", "east")

    class _Geom:
        swiglu = swiglu_xchg
        xchg = swiglu_xchg
        b_banks = 8
        tensor_n_tiles = tensor_n
        bank_home = _BH_HOMES

    gx, rows = 11, 10
    layout = pd.bank_layout(_Geom, gx, rows)
    assert layout is not None
    _, _, sizes = pd.bank_classes(_Geom)
    for u, size in enumerate(sizes):  # every unit owned exactly once
        assert sum(w for (uu, _, w) in layout.values() if uu == u and w) == size
    # the shared home row (banks 0 and 4, row 9): bank 0 owns x < 7, bank 4 x >= 7 (its home)
    for x in range(gx):
        u, _, w = layout[(x, 9)]
        if w:
            assert u == (0 if x < 7 else 4), (x, u)


# Refinement 5: the folded R1a split (FOLD_SPLIT). (logical grid, region, placement, shape, chunks) forced through
# choose_split with the op's own blocking; every irregular-line mode (FOLD_EXTRA_CELL), with and without epilogues.
FOLD_CASES = [
    # fold_t: 12 M-bands (one in the spare row below an 11 x 9 rect_t), 9 N-bands; 2 x 2 tiles per core
    ((12, 9, 2, 2, "fold_t"), (1, 768, 1024), (1024, 576), 3),
    # fold: 12 N-bands (one in the spare row below a 9 x 11 rect), 9 M-bands
    ((9, 12, 2, 2, "fold"), (1, 576, 1024), (1024, 768), 3),
]


def _fold_grid_ok(device):
    g = device.compute_with_storage_grid_size()
    if (g.x, g.y) != (11, 10):
        pytest.skip(f"the fold cases are laid out for the 11 x 10 grid, got {g.x} x {g.y}")


def test_fold_lines_cover_the_grid(device):
    """Host-only: every core of a fold sits on exactly one act line and one weight line of the right length, each line
    injects from one of its own cores, and every channel object's lines are its receiver order's consecutive groups."""
    _fold_grid_ok(device)
    gx = device.compute_with_storage_grid_size().x
    for mode in ("receive", "inject", "self_read"):
        for (gm, gn, cm, cn, placement), *_ in FOLD_CASES:
            grid = pd.GridChoice(gm, gn, cm, cn, 1, placement)
            pd_mode, pd.FOLD_EXTRA_CELL = pd.FOLD_EXTRA_CELL, mode
            try:
                act, weight, member = pd.fold_line_objects(grid, gx, *pd.injector_offsets(grid))
            finally:
                pd.FOLD_EXTRA_CELL = pd_mode
            cores = {pd.fold_core(placement, gx, gm, gn, i, j) for i in range(gm) for j in range(gn)}
            assert len(cores) == gm * gn and set(member) == cores
            for objs in (act, weight):
                seen = [c for _, lines, _ in objs for line in lines for c in line]
                assert sorted(seen) == sorted(cores)  # each core on one line of the channel
                for order, lines, injectors in objs:
                    assert all(inj in line for line, inj in zip(lines, injectors))
                    assert pd._line_object(lines) is not None
            for c in cores:  # the role flags match the injector lists
                a_sends = any(c in inj for _, _, inj in act)
                b_sends = any(c in inj for _, _, inj in weight)
                assert member[c][:2] == (int(a_sends), int(b_sends))


@pytest.mark.parametrize("mode", ["inject", "receive", "self_read"])
@pytest.mark.parametrize("bias, swiglu", [(False, False), (True, False), (False, True)], ids=["none", "bias", "swiglu"])
@pytest.mark.parametrize("spec, a_shape, b_shape, chunks", FOLD_CASES, ids=["fold_t", "fold"])
def test_fold_split(device, monkeypatch, spec, a_shape, b_shape, chunks, bias, swiglu, mode):
    _fold_grid_ok(device)
    gm, gn, cm, cn, placement = spec
    monkeypatch.setattr(pd, "FOLD_EXTRA_CELL", mode)

    def choose_split(geom, gx, gy, budget):
        grid = pd.GridChoice(gm, gn, cm, cn, 1, placement)
        return grid, pd.choose_blocking(geom, grid, budget)

    monkeypatch.setattr(pd, "choose_split", choose_split)
    geom, grid, blk = _plan(device, a_shape, b_shape, chunks, "swiglu" if swiglu else "none")
    assert pd.regime(geom, grid, blk) == "R1a" and grid.placement == placement
    _run(device, a_shape, b_shape, chunks, bias=bias, swiglu=swiglu)


def test_fold_chosen_for_single_block_qkv(device):
    """The flagged single-block QKV (72 x 288 tiles) takes the 12 x 9 fold: 6 x 32 = 192 tiles per core on 108 cores
    (every rectangle split needs >= 7 x 29 = 203)."""
    _fold_grid_ok(device)
    geom, grid, blk = _plan(device, (1, 2304, 6144), (6144, 9216), 3)
    assert (grid.placement, grid.grid_m, grid.grid_n, grid.core_m_tiles, grid.core_n_tiles) == ("fold_t", 12, 9, 6, 32)
