# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Regime-pinned tests (op_design.md, Work Distribution): each case asserts the plan's regime (and the S5 residual
prefetch depth where it matters), then checks the numerics of the fused op on that plan. Shapes are model-sized so
every data-movement path of the epilogue runs: the residual streamed after the walk while the reader serves its
tail-write share (residual_rows < block_m), the broadcast gate row riding R1e's B tail, R1b-bank's strided column map,
R1g's B-resident M-block walk. Plans hold on grids >= 8 x 8 (they are asserted only for the regime, not the split)."""

import math

import pytest
import torch
import ttnn

from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import gen_dit_minimal_matmul_addcmul_fused
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)
from eval.golden_tests.gen_dit_minimal_matmul_addcmul_fused.helpers import quantize, tolerance_for
from eval.metrics import check_output

# name: (A, B, gate, bias?, weight dtype, fidelity, expected regime tags, residual_rows check)
CASES = {
    "r1a_multi_kblock_rows_lt_block": (
        (4096, 4096),
        (4096, 4096),
        (1, 4096),
        True,
        ttnn.bfloat16,
        ttnn.MathFidelity.LoFi,
        {"R1a"},
        "lt_block",
    ),
    "r1a_full_gate_deep_k": (
        (1024, 8192),
        (8192, 1536),
        (1024, 1536),
        False,
        ttnn.bfloat8_b,
        ttnn.MathFidelity.HiFi2,
        {"R1a"},
        None,
    ),
    "r1b_bank_prompt": (
        (256, 3072),
        (3072, 3072),
        (1, 3072),
        True,
        ttnn.bfloat16,
        ttnn.MathFidelity.HiFi2,
        {"R1b", "bank"},
        None,
    ),
    "r1b_bank_full_gate": (
        (256, 3072),
        (3072, 3072),
        (256, 3072),
        False,
        ttnn.bfloat16,
        ttnn.MathFidelity.HiFi2,
        {"R1b", "bank"},
        None,
    ),
    "r1e_tall_bias_gate_tail": (
        (32768, 256),
        (256, 64),
        (1, 64),
        True,
        ttnn.bfloat16,
        ttnn.MathFidelity.HiFi2,
        {"R1e"},
        None,
    ),
    "r1e_tall_full_gate": (
        (32768, 256),
        (256, 64),
        (32768, 64),
        False,
        ttnn.bfloat16,
        ttnn.MathFidelity.HiFi2,
        {"R1e"},
        None,
    ),
    "r1g_output_heavy": (
        (4096, 1536),
        (1536, 5120),
        (1, 5120),
        True,
        ttnn.bfloat4_b,
        ttnn.MathFidelity.LoFi,
        {"R1g"},
        None,
    ),
    "r1a_split_lines": (
        (512, 4096),
        (4096, 1024),
        (1, 1024),
        True,
        ttnn.bfloat16,
        ttnn.MathFidelity.HiFi2,
        {"split"},
        None,
    ),
}


def _tags(geom, grid, blk):
    mode = pd.operand_mode(geom, grid, blk)
    return {
        n
        for n, f in (
            ("R1a", mode == 1),
            ("R1b", mode == 2),
            ("split", pd.r1a_split(geom, grid, blk)),
            ("R1e", pd.r1_b_mcast(geom, grid, blk)),
            ("R1g", blk.r1g),
            ("bank", grid.placement == "bank"),
        )
        if f
    }


@pytest.mark.parametrize("case", list(CASES), ids=list(CASES))
def test_regime(device, case):
    _run_regime(device, case)


# Refinement 1: the gate in every dtype on the regime paths that carry it differently -- the R1e B-tail row (bias then
# gate, raw bytes, the two in different dtypes and the bfp tiles not a multiple of B's), the bank-local column map,
# R1g, the R1a split lines, the multi-K-block walk. A float32 gate (fp32 DEST) takes the fp32-to-DEST path: the
# broadcast row materialized by the reader, the full gate's CB unpacked straight to DEST.
FP32, BFP8, BFP4 = ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b
GATE_CASES = [
    ("r1e_tall_bias_gate_tail", FP32, None),
    ("r1e_tall_bias_gate_tail", BFP8, None),
    ("r1e_tall_bias_gate_tail", BFP4, None),
    ("r1e_tall_bias_gate_tail", FP32, BFP8),  # bias / B in bfp8 (1088 B tiles), the gate in fp32 after it
    ("r1e_tall_bias_gate_tail", BFP4, BFP8),
    ("r1e_tall_full_gate", FP32, None),
    ("r1b_bank_prompt", FP32, None),
    ("r1b_bank_full_gate", BFP8, None),
    ("r1g_output_heavy", FP32, None),
    ("r1a_split_lines", BFP4, None),
    ("r1a_full_gate_deep_k", FP32, None),
    ("r1a_multi_kblock_rows_lt_block", FP32, None),
]


@pytest.mark.parametrize(
    "case,gate_dtype,wdt",
    GATE_CASES,
    ids=[f"{c}-gate_{str(g).split('.')[-1]}" + (f"-w_{str(w).split('.')[-1]}" if w else "") for c, g, w in GATE_CASES],
)
def test_regime_gate_dtype(device, case, gate_dtype, wdt):
    _run_regime(device, case, gate_dtype=gate_dtype, wdt_override=wdt)


# Refinement 2: the residual and / or the gate sharded in L1 (addcmul_memory = sharded) on every regime path. The op
# picks its split independently of the caller's shard grid, so each core's residual / gate tiles are gathered from the
# owning cores through the TensorAccessor page map (trow * n_tiles + col) -- under R1b-bank's strided column map and
# bank_perm slot order, R1e's B-tail gate row, R1g's M-block walk, the R1a split lines and the multi-K-block walk.
SHARD_CASES = [
    # case, residual strategy, gate strategy (None: DRAM interleaved)
    ("r1a_multi_kblock_rows_lt_block", "block", "width"),
    ("r1a_full_gate_deep_k", "height", "block"),
    ("r1a_split_lines", "width", None),
    ("r1b_bank_prompt", "block", "width"),
    ("r1b_bank_full_gate", "width", "height"),
    ("r1e_tall_bias_gate_tail", "height", "width"),
    ("r1e_tall_full_gate", "block", "height"),
    ("r1g_output_heavy", "height", "width"),
]


def _shard_mc(shape, strategy, grid):
    """L1 sharded config over `shape`'s tiles on up to the device grid (whole tiles per shard, as many cores as divide
    the tiles), so model-sized residuals fit."""
    rows, cols = shape[-2] if len(shape) > 1 else 1, shape[-1]
    rows = -(-rows // 32) * 32
    tr, tc = rows // 32, cols // 32
    ml = {"height": ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "width": ttnn.TensorMemoryLayout.WIDTH_SHARDED}
    if strategy == "block":
        gy = next(d for d in range(min(grid.y, tr), 0, -1) if tr % d == 0)
        gx = next(d for d in range(min(grid.x, tc), 0, -1) if tc % d == 0)
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
        spec = ttnn.ShardSpec(cores, [rows // gy, cols // gx], ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)
    units = tr if strategy == "height" else tc
    n = next(d for d in range(min(grid.x * grid.y, units), 0, -1) if units % d == 0)
    cores = ttnn.num_cores_to_corerangeset(n, grid, True)
    shard = [rows // n, cols] if strategy == "height" else [rows, cols // n]
    return ttnn.MemoryConfig(
        ml[strategy], ttnn.BufferType.L1, ttnn.ShardSpec(cores, shard, ttnn.ShardOrientation.ROW_MAJOR)
    )


@pytest.mark.parametrize(
    "case,r_strategy,g_strategy",
    SHARD_CASES,
    ids=[f"{c}-r_{r}-g_{g}" for c, r, g in SHARD_CASES],
)
def test_regime_sharded_addcmul(device, monkeypatch, case, r_strategy, g_strategy):
    if case == "r1a_multi_kblock_rows_lt_block":
        # Keep this case's streamed residual tail (rows < block_m) gathering from the shards: Perf 1's chunked line
        # staging would hold the whole sharded residual here (test_regime_line_chunks covers that plan).
        monkeypatch.setattr(pd, "LINE_CHUNKS", 1)
    _run_regime(device, case, r_shard=r_strategy, g_shard=g_strategy)


# Refinement 4: the walk-fill and tail knobs, at their defaults off (the pre-Refinement-4 programs) and at their parked
# settings on (correct, not yet winning: TAIL_BANK_ROUTE, RESIDUAL_PREFETCH_SPREAD; Perf 1 removed EPILOGUE_TWO_SLOT
# with the eltwise-chain epilogue it parked), on the R1a
# split lines (the line stagger and the prefetch schedule), the fixed-line full-gate walk and a multi-K-block walk
# whose residual partly trails it.
KNOB_CASES = [
    ("r1a_split_lines", {"RESIDUAL_PREFETCH_FROM": 0, "R1A_LINE_STAGGER": False}),
    ("r1a_split_lines", {"TAIL_BANK_ROUTE": True}),
    ("r1a_full_gate_deep_k", {"TAIL_BANK_ROUTE": True}),
    ("r1a_multi_kblock_rows_lt_block", {"RESIDUAL_PREFETCH_SPREAD": False}),
]


@pytest.mark.parametrize(
    "case,knobs", KNOB_CASES, ids=[f"{c}-{'-'.join(f'{k}={v}' for k, v in kn.items())}" for c, kn in KNOB_CASES]
)
def test_regime_r4_knobs(device, monkeypatch, case, knobs):
    for name, value in knobs.items():
        assert hasattr(pd, name), name
        monkeypatch.setattr(pd, name, value)
    _run_regime(device, case)


# Refinement 5: the B line's staging aliased into cb_output_tiles (STAGE_IN_OUTPUT_CB, on) with the spread residual
# prefetch (on), against the pre-Refinement-5 program (both off); and the parked trailing-stream knobs (rows in flight,
# eager tail serving, the row-gradient tail split), on the one-block split-lines walk, the small split-lines case and
# the fixed-line full-gate walk (the full gate's pending rows in lockstep with the residual's).
R5_KNOB_CASES = [
    ("r1a_multi_kblock_rows_lt_block", {"STAGE_IN_OUTPUT_CB": False, "RESIDUAL_PREFETCH_SPREAD": False}),
    (
        "r1a_multi_kblock_rows_lt_block",
        {"RESIDUAL_STREAM_INFLIGHT": 3, "RESIDUAL_STREAM_EAGER_SERVE": True, "TAIL_ROW_NC_PCT": (0, 60)},
    ),
    ("r1a_split_lines", {"RESIDUAL_STREAM_INFLIGHT": 4, "TAIL_ROW_NC_PCT": (10, 50)}),
    ("r1a_full_gate_deep_k", {"RESIDUAL_STREAM_INFLIGHT": 2, "RESIDUAL_STREAM_EAGER_SERVE": True}),
]


@pytest.mark.parametrize(
    "case,knobs",
    R5_KNOB_CASES,
    ids=[f"{c}-{'-'.join(f'{k}={v}' for k, v in kn.items())}" for c, kn in R5_KNOB_CASES],
)
def test_regime_r5_knobs(device, monkeypatch, case, knobs):
    for name, value in knobs.items():
        assert hasattr(pd, name), name
        monkeypatch.setattr(pd, name, value)
    _run_regime(device, case)


def test_regime_stage_in_output(device):
    """The 4096^3 one-block split-lines walk stages B in cb_output_tiles (sized to hold it), and the L1 that frees buys
    residual rows over the separate-staging plan."""
    geom, g, blk = _run_regime(device, "r1a_multi_kblock_rows_lt_block")
    assert blk.line_staging and pd.stage_in_output(g, blk), f"alias off: grid {g.grid_m}x{g.grid_n}, blk {blk}"
    stage = pd.b_stage_tiles(blk) * geom.b_tile_bytes
    assert pd.output_cb_pages(geom, g, blk) * geom.o_tile_bytes >= stage
    assert pd.staging_bytes(geom, blk, g) < pd.staging_bytes(geom, blk)


@pytest.mark.parametrize(
    "line_chunks,r_shard,g_shard",
    [(None, None, None), (1, None, None), (None, "block", "width")],
    ids=["solved", "one_chunk", "solved_sharded_residual"],
)
def test_regime_line_chunks(device, monkeypatch, line_chunks, r_shard, g_shard):
    """Perf 1: the 4096^3 one-block split-lines walk (residual not whole in L1) takes chunked line staging -- each turn
    multicast in LINE_CHUNKS chunks through a half-size staging slot -- because it buys residual rows; LINE_CHUNKS = 1
    runs the one-K-block staging on the same regime. With the residual block-sharded the chunked plan holds the whole
    residual (rows == block_m). All correct."""
    if line_chunks is not None:
        monkeypatch.setattr(pd, "LINE_CHUNKS", line_chunks)
    geom, g, blk = _run_regime(
        device, "r1a_multi_kblock_rows_lt_block", r_shard=r_shard, g_shard=g_shard, check_rows=r_shard is None
    )
    if line_chunks is None:
        assert blk.line_chunks == pd.LINE_CHUNKS > 1, f"chunking off: blk {blk}"
        assert pd.a_stage_tiles(blk) < blk.act_kblock_tiles and pd.b_stage_tiles(blk) < blk.weight_kblock_tiles
    else:
        assert blk.line_chunks == 1


def _run_regime(device, case, gate_dtype=ttnn.bfloat16, wdt_override=None, r_shard=None, g_shard=None, check_rows=True):
    a_shape, b_shape, g_shape, has_bias, wdt, fid, want, rows_check = CASES[case]
    wdt = wdt_override or wdt
    grid = device.compute_with_storage_grid_size()
    if grid.x < 8 or grid.y < 8:
        pytest.skip("regime plans are pinned for grids >= 8 x 8")
    torch.manual_seed(7)
    k, n = b_shape
    A = torch.randn(a_shape)
    W = torch.randn(b_shape) / math.sqrt(k)
    R = torch.randn(a_shape[0], n)
    G = torch.randn(g_shape) * 0.5 + 1.0
    Z = torch.randn(1, n) * 0.5 if has_bias else None
    scalar = -0.75
    to = lambda t, dt, mc=None: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    r_mc = _shard_mc(list(R.shape), r_shard, grid) if r_shard else None
    g_mc = _shard_mc(list(G.shape), g_shard, grid) if g_shard else None
    tA, tB, tR, tG = to(A, ttnn.bfloat16), to(W, wdt), to(R, wdt, r_mc), to(G, gate_dtype, g_mc)
    tZ = to(Z, wdt) if has_bias else None
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)

    # The plan this call runs (the output stands in by A's shape / dtype: same tile bytes and placement).
    out_probe = ttnn.allocate_tensor_on_device(
        ttnn.Shape([a_shape[0], n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    geom, g, blk, _ = pd.plan(tA, tB, out_probe, True, device, tR, tG, tZ, fid)
    ttnn.deallocate(out_probe)
    tags = _tags(geom, g, blk)
    assert want <= tags, f"{case}: plan {tags} (grid {g.grid_m}x{g.grid_n} {g.placement}, blk {blk}) misses {want}"
    if rows_check == "lt_block" and check_rows:
        assert blk.rows_resident < blk.block_m_tiles, f"{case}: residual_rows {blk.rows_resident} >= block_m"

    out = gen_dit_minimal_matmul_addcmul_fused(tA, tB, scalar, tR, tG, tZ, compute_kernel_config=cfg)
    Wq, Rq = quantize(W, wdt).float(), quantize(R, wdt).float()
    y = quantize(A, ttnn.bfloat16).float() @ Wq
    if has_bias:
        y = y + quantize(Z, wdt).float()
    g_ref = quantize(G, gate_dtype).float()
    expected = Rq + scalar * y * (g_ref.reshape(n) if g_shape[0] == 1 else g_ref)
    check_output(
        out,
        expected,
        shape=[a_shape[0], n],
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance_for(ttnn.bfloat16, True, {"math_fidelity": fid}),
    )
    return geom, g, blk
