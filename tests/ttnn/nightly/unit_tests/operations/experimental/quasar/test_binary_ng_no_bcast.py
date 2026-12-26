# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Sweep for the generalized Metal 2.0 / DataflowBuffer (DFB) no-broadcast slice of the experimental
quasar binary ops. matches_metal_v2_slice routes the whole no-broadcast tensor-tensor TILE slice to the
DFB factory (binary_ng_metal_v2_factory.cpp) — FPU and SFPU, interleaved and sharded, every dtype but
int32 with matching a and b dtypes, full lhs/rhs/post activations. On Quasar the native factory runs every case,
and a case its gate refuses raises; TTNN_QSR_NATIVE=0 runs the deprecated Metal 2.0 factory instead.

This sweep exercises the capabilities the ResNet residual-add canary (test_binary_ng_resnet_add.py)
does not: the interleaved/DRAM path (TensorAccessor NoC reads + split_work_to_cores placement +
non-borrowed rings), the generalized FPU compute beyond ADD (subtract/multiply), fp32 (fp32 dest
accumulation + unpack-to-dest), the lhs-activation post DFB self-loop, and the SFPU compute kernel.

The DFB path is arch-portable (CB-backed on Wormhole, overlay-backed on Quasar), so the same test
runs on real Wormhole and the Quasar simulator. Shapes/grids fit both Wormhole (8x8) and the Quasar
simulator (8x4).

Run on Wormhole:
    pytest tests/ttnn/nightly/unit_tests/operations/experimental/quasar/test_binary_ng_no_bcast.py

Run on the Quasar simulator (the full bf16 FPU/SFPU matrix incl. lhs/rhs activations runs, plus fp32
add/sub/mul/div — fp32 add/sub now route the ported SFPU primitives, see _run):
    TT_METAL_SIMULATOR=<path>/libttsim.so TT_SIMULATOR_LOCALHOST=1 TT_METAL_SLOW_DISPATCH_MODE=1 \
        pytest tests/ttnn/nightly/unit_tests/operations/experimental/quasar/test_binary_ng_no_bcast.py
"""

import itertools
import time

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.binary_ng_quasar_test_utils import (
    _DIVIDE_NOT_NAN,
    _OPS,
    _SPECIAL,
    _assert_nd_only,
    _fpu_add_bf16,
    _matches_none,
    _run,
    _run_special,
    _run_mixed,
    _height_sharded_config,
    _block_sharded_config,
    _nd_sharded_config,
    _width_sharded_config,
)
from tests.ttnn.unit_tests.operations.eltwise.test_binary_sub_device_grid import _sub_device_delay_program
from tt_py_test_utils_common.utility_functions import is_quasar, skip_for_slow_dispatch

# Every test in this module takes the function-scoped `device` fixture without
# parametrizing device_params, so the device is opened once per module rather than
# once per test.
pytestmark = pytest.mark.use_module_device

# Interleaved tensor: 32x40 tiles (1280 tiles) so split_work_to_cores spreads many tiles per core on
# both an 8x8 (Wormhole) and an 8x4 (Quasar sim) worker grid -- ~20 tiles/core on 8x8, ~40/core on 8x4,
# so the compute kernel's per-tile loop runs many iterations. No operand is sharded here, so the size is
# bounded only by DRAM (the tensors stream through per-core DFB rings, never fully L1-resident).
_INTERLEAVED_SHAPE = (32 * 32, 40 * 32)

# Sharded configs: a 4-tall height-shard column and a 2x2 block grid, both fit 8x4. Each shard is a
# 4x4-tile square ([128, 128] = 16 tiles), so every core processes 16 tiles (16 compute-loop iterations).
# Each *_SHAPE is exactly shard x grid.
_HEIGHT_GRID = ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))})
_HEIGHT_SHARD = [4 * 32, 4 * 32]  # 16 tiles/core
_HEIGHT_SHAPE = (4 * 4 * 32, 4 * 32)  # 4 cores tall x [128,128] = [512, 128]
_BLOCK_GRID = ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (1, 1))})  # 2x2 grid
_BLOCK_SHARD = [4 * 32, 4 * 32]  # 16 tiles/core
_BLOCK_SHAPE = (2 * 4 * 32, 2 * 4 * 32)  # 2x2 cores x [128,128] = [256, 256]

# Mixed-layout tests with a SHARDED output: every operand (a, b, out) may independently be interleaved
# (DRAM) or L1-sharded, so all layouts must describe the SAME tensor shape. Use a 16x16-tile square (256
# tiles); each sharded layout below tiles it across cores that fit the Quasar 8x4 grid. The op runs on
# the sharded OUTPUT's grid, so compute tiles/core = 256 / (output shard grid) >= 16 for every case here
# (e.g. height/width output = 64 tiles/core on 4 cores; block output = 16 tiles/core on a 16-core grid).
# Mixed cases whose OUTPUT is INTERLEAVED do NOT use this shape -- they run on the full worker grid via
# split_work_to_cores, so 256 tiles would be only ~4/core; they use _BIG_SHAPE below instead.
# Height-sharded: 16 tile-rows down a 4-tall column => [128, 512] shard = 64 tiles/core.
_MIXED_HEIGHT = _height_sharded_config([4 * 32, 16 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}))
# Block-sharded: 16x16 tiles on a 4x4 grid => [128, 128] shard = 16 tiles/core (x<=3, y<=3 fit 8x4).
_MIXED_BLOCK = _block_sharded_config([4 * 32, 4 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 3))}))
# Width-sharded: 16 tile-columns across a 4-wide row (full height) => [512, 128] shard = 64 tiles/core.
_MIXED_WIDTH = _width_sharded_config([16 * 32, 4 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 0))}))
# A second height-sharded spec on a DIFFERENT grid (column x=1, not x=0) for the grid-mismatch case:
# same shape and 64 tiles/core, but the grid differs from _MIXED_HEIGHT so an input on it is NoC-read,
# not borrowed.
_MIXED_HEIGHT_ALT = _height_sharded_config([4 * 32, 16 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((1, 0), (1, 3))}))
# Width shards on _MIXED_HEIGHT's grid: the same cores, a different shard spec. Borrowing in place would
# map core i's input rows onto output columns it does not hold.
_MIXED_WIDTH_ON_HEIGHT_GRID = _width_sharded_config(
    [16 * 32, 4 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))})
)
# Height and block shards with ONE shard spec on a 2x2 grid: the height layout puts its two [256, 512]
# shards on (0,0) and (1,0), the block layout, one shard column wide, on (0,0) and (0,1). Only the full
# memory config tells them apart, so borrowing in place would move the second shard to another core.
_SAME_SPEC_GRID = ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (1, 1))})
_SAME_SPEC_HEIGHT = _height_sharded_config([8 * 32, 16 * 32], _SAME_SPEC_GRID)
_SAME_SPEC_BLOCK = _block_sharded_config([8 * 32, 16 * 32], _SAME_SPEC_GRID)
# Height shards on that grid in row-major and in column-major core order: shard 1 sits on (1,0) in one
# and on (0,1) in the other. Built from a ShardSpec, because create_sharded_memory_config transposes the
# shard shape for column-major.
_ORIENT_ROW = _height_sharded_config([4 * 32, 16 * 32], _SAME_SPEC_GRID)
_ORIENT_COL = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(_SAME_SPEC_GRID, [4 * 32, 16 * 32], ttnn.ShardOrientation.COL_MAJOR),
)
_I = ttnn.DRAM_MEMORY_CONFIG
# L1-interleaved (vs DRAM-interleaved _I). is_native_L1_sharding can hold with an L1-interleaved input
# (a single L1-sharded operand satisfies it), but an interleaved operand has no shard spec to borrow, so
# such a mix must take the all-NoC path -- never borrow.
_IL1 = ttnn.L1_MEMORY_CONFIG

# --- Generality matrix: all three operands sharded with DIFFERENT strategies, and/or each operand on a
# DISTINCT core grid. All describe the same _MIXED_SHAPE (16x16 tiles); all grids fit the Quasar 8x4
# worker grid. The factory borrows only when all three operands are L1-sharded with ONE memory config (the
# is_native case); three different strategies (or grids) are not native, so NOTHING is borrowed -- every
# operand, output included, is read/written via its sharding-aware TensorAccessor. This exercises the
# all-NoC path across strategy AND grid boundaries, which the H/B same-strategy matrix above never does.
#
# Each strategy on its canonical grid (x=0 column / y=0 row / 4x4 block) -- used where the strategies
# differ but the grids may coincide:
_GEN_HEIGHT = _MIXED_HEIGHT  # Height: [128,512] shard down column x=0 (64 tiles/core).
_GEN_WIDTH = _MIXED_WIDTH  # Width: [512,128] shard across row y=0 (64 tiles/core).
_GEN_BLOCK = _MIXED_BLOCK  # Block: [128,128] shard on the 4x4 grid (16 tiles/core).

# Three operands each on a DISTINCT, non-overlapping CoreRangeSet (and distinct strategies):
#   a = Height down column x=0 ([128,512] shard, 64 tiles/core); b = Width across row y=1 ([512,128]
#   shard, 64 tiles/core); out = Block on the 2x2 grid at (2,2)-(3,3) ([256,256] shard, 64 tiles/core).
#   No grid matches the output's, so every operand (output included) is NoC-read/written.
_GRID_A_HEIGHT = _MIXED_HEIGHT  # column x=0, rows 0..3
_GRID_B_WIDTH = _width_sharded_config([16 * 32, 4 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 1), (3, 1))}))  # row y=1
_GRID_C_BLOCK = _block_sharded_config(
    [8 * 32, 8 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((2, 2), (3, 3))})
)  # 2x2 @(2,2)

# --- Big-shape configs for INTERLEAVED-OUTPUT mixed/generality cases -----------------------------------
# These cases run on the FULL worker grid (split_work_to_cores), not a small output shard grid, so they
# need a large total tile count to reach >=16 compute tiles/core. The output is interleaved (streamed
# through per-core DFB rings), so only the sharded INPUT operands occupy L1.
#
# A height/width shard can only spread across its column/row, which is at most 4 cores on the Quasar 8x4
# grid, so a T-tile height/width input is always T/4 tiles/core there -- it cannot be spread thinner. The
# Quasar L1 bank is ~1.19 MB and its bank-allocator budgets L1 per bank across the whole grid, so two
# sharded inputs draw from the SAME per-bank budget even when their core grids are disjoint. Two 320-tile
# (640 KB) shards therefore do not co-reside. So:
#   * Cases with ONE sharded input use _BIG_SHAPE (1280 tiles): 320 tiles/core for the lone shard fits
#     alone, and the full-grid compute is ~20/core on 8x8 Wormhole, ~40/core on 8x4 Quasar.
#   * Cases with TWO sharded inputs use _BIG_SHAPE_2SHARD (1024 tiles): each input is 256 tiles/core
#     (512 KB), so both co-reside in one ~1.19 MB bank (~1.0 MB total, leaving room for the streamed
#     output ring). Full-grid compute is 16/core on 8x8 Wormhole, 32/core on 8x4 Quasar.
# Shapes are shard x grid exactly, all grids fit 8x4 (x<=7, y<=3).
_BIG_SHAPE = (32 * 32, 40 * 32)  # 1280 tiles, single-sharded-input cases
# Height-sharded big input down column x=0: [256,1280] shard on 4 cores => 320 tiles/core.
_BIG_HEIGHT = _height_sharded_config([8 * 32, 40 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}))
# Width-sharded big input across row y=0: [1024,320] shard on 4 cores => 320 tiles/core.
_BIG_WIDTH = _width_sharded_config([32 * 32, 10 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 0))}))

_BIG_SHAPE_2SHARD = (32 * 32, 32 * 32)  # 1024 tiles, two-sharded-input cases (each shard fits paired in L1)
# Two height inputs on DISJOINT columns (x=0, x=1), each [256,1024] => 256 tiles/core: both fit one bank.
_BIG2_HEIGHT_A = _height_sharded_config([8 * 32, 32 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}))
_BIG2_HEIGHT_B = _height_sharded_config([8 * 32, 32 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((1, 0), (1, 3))}))
# Distinct-grid distinct-strategy pair for H@g0.W@g1.I: height down column x=4 ([256,1024]) and width
# across row y=1 ([1024,256]). Column x=4 and row y=1 are disjoint (x=4 not in 0..3); each is 256
# tiles/core, so both fit one bank.
_BIG2_HEIGHT_G = _height_sharded_config([8 * 32, 32 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((4, 0), (4, 3))}))
_BIG2_WIDTH_G = _width_sharded_config([32 * 32, 8 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 1), (3, 1))}))


@pytest.mark.parametrize("op_name", ["add", "subtract", "multiply"])
@pytest.mark.parametrize("dtype_tt", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("post_relu", [False, True])
def test_no_bcast_interleaved(device, op_name, dtype_tt, post_relu):
    # The key new path: DRAM-interleaved inputs/output route through the dual-mode reader/writer
    # (TensorAccessor NoC) + split_work_to_cores placement + non-borrowed DFB rings.
    _run(
        device,
        op_name,
        ttnn.DRAM_MEMORY_CONFIG,
        dtype_tt,
        _INTERLEAVED_SHAPE,
        post_act=ttnn.UnaryOpType.RELU if post_relu else None,
    )


@pytest.mark.parametrize("op_name", ["add", "subtract", "multiply"])
@pytest.mark.parametrize("layout", ["height", "block"])
@pytest.mark.parametrize("post_relu", [False, True])
def test_no_bcast_sharded(device, op_name, layout, post_relu):
    # Generalized sharded FPU compute beyond the canary's ADD (subtract/multiply on the borrowed-shard
    # path), height and block sharded.
    if layout == "height":
        mem_config = _height_sharded_config(_HEIGHT_SHARD, _HEIGHT_GRID)
        shape = _HEIGHT_SHAPE
    else:
        mem_config = _block_sharded_config(_BLOCK_SHARD, _BLOCK_GRID)
        shape = _BLOCK_SHAPE
    _run(device, op_name, mem_config, ttnn.bfloat16, shape, post_act=ttnn.UnaryOpType.RELU if post_relu else None)


@pytest.mark.parametrize("op_name", ["add", "multiply"])
@pytest.mark.parametrize("layout", ["interleaved", "height"])
def test_no_bcast_lhs_activation(device, op_name, layout):
    # lhs activation forces the post_lhs DFB (CBIndex c_3) — a compute-kernel self-loop (the kernel
    # both produces and consumes it), plus a post activation. Exercised on the FPU (add) and SFPU
    # (multiply) compute kernels, interleaved and sharded. The activation packs relu(a) into post_lhs,
    # which on Quasar needs the pack_init retarget (pack_reconfig_data_format is gasket-only there).
    if layout == "interleaved":
        mem_config = ttnn.DRAM_MEMORY_CONFIG
        shape = _INTERLEAVED_SHAPE
    else:
        mem_config = _height_sharded_config(_HEIGHT_SHARD, _HEIGHT_GRID)
        shape = _HEIGHT_SHAPE
    _run(
        device,
        op_name,
        mem_config,
        ttnn.bfloat16,
        shape,
        lhs_act=ttnn.UnaryOpType.RELU,
        post_act=ttnn.UnaryOpType.RELU,
    )


@pytest.mark.parametrize("layout", ["interleaved", "height"])
def test_no_bcast_lhs_silu_swiglu(device, layout):
    # Llama 3.2 1B SwiGLU: a multiply with a fused lhs SiLU -- silu(a) * b -- the exact binary-op
    # activation the model emits (models/tt_transformers/tt/mlp.py: ttnn.mul(w1_out, w3_out,
    # input_tensor_a_activations=[ttnn.UnaryOpType.SILU])). Same lhs-activation self-loop as
    # test_no_bcast_lhs_activation, but with SiLU (an SFPU activation, no packer fast-path) on the SFPU
    # multiply kernel and no post activation (SwiGLU is just silu(a)*b). bf16; interleaved and height-sharded.
    if layout == "interleaved":
        mem_config = ttnn.DRAM_MEMORY_CONFIG
        shape = _INTERLEAVED_SHAPE
    else:
        mem_config = _height_sharded_config(_HEIGHT_SHARD, _HEIGHT_GRID)
        shape = _HEIGHT_SHAPE
    _run(device, "multiply", mem_config, ttnn.bfloat16, shape, lhs_act=ttnn.UnaryOpType.SILU, pcc=0.99)


# Class-(C) coverage headroom (QUASAR_PARITY_GAPS.md §5): activations the WH-baseline matrix
# (QUASAR_LLK_GAPS.md Table 2) marks SUPPORTED on Quasar but that this op previously never exercised —
# only relu and silu were tested. gelu/tanh/square/sigmoid are the model-relevant fusions and each has a
# Quasar ckernel + SfpuType + an #else ARCH_QUASAR compute-API branch, so they should fuse today. This
# validates that matrix claim end-to-end through the op; a failure means either an op-layer gap or an
# over-optimistic matrix cell (both worth knowing).
_LLK_SUPPORTED_ACTS = [
    ttnn.UnaryOpType.GELU,
    ttnn.UnaryOpType.TANH,
    ttnn.UnaryOpType.SQUARE,
    ttnn.UnaryOpType.SIGMOID,
]


@pytest.mark.parametrize("act", _LLK_SUPPORTED_ACTS)
@pytest.mark.parametrize("position", ["post", "lhs"])
@pytest.mark.parametrize("layout", ["interleaved", "height"])
def test_no_bcast_activation_supported(device, act, position, layout):
    # Each activation fused on the SFPU multiply kernel, as a post activation (act(a*b)) and as an lhs
    # (pre) activation (act(a)*b — the post_lhs DFB self-loop path that needs Quasar's pack_init retarget).
    # bf16; interleaved and height-sharded. These activations are accurate in bf16, so _run uses the file's
    # default _PCC[bf16] (0.997) — not the looser 0.99 the divide/silu tests need.
    if layout == "interleaved":
        mem_config = ttnn.DRAM_MEMORY_CONFIG
        shape = _INTERLEAVED_SHAPE
    else:
        mem_config = _height_sharded_config(_HEIGHT_SHARD, _HEIGHT_GRID)
        shape = _HEIGHT_SHAPE
    act_kwarg = {"post_act": act} if position == "post" else {"lhs_act": act}
    _run(device, "multiply", mem_config, ttnn.bfloat16, shape, **act_kwarg)


# Special values: every pair of 1.5, -2, +0, -0, +inf, -inf and NaN, as production's test_div_fp32 checks them, so inf
# and NaN must sit where torch puts them. Quasar only: Wormhole's bf16 has no NaN (a NaN operand comes out as inf or a
# finite number), and its fp32 divide gives NaN for the pairs that Quasar's does not.
_SPECIAL_SKIP = pytest.mark.skipif(not is_quasar(), reason="Quasar's special values; Wormhole's bf16 has no NaN")


@_SPECIAL_SKIP
@pytest.mark.parametrize("op_name", ["add", "subtract", "multiply", "divide"])
@pytest.mark.parametrize("dtype_tt", [ttnn.bfloat16, ttnn.float32])
def test_no_bcast_special_values(device, op_name, dtype_tt):
    pairs = [p for p in itertools.product(_SPECIAL, repeat=2) if op_name != "divide" or p not in _DIVIDE_NOT_NAN]
    _run_special(device, op_name, dtype_tt, pairs)


# Quasar's SFPU divide gives a number where IEEE gives NaN for these six pairs. Strict, so that the test fails as soon
# as the divide gives NaN for them.
@_SPECIAL_SKIP
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Quasar's divide gives a number, not NaN, for these pairs"
)
@pytest.mark.parametrize("dtype_tt", [ttnn.bfloat16, ttnn.float32])
def test_no_bcast_divide_special_values_known_difference(device, dtype_tt):
    _run_special(device, "divide", dtype_tt, _DIVIDE_NOT_NAN)


@pytest.mark.parametrize("dtype_tt", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("layout", ["interleaved", "height"])
def test_no_bcast_sfpu_divide(device, dtype_tt, layout):
    # SFPU compute kernel (double-DST stride) via divide, on interleaved and sharded. fp32 divide
    # routes SFPU and is supported on Quasar (as are fp32 add/sub/mul since #49883), so both bf16 and
    # fp32 are exercised here.
    if layout == "interleaved":
        mem_config = ttnn.DRAM_MEMORY_CONFIG
        shape = _INTERLEAVED_SHAPE
    else:
        mem_config = _height_sharded_config(_HEIGHT_SHARD, _HEIGHT_GRID)
        shape = _HEIGHT_SHAPE
    _run(device, "divide", mem_config, dtype_tt, shape, pcc=0.99)


@pytest.mark.parametrize("layout", ["interleaved", "height"])
def test_no_bcast_sfpu_rsub_fp32(device, layout):
    # fp32 rsub routes the SFPU compute kernel (rsub_binary_tile, b - a), on interleaved and sharded. Exact: the
    # golden is torch's fp32 b - a on the device's operands, with a 0 ULP bound.
    if layout == "interleaved":
        mem_config = ttnn.DRAM_MEMORY_CONFIG
        shape = _INTERLEAVED_SHAPE
    else:
        # Shard over the device's whole compute grid rather than a fixed one: a small emulator grid (two L1 banks
        # on emu-quasar 2x3_DISPATCH) has no bank on the cores a fixed four-core column would ask for.
        grid = device.compute_with_storage_grid_size()
        num_cores = grid.x * grid.y
        core_grid = ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (grid.x - 1, grid.y - 1))})
        mem_config = _height_sharded_config(_HEIGHT_SHARD, core_grid)
        shape = (num_cores * _HEIGHT_SHARD[0], _HEIGHT_SHARD[1])
    _run(device, "rsub", mem_config, ttnn.float32, shape)


# (a_mem, b_mem, out_mem) permutations beyond the uniform III / SSS already covered by
# test_no_bcast_interleaved / test_no_bcast_sharded. The id encodes the layout of each operand:
#   I = DRAM-interleaved (NoC), IL1 = L1-interleaved (NoC), H/B/W = height/block/width sharded. The
#   Metal 2.0 factory borrows ONLY when all three operands are L1-sharded with one memory config (the
#   is_native case); any interleaved operand, or a different memory config, takes the all-NoC path where
#   every operand (output included) is read/written via its own sharding-aware TensorAccessor. The native
#   factory, the default on Quasar, borrows per operand instead, by its anchor, an L1 shard config or the L1
#   banks; test_binary_ng_quasar_native.py checks where each mix runs.
_MIXED_CASES = [
    # NOTE: the interleaved-OUTPUT mixed cases (H.I.I, I.H.I, H.H.I, W.I.I) live in _MIXED_INTERLEAVED_OUT_CASES
    # below -- they run on the full worker grid (not the output shard grid), so they need _BIG_SHAPE to reach
    # >=16 compute tiles/core. Every case in THIS list has a SHARDED output (op runs on that small grid).
    # --- Hard tier: output SHARDED with an interleaved input. Metal 2.0: not all-sharded => all NoC; the
    #     output is NoC-written and the inputs NoC-read via sharding-aware TensorAccessors over a linear
    #     split_work_to_cores partition (nothing borrowed; HAS_SHARDING off). ---
    pytest.param(_I, _MIXED_HEIGHT, _MIXED_HEIGHT, id="I.H.H"),  # a interleaved -> Metal 2.0: all NoC
    pytest.param(_MIXED_HEIGHT, _I, _MIXED_HEIGHT, id="H.I.H"),  # b interleaved -> Metal 2.0: all NoC
    pytest.param(_I, _I, _MIXED_HEIGHT, id="I.I.H"),  # both inputs interleaved, sharded out
    pytest.param(_I, _I, _MIXED_BLOCK, id="I.I.B"),  # both inputs interleaved, BLOCK-sharded out
    # --- L1-interleaved inputs (not DRAM): is_native_L1_sharding is true for IL1.IL1.<sharded> (equal
    #     input configs + sharded output), but neither input has a shard spec to borrow. The Metal 2.0
    #     factory takes the all-NoC path; the native factory borrows the two input slices and writes the
    #     output over the NoC in bank order. ---
    pytest.param(_IL1, _IL1, _MIXED_HEIGHT, id="IL1.IL1.H"),  # both inputs L1-interleaved
    pytest.param(_IL1, _IL1, _MIXED_BLOCK, id="IL1.IL1.B"),  # both inputs L1-interleaved
    pytest.param(_IL1, _MIXED_HEIGHT, _MIXED_HEIGHT, id="IL1.H.H"),  # a L1-interleaved -> Metal 2.0: all NoC
    # --- Grid-mismatch: input-a sharded on a DIFFERENT grid than the sharded output => grids do not all
    #     match (not is_native). Metal 2.0: nothing borrowed, every operand NoC-read/written. ---
    pytest.param(_MIXED_HEIGHT_ALT, _MIXED_HEIGHT, _MIXED_HEIGHT, id="Halt.H.H"),  # S(grid!=out).S.S
    # --- Same grid, different shard spec: height-sharded inputs into a width-sharded output on the same
    #     column. The grids match but the specs do not, so the output must not be borrowed with the inputs. ---
    pytest.param(_MIXED_HEIGHT, _MIXED_HEIGHT, _MIXED_WIDTH_ON_HEIGHT_GRID, id="H.H.W@same-grid"),
    # --- One shard spec, different layout: height-sharded inputs into a block-sharded output. The shard
    #     specs compare equal, but the shards sit on different cores, so the output must not be borrowed with
    #     the inputs. ---
    pytest.param(_SAME_SPEC_HEIGHT, _SAME_SPEC_HEIGHT, _SAME_SPEC_BLOCK, id="H.H.B@same-spec"),
    # --- One shard shape and grid, different core order: row-major inputs into a column-major output. ---
    pytest.param(_ORIENT_ROW, _ORIENT_ROW, _ORIENT_COL, id="H.H.Hcol@same-grid"),
    # --- Width sharding: one uniform all-width case (borrowed) + a mixed-width case. The interleaved-output
    #     W.I.I case is in _MIXED_INTERLEAVED_OUT_CASES (needs _BIG_SHAPE). ---
    pytest.param(_MIXED_WIDTH, _MIXED_WIDTH, _MIXED_WIDTH, id="W.W.W"),  # uniform width, one grid (all borrowed)
    pytest.param(_I, _MIXED_WIDTH, _MIXED_WIDTH, id="I.W.W"),  # a interleaved, width-out
]


@pytest.mark.parametrize("op_name", ["add", "multiply"])
@pytest.mark.parametrize("a_mem, b_mem, out_mem", _MIXED_CASES)
def test_no_bcast_mixed_layout(device, op_name, a_mem, b_mem, out_mem):
    # Mixed sharded/interleaved (and width-sharded) layouts, one config per operand. bf16 add takes the
    # FPU compute kernel; bf16 multiply takes the SFPU kernel. Grids fit the Quasar 8x4 grid.
    pcc = 0.99 if op_name == "multiply" else None
    _run_mixed(device, op_name, a_mem, b_mem, out_mem, ttnn.bfloat16, pcc=pcc)


@pytest.mark.parametrize("op_name", ["add", "multiply"])
def test_no_bcast_sharded_output_tensor_decides_borrowing(device, op_name):
    # memory_config matches the inputs, but the supplied output tensor is block-sharded with the same shard
    # spec. The op must follow the output tensor's own config, so the output must not be borrowed with the
    # inputs.
    pcc = 0.99 if op_name == "multiply" else None
    _run_mixed(
        device,
        op_name,
        _SAME_SPEC_HEIGHT,
        _SAME_SPEC_HEIGHT,
        _SAME_SPEC_HEIGHT,
        ttnn.bfloat16,
        pcc=pcc,
        output_tensor_mem=_SAME_SPEC_BLOCK,
    )


# --- Generality cases: all-three-sharded with DIFFERENT strategies, and distinct-grid-per-operand. ---
# With three different strategies (or grids) the operands do not share one memory config, so the config
# is not is_native and NOTHING is borrowed -- every operand, the output included, is read/written via its
# sharding-aware TensorAccessor. The id is a.b.out where H/W/B is the strategy; a "@gN" suffix marks an
# operand on a distinct (non-canonical) grid.
_GENERALITY_CASES = [
    # All three sharded, three DIFFERENT strategies, output strategy varies (Block, then Height, then
    # Width) -- every operand NoC-read/written across a strategy boundary:
    pytest.param(_GEN_HEIGHT, _GEN_WIDTH, _GEN_BLOCK, id="H.W.B"),  # out=Block, a=Height, b=Width
    pytest.param(_GEN_WIDTH, _GEN_BLOCK, _GEN_HEIGHT, id="W.B.H"),  # out=Height, a=Width, b=Block
    pytest.param(_GEN_BLOCK, _GEN_HEIGHT, _GEN_WIDTH, id="B.H.W"),  # out=Width, a=Block, b=Height
    # Distinct core grid AND strategy per operand: a=Height@col0, b=Width@row1, out=Block@2x2(2,2). No
    # grids match, so every operand is NoC-read/written across both a grid and a strategy boundary -- the
    # broadest sharded->sharded case.
    pytest.param(_GRID_A_HEIGHT, _GRID_B_WIDTH, _GRID_C_BLOCK, id="H@g0.W@g1.B@g2"),
    # NOTE: the distinct-grid sharded-inputs -> INTERLEAVED-output case (H@g0.W@g1.I) lives in
    # _MIXED_INTERLEAVED_OUT_CASES below -- it runs on the full worker grid and needs _BIG_SHAPE.
]


@pytest.mark.parametrize("op_name", ["add", "multiply"])
@pytest.mark.parametrize("a_mem, b_mem, out_mem", _GENERALITY_CASES)
def test_no_bcast_mixed_strategy_and_grid(device, op_name, a_mem, b_mem, out_mem):
    # Prove the factory has NO restriction on the non-borrowed operands: different shard STRATEGIES per
    # operand (Height/Width/Block) and DIFFERENT core grids per operand both route through the NoC
    # (TensorAccessor) path. bf16 add => FPU compute kernel; bf16 multiply => SFPU kernel. Passing is itself
    # proof of DFB routing, because an op outside the factories' slices throws.
    pcc = 0.99 if op_name == "multiply" else None
    _run_mixed(device, op_name, a_mem, b_mem, out_mem, ttnn.bfloat16, pcc=pcc)


# --- Interleaved-OUTPUT mixed/generality cases (pulled out of _MIXED_CASES / _GENERALITY_CASES) --------
# The output is interleaved, so the op does NOT run on a small output shard grid -- it splits over the
# FULL worker grid via split_work_to_cores. To reach >=16 compute tiles/core there each case runs at a big
# shape (last param): _BIG_SHAPE (1280 tiles) for the single-sharded-input cases, _BIG_SHAPE_2SHARD (1024
# tiles) for the two-sharded-input cases so both input shards co-reside in one Quasar L1 bank (see the
# big-shape config block above). Metal 2.0 routing: an interleaved output means not-all-sharded, so every
# operand (any sharded input included) is NoC-read/written -- nothing is borrowed. The native factory borrows
# nothing either: each input shard sits on 4 clusters, fewer than the 32 that the legacy binary_ng splits the
# tiles over, so no shard is an anchor.
_MIXED_INTERLEAVED_OUT_CASES = [
    pytest.param(_BIG_HEIGHT, _I, _I, _BIG_SHAPE, id="H.I.I"),  # S.I.I: one height input
    pytest.param(_I, _BIG_HEIGHT, _I, _BIG_SHAPE, id="I.H.I"),  # I.S.I: one height input
    pytest.param(_BIG_WIDTH, _I, _I, _BIG_SHAPE, id="W.I.I"),  # one width input
    # H.H.I: two height inputs on DISJOINT columns (x=0 and x=1); _BIG_SHAPE_2SHARD keeps each at 256
    # tiles/core so both fit one Quasar L1 bank.
    pytest.param(_BIG2_HEIGHT_A, _BIG2_HEIGHT_B, _I, _BIG_SHAPE_2SHARD, id="H.H.I"),  # S.S.I
    # Generality: distinct-grid AND distinct-strategy sharded inputs feeding an interleaved output. Height
    # on column x=4 and width on row y=1 are disjoint (x=4 not in 0..3); _BIG_SHAPE_2SHARD keeps each at 256
    # tiles/core so both fit one bank. Confirms split_work_to_cores NoC-reads arbitrary grids/strategies.
    pytest.param(_BIG2_HEIGHT_G, _BIG2_WIDTH_G, _I, _BIG_SHAPE_2SHARD, id="H@g0.W@g1.I"),
]


@pytest.mark.parametrize("op_name", ["add", "multiply"])
@pytest.mark.parametrize("a_mem, b_mem, out_mem, shape", _MIXED_INTERLEAVED_OUT_CASES)
def test_no_bcast_mixed_interleaved_out(device, op_name, a_mem, b_mem, out_mem, shape):
    # Mixed sharded/interleaved layouts whose OUTPUT is interleaved: the op runs on the full worker grid
    # (split_work_to_cores), so the big per-case shape gives >=16 compute tiles/core. Same all-NoC routing
    # as the interleaved-output entries that used to sit in _MIXED_CASES/_GENERALITY_CASES; only the tile
    # count grows. bf16 add => FPU compute kernel; bf16 multiply => SFPU kernel. Grids fit the Quasar 8x4.
    pcc = 0.99 if op_name == "multiply" else None
    _run_mixed(device, op_name, a_mem, b_mem, out_mem, ttnn.bfloat16, shape=shape, pcc=pcc)


def test_no_bcast_op_outside_the_slices_is_refused(device, expect_error):
    # A float32 and bfloat16 pair outside add, subtract, multiply, divide, maximum and minimum is outside the
    # Quasar-native and the Metal 2.0 slice on every arch, so the op throws.
    a = ttnn.from_torch(torch.randn(32, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.randn(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "is not supported for"):
        ttnn.experimental.quasar.rsub(a, b)


# An ND_SHARDED config is sharded but has no 2D shard spec. Neither gate admits one beside a tensor b, so each
# operand, and the output, must reach the gate and raise its error.
_ND_REFUSED_SHAPE = (1, 1, 4 * 32, 4 * 32)
_ND = _nd_sharded_config()
_ND_REFUSED_HEIGHT = _height_sharded_config([32, 4 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 0))}))


@pytest.mark.parametrize(
    "a_mem, b_mem, out_mem, output_tensor_mem",
    [
        pytest.param(_ND, _I, None, None, id="nd_a"),
        pytest.param(_ND, _ND, None, None, id="nd_a-nd_b"),
        pytest.param(_ND, _ND_REFUSED_HEIGHT, None, None, id="nd_a-height_b"),
        pytest.param(_I, _ND, None, None, id="dram_a-nd_b"),
        pytest.param(_ND_REFUSED_HEIGHT, _ND, None, None, id="height_a-nd_b"),
        pytest.param(_I, _I, None, _ND, id="nd_output_tensor"),
        pytest.param(_I, _I, _ND, None, id="nd_memory_config"),
        pytest.param(_ND_REFUSED_HEIGHT, _I, _ND, None, id="height_a-nd_memory_config"),
    ],
)
def test_no_bcast_nd_sharded_is_refused(device, expect_error, a_mem, b_mem, out_mem, output_tensor_mem):
    def to_device(mem_config):
        tensor = ttnn.from_torch(
            torch.ones(_ND_REFUSED_SHAPE),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=mem_config,
        )
        if mem_config is _ND:
            _assert_nd_only(tensor)
        return tensor

    a, b = to_device(a_mem), to_device(b_mem)
    kwargs = {}
    if out_mem is not None:
        kwargs["memory_config"] = out_mem
    if output_tensor_mem is not None:
        kwargs["output_tensor"] = to_device(output_tensor_mem)
    with expect_error(RuntimeError, "is not supported for"):
        ttnn.experimental.quasar.add(a, b, **kwargs)


@skip_for_slow_dispatch()
@pytest.mark.parametrize("a_layout", ["height", "nd"])
def test_inferred_sharded_output_runs_on_its_sub_device(device, a_layout):
    """With a sharded `a` on the second sub-device and no memory_config, the output lives there, so the op must run
    there: a read that waits only for that sub-device must see its output."""
    sd0_cores = ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 3))})
    sd1_cores = ttnn.CoreRangeSet({ttnn.CoreRange((4, 0), (5, 3))})
    manager = device.create_sub_device_manager([ttnn.SubDevice([sd0_cores]), ttnn.SubDevice([sd1_cores])], 3200)
    device.load_sub_device_manager(manager)
    try:
        shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange((4, 0), (4, 3))})
        if a_layout == "height":
            # b is a DRAM-interleaved tensor, so the native L1 sharding path declines the op.
            a_config = _height_sharded_config([32, 4 * 32], shard_grid)
        else:
            # Neither gate admits an ND operand beside a tensor b, so b is a scalar.
            if is_quasar():
                pytest.skip("Quasar's native gate refuses ND shards")
            a_config = ttnn.MemoryConfig(
                buffer_type=ttnn.BufferType.L1,
                nd_shard_spec=ttnn.NdShardSpec(
                    shard_shape=[1, 1, 32, 32], grid=shard_grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
                ),
            )
        shape = (1, 1, 4 * 32, 4 * 32)
        cfg = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        a_values = (torch.arange(128 * 128).reshape(shape) % 251).float()
        a = ttnn.from_torch(a_values, memory_config=a_config, **cfg)
        if a_layout == "nd":
            _assert_nd_only(a)
        b = ttnn.from_torch(torch.full(shape, 4.0), memory_config=_I, **cfg) if a_layout == "height" else 4.0

        # Compile and cache the op first, so the timed call below only dispatches.
        warm = ttnn.experimental.quasar.add(a, b)
        output_config = warm.memory_config()
        ttnn.deallocate(warm)
        # Leave a known value where the output will be allocated, so an unwritten output is detectable.
        placeholder = ttnn.from_torch(torch.full(shape, -7.0), memory_config=output_config, **cfg)
        ttnn.deallocate(placeholder)

        dummy = ttnn.from_torch(torch.zeros(32, 32), **cfg)
        # Compile the delay kernel first, so the calibration below times only its run.
        ttnn.generic_op([dummy, dummy], _sub_device_delay_program(sd0_cores, 1))
        ttnn.synchronize_device(device)
        # Calibrate the delay kernel to roughly one second on this device.
        start = time.monotonic()
        ttnn.generic_op([dummy, dummy], _sub_device_delay_program(sd0_cores, 5_000_000))
        ttnn.synchronize_device(device)
        iterations = int(5_000_000 / max(time.monotonic() - start, 1e-3))

        ttnn.generic_op([dummy, dummy], _sub_device_delay_program(sd0_cores, iterations))
        device.set_sub_device_stall_group([ttnn.SubDeviceId(1)])
        try:
            early = ttnn.to_torch(ttnn.experimental.quasar.add(a, b)).float()
        finally:
            device.reset_sub_device_stall_group()
            ttnn.synchronize_device(device)
        assert torch.equal(early, a_values + 4.0), f"{int((early == -7).sum())} elements were read before written"
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)


@pytest.mark.skipif(is_quasar(), reason="Quasar has no UInt32 data format")
@pytest.mark.parametrize(
    "op_type, scalar", [(ttnn.UnaryOpType.MUL_UNARY_SFPU, 2.5), (ttnn.UnaryOpType.ADD_UNARY_SFPU, 3.0)]
)
def test_no_bcast_post_activations_after_typecast_use_cast_dtype(device, op_type, scalar):
    # Between TYPECAST(UINT32 -> FLOAT32) and TYPECAST(FLOAT32 -> UINT32) DST holds fp32, so the scalar op must take
    # its float kernel: the uint32 kernel would misread the fp32 bits, and its scalar check rejects 2.5. The inputs are
    # even, so (a + b) * 2.5 is an integer and the cast back is exact.
    torch.manual_seed(0)
    a = torch.randint(0, 500, (64, 128), dtype=torch.int64) * 2
    b = torch.randint(0, 500, (64, 128), dtype=torch.int64) * 2
    a_tt = ttnn.from_torch(a.to(torch.uint32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    b_tt = ttnn.from_torch(b.to(torch.uint32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    activations = [
        ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.UINT32.value, ttnn.DataType.FLOAT32.value),
        ttnn.UnaryWithParam(op_type, scalar),
        ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.FLOAT32.value, ttnn.DataType.UINT32.value),
    ]

    out = ttnn.experimental.quasar.add(a_tt, b_tt, activations=activations)

    expected = (a + b) * 5 // 2 if op_type == ttnn.UnaryOpType.MUL_UNARY_SFPU else a + b + 3
    assert out.dtype == ttnn.uint32
    assert torch.equal(ttnn.to_torch(out, dtype=torch.uint32).to(torch.int64), expected)


# Row-major operands go through tilize, the TILE op and untilize: the device op takes TILE operands only. These run on
# Quasar only: on Wormhole and Blackhole this op runs the Metal 2.0 factory, and _rm_oracle models Quasar's FPU
# rounding.
_QUASAR_ONLY = pytest.mark.skipif(not is_quasar(), reason="Quasar only")

# name -> (op, a's shape, b's shape or a Python scalar, dtype, memory config). The widths 2 and 100 are not multiples
# of 32, so the result must drop the tile padding; (64, 128) is whole tiles. (1, 1, 2) broadcasts b's row.
_RM_CASES = {
    "add-fp32-vad": ("add", (1, 300, 2), (1, 300, 2), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG),
    "add-bf16-l1": ("add", (2, 64, 100), (2, 64, 100), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG),
    "multiply-fp32-whole-tiles": ("multiply", (64, 128), (64, 128), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG),
    "add-bf16-row-broadcast": ("add", (1, 300, 2), (1, 1, 2), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    "multiply-scalar-fp32-vad": ("multiply", (1, 300, 2), 2.0, ttnn.float32, ttnn.DRAM_MEMORY_CONFIG),
    "add-scalar-bf16-l1": ("add", (2, 64, 100), 0.5, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG),
}


def _rm_oracle(op, dtype, a, b):
    """The kernel's result on the device operands: fp32 add and multiply run on the SFPU and are exact; the bf16 add
    runs on the FPU, which rounds twice."""
    if dtype == ttnn.bfloat16:
        assert op == "add", f"no bf16 model for {op}"
        return _fpu_add_bf16(a, b)
    return _OPS[op][1](a, b)


@_QUASAR_ONLY
@pytest.mark.parametrize("name", list(_RM_CASES))
def test_row_major_runs_through_the_tile_path(device, name):
    op, a_shape, b, dtype, mem = _RM_CASES[name]
    torch.manual_seed(0)
    cfg = dict(dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem)
    ta = ttnn.from_torch(torch.randn(a_shape), **cfg)
    tb = ttnn.from_torch(torch.randn(b), **cfg) if isinstance(b, tuple) else b
    out = _OPS[op][0]()(ta, tb)

    assert out.layout == ttnn.ROW_MAJOR_LAYOUT, f"output layout {out.layout}"
    assert out.dtype == dtype, f"output dtype {out.dtype}"
    a_dev = ttnn.to_torch(ta).float()
    b_dev = ttnn.to_torch(tb).float() if isinstance(b, tuple) else torch.full_like(a_dev, b)
    golden = _rm_oracle(op, dtype, a_dev, b_dev)
    got = ttnn.to_torch(out)
    assert tuple(got.shape) == tuple(golden.shape), f"output shape {tuple(got.shape)}, expected {tuple(golden.shape)}"
    wrong = _matches_none(got, [golden.to(got.dtype)], 0)
    assert not wrong.any(), f"{int(wrong.sum())} of {wrong.numel()} elements differ from the oracle"


@_QUASAR_ONLY
def test_row_major_with_an_output_tensor_is_refused(device, expect_error):
    # Control: the same row-major add with no output tensor runs.
    rm = dict(dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    a = ttnn.from_torch(torch.randn(1, 300, 2), **rm)
    b = ttnn.from_torch(torch.randn(1, 300, 2), **rm)
    control = ttnn.experimental.quasar.add(a, b)
    assert control.layout == ttnn.ROW_MAJOR_LAYOUT, f"the control add returned layout {control.layout}, not row-major"
    out = ttnn.from_torch(torch.zeros(1, 300, 2), **rm)
    with expect_error(RuntimeError, "Optional output tensor with Row Major input"):
        ttnn.experimental.quasar.add(a, b, output_tensor=out)


# MX and block-float tensors exist in TILE layout only. Two row-major operands give a row-major result (a scalar b
# counts as row-major), so such an output dtype is refused, not returned as bfloat16. With one TILE operand the result
# is TILE, so an MX dtype runs (Quasar has no block-float kernel path, so that control runs for MX only).
_TILE_ONLY_DTYPES = {
    "mxint8": ttnn.mxint8,
    "mxfp8_e4m3": ttnn.mxfp8_e4m3,
    "mxfp4": ttnn.mxfp4,
    "bfloat8_b": ttnn.bfloat8_b,
    "bfloat4_b": ttnn.bfloat4_b,
}
_MX_DTYPE_NAMES = ("mxint8", "mxfp8_e4m3", "mxfp4")


@_QUASAR_ONLY
@pytest.mark.parametrize("b_kind", ["tensor", "scalar"])
@pytest.mark.parametrize("dtype_name", list(_TILE_ONLY_DTYPES))
def test_row_major_with_a_tile_only_dtype_is_refused(device, expect_error, dtype_name, b_kind):
    dtype = _TILE_ONLY_DTYPES[dtype_name]
    place = dict(dtype=ttnn.bfloat16, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ta, tb = torch.randn(1, 64, 64), torch.randn(1, 64, 64)
    a = ttnn.from_torch(ta, layout=ttnn.ROW_MAJOR_LAYOUT, **place)
    b = ttnn.from_torch(tb, layout=ttnn.ROW_MAJOR_LAYOUT, **place) if b_kind == "tensor" else 2.0
    # Control: the same add into bfloat16 runs and returns a row-major result.
    control = ttnn.experimental.quasar.add(a, b, dtype=ttnn.bfloat16)
    assert control.layout == ttnn.ROW_MAJOR_LAYOUT, f"the control add returned layout {control.layout}, not row-major"
    if dtype_name in _MX_DTYPE_NAMES:
        # Control: with one TILE operand (b, or a beside a scalar b) the result is TILE and keeps the MX dtype.
        if b_kind == "tensor":
            mixed = ttnn.experimental.quasar.add(a, ttnn.from_torch(tb, layout=ttnn.TILE_LAYOUT, **place), dtype=dtype)
        else:
            mixed = ttnn.experimental.quasar.add(ttnn.from_torch(ta, layout=ttnn.TILE_LAYOUT, **place), b, dtype=dtype)
        assert (mixed.layout, mixed.dtype) == (
            ttnn.TILE_LAYOUT,
            dtype,
        ), f"one TILE operand gave {mixed.layout} {mixed.dtype}, not TILE {dtype}"
    with expect_error(RuntimeError, "a row-major output cannot have the dtype"):
        ttnn.experimental.quasar.add(a, b, dtype=dtype)


@_QUASAR_ONLY
def test_row_major_tall_result_on_a_sub_core_grid_is_refused(device, expect_error):
    # The untilize takes a sub-core grid only for a result one tile row high, as production's does. A tile-aligned
    # row-major result 32 tile rows high on a grid is refused, as in production; without the grid it runs.
    rm = dict(dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    a = ttnn.from_torch(torch.randn(32 * 32, 4 * 32), **rm)
    b = ttnn.from_torch(torch.randn(32 * 32, 4 * 32), **rm)
    control = ttnn.experimental.quasar.add(a, b)
    assert control.layout == ttnn.ROW_MAJOR_LAYOUT, f"the control add returned layout {control.layout}, not row-major"
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))})
    with expect_error(RuntimeError, "sub_core_grids untilize only supports tensors with a single tile-row height"):
        ttnn.experimental.quasar.add(a, b, sub_core_grids=grid)
