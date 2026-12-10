# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests of a 1D program config's `untilize_out` (a row-major result), of the seven activations of tt-metal's
general matmul, and of an activation given as a `ttnn.UnaryWithParam`.

  - the row-major result is packed untilized by the compute kernel (one ring entry per tile row of a unit) and its
    rows stored by the writer into the result's pages, on every kernel path: units of several tiles and several
    NEOs (STRIDED out ring), several rounds, the three shardings of the result (a page is a shard's width for width
    and block, a whole row for height), runs of whole pages coalesced and rows cut across pages, M and N that are not
    multiples of 32, a batch of pairs, the transposed-a path (packs into its own rings between units), the K split
    and the multicast strips;
  - `untilize_out` with a result that is not sharded, or that is neither bfloat16 nor float32, is refused;
  - the seven activations, by name and as a `ttnn.UnaryWithParam`, on a unit of several tiles over several rounds,
    each at the PCC tt-metal's general matmul tests ask of it (`ACTIVATIONS`);
  - the op in one device session after another program and before one of tt-metal's own.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    ACTIVATIONS,
    HIFI4,
    allocate_result,
    check,
    program_config,
    put,
    random_operands,
    read,
    reference,
    run_program,
    sharded_memory_config,
)
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul.matmul_program_artifacts import THREAD_PLAN

SEVEN = ["relu6", "tanh", "sigmoid", "hardsigmoid", "hardtanh", "selu", "softplus"]

H, W, B = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK


def _one_d(per_core_M, per_core_N, untilize_out=True, grid=(2, 1)):
    return program_config(
        "1d",
        compute_with_storage_grid_size=grid,
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
        untilize_out=untilize_out,
    )


# --- the public op: 1D config with untilize_out, each sharding of the result ---------------------------------------
# id -> (a's shape, b's shape, per_core_M, per_core_N, memory config of the result)
PUBLIC = {
    # width-sharded: a shard per core is a whole unit row
    "width_32x64x128": ((1, 1, 32, 64), (1, 1, 64, 128), 1, 2, ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG),
    # height-sharded: a page is a whole row of the result
    "height_128x64x64": ((1, 1, 128, 64), (1, 1, 64, 64), 1, 2, ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG),
    # block-sharded on a 2 x 2 grid of shards
    "block_64x64x128": ((1, 1, 64, 64), (1, 1, 64, 128), 1, 2, ttnn.L1_BLOCK_SHARDED_MEMORY_CONFIG),
    # N not a multiple of 32: columns past the logical result are not stored; the last shard is narrow. (A ragged M
    # cannot be width-sharded in row-major: ttnn wants the shard height to be the tensor's.)
    "width_ragged_n_64x64x100": ((1, 1, 64, 64), (1, 1, 64, 100), 2, 2, ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG),
    # M not a multiple of 32: rows past the logical result are not stored; the last shard is short
    "height_ragged_m_50x64x64": ((1, 1, 50, 64), (1, 1, 64, 64), 1, 2, ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG),
    # a batch of pairs (rows of two matrices, M = 40 each), height-sharded
    "height_batched_2x40x64x64": ((2, 1, 40, 64), (2, 1, 64, 64), 2, 2, ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG),
}


@pytest.mark.parametrize("case", list(PUBLIC))
def test_untilize_out_public(device, case):
    a_shape, b_shape, pm, pn, where = PUBLIC[case]
    ta, tb, a, b = random_operands(device, a_shape, b_shape)
    out = matmul(
        a, b, memory_config=where, dtype=ttnn.bfloat16, program_config=_one_d(pm, pn), compute_kernel_config=HIFI4
    )
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    assert out.memory_config().memory_layout == where.memory_layout
    check(read(out), reference(ta, tb), 0.999)


def test_untilize_out_transpose_a(device):
    """The transposed-a path packs into its own rings between units; the untilize MOP is re-aimed before each unit."""
    torch.manual_seed(1)
    ta, tb = torch.randn(1, 1, 128, 64, dtype=torch.bfloat16), torch.randn(1, 1, 128, 64, dtype=torch.bfloat16)
    a, b = put(ta, device), put(tb, device)
    out = matmul(
        a,
        b,
        transpose_a=True,
        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
        program_config=_one_d(2, 1),
        compute_kernel_config=HIFI4,
    )
    check(read(out), reference(ta, tb, transpose_a=True), 0.999)


# --- paths pinned through the planning knobs of `create_program_artifacts` -----------------------------------------
# id -> (a's shape, b's shape, result memory config, knobs)
PINNED = {
    # four NEOs, 2 x 2 units, several rounds; a page (64 wide) is a unit row: whole-page runs, coalesced
    "plan_2x2_coalesced": (
        (1, 1, 256, 128),
        (1, 1, 128, 256),
        sharded_memory_config(W, (256, 64), (4, 1)),
        {"threads": THREAD_PLAN, "max_clusters": 1, "sub_block": (2, 2), "shared": False},
    ),
    # 1 x 4 units over 64-wide pages: every row cut at a page boundary
    "plan_1x4_cut_rows": (
        (1, 1, 128, 64),
        (1, 1, 64, 256),
        sharded_memory_config(W, (128, 64), (4, 1)),
        {"threads": THREAD_PLAN, "max_clusters": 1, "sub_block": (1, 4), "shared": False},
    ),
    # a unit row narrower than a page (32 of 128): rows at an offset into the page; height shards of 32 rows
    "height_narrow_units": (
        (1, 1, 128, 64),
        (1, 1, 64, 128),
        sharded_memory_config(H, (32, 128), (4, 1)),
        {"threads": (2, 2, 2), "max_clusters": 2, "sub_block": (1, 1)},
    ),
    # the shared regime (a round's strips read once for all its NEOs), rounds of 2 x 2 units
    "shared_rounds": (
        (1, 1, 256, 64),
        (1, 1, 64, 256),
        sharded_memory_config(B, (128, 128), (2, 2)),
        {"threads": THREAD_PLAN, "max_clusters": 1, "sub_block": (1, 2), "shared": (2, 2)},
    ),
    # the K split: the owner adds the partial sums, then packs untilized
    "split_k": (
        (1, 1, 32, 1024),
        (1, 1, 1024, 64),
        sharded_memory_config(W, (32, 64), (1, 1)),
        {"k_split": 4, "threads": (1, 1, 1), "sub_block": (1, 2)},
    ),
    # the multicast regime: strips multicast across clusters
    "mcast": (
        (1, 1, 256, 256),
        (1, 1, 256, 256),
        sharded_memory_config(H, (32, 256), (8, 1)),
        {"mcast": (8, 4), "threads": (2, 1, 1), "shared": (1, 1), "sub_block": (1, 2)},
    ),
}


@pytest.mark.parametrize("case", list(PINNED))
def test_untilize_out_paths(device, case):
    a_shape, b_shape, where, knobs = PINNED[case]
    ta, tb, a, b = random_operands(device, a_shape, b_shape)
    out = allocate_result(a, b, memory_config=where, layout=ttnn.ROW_MAJOR_LAYOUT)
    got = read(run_program(a, b, out, HIFI4, **knobs))
    check(got, reference(ta, tb), 0.999)


def test_untilize_out_with_activation(device):
    """The activation in DEST, then the untilized pack: one rounding."""
    ta, tb, a, b = random_operands(device, (1, 1, 64, 64), (1, 1, 64, 128))
    pc = program_config(
        "1d",
        compute_with_storage_grid_size=(2, 1),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=2,
        per_core_N=2,
        fuse_batch=True,
        fused_activation="relu",
        mcast_in0=True,
        untilize_out=True,
    )
    out = matmul(
        a, b, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, program_config=pc, compute_kernel_config=HIFI4
    )
    check(read(out), reference(ta, tb, activation="relu"), 0.999)


def test_untilize_out_rejections(device, expect_error):
    _, _, a, b = random_operands(device, (1, 1, 32, 64), (1, 1, 64, 128))
    # a result that is not sharded: the default, interleaved in DRAM
    with expect_error(ValueError, "matmul: untilize_out needs a sharded memory_config"):
        matmul(a, b, program_config=_one_d(1, 4, grid=(1, 1)))
    # a result that is not sharded: interleaved in L1
    with expect_error(ValueError, "matmul: untilize_out needs a sharded memory_config"):
        matmul(a, b, memory_config=ttnn.L1_MEMORY_CONFIG, program_config=_one_d(1, 4, grid=(1, 1)))
    # an MX result: neither bfloat16 nor float32
    with expect_error(ValueError, "matmul: untilize_out needs a bfloat16 or float32 result"):
        matmul(
            a,
            b,
            dtype=ttnn.mxint8,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=_one_d(1, 4, grid=(1, 1)),
        )


# --- the activations of tt-metal's general matmul ------------------------------------------------------------------


@pytest.mark.parametrize("given", ["name", "object"])
@pytest.mark.parametrize("activation", SEVEN)
def test_general_activations(device, activation, given):
    """A unit of 2 x 2 tiles over several rounds on one NEO: every DEST tile of every unit is activated."""
    ta, tb, a, b = random_operands(device, (1, 1, 128, 64), (1, 1, 64, 128))
    value = activation if given == "name" else ttnn.UnaryWithParam(getattr(ttnn.UnaryOpType, activation.upper()))
    if given == "name":
        knobs = {"threads": (1, 1, 1), "max_clusters": 1, "sub_block": (2, 2), "shared": False}
        got = read(run_program(a, b, allocate_result(a, b), HIFI4, activation=activation, **knobs))
    else:
        got = read(matmul(a, b, activation=value, compute_kernel_config=HIFI4))
    check(got, reference(ta, tb, activation=activation), ACTIVATIONS[activation][1])


def test_untilize_out_shares_a_device_session(device):
    """After another program (a tiled product) and before one of tt-metal's own (to_layout of the result)."""
    ta, tb, a, b = random_operands(device, (1, 1, 64, 64), (1, 1, 64, 128))
    expected = reference(ta, tb)
    check(read(matmul(a, b, compute_kernel_config=HIFI4)), expected, 0.999)
    out = matmul(
        a,
        b,
        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        program_config=_one_d(2, 2),
        compute_kernel_config=HIFI4,
    )
    tiled = ttnn.to_layout(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG), ttnn.TILE_LAYOUT)
    check(read(tiled), expected, 0.999)
    check(read(matmul(a, b, compute_kernel_config=HIFI4)), expected, 0.999)
