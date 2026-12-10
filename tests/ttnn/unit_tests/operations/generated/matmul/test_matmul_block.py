# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The block matmul of matmul's compute kernel: a unit's products as one matmul_block_k call a K-chunk (BLOCK_MATMUL)
instead of the per-tile matmul_tiles loop. On every layout whose input rings are contiguous to the NEO it must be
bit-identical to the per-tile loop; elsewhere it is refused. Also which calls take it by default
(`block_matmul_wins`)."""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    HIFI4,
    allocate,
    compute_config,
    put,
    relative_rms,
    run_program,
    sharded_memory_config,
)
from ttnn.operations.generated.matmul.matmul_program_artifacts import (
    blocking,
    block_matmul_applies,
    block_matmul_wins,
    create_program_artifacts,
)

H, W = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH


# id -> (a's shape, b's shape, dtype, fp32_dest_acc_en, knobs, where a lives, where b lives, transpose_b). A sharded
# operand is (strategy, shard shape, n): its shards on the first n cores row-wise; None is DRAM.
CASES = {
    # one NEO a cluster: a 4 x 2 unit (rt > ct: DEST written strided), a 2 x 2 unit with b transposed by the unpacker
    "c1_sub4x2": (
        (1, 1, 2048, 64),
        (1, 1, 64, 64),
        ttnn.bfloat16,
        False,
        {"threads": (1, 1, 1), "sub_block": (4, 2), "shared": False, "mcast": False},
        None,
        None,
        False,
    ),
    "c1_sub2x2_tB": (
        (1, 1, 128, 256),
        (1, 1, 128, 256),
        ttnn.bfloat16,
        False,
        {"threads": (1, 1, 1), "sub_block": (2, 2), "shared": False, "mcast": False, "k_split": 1},
        None,
        None,
        True,
    ),
    # the shared regime's ALL rings (a 2 x 2 round of 1 x 2 units) and the multicast regime's (the op's own pick,
    # 2 x 2 units, on 512 x 1024 . 1024 x 512)
    "shared_sub1x2": (
        (1, 1, 128, 512),
        (1, 1, 512, 256),
        ttnn.bfloat16,
        False,
        {"threads": (4, 4, 2), "shared": (2, 2), "sub_block": (1, 2)},
        None,
        None,
        False,
    ),
    "mcast_derived": ((1, 1, 512, 1024), (1, 1, 1024, 512), ttnn.bfloat16, False, {}, None, None, False),
    # resident shards: a's rows Kt tiles apart, b's K steps a shard row apart
    "resident_a": (
        (1, 1, 2048, 64),
        (1, 1, 64, 64),
        ttnn.bfloat16,
        False,
        {"local": True},
        (H, (64, 64), 32),
        None,
        False,
    ),
    "resident_b": (
        (1, 1, 128, 512),
        (1, 1, 512, 256),
        ttnn.bfloat16,
        False,
        {"local": True},
        None,
        (W, (512, 32), 8),
        False,
    ),
    # a K split on one NEO, and ragged K (the explicit-sync reader)
    "split_c1_sub1x2": (
        (1, 1, 32, 2048),
        (1, 1, 2048, 64),
        ttnn.bfloat16,
        False,
        {"k_split": 4, "threads": (1, 1, 1), "sub_block": (1, 2), "shared": False},
        None,
        None,
        False,
    ),
    "ragged_c1_sub2x2": (
        (1, 1, 64, 50),
        (1, 1, 50, 64),
        ttnn.bfloat16,
        False,
        {"threads": (1, 1, 1), "sub_block": (2, 2), "shared": False, "mcast": False},
        None,
        None,
        False,
    ),
    # float32 operands at a 32-bit DEST (the default keeps matmul_tiles there; the block path is still exact)
    "f32_shared_sub1x2": (
        (1, 1, 128, 512),
        (1, 1, 512, 256),
        ttnn.float32,
        True,
        {"threads": (4, 4, 2), "shared": (2, 2), "sub_block": (1, 2)},
        None,
        None,
        False,
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_block_matmul_matches_tiles(device, name):
    shape_a, shape_b, dtype, fp32, knobs, where_a, where_b, transpose_b = CASES[name]
    torch.manual_seed(0)
    ta, tb = torch.randn(shape_a), torch.randn(shape_b)

    def place(t, where):
        config = sharded_memory_config(*where) if where else ttnn.DRAM_MEMORY_CONFIG
        return put(t, device, dtype, config)

    a, b = place(ta, where_a), place(tb, where_b)
    ref = ta.double() @ (tb.double().transpose(-1, -2) if transpose_b else tb.double())
    results = {}
    for block in (False, True):
        out = allocate(device, ref.shape, dtype)
        run_program(a, b, out, compute_config(fp32), transpose_b=transpose_b, block_matmul=block, **knobs)
        results[block] = ttnn.to_torch(out).double()
    k = blocking(a, b, out, fp32, transpose_b=transpose_b, **knobs)
    assert block_matmul_applies(k)
    assert torch.equal(results[True], results[False]), "matmul_block differs from matmul_tiles"
    rms = relative_rms(results[True], ref)
    assert rms < 0.02, rms


def test_block_matmul_refused_on_strided_rings(device, expect_error):
    # four NEOs on STRIDED rings: the block unpack would read another NEO's tiles
    a = put(torch.randn(1, 1, 128, 512), device)
    b = put(torch.randn(1, 1, 512, 256), device)
    out = allocate(device, (1, 1, 128, 256))
    with expect_error(ValueError, "block_matmul needs contiguous input rings"):
        create_program_artifacts(a, b, out, HIFI4, threads=(4, 4, 2), shared=False, sub_block=(1, 2), block_matmul=True)


# The plan of a 1 x 2 unit in the shared regime, pinned: left free, 128 x 512 x 256 runs in the multicast regime on
# units of one tile, which reuse nothing.
SHARED_1X2 = {"threads": (4, 4, 2), "shared": (2, 2), "sub_block": (1, 2), "k_split": 1}

# id -> (M, K, N, dtype, planning knobs ({}: the op's own plan), whether the default takes matmul_block on that plan)
GATE = {
    "mcast_2x2_bf16": (512, 1024, 512, ttnn.bfloat16, {}, True),  # 64 unpacks saved a unit
    "shared_1x2_bf16": (128, 512, 256, ttnn.bfloat16, SHARED_1X2, True),  # 16
    "c1_4x2_shortk": (2048, 64, 64, ttnn.bfloat16, {}, False),  # 12: under BLOCK_MATMUL_MIN_SAVED_UNPACKS
    "one_tile_units": (32, 4096, 32, ttnn.bfloat16, {}, False),  # 1 x 1: nothing reused
    # float32 operands: not in BLOCK_MATMUL_DTYPES
    "shared_1x2_float32": (128, 512, 256, ttnn.float32, SHARED_1X2, False),
}


@pytest.mark.parametrize("name", list(GATE))
def test_block_matmul_default_gate(device, name):
    M, K, N, dtype, knobs, expected = GATE[name]
    a = put(torch.randn(1, 1, M, K), device, dtype)
    b = put(torch.randn(1, 1, K, N), device, dtype)
    out = allocate(device, (1, 1, M, N), dtype)
    fp32 = dtype == ttnn.float32
    k = blocking(a, b, out, fp32, **knobs)
    if knobs:
        assert (k["sub_block_m"], k["sub_block_n"], k["k_split"]) == (1, 2, 1), k
    assert block_matmul_wins(k, a, b) is expected
