# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Full dtype, output-config, shape and op matrices for row-major transpose and permute of ND and HEIGHT sharded
tensors whose shards do not divide the tensor. A smoke subset runs from
tests/ttnn/unit_tests/operations/data_movement/test_permute.py.
"""

import pytest

import ttnn

from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import (
    run_padded_width_height_sharded,
    run_prim_path_permute,
    run_ragged_nd_shard_transpose,
)

_RAGGED_SHAPES = [
    ([2, 1, 64, 50], [1, 1, 64, 16], ((0, 0), (0, 0))),
    ([2, 2, 70, 50], [1, 1, 8, 50], ((0, 0), (0, 0))),
    ([2, 2, 70, 64], [1, 1, 8, 64], ((0, 0), (0, 0))),
    ([2, 2, 70, 50], [1, 1, 8, 16], ((0, 0), (2, 1))),
    ([2, 2, 64, 48], [1, 1, 64, 16], ((0, 0), (0, 0))),
    ([2, 2, 64, 50], [1, 1, 8, 50], ((0, 0), (0, 0))),
    ([1, 1, 128, 50], [1, 1, 64, 16], ((0, 0), (0, 0))),
    ([4, 1, 64, 50], [2, 1, 32, 50], ((0, 0), (0, 0))),
    ([1, 1, 70, 50], [1, 1, 8, 50], ((0, 0), (0, 0))),
]
_RAGGED_IDS = [
    "w_ragged",
    "h_ragged_full_width",
    "h_ragged_aligned_width",
    "both_ragged_grid",
    "even",
    "even_rows",
    "batch1",
    "leading_dim_sharded",
    "batch1_h_ragged",
]


# A sharded (0, 1, 3, 2) permute is decomposed into ttnn::transpose, so the "permute" case runs the transpose path.
@pytest.mark.parametrize("op", ["transpose", "permute", "quasar_transpose"])
@pytest.mark.parametrize("dtype", [ttnn.int32, ttnn.bfloat16])
@pytest.mark.parametrize("out_config", [None, ttnn.DRAM_MEMORY_CONFIG], ids=["default", "dram"])
@pytest.mark.parametrize("shape, shard_shape, grid", _RAGGED_SHAPES, ids=_RAGGED_IDS)
def test_transpose_permute_rm_ragged_nd_shards(device, op, dtype, out_config, shape, shard_shape, grid):
    run_ragged_nd_shard_transpose(device, op, dtype, out_config, shape, shard_shape, grid)


# Sharded permutes that ttnn::permute does not decompose into transposes reach prim::permute, whose readers and
# writers use noc_async_*_sharded and so depend on the same staging gate.
@pytest.mark.parametrize("dtype", [ttnn.int32, ttnn.bfloat16])
@pytest.mark.parametrize("out_config", [None, ttnn.DRAM_MEMORY_CONFIG], ids=["default", "dram"])
@pytest.mark.parametrize("dims", [(1, 0, 3, 2), (2, 1, 0, 3), (3, 2, 1, 0)])
@pytest.mark.parametrize(
    "shape, shard_shape, grid",
    [_RAGGED_SHAPES[i] for i in (0, 1, 2, 3, 4, 7)],
    ids=[_RAGGED_IDS[i] for i in (0, 1, 2, 3, 4, 7)],
)
def test_permute_rm_ragged_nd_shards_prim_path(device, dims, dtype, out_config, shape, shard_shape, grid):
    run_prim_path_permute(device, dims, dtype, out_config, shape, shard_shape, grid)


# A legacy HEIGHT_SHARDED input whose rows are padded to the shard width, with an output shard whose height divides
# the logical output height, must not take the native sharded RM factory: its reader steps by logical row bytes.
@pytest.mark.parametrize(
    "op, dtype",
    [
        ("transpose", ttnn.float32),
        ("transpose", ttnn.bfloat16),
        ("transpose", ttnn.int32),
        ("permute", ttnn.float32),
        ("permute", ttnn.bfloat16),
        ("permute", ttnn.int32),
        ("quasar_transpose", ttnn.bfloat16),
        ("quasar_transpose", ttnn.int32),
    ],
)
@pytest.mark.parametrize("explicit_output_shard", [True, False], ids=["output_shard", "default_output"])
@pytest.mark.parametrize(
    "shape, in_shard, out_shard",
    [
        ([2, 1, 64, 48], [128, 64], [96, 64]),
        ([2, 1, 32, 48], [64, 64], [96, 32]),
        ([4, 1, 64, 48], [256, 64], [192, 64]),
    ],
    ids=["b2_h64", "b2_h32", "b4_h64"],
)
def test_transpose_rm_padded_width_height_sharded(device, op, dtype, shape, in_shard, out_shard, explicit_output_shard):
    run_padded_width_height_sharded(device, op, dtype, shape, in_shard, out_shard, explicit_output_shard)
