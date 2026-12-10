# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests of where matmul's operands live: every placement of both operands takes one data path.

Shards that do not divide the operand evenly (the last shard holds padding tiles), for each kind of shard of `a`
and of `b`, on a product spread over several clusters, each followed by a program of tt-metal's own on the result in
the same device session. Both operands are read through their TensorAccessor, which maps a logical tile to its
shard core and skips the padding.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    put,
    read_untilized,
    reference,
    sharded_memory_config,
)
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.matmul import matmul

H, W, B = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK
L1 = ttnn.L1_MEMORY_CONFIG

# a is 96 x 128 (Mt 3, Kt 4), b is 128 x 160 (Kt 4, Nt 5): 15 output tiles over several clusters.
# Each sharded placement leaves its last shard part padding. The cores are (across, down), from core (0, 0).
CASES = {
    "a_height_padded": (sharded_memory_config(H, (64, 128), (2, 1)), None),  # M cut 2 + 1 tiles
    "a_block_padded": (sharded_memory_config(B, (64, 96), (2, 2)), None),  # M cut 2 + 1, K cut 3 + 1
    "b_height_padded": (None, sharded_memory_config(H, (96, 160), (2, 1))),  # K cut 3 + 1
    "b_width_padded": (None, sharded_memory_config(W, (128, 96), (2, 1))),  # N cut 3 + 2
    "b_block_padded": (L1, sharded_memory_config(B, (96, 64), (3, 2))),  # K cut 3 + 1, N cut 2 + 2 + 1
    "both_block": (sharded_memory_config(B, (64, 96), (2, 2)), sharded_memory_config(B, (96, 64), (3, 2))),
}


@pytest.mark.parametrize("case", list(CASES))
def test_padded_shards_then_tt_metal_program(device, case):
    where_a, where_b = CASES[case]
    torch.manual_seed(7)
    ta = torch.randn(1, 1, 96, 128, dtype=torch.bfloat16)
    tb = torch.randn(1, 1, 128, 160, dtype=torch.bfloat16)
    a = put(ta, device, memory_config=where_a or ttnn.DRAM_MEMORY_CONFIG)
    b = put(tb, device, memory_config=where_b or ttnn.DRAM_MEMORY_CONFIG)
    expected = reference(ta, tb)
    out = matmul(a, b)
    # the result is placed where `memory_config` says (here the default, DRAM): the operands' placement does not
    # move it
    assert out.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    got = read_untilized(out)
    assert got.shape == expected.shape
    assert_with_pcc(expected, got, 0.998)
