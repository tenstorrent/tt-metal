# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 1 (R4w, width_sharded placement): pins the topology edges the golden cartesian does not reach.

- An explicit output shard spec whose cores are not A's shard cores (the workers are the output's cores, the
  rounds' senders A's), on a non-origin grid.
- A ragged last output shard (the last worker's valid columns < the shard width: stale B slots feed only the
  shard's padding columns).
- A ragged last K shard (K tiles not a multiple of the shard width: the last round's K-block is partly padding,
  excluded by the K-walk's last-block width).
"""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from eval.golden_tests.g1_matmul.helpers import TOLERANCES, check_output, create_ttnn_input_tensor
from ttnn.operations.g1_matmul import g1_matmul


def _width_spec(cores, rows, width_tiles):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, [rows, width_tiles * 32], ttnn.ShardOrientation.ROW_MAJOR),
    )


def _row(x0, x1, y):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y), ttnn.CoreCoord(x1, y))})


@pytest.mark.parametrize(
    "m, k, n, a_kw, out_w",
    [
        (64, 320, 320, 3, 3),  # K 10 tiles over 4 shards of 3 (ragged last K shard); N 10 tiles over 4 of 3
        (96, 256, 192, 2, 4),  # even K shards; N 6 tiles over 2 shards of 4 (ragged last output shard)
    ],
)
def test_width_sharded_explicit_output_spec(device, m, k, n, a_kw, out_w):
    torch.manual_seed(7)
    A = torch.randn(1, 1, m, k)
    B = torch.randn(k, n) / math.sqrt(k)
    kt, nt = math.ceil(k / 32), math.ceil(n / 32)
    a_mc = _width_spec(_row(0, math.ceil(kt / a_kw) - 1, 0), m, a_kw)
    out_mc = _width_spec(_row(2, 2 + math.ceil(nt / out_w) - 1, 1), m, out_w)  # cores (2, 1).. : not A's
    ttnn_A = create_ttnn_input_tensor(A, device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=a_mc)
    ttnn_B = create_ttnn_input_tensor(B, device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    out = g1_matmul(ttnn_A, ttnn_B, memory_config=out_mc)
    got = out.memory_config()
    assert got.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED and got.buffer_type == ttnn.BufferType.L1
    assert list(got.shard_spec.shape) == [m, out_w * 32] and got.shard_spec.grid == out_mc.shard_spec.grid
    expected = torch.matmul(A.bfloat16().float(), B.bfloat16().float())
    check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=TOLERANCES[(ttnn.bfloat16, True)],
    )
