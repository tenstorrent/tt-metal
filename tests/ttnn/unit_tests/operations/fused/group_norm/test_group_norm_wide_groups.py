# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Groups wider than a tile that start inside one (C / G is 44 or 56), interleaved and on a single-core shard."""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    EPS,
    TOLERANCES,
    check_output,
    torch_group_norm,
)

pytestmark = pytest.mark.use_module_device


@pytest.mark.parametrize("sharded", [False, True], ids=["interleaved", "sharded"])
@pytest.mark.parametrize(
    "N, C, HW, num_groups",
    [(1, 448, 32, 8), (1, 448, 128, 8), (1, 88, 32, 2), (2, 88, 32, 2), (2, 224, 32, 4)],
)
def test_wide_unaligned_groups(device, N, C, HW, num_groups, sharded):
    torch.manual_seed(0)
    # A distinct scale per group: statistics taken from a neighbouring group's channels cannot pass.
    scale = torch.arange(1, num_groups + 1, dtype=torch.float32).repeat_interleave(C // num_groups)
    x = (torch.rand(N, 1, HW, C) * scale).bfloat16()
    expected = torch_group_norm(x, num_groups, eps=EPS)

    layout = ttnn.ROW_MAJOR_LAYOUT if sharded else ttnn.TILE_LAYOUT
    memory_config = ttnn.DRAM_MEMORY_CONFIG
    if sharded:
        core = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
        spec = ttnn.ShardSpec(core, (N * HW, C), ttnn.ShardOrientation.ROW_MAJOR)
        memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    tt_x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=memory_config)
    out = ttnn.group_norm(tt_x, num_groups, epsilon=EPS, memory_config=memory_config, inplace=False)
    check_output(
        out,
        expected,
        shape=(N, 1, HW, C),
        dtype=ttnn.bfloat16,
        expected_layout=layout,
        tolerance=TOLERANCES[ttnn.bfloat16],
    )
