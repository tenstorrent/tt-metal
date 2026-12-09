# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_move device-ns bench (verifier). Run through the eval runner so device_kernel_ns is captured:

    eval/eval_test_runner.sh tests/ttnn/unit_tests/operations/gen_move/perf/ /tmp/gen_move_perf

Each test dispatches the op's own cached program once inside one `op_window`, at pinned
(src, dst) inside a scratch BLOCK_SHARDED tensor (production grid 8x8, S = 8 bfloat8_b tiles
= 8704 B per core), so d is exact:
  floor      src == dst   -> the kernel returns at once: 64-core launch + plan only (the floor)
  up_half    d = +4352    -> the perf-flagged production regime (golden L0, ordered_copy, 2 chunks)
  up_full    d = +8704    -> disjoint_copy, 1 chunk
  up_tile    d = +1088    -> ordered_copy, 8 chunks (small-|d| barrier chain)
  down_half  d = -4352    -> ordered_copy ascending
"""

import pytest
import torch
import ttnn

from eval import metrics_plugin
from ttnn.operations.gen_move.gen_move_program_descriptor import build_program_for

TILE_BYTES = 1088
S = 8 * TILE_BYTES
Y_TILES = 16
CASES = {"floor": (0, 0), "up_half": (0, 4), "up_full": (0, 8), "up_tile": (0, 1), "down_half": (4, 0)}


def _grid():
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})


@pytest.mark.parametrize("rep", range(5))
@pytest.mark.parametrize("case", list(CASES))
def test_bench(device, case, rep):
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_grid(), [Y_TILES * 32, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    y = ttnn.from_torch(
        torch.randn(1, 1, 8 * Y_TILES * 32, 256).to(torch.bfloat16),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
    )
    program = build_program_for(S, _grid())
    s_t, d_t = CASES[case]
    base = y.buffer_address()
    desc = program.descriptor(base + s_t * TILE_BYTES, base + d_t * TILE_BYTES)
    ttnn.generic_op([y], desc)  # warm (compile + cache)
    ttnn.synchronize_device(device)
    desc = program.descriptor(base + s_t * TILE_BYTES, base + d_t * TILE_BYTES)
    with metrics_plugin.op_window():
        ttnn.generic_op([y], desc)
    ttnn.synchronize_device(device)
    ttnn.deallocate(y)
