# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_move knob sweep (Refinement 1). Same harness as test_gen_move_perf_bench.py, but the
hazard-chain depth knob m (INFLIGHT_DEPTH) and the mover count (NUM_MOVERS) are pinned per row
instead of taken from the module defaults:

    eval/eval_test_runner.sh tests/ttnn/unit_tests/operations/gen_move/perf/ /tmp/gen_move_perf
"""

import pytest
import torch
import ttnn

from eval import metrics_plugin
from ttnn.operations.gen_move.gen_move_program_descriptor import build_program_for

TILE_BYTES = 1088
S = 8 * TILE_BYTES
Y_TILES = 16
CASES = {"up_half": (0, 4), "down_half": (4, 0), "up_tile": (0, 1), "up_full": (0, 8)}


def _grid():
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})


@pytest.mark.parametrize("rep", range(3))
@pytest.mark.parametrize("movers", [1, 2])
@pytest.mark.parametrize("depth", [1, 2, 4])
@pytest.mark.parametrize("case", list(CASES))
def test_depth_sweep(device, case, depth, movers, rep):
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
    program = build_program_for(S, _grid(), inflight_depth=depth, num_movers=movers)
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
