# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C3: prefill -> decode head hand-in: the LAST prompt token's residual becomes lane u of the decode ``R_head`` tile.

Prefill never runs the LM head on a chunk (only the last row of the last chunk is needed, and only to emit the first token).  The decode head
(``embedding_head.FinalHead``: final mixer on ``R [1,4,32,2048]`` + the vocab-parallel LM head + the greedy candidate gather / resolve) is
reused unchanged: the last token's R row ``[1,4,1,2048]`` (16 KB; under SP4 it sits on the chip owning the last token shard and is all-gathered
to every chip, hook ``Hooks.broadcast_row`` in the driver) is written into lane u of an otherwise zero tile.  The same tile is the MTP drafter tap
(``R_head`` = the residual BEFORE the final mixer, per lane).  Rows are independent in the mixer (rms_norm, matmuls, sigmoid), so lane u of the
result equals what the decode chain produces for that token.
"""

from __future__ import annotations

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import BRANCHES, HIDDEN, ROWS

DRAM = ttnn.DRAM_MEMORY_CONFIG


def lane_tile(mesh, r_row, lane: int):
    """``r_row`` [1,4,1,2048] bf16 TILE -> R_head tile [1,4,32,2048] with row ``lane`` = r_row, all other rows zero."""
    sel = torch.zeros(1, 1, ROWS, 1)
    sel[0, 0, lane, 0] = 1.0
    onehot = ttnn.from_torch(sel, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM)
    out = ttnn.multiply(onehot, r_row, dtype=ttnn.bfloat16, memory_config=DRAM)  # [1,1,32,1] x [1,4,1,2048]
    ttnn.deallocate(onehot)
    return out


def last_row(R, row: int):
    """Row ``row`` of the chunk residual ``R`` [1,4,M,2048] -> [1,4,1,2048] (a full-range slice returns R itself: never free it)."""
    return ttnn.slice(R, (0, 0, row, 0), (1, BRANCHES, row + 1, HIDDEN), memory_config=DRAM)
