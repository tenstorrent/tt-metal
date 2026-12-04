// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "g6_to_layout_block_walk.hpp"

// r1_bank_run_writes: the grouping of a full-row block's tile-rows, shared by the untilize compute (which
// packs each group in bank-run order) and the row writer (which writes its runs). See the compute kernel's
// head comment for the stage order.

namespace g6_to_layout::bank_runs {

// K = 8 packs tile-rows r and r + 1 of the block as one group when both are live and r has 32 live rows,
// so tile-row r + 1's output pages follow r's directly.
FORCE_INLINE bool pair_tile_rows(const Block& block, uint32_t r) {
    return r + 1 < block.rows && live_rows_of(block.tile_row + r) == TILE_HW;
}

}  // namespace g6_to_layout::bank_runs
