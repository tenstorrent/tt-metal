// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// store_block's row write: `cols` consecutive output tiles of tile row `trow` (batch * tensor_m_tiles + row), from L1
// tiles packed `tile_bytes` apart at `l1`, through the output's TensorAccessor (interleaved DRAM / L1, or the sharded
// accessor of a dram_sharded output written off its owner). Block column n lands at output column col + n * stride
// (stride > 1: the R1b bank-local split, whose units are `stride` columns apart). `owns(n)` selects the tiles this RISC
// writes (the tail write split hands part of the last block to the reader); the others are skipped.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace out_row {
template <typename Acc, typename Owns>
FORCE_INLINE void write_row(
    const Acc& acc,
    uint32_t tile_bytes,
    uint32_t l1,
    uint32_t trow,
    uint32_t row_tiles,
    uint32_t col,
    uint32_t cols,
    Owns owns,
    uint32_t stride = 1) {
    const uint32_t page = trow * row_tiles + col;
    for (uint32_t n = 0; n < cols; ++n) {
        if (owns(n)) {
            noc_async_write(l1, acc.get_noc_addr(page + n * stride), tile_bytes);
        }
        l1 += tile_bytes;
    }
}
}  // namespace out_row
