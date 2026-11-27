// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Output row writes shared by the writer (NoC1) and the reader's tail share (NoC0, tail_split.hpp).
// One output tile row segment of a block: `cols` consecutive block columns of tile row `trow` of the folded output
// ((lead * img_m) x out_n tiles, page = trow * out_n + col), from L1 tiles packed `tile_bytes` apart.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace out_rows {

// Write the tiles `owns(n)` selects (n = 0 .. cols-1, block-relative) of row `trow` starting at output column `col0`.
// `stride` (Refinement 15, the R1b bank-local stream): block column n lands at output column col0 + n * stride.
template <typename Acc, typename Owns>
FORCE_INLINE void write_row(
    const Acc& acc,
    uint32_t out_n_tiles,
    uint32_t tile_bytes,
    uint32_t l1,
    uint32_t trow,
    uint32_t col0,
    uint32_t cols,
    Owns owns,
    uint32_t stride = 1) {
#ifdef GM_ABLATE_OUT
    return;  // perf tooling (host ABLATE_DEFINES): the output tile writes are stubbed, every handshake kept
#endif
    const uint32_t page = trow * out_n_tiles + col0;
    for (uint32_t n = 0; n < cols; ++n) {
        if (owns(n)) {
            noc_async_write(l1, acc.get_noc_addr(page + n * stride), tile_bytes);
        }
        l1 += tile_bytes;
    }
}

}  // namespace out_rows
