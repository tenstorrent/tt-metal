// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Output row writes shared by the writer (NoC1) and the reader's tail share (NoC0, tail_split.hpp).
// One output tile row segment of a block: `cols` consecutive block columns of tile row `trow` of the folded output
// ((lead * img_m) x out_n tiles, page = trow * out_n + col), from L1 tiles packed `tile_bytes` apart.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

#ifndef GM_OUT_ROTATE
#define GM_OUT_ROTATE 0
#endif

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
#if GM_OUT_ROTATE
    // R1g (host R1G_WRITE_STAGGER): every core writes one row per M-block in near-lockstep, and with a per-core width
    // that is a multiple of the DRAM banks every core's row starts on the same bank. Start each row's writes at a
    // column rotated by the row and the core's column region so concurrent rows start on different banks (only the
    // issue order changes: `owns` and the tile -> page map are untouched).
    const uint32_t rot = cols ? (trow + col0 / cols) % cols : 0;
    for (uint32_t i = 0; i < cols; ++i) {
        const uint32_t n = (i + rot) < cols ? i + rot : i + rot - cols;
        if (owns(n)) {
            noc_async_write(l1 + n * tile_bytes, acc.get_noc_addr(page + n * stride), tile_bytes);
        }
    }
#else
    for (uint32_t n = 0; n < cols; ++n) {
        if (owns(n)) {
            noc_async_write(l1, acc.get_noc_addr(page + n * stride), tile_bytes);
        }
        l1 += tile_bytes;
    }
#endif
}

}  // namespace out_rows
