// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "g6_to_layout_block_walk.hpp"

// nan_scan_trisc: split of a core's bfloat8_b NaN scan between the reader (NCRISC) and the unpack thread of the
// untilize compute (TRISC_0). The core's live tiles in walk order (blocks, tile-rows, columns): the reader scans
// the first ones, TRISC_0 the last k = round(T * TRISC_SHARE_EIGHTHS / 8), at most the tiles of the core's last
// SCAN_SAFE_BLOCKS blocks, whose tile-window slots are never refilled (the window holds that many blocks), so
// TRISC_0 scans them after its last pop. A tile-row whose first live tile is `base` gives the reader its columns
// [0, s) and TRISC_0 [s, cols); the reader pushes one cb_nan_marks page per live tile-row (empty when s = 0),
// TRISC_0 one cb_nan_marks_t page per live tile-row with s < cols. The reader, the compute and the writer walk
// the same blocks and agree on every s.

#ifndef G6_TRISC_SHARE_EIGHTHS
#define G6_TRISC_SHARE_EIGHTHS 3
#endif

namespace g6_to_layout {

constexpr uint32_t TRISC_SHARE_EIGHTHS = G6_TRISC_SHARE_EIGHTHS;
// TILE_BLOCK_DEPTH of the host (blocks resident in cb_tile_window).
constexpr uint32_t SCAN_SAFE_BLOCKS = 2;

// Live tile (walk order) from which TRISC_0 scans.
template <bool sharded>
FORCE_INLINE uint32_t trisc_first_tile() {
    CoreBlocks<sharded> walk;
    Block b;
    uint32_t total = 0, last = 0, prev = 0;
    while (walk.next(b)) {
        const uint32_t tiles = b.rows * b.cols;
        total += tiles;
        prev = last;
        last = tiles;
    }
    static_assert(SCAN_SAFE_BLOCKS == 2, "the walk above keeps the last two blocks");
    const uint32_t k = min_u32((total * TRISC_SHARE_EIGHTHS + 4) / 8, last + prev);
    return total - k;
}

// Reader columns [0, s) of a tile-row of `cols` tiles whose first live tile is `base`.
FORCE_INLINE uint32_t reader_cols(uint32_t first_trisc, uint32_t base, uint32_t cols) {
    return first_trisc <= base ? 0 : min_u32(first_trisc - base, cols);
}

// Mode 2 (G6_NST_MODE=2): every live tile-row of a fast-untilize block gives TRISC_0 its last
// round(cols * TRISC_COLS_EIGHTHS / 8) columns, scanned right after that tile-row's unpack is issued and
// before its tile-window pages are popped (so they cannot be refilled under the scan).
#ifndef G6_NST_MODE
#define G6_NST_MODE 1
#endif
#ifndef G6_TRISC_COLS_EIGHTHS
#define G6_TRISC_COLS_EIGHTHS 3
#endif
constexpr uint32_t NST_MODE = G6_NST_MODE;
constexpr uint32_t TRISC_COLS_EIGHTHS = G6_TRISC_COLS_EIGHTHS;
FORCE_INLINE uint32_t trisc_cols_of(uint32_t cols) {
    return Geometry::block_cols_tiles < 2 ? 0 : (cols * TRISC_COLS_EIGHTHS + 4) / 8;
}

// The split as the reader and the writer walk it: reader columns of each live tile-row in walk order.
struct NanSplit {
    uint32_t first = 0;
    uint32_t base = 0;
    template <bool sharded>
    FORCE_INLINE void init() {
        if constexpr (NST_MODE == 1) {
            first = trisc_first_tile<sharded>();
        }
    }
    FORCE_INLINE uint32_t next(uint32_t cols) {
        if constexpr (NST_MODE == 1) {
            const uint32_t s = reader_cols(first, base, cols);
            base += cols;
            return s;
        } else {
            return cols - trisc_cols_of(cols);
        }
    }
};

}  // namespace g6_to_layout
