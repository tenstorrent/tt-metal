// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "g6_to_layout_block_walk.hpp"

// nan_scan_trisc (mode 4): split of a core's bfloat8_b NaN scan between the reader (NCRISC) and the unpack thread
// of the untilize compute (TRISC_0). The core's live tiles in walk order (blocks, tile-rows, columns): the reader
// scans the first ones, TRISC_0 the last k, all inside the core's last block (the host computes the first TRISC
// tile, k = min(round(T * share / 8), tiles of the last block), and appends it to the core's runtime args). TRISC_0
// scans them after its last pop (the reader never refills the last block's tile-window slots) onto
// cb_nan_marks_t, one page per tile-row holding TRISC columns; the reader, which reaches the last block after
// its last push, folds each such page into its own cb_nan_marks page (merge_trisc_marks), so the writer reads
// one page per tile-row, as without the split.

namespace g6_to_layout {

// Runtime arg after the core's block args (interleaved: tile_begin, num_tiles; sharded: the shard rectangle).
template <bool sharded>
constexpr uint32_t FIRST_TRISC_TILE_ARG = sharded ? 4 : 2;

struct NanSplit {
    uint32_t first = 0;
    uint32_t base = 0;
    template <bool sharded>
    FORCE_INLINE void init() {
        first = get_arg_val<uint32_t>(FIRST_TRISC_TILE_ARG<sharded>);
    }
    // Reader columns [0, s) of the next live tile-row of `cols` tiles.
    FORCE_INLINE uint32_t next(uint32_t cols) {
        const uint32_t s = first <= base ? 0 : min_u32(first - base, cols);
        base += cols;
        return s;
    }
};

}  // namespace g6_to_layout
