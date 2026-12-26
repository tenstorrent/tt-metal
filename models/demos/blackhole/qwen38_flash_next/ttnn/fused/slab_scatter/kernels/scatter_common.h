// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The scatter's packets (scatter_layout.h says what travels) and the reads of a partial.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "scatter_layout.h"

// f(peer, hops, unit) for every packet of a hub in the order it sends them
template <typename F>
FORCE_INLINE void for_packets(uint32_t rank, uint32_t link, bool forward, F&& f) {
    const uint32_t range = forward ? DEVICES - 1 - rank : rank;
    for (uint32_t unit = link; unit < UNITS; unit += LINKS) {
        for (uint32_t hops = 1; hops <= range; ++hops) {
            f(forward ? rank + hops : rank - hops, hops, unit);
        }
    }
}

// f(offset in tiles, tiles) for the runs of a unit that are one access: all of it in DRAM, a tile each in L1, whose
// banks are the cores
template <bool in_dram, typename F>
FORCE_INLINE void for_runs(uint32_t tiles, F&& f) {
    for (uint32_t k = 0; k < tiles; k += in_dram ? tiles : 1) {
        f(k, in_dram ? tiles : 1);
    }
}

// Reads device `owner`'s unit of a partial ([tile row][DEVICES][SLICE]).
template <typename Accessor>
FORCE_INLINE void read_unit(const Accessor& partial, uint32_t owner, uint32_t unit, uint32_t dst, uint32_t bytes) {
    const uint32_t page = unit_page(unit);
    uint32_t row = page / SLICE, column = page % SLICE, tiles = unit_tiles(unit);
    while (tiles) {
        uint32_t run =
            (SLICE - column + BANKS - 1) / BANKS;  // of this tile row, side by side in the partial's bank too
        run = run < tiles ? run : tiles;
        noc_async_read(partial.get_noc_addr((row * DEVICES + owner) * SLICE + column), dst, run * bytes);
        dst += run * bytes;
        tiles -= run;
        column += run * BANKS - SLICE;
        ++row;
    }
}
