// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Row groups for multi-row stream ops with more than 8 rows (ROWS = 16: 4 users x 4 verify rows, 2 users x 8 drafter
// rows). custom_mm's in0 tile is at most [8, 32], so an op's M rows split into RG = M / 8 groups of GR = 8 rows: the
// compute kernel runs custom_mm once per group on every weight tile (in0 tile g * kt + j, DST tile g; the weights are
// read from DRAM once) and packs RG output tiles per column. Between ops the activation keeps the [M, 32] row-tile
// layout (fused_decode/boundary.py): the writers split it into [8, 32] group tiles on the way in and merge the group
// tiles back on the way out. ROWS <= 8: RG = 1, GR = ROWS (the layouts are unchanged).
//
// [M, 32] tile (M <= 16): face 0 = M rows x 16 values (row r at 32 r), face 1 = the next 16 values (at 32 M + 32 r).
// [8, 32] group tile g of it: rows 8 g .. 8 g + 7: face 0 at 32 (r % 8), face 1 at 256 + 32 (r % 8).
#pragma once

#include <cstdint>

namespace rowgrp {

template <uint32_t ROWS_>
struct Groups {
    static constexpr uint32_t rows = ROWS_;
    static constexpr uint32_t RG = rows > 8 ? rows / 8 : 1;  // groups
    static constexpr uint32_t GR = rows / RG;                // rows per group tile
    static_assert(rows <= 8 || rows % 8 == 0, "more than 8 rows: whole groups of 8");
    static_assert(rows <= 16, "row groups: the [M, 32] row-tile layout holds at most 16 rows per face");
    static constexpr uint32_t tile_bytes = 64 * GR;  // one group tile
    static constexpr uint32_t face1 = 32 * GR;       // face 1 offset in a group tile
    static constexpr uint32_t big_tile = 64 * rows;  // one [M, 32] tile (the inter-op layout)
    static constexpr uint32_t big_face1 = 32 * rows;

    // row r, face f of activation tile j in a group-major buffer of RG x kt group tiles (cb_x / cb_in0)
    static constexpr uint32_t in_off(uint32_t j, uint32_t r, uint32_t f, uint32_t kt) {
        return ((r / GR) * kt + j) * tile_bytes + f * face1 + (r % GR) * 32;
    }
    // row r, face f of an output column's RG group tiles (cb_out: RG consecutive pages per column)
    static constexpr uint32_t out_off(uint32_t r, uint32_t f) { return (r / GR) * tile_bytes + f * face1 + (r % GR) * 32; }
    // row r, face f of one [M, 32] tile of the inter-op row-tile layout
    static constexpr uint32_t big_off(uint32_t r, uint32_t f) { return f * big_face1 + r * 32; }
};

}  // namespace rowgrp
