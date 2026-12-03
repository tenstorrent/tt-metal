// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "grouped_matmul_planner.hpp"

#include <algorithm>
#include <span>

namespace ttnn::operations::bringup::ds41::grouped_matmul {

namespace {

// bank_block_w()'s L1 rule (CU.2 removed the interleaved plan(), which shared it): 2 x-blocks + 2 w-blocks + fp32
// partials + the output tiles within kL1Budget.
bool block_fits(uint64_t mt, uint64_t bw, uint64_t pn, uint64_t a, uint64_t b, uint64_t o, uint64_t f32) {
    const uint64_t part = mt * pn * f32;
    return (2 * mt * bw * a) + (2 * bw * pn * b) + part + (mt * pn * o) <= kL1Budget;
}

// The widest block of the caller's block_w (alone, when given) or kBlockWidths that divides kt and fits; 0: none.
uint32_t pick_block_w(
    uint32_t mt, uint32_t kt, uint32_t pn, uint32_t a, uint32_t b, uint32_t o, uint32_t f32, uint32_t block_w) {
    const uint32_t given[] = {block_w};
    const std::span<const uint32_t> widths =
        block_w != 0 ? std::span<const uint32_t>(given) : std::span<const uint32_t>(kBlockWidths);
    for (const uint32_t bw : widths) {
        if (kt % bw == 0 && block_fits(mt, bw, pn, a, b, o, f32)) {
            return bw;
        }
    }
    return 0;
}

}  // namespace

uint32_t solve_bank_block_w(
    uint32_t mt,
    uint32_t kt,
    uint32_t pn_max,
    uint32_t a_tile_bytes,
    uint32_t b_tile_bytes,
    uint32_t o_tile_bytes,
    uint32_t f32_tile_bytes,
    uint32_t block_w) {
    return pick_block_w(mt, kt, pn_max, a_tile_bytes, b_tile_bytes, o_tile_bytes, f32_tile_bytes, block_w);
}

}  // namespace ttnn::operations::bringup::ds41::grouped_matmul
