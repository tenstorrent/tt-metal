// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// One Dst block of a core's region: g_dim row pairs x c_dim column pairs of tile pairs.
struct R16Block {
    uint32_t index;
    uint32_t row_block;
    // Place in the order the region's column blocks are worked through, not in the region.
    uint32_t col_block;
    uint32_t first_row_pair;
    uint32_t first_col_pair;
    uint32_t g_dim;
    uint32_t c_dim;
};

// How a region of 2 * row_blocks * g_dim x 2 * col_blocks * c_dim tiles is cut into Dst blocks,
// and where each packed tile of a block belongs. Shared by the compute kernel and the writer.
struct R16BlockGrid {
    uint32_t row_blocks;
    uint32_t col_blocks;
    uint32_t g_dim;
    uint32_t c_dim;

    static constexpr uint32_t TILES_PER_COMBO = 4;

    constexpr uint32_t combos() const { return g_dim * c_dim; }
    constexpr uint32_t num_blocks() const { return row_blocks * col_blocks; }
    constexpr uint32_t tiles_per_block() const { return TILES_PER_COMBO * combos(); }
    constexpr uint32_t region_rows() const { return 2 * row_blocks * g_dim; }
    constexpr uint32_t region_cols() const { return 2 * col_blocks * c_dim; }
    // Both Src registers have two banks, so two row pairs and two column pairs can stay loaded.
    constexpr bool reuse() const { return g_dim == 2 && c_dim == 2; }

    // Column block of the region that is worked through as number `order`, when the region
    // starts with column block `first` and wraps round.
    constexpr uint32_t col_block_at(uint32_t order, uint32_t first) const {
        if (first == 0) {
            return order;
        }
        return order + first < col_blocks ? order + first : order + first - col_blocks;
    }

    // Blocks run column block by column block: the A strip arrives row block by row block, and
    // only the first column block has to wait for it.
    // first_col_block: the column block the region starts with. The host gives the regions of
    // different columns different ones where they would otherwise all write the same DRAM banks
    // at any time.
    constexpr R16Block block(uint32_t index, uint32_t first_col_block) const {
        const uint32_t col_block = index / row_blocks;
        const uint32_t row_block = index % row_blocks;
        const uint32_t first_col_pair = col_block_at(col_block, first_col_block) * c_dim;
        return {index, row_block, col_block, row_block * g_dim, first_col_pair, g_dim, c_dim};
    }

    // Row pair and column pair of a combo, in the order the combos occupy Dst.
    constexpr uint32_t combo_row_pair(uint32_t combo) const { return reuse() ? combo >> 1 : combo / c_dim; }
    constexpr uint32_t combo_col_pair(uint32_t combo) const {
        // Reuse order: (a0 b0) (a0 b1) (a1 b1) (a1 b0).
        return reuse() ? (combo == 1 || combo == 2) : combo % c_dim;
    }

    // Region tile coordinates of Dst slot `slot` of a combo: slot = 2 * column tile + row tile.
    constexpr uint32_t tile_row(const R16Block& block, uint32_t combo, uint32_t slot) const {
        return 2 * (block.first_row_pair + combo_row_pair(combo)) + (slot & 1);
    }
    constexpr uint32_t tile_col(const R16Block& block, uint32_t combo, uint32_t slot) const {
        return 2 * (block.first_col_pair + combo_col_pair(combo)) + (slot >> 1);
    }
};
