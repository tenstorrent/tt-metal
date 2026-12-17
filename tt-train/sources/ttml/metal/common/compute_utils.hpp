// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>

#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t onetile = 1U;

/**
 * Pack one tile from reg to cb, reserve+wait+pack+push.
 * NOTE: Call after tile_regs_commit(). The order of commit and wait does not matter when adjacent
 * (they affect different threads). Commit releases the lock for math so pack can start; wait
 * ensures math is done. Prefer commit first, then wait.
 */
inline void pack_and_push(const uint32_t reg, const uint32_t cb) {
    cb_reserve_back(cb, onetile);
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    pack_tile(reg, cb);
    tile_regs_release();
    cb_push_back(cb, onetile);
}

/**
 * Pack two single tiles from two DEST registers to two CBs, reserve+wait+pack+push.
 * NOTE: Call after tile_regs_commit(). The order of commit and wait does not matter when adjacent
 * (they affect different threads). Commit releases the lock for math so pack can start; wait
 * ensures math is done. Prefer commit first, then wait.
 */
inline void pack_and_push_two_tiles(
    const uint32_t reg_1, const uint32_t cb_1, const uint32_t reg_2, const uint32_t cb_2) {
    cb_reserve_back(cb_1, onetile);
    cb_reserve_back(cb_2, onetile);
    tile_regs_wait();
    pack_reconfig_data_format(cb_1);
    pack_tile(reg_1, cb_1);
    pack_reconfig_data_format(cb_2);
    pack_tile(reg_2, cb_2);
    tile_regs_release();
    cb_push_back(cb_1, onetile);
    cb_push_back(cb_2, onetile);
}

/**
 * Pack a block of n tiles from consecutive DEST registers (0..block_size-1), reserve+wait+pack+push.
 * NOTE: Call after tile_regs_commit(). The order of commit and wait does not matter when adjacent
 * (they affect different threads). Commit releases the lock for math so pack can start; wait
 * ensures math is done. Prefer commit first, then wait.
 */
inline void pack_and_push_block(const uint32_t cb_output, const uint32_t block_size) {
    cb_reserve_back(cb_output, block_size);
    tile_regs_wait();
    pack_reconfig_data_format(cb_output);
    for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
        pack_tile(block_idx, cb_output);
    }
    tile_regs_release();
    cb_push_back(cb_output, block_size);
}

/**
 * Pack a block of tiles from consecutive DEST registers to a CB using L1 accumulation.
 * Does NOT reserve or push; caller must cb_reserve_back once before the first block and
 * cb_push_back once after all blocks are accumulated.
 * NOTE: Call after tile_regs_commit(). Waits for tile regs inside (same as other pack helpers).
 * Uses pack_tile with out_of_order_output so each tile writes to its CB index (dst_start_index + block_idx).
 *
 * @param cb_idx Output circular buffer (already reserved by caller for full accumulation)
 * @param first_block true for the first block (zero accumulator), false to accumulate into existing CB data
 * @param num_tiles Number of tiles to pack (consecutive registers 0..num_tiles-1)
 * @param dst_start_index First output tile index in the reserved CB region
 */
inline void pack_l1_acc_block(
    const uint32_t cb_idx, const bool first_block, const uint32_t num_tiles, const uint32_t dst_start_index) {
    tile_regs_wait();
    pack_reconfig_data_format(cb_idx);
    pack_reconfig_l1_acc(first_block ? 0 : 1U);
    for (uint32_t block_idx = 0; block_idx < num_tiles; ++block_idx) {
        pack_tile</* out_of_order_output = */ true>(block_idx, cb_idx, dst_start_index + block_idx);
    }
    pack_reconfig_l1_acc(0);
    tile_regs_release();
}

/**
 * Pack two DEST registers into two CBs using L1 accumulation.
 * Does NOT reserve or push; caller must reserve/push around the full accumulation window.
 * NOTE: Call after tile_regs_commit(). Waits for tile regs inside.
 */
inline void pack_two_l1_acc_tiles(
    const bool first_block, const uint32_t reg_0, const uint32_t cb_0, const uint32_t reg_1, const uint32_t cb_1) {
    tile_regs_wait();
    pack_reconfig_l1_acc(first_block ? 0 : 1U);
    pack_reconfig_data_format(cb_0);
    pack_tile</* out_of_order_output = */ true>(reg_0, cb_0, 0U);
    pack_reconfig_data_format(cb_1);
    pack_tile</* out_of_order_output = */ true>(reg_1, cb_1, 0U);
    pack_reconfig_l1_acc(0);
    tile_regs_release();
}

/**
 * Pack three DEST registers into three CBs using L1 accumulation.
 * Does NOT reserve or push; caller must reserve/push around the full accumulation window.
 * NOTE: Call after tile_regs_commit(). Waits for tile regs inside.
 */
inline void pack_three_l1_acc_tiles(
    const bool first_block,
    const uint32_t reg_0,
    const uint32_t cb_0,
    const uint32_t reg_1,
    const uint32_t cb_1,
    const uint32_t reg_2,
    const uint32_t cb_2) {
    tile_regs_wait();
    pack_reconfig_l1_acc(first_block ? 0 : 1U);
    pack_reconfig_data_format(cb_0);
    pack_tile</* out_of_order_output = */ true>(reg_0, cb_0, 0U);
    pack_reconfig_data_format(cb_1);
    pack_tile</* out_of_order_output = */ true>(reg_1, cb_1, 0U);
    pack_reconfig_data_format(cb_2);
    pack_tile</* out_of_order_output = */ true>(reg_2, cb_2, 0U);
    pack_reconfig_l1_acc(0);
    tile_regs_release();
}

/**
 * Pack four DEST registers into four CBs using L1 accumulation.
 * Does NOT reserve or push; caller must reserve/push around the full accumulation window.
 * NOTE: Call after tile_regs_commit(). Waits for tile regs inside.
 */
inline void pack_four_l1_acc_tiles(
    const bool first_block,
    const uint32_t reg_0,
    const uint32_t cb_0,
    const uint32_t reg_1,
    const uint32_t cb_1,
    const uint32_t reg_2,
    const uint32_t cb_2,
    const uint32_t reg_3,
    const uint32_t cb_3) {
    tile_regs_wait();
    pack_reconfig_l1_acc(first_block ? 0 : 1U);
    pack_reconfig_data_format(cb_0);
    pack_tile</* out_of_order_output = */ true>(reg_0, cb_0, 0U);
    pack_reconfig_data_format(cb_1);
    pack_tile</* out_of_order_output = */ true>(reg_1, cb_1, 0U);
    pack_reconfig_data_format(cb_2);
    pack_tile</* out_of_order_output = */ true>(reg_2, cb_2, 0U);
    pack_reconfig_data_format(cb_3);
    pack_tile</* out_of_order_output = */ true>(reg_3, cb_3, 0U);
    pack_reconfig_l1_acc(0);
    tile_regs_release();
}

/**
 * Fill DEST register i with zero.
 */
inline void zero_dst_reg(const uint32_t i) {
    constexpr float zero = 0.0f;
    fill_tile_init();
    fill_tile(i, zero);
}

// Create and push a zero tile to the specified circular buffer
inline void push_zero_tile(const uint32_t cb_id) {
    constexpr uint32_t DST_REG_ID = 0;
    tile_regs_acquire();
    zero_dst_reg(DST_REG_ID);
    tile_regs_commit();
    pack_and_push(DST_REG_ID, cb_id);
}

/**
 * Pack two blocks of n tiles from consecutive DEST registers to two output CBs, reserve+wait+pack+push.
 * NOTE: Call after tile_regs_commit(). The order of commit and wait does not matter when adjacent
 * (they affect different threads). Commit releases the lock for math so pack can start; wait
 * ensures math is done. Prefer commit first, then wait.
 */
inline void pack_and_push_two_blocks(
    const uint32_t cb_output_1, const uint32_t cb_output_2, const uint32_t block_size) {
    cb_reserve_back(cb_output_1, block_size);
    cb_reserve_back(cb_output_2, block_size);
    tile_regs_wait();
    pack_reconfig_data_format(cb_output_1);
    for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
        pack_tile(block_idx, cb_output_1);
    }
    pack_reconfig_data_format(cb_output_2);
    for (uint32_t block_idx = 0; block_idx < block_size; ++block_idx) {
        pack_tile(block_idx, cb_output_2);
    }
    tile_regs_release();
    cb_push_back(cb_output_1, block_size);
    cb_push_back(cb_output_2, block_size);
}

/**
 * Copy tiles [tile_base, tile_base + num_tiles) of the fronted source CB to the output CB (reconfig data format for
 * both; copy_tile per tile, then pack). Reserves and pushes the output; the caller waits for and pops the source.
 */
inline void copy_tiles_to_output(
    const uint32_t cb_source, const uint32_t cb_output, const uint32_t tile_base, const uint32_t num_tiles) {
    cb_reserve_back(cb_output, num_tiles);

    pack_reconfig_data_format(cb_output);
    reconfig_data_format(cb_source, cb_source);

    copy_init(cb_source);
    for (uint32_t tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        tile_regs_acquire();
        copy_tile(cb_source, tile_base + tile_idx, /* register idx */ 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(/* register idx */ 0, cb_output);
        tile_regs_release();
    }
    cb_push_back(cb_output, num_tiles);
}

/**
 * Copy tiles from source CB to output CB, waiting for and popping the source.
 * Useful for transferring intermediate results to output buffers or between compute stages.
 */
inline void pack_tiles_to_output(const uint32_t cb_source, const uint32_t cb_output, const uint32_t num_tiles) {
    cb_wait_front(cb_source, num_tiles);
    copy_tiles_to_output(cb_source, cb_output, /* tile_base */ 0U, num_tiles);
    cb_pop_front(cb_source, num_tiles);
}

// DEST[reg] = the sum of the first num_tiles tiles of cb_in, with DEST[reg + 1] as scratch. Leaves SrcA on cb_in, so
// the caller reconfigures it for its next copy.
inline void sum_tiles_to_dest(const uint32_t cb_in, const uint32_t num_tiles, const uint32_t reg) {
    const uint32_t scratch_reg = reg + 1U;
    reconfig_data_format_srca(cb_in);
    copy_init(cb_in);
    copy_tile(cb_in, /* tile_idx */ 0, reg);
    for (uint32_t tile = 1; tile < num_tiles; ++tile) {
        copy_init(cb_in);
        copy_tile(cb_in, tile, scratch_reg);
        add_binary_tile_init();
        add_binary_tile(reg, scratch_reg, reg);
    }
}
