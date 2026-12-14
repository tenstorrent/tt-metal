// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/debug/assert.h"
#include "experimental/kernel_args.h"

constexpr uint32_t NUM_TILES_IN_TILIZED_CHUNK = 32;

// pack_untilize pulls block_ct_dim tiles into DEST before packing, so block_ct_dim is bounded by
// DEST capacity (16-bit half-sync = 8 tiles; this op runs with fp32_dest_acc_en = false). The
// 32-tile-wide chunk is therefore untilized in DEST-sized sub-blocks, with block_c_index placing
// each sub-block in the correct output columns (full_ct_dim = 32) so tile ordering matches the
// legacy unpack-untilize reorg.
constexpr uint32_t UNTILIZE_SUBBLOCK_CT = 8;
constexpr uint32_t UNTILIZE_FULL_CT = NUM_TILES_IN_TILIZED_CHUNK;
constexpr uint32_t UNTILIZE_NUM_SUBBLOCKS = UNTILIZE_FULL_CT / UNTILIZE_SUBBLOCK_CT;
static_assert(UNTILIZE_FULL_CT % UNTILIZE_SUBBLOCK_CT == 0);

// Staging CB always has NUM_TILES_IN_TILIZED_CHUNK tiles; pop the full chunk to keep it clean.
FORCE_INLINE void pack_block_rows_into_tiles(uint32_t cb_in, uint32_t cb_out) {
    DataflowBuffer cb_in_obj(cb_in);
    DataflowBuffer cb_out_obj(cb_out);

    reconfig_data_format_srca(cb_in);
    pack_reconfig_data_format(cb_out);

    pack_untilize_init<UNTILIZE_SUBBLOCK_CT, UNTILIZE_FULL_CT>(cb_in, cb_out);

    cb_in_obj.wait_front(NUM_TILES_IN_TILIZED_CHUNK);
    cb_out_obj.reserve_back(NUM_TILES_IN_TILIZED_CHUNK);

    // pack_untilize_block does not offset its input read by block_c_index, so pop the input
    // incrementally; each sub-block reads the next UNTILIZE_SUBBLOCK_CT tiles (32 popped total).
    for (uint32_t b = 0; b < UNTILIZE_NUM_SUBBLOCKS; ++b) {
        pack_untilize_block<UNTILIZE_SUBBLOCK_CT, UNTILIZE_FULL_CT>(
            cb_in, /*block_rt_dim=*/1, cb_out, /*block_c_index=*/b);
        cb_in_obj.pop_front(UNTILIZE_SUBBLOCK_CT);
    }

    cb_out_obj.push_back(NUM_TILES_IN_TILIZED_CHUNK);

    pack_untilize_uninit(cb_out);
}

FORCE_INLINE void tilize_full_chunk(uint32_t cb_in, uint32_t cb_dst) {
    DataflowBuffer cb_in_obj(cb_in);
    DataflowBuffer cb_dst_obj(cb_dst);

    reconfig_data_format_srca(cb_in);
    pack_reconfig_data_format(cb_dst);

    tilize_init(cb_in, NUM_TILES_IN_TILIZED_CHUNK, cb_dst);

    cb_in_obj.wait_front(NUM_TILES_IN_TILIZED_CHUNK);
    cb_dst_obj.reserve_back(NUM_TILES_IN_TILIZED_CHUNK);

    tilize_block(cb_in, NUM_TILES_IN_TILIZED_CHUNK, cb_dst);

    cb_dst_obj.push_back(NUM_TILES_IN_TILIZED_CHUNK);
    cb_in_obj.pop_front(NUM_TILES_IN_TILIZED_CHUNK);

    tilize_uninit(cb_in, cb_dst);
}

FORCE_INLINE void copy_valid_tiles(uint32_t cb_src, uint32_t cb_dst, uint32_t num_valid_tiles) {
    DataflowBuffer cb_src_obj(cb_src);
    DataflowBuffer cb_dst_obj(cb_dst);

    cb_src_obj.wait_front(NUM_TILES_IN_TILIZED_CHUNK);

    reconfig_data_format_srca(cb_src);
    pack_reconfig_data_format(cb_dst);
    copy_init(cb_src);
#ifdef ARCH_QUASAR
    pack_init(cb_dst);
#endif

    for (uint32_t tile_idx = 0; tile_idx < num_valid_tiles; ++tile_idx) {
        cb_dst_obj.reserve_back(1);

        tile_regs_acquire();
        copy_tile(cb_src, tile_idx, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_dst);
        tile_regs_release();

        cb_dst_obj.push_back(1);
    }

    cb_src_obj.pop_front(NUM_TILES_IN_TILIZED_CHUNK);
}

// tilize_block writes 32 tiles; cb_out only has room for num_valid_tiles.
FORCE_INLINE void pack_block_tiles_into_rows(uint32_t cb_in, uint32_t cb_out, uint32_t num_valid_tiles) {
#ifdef PARTIAL_ROW
    constexpr uint32_t cb_scratch = dfb::tilize_scratch;
    if (num_valid_tiles != NUM_TILES_IN_TILIZED_CHUNK) {
        tilize_full_chunk(cb_in, cb_scratch);
        copy_valid_tiles(cb_scratch, cb_out, num_valid_tiles);
        return;
    }
#else
    // Row length is a multiple of 32 here, so every chunk is full.
    ASSERT(num_valid_tiles == NUM_TILES_IN_TILIZED_CHUNK);
#endif
    tilize_full_chunk(cb_in, cb_out);
}

FORCE_INLINE void mul(uint32_t cb_a, uint32_t cb_b, uint32_t cb_out) {
    DataflowBuffer cb_a_obj(cb_a);
    DataflowBuffer cb_b_obj(cb_b);
    DataflowBuffer cb_out_obj(cb_out);

    reconfig_data_format(cb_a, cb_b);
    pack_reconfig_data_format(cb_out);

    mul_init(cb_a, cb_b);
#ifdef ARCH_QUASAR
    // Quasar bakes the pack output buffer at init: retarget it at cb_out.
    pack_init(cb_out);
#endif

    cb_a_obj.wait_front(1);
    cb_b_obj.wait_front(1);
    cb_out_obj.reserve_back(1);

    tile_regs_acquire();
    mul_tiles(cb_a, cb_b, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();

    cb_out_obj.push_back(1);
    cb_a_obj.pop_front(1);
    cb_b_obj.pop_front(1);
}

FORCE_INLINE void sum(uint32_t cb_a, uint32_t cb_b, uint32_t cb_out) {
    DataflowBuffer cb_a_obj(cb_a);
    DataflowBuffer cb_b_obj(cb_b);
    DataflowBuffer cb_out_obj(cb_out);

    reconfig_data_format(cb_a, cb_b);
    pack_reconfig_data_format(cb_out);

    add_init(cb_a, cb_b);
#ifdef ARCH_QUASAR
    pack_init(cb_out);
#endif

    cb_a_obj.wait_front(1);
    cb_b_obj.wait_front(1);
    cb_out_obj.reserve_back(1);

    tile_regs_acquire();
    add_tiles(cb_a, cb_b, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();

    cb_out_obj.push_back(1);
    cb_a_obj.pop_front(1);
    cb_b_obj.pop_front(1);
}

FORCE_INLINE void copy(uint32_t cb_in, uint32_t cb_out) {
    DataflowBuffer cb_in_obj(cb_in);
    DataflowBuffer cb_out_obj(cb_out);

    reconfig_data_format_srca(cb_in);
    pack_reconfig_data_format(cb_out);

    copy_init(cb_in);
#ifdef ARCH_QUASAR
    pack_init(cb_out);
#endif

    cb_in_obj.wait_front(1);
    cb_out_obj.reserve_back(1);

    tile_regs_acquire();
    copy_tile(cb_in, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();

    // Don't pop the copied tile - caller can do it
    cb_out_obj.push_back(1);
}

FORCE_INLINE void compute_ht(
    uint32_t cb_a,
    uint32_t cb_bx,
    uint32_t cb_out,
    uint32_t cb_h_prev,
    uint32_t cb_ah,
    uint32_t cb_h,
    uint32_t cb_h_acc,
    uint32_t num_tiles) {
    DataflowBuffer cb_h_obj(cb_h);
    DataflowBuffer cb_h_prev_obj(cb_h_prev);
    for (uint32_t idx = 0; idx < num_tiles; idx++) {
        mul(cb_a, cb_h_prev, cb_ah);
        sum(cb_ah, cb_bx, cb_h);
        copy(cb_h, cb_h_prev);
        copy(cb_h, cb_out);  // TODO: Get rid of this extraneous copy
        cb_h_obj.pop_front(1);
    }
    copy(cb_h_prev, cb_h_acc);  // Store the last row of this tile for the next iteration

    // Remove the last hidden state; copy() above already waited for it and unpacked it.
    cb_h_prev_obj.pop_front(1);
}

void kernel_main() {
    // a and bx share the staging DFB.
    constexpr uint32_t cb_a_in = dfb::staging;
    constexpr uint32_t cb_bx_in = dfb::staging;
    constexpr uint32_t cb_h_in = dfb::h_in;
    constexpr uint32_t cb_a_tilize_in = dfb::a_tilize_in;
    constexpr uint32_t cb_bx_tilize_in = dfb::bx_tilize_in;
    constexpr uint32_t cb_h_prev = dfb::h_prev;
    constexpr uint32_t cb_ah = dfb::ah;
    constexpr uint32_t cb_h = dfb::h;
    constexpr uint32_t cb_tilize_out = dfb::tilize_out;
    constexpr uint32_t cb_out = dfb::out;
    constexpr uint32_t cb_h_acc = dfb::h_acc;
    constexpr uint32_t cb_h_final = dfb::h_final;

    const uint32_t total_tiles = get_arg(args::total_tiles);
    const uint32_t total_tiles_per_row = get_arg(args::total_tiles_per_row);
    const uint32_t total_tiles_per_col = get_arg(args::total_tiles_per_col);
    const uint32_t num_chunks_per_row = get_arg(args::num_chunks_per_row);

    DataflowBuffer cb_h_in_obj(cb_h_in);
    DataflowBuffer cb_h_acc_obj(cb_h_acc);

    compute_kernel_hw_startup(cb_a_in, cb_bx_in, cb_out);
    const uint32_t num_tiles_last_chunk = total_tiles_per_row % NUM_TILES_IN_TILIZED_CHUNK == 0
                                              ? NUM_TILES_IN_TILIZED_CHUNK
                                              : total_tiles_per_row % NUM_TILES_IN_TILIZED_CHUNK;

    // Fill initial hidden states
    for (uint32_t tilized_chunk_idx = 0; tilized_chunk_idx < num_chunks_per_row; tilized_chunk_idx++) {
        copy(cb_h_in, cb_h_acc);
        cb_h_in_obj.pop_front(1);
    }

    // For each row of tiles we want to tilize chunks of 32 tiles to pack the rows into tiles
    for (uint32_t row_idx = 0; row_idx < total_tiles_per_col; row_idx++) {
        for (uint32_t tilized_chunk_idx = 0; tilized_chunk_idx < num_chunks_per_row; tilized_chunk_idx++) {
            // Load the last row from the hidden state above this row
            copy(cb_h_acc, cb_h_prev);
            cb_h_acc_obj.pop_front(1);

            // If we don't have a full chunk (NUM_TILES_IN_TILIZED_CHUNK tiles) we should figure out how many tiles we
            // have left. This only runs 2-3 tiles per shard so no need to unroll.
            const uint32_t remaining_tiles_in_chunk =
                tilized_chunk_idx == num_chunks_per_row - 1 ? num_tiles_last_chunk : NUM_TILES_IN_TILIZED_CHUNK;

            pack_block_rows_into_tiles(cb_a_in, cb_a_tilize_in);
            pack_block_rows_into_tiles(cb_bx_in, cb_bx_tilize_in);

            compute_ht(
                cb_a_tilize_in,
                cb_bx_tilize_in,
                cb_tilize_out,
                cb_h_prev,
                cb_ah,
                cb_h,
                cb_h_acc,
                NUM_TILES_IN_TILIZED_CHUNK);

            pack_block_tiles_into_rows(cb_tilize_out, cb_out, remaining_tiles_in_chunk);
        }
    }

    // The last row's hidden state stays in h_acc's memory; hand it to the writer through the aliased h_final.
    DataflowBuffer cb_h_final_obj(cb_h_final);
    // On Quasar a pop must follow an unpack and a push must follow a pack (TEN-4746); the dummies touch no L1.
    cb_h_acc_obj.wait_front(num_chunks_per_row);
#ifdef ARCH_QUASAR
    dummy_unpack(cb_h_acc);
#endif
    cb_h_acc_obj.pop_front(num_chunks_per_row);
    cb_h_final_obj.reserve_back(num_chunks_per_row);
#ifdef ARCH_QUASAR
    dummy_pack(cb_h_final);
#endif
    cb_h_final_obj.push_back(num_chunks_per_row);
}
