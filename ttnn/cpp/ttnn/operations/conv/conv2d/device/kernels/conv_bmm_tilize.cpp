// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "internal/mod_div_lib.h"
#include "api/tile_constants.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tile_move_copy.h"
#ifdef EPILOGUE_STATS
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#endif
#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

// #include "api/debug/dprint.h"

#define DEBUG_PRINT 0

#ifdef SPLIT_READER
template <
    uint32_t in_block_w,
    uint32_t in_cb_id,
    uint32_t out_cb_id,
    bool init_tilize = true,
    bool uninit_tilize = true>
__attribute__((noinline)) void tilize_in(
#else
template <
    uint32_t in_block_w,
    uint32_t in_cb_id,
    uint32_t out_cb_id,
    bool init_tilize = true,
    bool uninit_tilize = true>
void tilize_in(
#endif
    uint32_t in_num_subblocks) {
    constexpr compute_kernel_lib::tilize_config::InitUninitMode init_uninit_mode =
        init_tilize ? (uninit_tilize ? compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit
                                     : compute_kernel_lib::tilize_config::InitUninitMode::InitOnly)
                    : (uninit_tilize ? compute_kernel_lib::tilize_config::InitUninitMode::UninitOnly
                                     : compute_kernel_lib::tilize_config::InitUninitMode::Neither);
    // Split-reader fires tilize_in twice back-to-back (first: init=true+uninit=false,
    // second: init=false+uninit=true). The second call must NOT reconfig datatypes —
    // doing so clobbers the bf16 SrcA override that fast_tilize_init installs for
    // fp32 input on BH (see _llk_unpack_fast_tilize_init_), breaking the second
    // tilize's MOP. Only reconfig on the init call; continuation reuses that state.
    constexpr auto reconfig_mode =
        init_tilize ? compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::UnpackReconfigure
                    : compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure;
    compute_kernel_lib::tilize<
        in_block_w,
        in_cb_id,
        out_cb_id,
        init_uninit_mode,
        compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
        reconfig_mode>(in_num_subblocks);
}  // tilize_in()

template <uint32_t in_cb_id, uint32_t in_block_w, uint32_t out_cb_id, typename DFBIn>
inline void tilize_single_block(DFBIn in_dfb) {
    in_dfb.wait_front(in_block_w);
    fast_tilize_block(in_cb_id, in_block_w, out_cb_id);
    in_dfb.pop_front(in_block_w);
}

template <uint32_t in_cb_id, uint32_t window_reuse_offset>
inline uint32_t update_in_cb(uint32_t in_cb_addr) {
    UNPACK((get_local_cb_interface(in_cb_id).fifo_rd_ptr = in_cb_addr));
    return in_cb_addr + window_reuse_offset;
}

template <uint32_t in_cb_id, uint32_t in_block_w, uint32_t out_cb_id, uint32_t tilized_cb_row_offset, typename DFBIn>
inline void tilize_single_block_with_out_cb_update(DFBIn in_dfb, uint32_t& out_cb_addr) {
    PACK((get_local_cb_interface(out_cb_id).fifo_wr_ptr = out_cb_addr));
    PACK((out_cb_addr += tilized_cb_row_offset));
    tilize_single_block<in_cb_id, in_block_w, out_cb_id>(in_dfb);
}

template <
    uint32_t in1_cb_id,
    uint32_t in2_cb_id,
    uint32_t in_block_w,
    uint32_t in1_num_subblocks,
    uint32_t in2_num_subblocks,
    uint32_t out_cb_id,
    uint32_t out_cb_tiles,
    uint32_t window_reuse_offset,
    uint32_t tilized_cb_row_offset,
    uint32_t tilized_cb_second_reader_offset,
    uint32_t image_width_in_tiles,
    typename DFBIn1,
    typename DFBIn2,
    typename DFBOut>
inline void tilize_in_reuse_split_reader(
    DFBIn1 in1_dfb,
    DFBIn2 in2_dfb,
    DFBOut out_dfb,
    uint32_t act_cb_start_address,
    uint32_t act_cb_second_reader_start_address) {
    // with activation reuse, the activation buffers are sized to fit one output image width only,
    // so we need to interleave waits and pops on the two buffers to allow parallelization;
    // we reserve back tilized CB to store whole act block h - and then we update write pointers so that
    // we fill in first row of the first half (NCRISC), first row of the second half (BRISC) and so on
    out_dfb.reserve_back(out_cb_tiles);
    fast_tilize_init_with_dt(in1_cb_id, in_block_w, out_cb_id);

    uint32_t in1_cb_addr = act_cb_start_address;
    uint32_t in2_cb_addr = act_cb_second_reader_start_address;

    uint32_t out_cb_addr, out_cb_addr_second_reader, out_cb_addr_init;
    PACK((out_cb_addr_init = get_local_cb_interface(out_cb_id).fifo_wr_ptr));
    PACK((out_cb_addr = out_cb_addr_init));
    PACK((out_cb_addr_second_reader = out_cb_addr_init + tilized_cb_second_reader_offset));

    constexpr uint32_t min_num_subblocks =
        in1_num_subblocks > in2_num_subblocks ? in2_num_subblocks : in1_num_subblocks;
    constexpr uint32_t min_num_image_rows = min_num_subblocks / image_width_in_tiles;
    constexpr uint32_t leftover_in1 = in1_num_subblocks - min_num_image_rows * image_width_in_tiles;
    constexpr uint32_t leftover_in2 = in2_num_subblocks - min_num_image_rows * image_width_in_tiles;
    constexpr uint32_t max_leftover = leftover_in1 > leftover_in2 ? leftover_in1 : leftover_in2;

    // process minimum number of image rows for both readers in the same loop
    for (uint32_t image_row = 0; image_row < min_num_image_rows; ++image_row) {
        // each time we start processing a new image row, we need to update the read pointer to the appropriate offset
        // from the start of the CB to match the reader behavior
        in1_cb_addr = update_in_cb<in1_cb_id, window_reuse_offset>(in1_cb_addr);
        in2_cb_addr = update_in_cb<in2_cb_id, window_reuse_offset>(in2_cb_addr);
        for (uint32_t image_col = 0; image_col < image_width_in_tiles; ++image_col) {
            tilize_single_block_with_out_cb_update<in1_cb_id, in_block_w, out_cb_id, tilized_cb_row_offset>(
                in1_dfb, out_cb_addr);
            tilize_single_block_with_out_cb_update<in2_cb_id, in_block_w, out_cb_id, tilized_cb_row_offset>(
                in2_dfb, out_cb_addr_second_reader);
        }
    }

    // leftover image rows if one reader had more rows than the other
    in1_cb_addr = update_in_cb<in1_cb_id, window_reuse_offset>(in1_cb_addr);
    in2_cb_addr = update_in_cb<in2_cb_id, window_reuse_offset>(in2_cb_addr);
    for (uint32_t image_col = 0; image_col < max_leftover; ++image_col) {
        if (image_col < leftover_in1) {
            tilize_single_block_with_out_cb_update<in1_cb_id, in_block_w, out_cb_id, tilized_cb_row_offset>(
                in1_dfb, out_cb_addr);

            if (image_col == image_width_in_tiles - 1) {
                in1_cb_addr = update_in_cb<in1_cb_id, window_reuse_offset>(in1_cb_addr);
            }
        }

        if (image_col < leftover_in2) {
            tilize_single_block_with_out_cb_update<in2_cb_id, in_block_w, out_cb_id, tilized_cb_row_offset>(
                in2_dfb, out_cb_addr_second_reader);

            if (image_col == image_width_in_tiles - 1) {
                in2_cb_addr = update_in_cb<in2_cb_id, window_reuse_offset>(in2_cb_addr);
            }
        }
    }

    // Restore fifo_wr_ptr to the reserved-region base so push_back advances from a
    // known starting point. Without this, push_back's fifo_wr_ptr += num_words
    // starts from whichever mid-region offset the last tilize_single_block left
    // and trips the LLK bounds assert (see GH #42510).
    PACK((get_local_cb_interface(out_cb_id).fifo_wr_ptr = out_cb_addr_init));
    out_dfb.push_back(out_cb_tiles);
    fast_tilize_uninit(in2_cb_id, out_cb_id, in_block_w);
}

template <uint32_t out_subblock_w, uint32_t out_block_w, typename DFBInterm, typename DFBOut>
inline void reblock_and_untilize(
    DFBInterm interm_dfb,
    DFBOut out_dfb,
    uint32_t num_out_subblocks_in_col,
    uint32_t out_subblock_num_tiles,
    uint32_t out_subblock_h) {
    const uint32_t interm_cb_id = interm_dfb.get_id();
    const uint32_t out_cb_id = out_dfb.get_id();
    uint32_t num_tiles_in_row_of_subblocks = mulsi3(out_subblock_num_tiles, num_out_subblocks_in_col);
    interm_dfb.wait_front(num_tiles_in_row_of_subblocks);
    uint32_t within_block_index = 0;
    for (uint32_t h = 0; h < out_subblock_h; h++) {
        uint32_t block_offset = 0;
        out_dfb.reserve_back(out_block_w);
        for (uint32_t n = 0; n < num_out_subblocks_in_col; n++) {
            tile_regs_acquire();
            for (uint32_t w = 0; w < out_subblock_w; w++) {
                uint32_t tile_index = block_offset + within_block_index + w;
                copy_tile(interm_cb_id, tile_index, w);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<out_subblock_w, out_block_w>(out_cb_id, 1, n);
            tile_regs_release();
            block_offset += out_subblock_num_tiles;
        }
        out_dfb.push_back(out_block_w);
        within_block_index += out_subblock_w;
    }
    interm_dfb.pop_front(num_tiles_in_row_of_subblocks);
}

#ifdef EPILOGUE_STATS
// Epilogue stats: the column sums of x and of x * x of every output tile go to rows 0 of stats tiles col and
// STATS_NTILES + col (packer L1 accumulation, in output tile order). Each reduce lands in its own dst tile, so the sums
// are packer fp32 sums of single-tile reduces. The helpers leave L1 accumulation off; the matmul loop sets it again
// before its next pack.

// The scratch CB is reserved, pushed and popped whole on every use, so its pointers are back at page 0 each time and
// the tile indices below never run past its end.

// One tile of the core's last, partial tile row: rows at or past valid_rows (shard padding past the image) are masked
// out first, so this tile runs its own mul / reduce inits.
template <uint32_t out_cb, uint32_t scratch_pages>
ALWI void epilogue_stats_masked_tile(uint32_t tile, uint32_t col) {
    tile_regs_acquire();
    reconfig_data_format(out_cb, STATS_MASK_CB);
    mul_init(out_cb, STATS_MASK_CB);
    mul_tiles(out_cb, STATS_MASK_CB, tile, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(STATS_SCRATCH_CB);
    pack_reconfig_l1_acc(0);
    cb_reserve_back(STATS_SCRATCH_CB, scratch_pages);
    pack_tile(0, STATS_SCRATCH_CB);
    cb_push_back(STATS_SCRATCH_CB, scratch_pages);
    tile_regs_release();
    cb_wait_front(STATS_SCRATCH_CB, scratch_pages);
    tile_regs_acquire();
    reconfig_data_format(STATS_SCRATCH_CB, STATS_SCALER_CB);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(STATS_SCRATCH_CB, STATS_SCALER_CB, STATS_CB);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(STATS_SCRATCH_CB, STATS_SCALER_CB, 0, 0, 0);
    reduce_uninit();
    reconfig_data_format(STATS_SCRATCH_CB, STATS_SCRATCH_CB);
    mul_init(STATS_SCRATCH_CB, STATS_SCRATCH_CB);
    mul_tiles(STATS_SCRATCH_CB, STATS_SCRATCH_CB, 0, 0, 1);
    cb_pop_front(STATS_SCRATCH_CB, scratch_pages);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(STATS_CB);
    pack_reconfig_l1_acc(1);
    pack_tile<true>(0, STATS_CB, col);
    pack_reconfig_data_format(STATS_SCRATCH_CB);
    pack_reconfig_l1_acc(0);
    cb_reserve_back(STATS_SCRATCH_CB, scratch_pages);
    pack_tile(1, STATS_SCRATCH_CB);
    cb_push_back(STATS_SCRATCH_CB, scratch_pages);
    tile_regs_release();
    tile_regs_acquire();
    cb_wait_front(STATS_SCRATCH_CB, scratch_pages);
    reconfig_data_format(STATS_SCRATCH_CB, STATS_SCALER_CB);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(STATS_SCRATCH_CB, STATS_SCALER_CB, STATS_CB);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(STATS_SCRATCH_CB, STATS_SCALER_CB, 0, 0, 0);
    reduce_uninit();
    cb_pop_front(STATS_SCRATCH_CB, scratch_pages);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(STATS_CB);
    pack_reconfig_l1_acc(1);
    pack_tile<true>(0, STATS_CB, STATS_NTILES + col);
    tile_regs_release();
    pack_reconfig_l1_acc(0);
}

// rows full tile rows of one subblock (row-major from tile0, sb_w wide): one mul init for all the squares, one reduce
// init for both sums, one pack window per tile row (each window packs sb_w different stats tiles).
template <uint32_t out_cb, uint32_t sb_w, uint32_t scratch_pages>
ALWI void epilogue_stats_full_rows(uint32_t tile0, uint32_t rows, uint32_t col0) {
    const uint32_t ntiles = rows * sb_w;
    tile_regs_acquire();
    reconfig_data_format(out_cb, out_cb);
    mul_init(out_cb, out_cb);
    for (uint32_t k = 0; k < ntiles; ++k) {
        mul_tiles(out_cb, out_cb, tile0 + k, tile0 + k, k);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(STATS_SCRATCH_CB);
    pack_reconfig_l1_acc(0);
    cb_reserve_back(STATS_SCRATCH_CB, scratch_pages);
    for (uint32_t k = 0; k < ntiles; ++k) {
        pack_tile(k, STATS_SCRATCH_CB);
    }
    cb_push_back(STATS_SCRATCH_CB, scratch_pages);
    tile_regs_release();

    reconfig_data_format(out_cb, STATS_SCALER_CB);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(out_cb, STATS_SCALER_CB, STATS_CB);
    pack_reconfig_data_format(STATS_CB);
    pack_reconfig_l1_acc(1);
    for (uint32_t h = 0; h < rows; ++h) {
        tile_regs_acquire();
        for (uint32_t w = 0; w < sb_w; ++w) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(out_cb, STATS_SCALER_CB, tile0 + h * sb_w + w, 0, w);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t w = 0; w < sb_w; ++w) {
            pack_tile<true>(w, STATS_CB, col0 + w);
        }
        tile_regs_release();
    }
    cb_wait_front(STATS_SCRATCH_CB, scratch_pages);
    reconfig_data_format_srca(out_cb, STATS_SCRATCH_CB);
    for (uint32_t h = 0; h < rows; ++h) {
        tile_regs_acquire();
        for (uint32_t w = 0; w < sb_w; ++w) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(STATS_SCRATCH_CB, STATS_SCALER_CB, h * sb_w + w, 0, w);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t w = 0; w < sb_w; ++w) {
            pack_tile<true>(w, STATS_CB, STATS_NTILES + col0 + w);
        }
        tile_regs_release();
    }
    cb_pop_front(STATS_SCRATCH_CB, scratch_pages);
    reduce_uninit();
    pack_reconfig_l1_acc(0);
}

// The stats of one output block (num_sb_h x num_sb_w subblocks of sb_h x sb_w tiles, pushed subblock by subblock from
// first_tile; the output CB is the core's whole shard, popped only after the kernel). Called once per block, so the
// caller restores its own init once per block.
template <uint32_t out_cb, uint32_t num_sb_h, uint32_t num_sb_w, uint32_t sb_h, uint32_t sb_w>
ALWI void epilogue_stats_block(uint32_t first_tile, uint32_t col_base, uint32_t row_base, uint32_t valid_rows) {
    constexpr uint32_t sb_tiles = sb_h * sb_w;
    constexpr uint32_t scratch_pages = sb_tiles > 2 ? sb_tiles : 2;  // the host sizes STATS_SCRATCH the same
    cb_wait_front(out_cb, first_tile + num_sb_h * num_sb_w * sb_tiles);
    const uint32_t valid_tile_rows = valid_rows / tt::constants::TILE_HEIGHT;
    const bool has_partial_row = valid_rows % tt::constants::TILE_HEIGHT != 0;
    for (uint32_t i = 0; i < num_sb_h; ++i) {
        const uint32_t row0 = row_base + i * sb_h;
        const uint32_t rows_left = valid_tile_rows > row0 ? valid_tile_rows - row0 : 0;
        const uint32_t full_rows = rows_left < sb_h ? rows_left : sb_h;
        const bool partial = has_partial_row && full_rows < sb_h && row0 + full_rows == valid_tile_rows;
        for (uint32_t j = 0; j < num_sb_w; ++j) {
            const uint32_t tile0 = first_tile + (i * num_sb_w + j) * sb_tiles;
            const uint32_t col0 = col_base + j * sb_w;
            if (full_rows > 0) {
                epilogue_stats_full_rows<out_cb, sb_w, scratch_pages>(tile0, full_rows, col0);
            }
            if (partial) {
                for (uint32_t w = 0; w < sb_w; ++w) {
                    epilogue_stats_masked_tile<out_cb, scratch_pages>(tile0 + full_rows * sb_w + w, col0 + w);
                }
            }
        }
    }
}
#endif

void kernel_main() {
    constexpr uint32_t in0_block_w = get_compile_time_arg_val(0);        // inner block size in tiles
    constexpr uint32_t in0_num_subblocks = get_compile_time_arg_val(1);  // outer row block size (in inner row blocks)
    constexpr uint32_t in0_block_num_tiles =
        get_compile_time_arg_val(2);  // out_subblock_h*in0_block_w*in0_num_subblocks;
    constexpr uint32_t in0_subblock_num_tiles = get_compile_time_arg_val(3);  // out_subblock_h*in0_block_w
    constexpr uint32_t reader_num_h_subblocks = get_compile_time_arg_val(4);
    constexpr uint32_t in1_num_subblocks =
        get_compile_time_arg_val(5);  // outer column block size (in inner column blocks)
    constexpr uint32_t in1_block_num_tiles =
        get_compile_time_arg_val(6);                               // out_subblock_w*in0_block_w* in1_num_subblocks;
    constexpr uint32_t in1_block_w = get_compile_time_arg_val(7);  // out_subblock_w*in1_num_subblocks
    // if these are not defined as volatile, it causes code size for TRISC2 to be too large if num_blocks > 1
    constexpr uint32_t in0_num_blocks_h = get_compile_time_arg_val(8);
    constexpr uint32_t in0_num_blocks_w = get_compile_time_arg_val(9);
    constexpr uint32_t in1_num_blocks_w = get_compile_time_arg_val(10);
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(11);          // inner row block size in tiles
    constexpr uint32_t out_subblock_w = get_compile_time_arg_val(12);          // inner column block size in tiles
    constexpr uint32_t out_subblock_num_tiles = get_compile_time_arg_val(13);  // out_subblock_h * out_subblock_w;
    constexpr bool height_sharded = get_compile_time_arg_val(14);
    constexpr bool untilize_out = get_compile_time_arg_val(15);
    constexpr uint32_t in0_cb_id = get_compile_time_arg_val(18);
    constexpr uint32_t in1_cb_id = get_compile_time_arg_val(19);
    constexpr uint32_t in0_pretilize_cb_id = get_compile_time_arg_val(20);
    constexpr uint32_t in0_cb_second_reader_id = get_compile_time_arg_val(21);
    constexpr uint32_t matmul_partials_cb = get_compile_time_arg_val(22);
    constexpr uint32_t tilized_in0_cb_id = get_compile_time_arg_val(23);
    constexpr uint32_t out_cb_id = get_compile_time_arg_val(24);
    constexpr uint32_t in0_nblocks_w_tilize = get_compile_time_arg_val(25);
    constexpr bool check_skip_compute = get_compile_time_arg_val(26);
    constexpr bool pack_relu = get_compile_time_arg_val(27);
    constexpr bool packer_untilize = get_compile_time_arg_val(28);
    constexpr bool packer_l1_acc = get_compile_time_arg_val(29);
    constexpr bool fuse_bias = get_compile_time_arg_val(30);
    constexpr bool split_reader = get_compile_time_arg_val(31);
    constexpr bool activation_reuse = get_compile_time_arg_val(32);

    constexpr uint32_t image_width_in_tiles = get_compile_time_arg_val(33);
    constexpr uint32_t window_reuse_offset = get_compile_time_arg_val(34);
    constexpr uint32_t tilized_cb_row_offset = get_compile_time_arg_val(35);
    constexpr uint32_t tilized_cb_second_reader_offset = get_compile_time_arg_val(36);
    constexpr bool split_reader_cb_shared = get_compile_time_arg_val(37) == 1;

    constexpr uint32_t out_block_num_tiles = in0_num_subblocks * in1_num_subblocks * out_subblock_num_tiles;
    constexpr uint32_t out_block_w = in1_block_w;

    constexpr uint32_t untilize_mode_out_cb_id = untilize_out ? matmul_partials_cb : out_cb_id;

    uint32_t bias_block_offset = 0;
    constexpr uint32_t bias_ntiles_w = get_compile_time_arg_val(16);
    constexpr uint32_t bias_cb_id = get_compile_time_arg_val(17);
    constexpr uint32_t mm_out_cb_id = fuse_bias ? matmul_partials_cb : untilize_mode_out_cb_id;

    constexpr uint32_t mm_in0_cb_id = height_sharded ? tilized_in0_cb_id : in0_cb_id;

    constexpr uint32_t in0_num_subblocks_read_last =
        (split_reader && !split_reader_cb_shared) ? reader_num_h_subblocks / 2 : 0;
    constexpr uint32_t in0_num_subblocks_read = reader_num_h_subblocks - in0_num_subblocks_read_last;

    // if activation reuse is enabled, we need to update read pointers of the act buffers
    // each time we pass on to the new output image row to match the reader behavior
    uint32_t act_cb_start_address = activation_reuse ? get_local_cb_interface(in0_cb_id).fifo_rd_ptr : 0;
    const uint32_t out_cb_tiles =
        activation_reuse ? in0_block_w * (in0_num_subblocks_read + in0_num_subblocks_read_last) : 0;
    const uint32_t tilized_cb_start_address =
        activation_reuse ? get_local_cb_interface(tilized_in0_cb_id).fifo_wr_ptr : 0;
    const uint32_t act_cb_second_reader_start_address =
        activation_reuse ? get_local_cb_interface(in0_cb_second_reader_id).fifo_rd_ptr : 0;

    // For block sharded conv2d, compute kernels may be scheduled on cores that only need tilize
    // operations (input grid) while actual matmul occurs on different cores (output grid).
    // Skip dummy compute operations when possible to reduce di/dt issues, but allow dummy
    // tilize operations on cores without input data for code simplicity.
    bool skip_compute = false;
    if constexpr (check_skip_compute) {
        skip_compute = (bool)get_arg_val<uint32_t>(0);
    }

    DataflowBuffer dfb_in0(in0_cb_id);
    DataflowBuffer dfb_in0_second_reader(in0_cb_second_reader_id);
    DataflowBuffer dfb_tilized_in0(tilized_in0_cb_id);
    DataflowBuffer dfb_mm_in0(mm_in0_cb_id);
    DataflowBuffer dfb_in1(in1_cb_id);
    DataflowBuffer dfb_matmul_partials(matmul_partials_cb);
    DataflowBuffer dfb_mm_out(mm_out_cb_id);
    DataflowBuffer dfb_out(out_cb_id);
    DataflowBuffer dfb_bias(bias_cb_id);
    DataflowBuffer dfb_untilize_mode_out(untilize_mode_out_cb_id);

    compute_kernel_hw_startup<SrcOrder::Reverse>(mm_in0_cb_id, in1_cb_id, out_cb_id);
#ifdef EPILOGUE_STATS
    // The only compute runtime arg with epilogue stats (the host keeps the output on the input cores, so there is no
    // skip-compute arg): this core's output rows that are image pixels.
    const uint32_t stats_valid_rows = get_arg_val<uint32_t>(0);
    uint32_t stats_tiles_pushed = 0;
    cb_reserve_back(STATS_CB, 2 * STATS_NTILES);
    cb_wait_front(STATS_SCALER_CB, 1);
    cb_wait_front(STATS_MASK_CB, 1);
#endif
    matmul_block_init(mm_in0_cb_id, in1_cb_id, false, out_subblock_w, out_subblock_h, in0_block_w);
#ifdef SFPU_OP_INIT_ACTIVATION
    SFPU_OP_INIT_ACTIVATION
#endif
    // in1 num blocks w is the outer loop. Output blocks are computed in col major order.
    for (uint32_t in1_block_w_i = 0; in1_block_w_i < in1_num_blocks_w; ++in1_block_w_i) {
        for (uint32_t in0_block_h_i = 0; in0_block_h_i < in0_num_blocks_h; ++in0_block_h_i) {
            if constexpr (pack_relu) {
                // for each output block we start we relu disabled so that intermediate results are not relu'd
                pack_relu_config(ReluConfig::none());
            }
            for (uint32_t in0_block_w_i = 0; in0_block_w_i < in0_num_blocks_w; ++in0_block_w_i) {
                const bool last_inner_dim_block = (in0_block_w_i == in0_num_blocks_w - 1);
                const bool reload_partials =
                    in0_block_w_i > 0 && (!packer_l1_acc || (!fuse_bias && last_inner_dim_block));
                const uint32_t curr_matmul_out_cb =
                    last_inner_dim_block && !fuse_bias ? mm_out_cb_id : matmul_partials_cb;
                if constexpr (!height_sharded) {
                    if (in0_block_w_i % in0_nblocks_w_tilize == 0) {
                        if constexpr (pack_relu && !fuse_bias) {
                            if (last_inner_dim_block) {
                                // if last block we pack the final result with relu enabled
                                pack_relu_config(ReluConfig::none());
                            }
                        }
                        if constexpr (packer_l1_acc) {
                            // curr_matmul_out_cb is the upcoming pack target, not necessarily PACK's current format.
                            // After K0, PACK is configured for partials until this tilize starts.
                            if (in0_block_w_i == 0) {
                                pack_reconfig_data_format(tilized_in0_cb_id);
                            } else {
                                pack_reconfig_data_format(matmul_partials_cb, tilized_in0_cb_id);
                            }
                            pack_reconfig_l1_acc(0);
                        }
                        tilize_in<
                            in0_block_w,
                            in0_pretilize_cb_id,
                            tilized_in0_cb_id,
                            true,
                            !split_reader || split_reader_cb_shared>(in0_num_subblocks_read);

                        if constexpr (split_reader && !split_reader_cb_shared) {
                            tilize_in<in0_block_w, in0_cb_second_reader_id, tilized_in0_cb_id, false, true>(
                                in0_num_subblocks_read_last);
                        }
                        reconfig_data_format(in0_pretilize_cb_id, in1_cb_id, in0_pretilize_cb_id, in0_cb_id);
                        matmul_block_init(in0_cb_id, in1_cb_id, false, out_subblock_w, out_subblock_h, in0_block_w);
                    }
                } else {
                    if constexpr (pack_relu && !fuse_bias) {
                        if (last_inner_dim_block) {
                            // if last block we pack the final result with relu enabled
                            pack_relu_config(ReluConfig::none());
                        }
                    }
                    if constexpr (packer_l1_acc) {
                        // curr_matmul_out_cb is the upcoming pack target, not necessarily PACK's current format.
                        // After K0, PACK is configured for partials until this tilize starts.
                        if (in0_block_w_i == 0) {
                            pack_reconfig_data_format(tilized_in0_cb_id);
                        } else {
                            pack_reconfig_data_format(matmul_partials_cb, tilized_in0_cb_id);
                        }
                        pack_reconfig_l1_acc(0);
                    }

                    if constexpr (!activation_reuse) {
                        tilize_in<in0_block_w, in0_cb_id, tilized_in0_cb_id, true, !split_reader>(
                            in0_num_subblocks_read);
                    }

                    if constexpr (split_reader) {
                        if constexpr (!activation_reuse) {
                            tilize_in<in0_block_w, in0_cb_second_reader_id, tilized_in0_cb_id, false, true>(
                                in0_num_subblocks_read_last);
                        } else {
                            PACK((get_local_cb_interface(tilized_in0_cb_id).fifo_wr_ptr = tilized_cb_start_address));
                            tilize_in_reuse_split_reader<
                                in0_cb_id,
                                in0_cb_second_reader_id,
                                in0_block_w,
                                in0_num_subblocks_read,
                                in0_num_subblocks_read_last,
                                tilized_in0_cb_id,
                                out_cb_tiles,
                                window_reuse_offset,
                                tilized_cb_row_offset,
                                tilized_cb_second_reader_offset,
                                image_width_in_tiles>(
                                dfb_in0,
                                dfb_in0_second_reader,
                                dfb_tilized_in0,
                                act_cb_start_address,
                                act_cb_second_reader_start_address);
                        }
                    }

                    reconfig_data_format(in0_cb_id, in1_cb_id, in0_cb_id, mm_in0_cb_id);
                    matmul_block_init(mm_in0_cb_id, in1_cb_id, false, out_subblock_w, out_subblock_h, in0_block_w);
                }

                dfb_mm_in0.wait_front(in0_block_num_tiles);

                uint32_t in0_index_subblock_offset = 0;
                if constexpr (check_skip_compute) {
                    if (skip_compute) {
                        dfb_mm_in0.pop_front(in0_block_num_tiles);
                        continue;
                    }
                }

                dfb_in1.wait_front(in1_block_num_tiles);

                if (last_inner_dim_block) {
                    if constexpr (!fuse_bias) {
                        if constexpr (pack_relu) {
                            // if last block we pack the final result with relu enabled
                            pack_relu_config(ReluConfig::zero());
                        }
                    }
                }

                if constexpr (packer_l1_acc) {
                    pack_reconfig_data_format(curr_matmul_out_cb);
                }
                for (uint32_t in0_subblock_i = 0; in0_subblock_i < in0_num_subblocks; ++in0_subblock_i) {
                    uint32_t in1_index_subblock_offset = 0;
                    for (uint32_t in1_subblock_i = 0; in1_subblock_i < in1_num_subblocks; ++in1_subblock_i) {
                        if (reload_partials) {
                            // Reconfigure input
                            reconfig_data_format_srca(in1_cb_id, matmul_partials_cb);
                            copy_init(matmul_partials_cb);
                            dfb_matmul_partials.wait_front(out_subblock_num_tiles);
                            tile_regs_acquire();

                            uint32_t start_dst_index = 0;
                            uint32_t start_tile_index = 0;
                            copy_block(
                                matmul_partials_cb, start_tile_index, start_dst_index, out_subblock_num_tiles);

                            dfb_matmul_partials.pop_front(out_subblock_num_tiles);
                            // Reconfigure srcA back
                            reconfig_data_format_srca(matmul_partials_cb, in1_cb_id);
                            matmul_block_init(
                                mm_in0_cb_id, in1_cb_id, false, out_subblock_w, out_subblock_h, in0_block_w);
                        } else {
                            // just acquire
                            tile_regs_acquire();
                        }

                        // Compute output sub-block
                        uint32_t dst_index =
                            0;  // start at 0, each call to matmul_block internally increments dst_index
                        uint32_t in0_index = in0_index_subblock_offset;  // offset into in0 block
                        uint32_t in1_index = in1_index_subblock_offset;  // offset into in1 block
                        // inner dim that we accumulate is the inner dim of in0/in1, which is in0_block_w
                        for (uint32_t inner_dim_idx = 0; inner_dim_idx < in0_block_w; inner_dim_idx++) {
                            // matmul outer product of (out_subblock_h x out_subblock_w) tiles that fill dst
                            // accumulation is done by iterating matmul_block across inner dim
                            // in0_block_w is passed as innder dim (kt) to matmul_block, internally used to stride in0
                            matmul_block(
                                mm_in0_cb_id,
                                in1_cb_id,
                                in0_index,
                                in1_index,
                                dst_index,
                                false,
                                out_subblock_w,
                                out_subblock_h,
                                in0_block_w);
                            in0_index++;               // stride right by 1
                            in1_index += in1_block_w;  // to stride down by 1 need to stride by in_per_core_w (should be
                                                       // called in1_block_w)
                        }

#ifdef SFPU_OP_INIT_ACTIVATION
                        if constexpr (!fuse_bias) {
                            if (last_inner_dim_block) {
                                for (uint32_t i = 0; i < out_subblock_num_tiles; ++i) {
                                    SFPU_OP_FUNC_ACTIVATION
                                }
                            }
                        }
#endif
                        tile_regs_commit();
                        auto curr_out_dfb = curr_matmul_out_cb == matmul_partials_cb ? dfb_matmul_partials : dfb_mm_out;
                        curr_out_dfb.reserve_back(out_subblock_num_tiles);
                        tile_regs_wait();

                        if constexpr (packer_l1_acc) {
                            pack_reconfig_l1_acc(in0_block_w_i == 0 || reload_partials ? 0 : 1);
                        }

                        uint32_t start_dst_index = 0;
                        pack_block(start_dst_index, curr_matmul_out_cb, out_subblock_num_tiles);

                        tile_regs_release();
                        curr_out_dfb.push_back(out_subblock_num_tiles);

                        in1_index_subblock_offset += out_subblock_w;
                    }  // for in1_num_subblocks
                    in0_index_subblock_offset += in0_subblock_num_tiles;
                }
#ifdef EPILOGUE_STATS
                if constexpr (!fuse_bias && !untilize_out) {
                    if (last_inner_dim_block) {
                        epilogue_stats_block<
                            out_cb_id,
                            in0_num_subblocks,
                            in1_num_subblocks,
                            out_subblock_h,
                            out_subblock_w>(
                            stats_tiles_pushed,
                            in1_block_w_i * in1_block_w,
                            in0_block_h_i * in0_num_subblocks * out_subblock_h,
                            stats_valid_rows);
                        stats_tiles_pushed += out_block_num_tiles;
                        reconfig_data_format(in1_cb_id, mm_in0_cb_id);
                        matmul_block_init(mm_in0_cb_id, in1_cb_id, false, out_subblock_w, out_subblock_h, in0_block_w);
                        pack_reconfig_data_format(mm_out_cb_id);
                    }
                }
#endif
                if constexpr (packer_l1_acc) {
                    const bool keep_partials =
                        last_inner_dim_block || (!fuse_bias && in0_block_w_i == in0_num_blocks_w - 2);
                    if (curr_matmul_out_cb == matmul_partials_cb && !keep_partials) {
                        // The logical partials FIFO is exactly one output block. Releasing the completed block makes
                        // the next K pass wrap naturally to the same physical addresses for packer accumulation.
                        dfb_matmul_partials.wait_front(out_block_num_tiles);
                        dfb_matmul_partials.pop_front(out_block_num_tiles);
                    }
                }

                dfb_mm_in0.pop_front(in0_block_num_tiles);
                dfb_in1.pop_front(in1_block_num_tiles);
            }  // for in0_num_blocks_w
            if constexpr (check_skip_compute) {
                if (skip_compute) {
                    continue;
                }
            }
            if constexpr (fuse_bias) {
                if constexpr (pack_relu) {
                    // if last block we pack the final result with relu enabled
                    pack_relu_config(ReluConfig::zero());
                }
                pack_reconfig_data_format(matmul_partials_cb, untilize_mode_out_cb_id);
                if constexpr (packer_l1_acc) {
                    pack_reconfig_l1_acc(0);
                }
                reconfig_data_format(in1_cb_id, matmul_partials_cb, mm_in0_cb_id, bias_cb_id);
                add_bcast_rows_init(matmul_partials_cb, bias_cb_id);

                dfb_bias.wait_front(bias_ntiles_w);
                dfb_matmul_partials.wait_front(out_block_num_tiles);
                for (uint32_t in0_subblock_i = 0; in0_subblock_i < in0_num_subblocks; ++in0_subblock_i) {
                    uint32_t in1_index_subblock_offset = 0;
                    for (uint32_t in1_subblock_i = 0; in1_subblock_i < in1_num_subblocks; ++in1_subblock_i) {
                        tile_regs_acquire();
                        uint32_t i = 0;
                        for (uint32_t h = 0; h < out_subblock_h; ++h) {
                            uint32_t bcast_tile_i = bias_block_offset + in1_index_subblock_offset;
                            for (uint32_t w = 0; w < out_subblock_w; ++w) {
                                add_tiles_bcast_rows(matmul_partials_cb, bias_cb_id, i, bcast_tile_i, i);
                                ++bcast_tile_i;
                                ++i;
                            }
                        }

#ifdef SFPU_OP_INIT_ACTIVATION
                        for (uint32_t i = 0; i < out_subblock_num_tiles; ++i) {
                            SFPU_OP_FUNC_ACTIVATION
                        }
#endif
                        tile_regs_commit();
                        // do not pop front bias as it may be used again for subsequent blocks
                        dfb_matmul_partials.pop_front(out_subblock_num_tiles);

                        dfb_untilize_mode_out.reserve_back(out_subblock_num_tiles);
                        tile_regs_wait();
                        for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                            pack_tile(i, untilize_mode_out_cb_id);
                        }
                        tile_regs_release();
                        dfb_untilize_mode_out.push_back(out_subblock_num_tiles);

                        in1_index_subblock_offset += out_subblock_w;
                    }  // for in1_num_subblocks
                }  // in0_num_subblocks
#ifdef EPILOGUE_STATS
                if constexpr (!untilize_out) {
                    epilogue_stats_block<
                        out_cb_id,
                        in0_num_subblocks,
                        in1_num_subblocks,
                        out_subblock_h,
                        out_subblock_w>(
                        stats_tiles_pushed,
                        in1_block_w_i * in1_block_w,
                        in0_block_h_i * in0_num_subblocks * out_subblock_h,
                        stats_valid_rows);
                    stats_tiles_pushed += out_block_num_tiles;
                    reconfig_data_format(matmul_partials_cb, bias_cb_id);
                    pack_reconfig_data_format(untilize_mode_out_cb_id);
                }
#endif
            }
            if constexpr (untilize_out) {
                if constexpr (packer_l1_acc) {
                    pack_reconfig_data_format(matmul_partials_cb, out_cb_id);
                    pack_reconfig_l1_acc(0);
                }
                if constexpr (pack_relu) {
                    pack_relu_config(ReluConfig::none());
                }
                if constexpr (!fuse_bias) {
                    reconfig_data_format_srca(in1_cb_id, matmul_partials_cb);
                }

                if constexpr (packer_untilize) {
                    pack_untilize_dest_init<out_subblock_w, out_block_w>(out_cb_id);
                    copy_init(matmul_partials_cb);
                    for (uint32_t in0_subblock_i = 0; in0_subblock_i < in0_num_subblocks; ++in0_subblock_i) {
                        reblock_and_untilize<out_subblock_w, out_block_w>(
                            dfb_matmul_partials, dfb_out, in1_num_subblocks, out_subblock_num_tiles, out_subblock_h);
                    }
                    pack_untilize_uninit(matmul_partials_cb);
                } else {
                    // Flatten nested loops into single iteration count: in0_num_subblocks * out_subblock_h
                    compute_kernel_lib::untilize<
                        out_block_w,
                        matmul_partials_cb,
                        out_cb_id,
                        compute_kernel_lib::untilize_config::InitUninitMode::InitAndUninit,
                        compute_kernel_lib::untilize_config::WaitMode::WaitBlock,
                        compute_kernel_lib::untilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(
                        in0_num_subblocks * out_subblock_h);
                }
            }
            if constexpr ((in1_num_blocks_w > 1 || in0_num_blocks_h > 1)) {
                if constexpr (fuse_bias) {
                    reconfig_data_format(matmul_partials_cb, in1_cb_id, bias_cb_id, mm_in0_cb_id);
                } else {
                    reconfig_data_format_srca(matmul_partials_cb, in1_cb_id);
                }
            }
        }  // for in0_num_blocks_h
        if constexpr (fuse_bias) {
            bias_block_offset += in1_block_w;
        }
    }  // for in1_num_blocks_w
    if constexpr (fuse_bias) {
        // The bias row is pushed once by the reader and re-waited by every output block that folds
        // it in, so it is popped once here rather than per block. Cores that skip compute never
        // reach that wait, so they must not pop either.
        if (!skip_compute) {
            dfb_bias.pop_front(bias_ntiles_w);
        }
    }
#ifdef EPILOGUE_STATS
    cb_pop_front(STATS_SCALER_CB, 1);
    cb_pop_front(STATS_MASK_CB, 1);
    cb_push_back(STATS_CB, 2 * STATS_NTILES);
#endif
}  // void kernel_main()
