// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Matmul fused with an optional tilize of input 0 (define TILIZE_IN=1) and an optional untilize of the output (define
// UNTILIZE_OUT=1).
//
// DataflowBuffer bindings: "in0" / "in1" (consumer) and "out" (producer), plus the intermediate buffers below. This
// kernel both fills and drains each intermediate (a self-loop), so each one is bound twice: as producer under the
// name given here and as consumer under that name with an "_in" suffix. As in dfb_t6_intra_2_0.cpp the kernel refers
// to a self-loop buffer through the producer name only.
//   tilized_in0     (TILIZE_IN only)    the tilized input 0
//   partials        (always)            partial matmul results, spilled and reloaded when num_blocks > 1
//   final_partials  (UNTILIZE_OUT only) the final matmul result, before reblocking
//   reblock         (UNTILIZE_OUT only) one row of output tiles, reordered for the untilize

#include <cstdint>

#include "api/compute/tilize.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

#include "internal/mod_div_lib.h"

// Largest pack_untilize block width (<= DEST tile capacity) dividing full_ct_dim.
constexpr uint32_t untilize_pack_block_ct(uint32_t full_ct_dim) {
    const uint32_t max_bct = DST_ACCUM_MODE ? 4 : 8;
    for (uint32_t bct = max_bct; bct >= 1; --bct) {
        if (full_ct_dim % bct == 0) {
            return bct;
        }
    }
    return 1;
}

// On Quasar the packer is initialised for one output buffer at a time, and the buffers this kernel packs to are
// separate allocations, so the packer is re-pointed before packing to a buffer. Wormhole/Blackhole need nothing here.
ALWI void set_pack_dst([[maybe_unused]] uint32_t dfb_id) {
#ifdef ARCH_QUASAR
    pack_init(dfb_id);
#endif
}

// Untilize `full_ct_dim` tiles from in_id to out_id using pack_untilize (replaces the removed
// unpack-based untilize op). Handles the full buffer hand-off (wait/reserve/pop/push).
template <uint32_t full_ct_dim>
ALWI void untilize_to_dfb(uint32_t in_id, uint32_t out_id) {
    constexpr uint32_t block_ct = untilize_pack_block_ct(full_ct_dim);
    constexpr uint32_t num_blocks = full_ct_dim / block_ct;
    DataflowBuffer dfb_in(in_id);
    DataflowBuffer dfb_out(out_id);
    pack_untilize_init<block_ct, full_ct_dim>(in_id, out_id);
    dfb_in.wait_front(full_ct_dim);
    dfb_out.reserve_back(full_ct_dim);
    for (uint32_t b = 0; b < num_blocks; ++b) {
        pack_untilize_block<block_ct, full_ct_dim>(in_id, 1, out_id, b);
        dfb_in.pop_front(block_ct);
    }
    dfb_out.push_back(full_ct_dim);
    pack_untilize_uninit(out_id);
}

inline void tilize_activation(
    uint32_t in0_id, uint32_t in0_subblock_h, uint32_t in0_block_w, uint32_t in0_num_subblocks, uint32_t out_id) {
    DataflowBuffer dfb_in0(in0_id);
    DataflowBuffer dfb_out(out_id);
    tilize_init(in0_id, in0_block_w, out_id);

    for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; in0_subblock++) {
        for (uint32_t h = 0; h < in0_subblock_h; h++) {
            dfb_in0.wait_front(in0_block_w);
            dfb_out.reserve_back(in0_block_w);
            tilize_block(in0_id, in0_block_w, out_id);
            dfb_out.push_back(in0_block_w);
            dfb_in0.pop_front(in0_block_w);
        }
    }

    tilize_uninit(in0_id, out_id);
}

template <uint32_t out_block_w>
inline void reblock_and_untilize(
    uint32_t num_out_subblocks_in_col,
    uint32_t out_subblock_num_tiles,
    uint32_t out_subblock_h,
    uint32_t out_subblock_w,
    uint32_t interm_id,
    uint32_t reblock_id,
    uint32_t out_id) {
    DataflowBuffer dfb_interm(interm_id);
    DataflowBuffer dfb_reblock(reblock_id);
    uint32_t num_tiles_in_row_of_subblocks = mulsi3(out_subblock_num_tiles, num_out_subblocks_in_col);
    dfb_interm.wait_front(num_tiles_in_row_of_subblocks);

    int within_block_index = 0;
    for (uint32_t h = 0; h < out_subblock_h; h++) {
        int block_offset = 0;

        // Reblock
        copy_init(interm_id);
        set_pack_dst(reblock_id);
        dfb_reblock.reserve_back(out_block_w);
        for (uint32_t n = 0; n < num_out_subblocks_in_col; n++) {
            for (uint32_t w = 0; w < out_subblock_w; w++) {
                uint32_t tile_index = block_offset + within_block_index + w;
                tile_regs_acquire();
                copy_tile(interm_id, tile_index, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, reblock_id);
                tile_regs_release();
            }
            block_offset += out_subblock_num_tiles;
        }
        dfb_reblock.push_back(out_block_w);

        // Untilize
        untilize_to_dfb<out_block_w>(reblock_id, out_id);

        within_block_index += out_subblock_w;
    }
    dfb_interm.pop_front(num_tiles_in_row_of_subblocks);
}

inline void pack_matmul_subblock(uint32_t dfb_id, uint32_t out_subblock_num_tiles) {
    DataflowBuffer dfb_dst(dfb_id);
    set_pack_dst(dfb_id);
    dfb_dst.reserve_back(out_subblock_num_tiles);
    for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
        pack_tile(i, dfb_id);
    }
    dfb_dst.push_back(out_subblock_num_tiles);
}

void kernel_main() {
    uint32_t in0_block_w = get_arg(args::in0_block_w);              // inner block size in tiles
    uint32_t in0_num_subblocks = get_arg(args::in0_num_subblocks);  // outer row block size (in inner row blocks)
    // out_subblock_h*in0_block_w*in0_num_subblocks;
    uint32_t in0_block_num_tiles = get_arg(args::in0_block_num_tiles);
    uint32_t in0_subblock_num_tiles = get_arg(args::in0_subblock_num_tiles);  // out_subblock_h*in0_block_w
    [[maybe_unused]] uint32_t in0_subblock_h = get_arg(args::in0_subblock_h);
    uint32_t in1_num_subblocks = get_arg(args::in1_num_subblocks);  // outer column block size (in inner column blocks)
    // out_subblock_w*in0_block_w* in1_num_subblocks;
    uint32_t in1_block_num_tiles = get_arg(args::in1_block_num_tiles);
    uint32_t in1_per_core_w = get_arg(args::in1_per_core_w);  // out_subblock_w*in1_num_subblocks

    // If I don't make this volatile, causes code size for TRISC2 to be too large if num_blocks > 1
    volatile uint32_t num_blocks = get_arg(args::num_blocks);  // outer inner dim (in inner dim blocks)

    uint32_t out_subblock_h = get_arg(args::out_subblock_h);                  // inner row block size in tiles
    uint32_t out_subblock_w = get_arg(args::out_subblock_w);                  // inner column block size in tiles
    uint32_t out_subblock_num_tiles = get_arg(args::out_subblock_num_tiles);  // out_subblock_h * out_subblock_w;

    [[maybe_unused]] constexpr uint32_t out_block_w = get_arg(args::in1_per_core_w);  // == in1_per_core_w

    bool spill = num_blocks > 1;

    bool enable_reload = false;

    constexpr uint32_t in0_id = dfb::in0;
    constexpr uint32_t in1_id = dfb::in1;
    constexpr uint32_t out_id = dfb::out;
    constexpr uint32_t partials_id = dfb::partials;
#if TILIZE_IN
    // If set, the reader delivers input 0 row-major and it is tilized here first.
    constexpr uint32_t tilized_in0_id = dfb::tilized_in0;
    constexpr uint32_t mm_in0_id = tilized_in0_id;
#else
    constexpr uint32_t mm_in0_id = in0_id;
#endif
#if UNTILIZE_OUT
    // If set, the consumer wants the output row-major.
    constexpr uint32_t final_partials_id = dfb::final_partials;
    constexpr uint32_t reblock_id = dfb::reblock;
#endif

    DataflowBuffer dfb_mm_in0(mm_in0_id);
    DataflowBuffer dfb_in1(in1_id);
    DataflowBuffer dfb_partials(partials_id);

    compute_kernel_hw_startup<SrcOrder::Reverse>(in0_id, in1_id, out_id);
    matmul_init(in0_id, in1_id);
    for (uint32_t block = 0; block < num_blocks; block++) {
        bool last_out = block == (num_blocks - 1);
#if TILIZE_IN
        tilize_activation(in0_id, in0_subblock_h, in0_block_w, in0_num_subblocks, tilized_in0_id);
        matmul_init(tilized_in0_id, in1_id);
#endif
        dfb_mm_in0.wait_front(in0_block_num_tiles);

        dfb_in1.wait_front(in1_block_num_tiles);
        int in0_index_subblock_offset = 0;
        for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; in0_subblock++) {
            int in1_index_subblock_offset = 0;
            for (uint32_t in1_subblock = 0; in1_subblock < in1_num_subblocks; in1_subblock++) {
                tile_regs_acquire();

                if (enable_reload) {
                    copy_init(partials_id);
                    dfb_partials.wait_front(out_subblock_num_tiles);
                    for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                        copy_tile(partials_id, i, i);
                    }
                    dfb_partials.pop_front(out_subblock_num_tiles);
                    matmul_init(mm_in0_id, in1_id);
                }

                // Compute output sub-block from in0_subblock x in1_subblock
                int dst_index = 0;
                int in0_index_h_offset = 0;
                for (uint32_t h = 0; h < out_subblock_h; h++) {
                    for (uint32_t w = 0; w < out_subblock_w; w++) {
                        int in1_index_inner_dim_offset = 0;
                        for (uint32_t inner_dim = 0; inner_dim < in0_block_w; inner_dim++) {
                            int in0_index = in0_index_subblock_offset + in0_index_h_offset + inner_dim;
                            int in1_index = in1_index_subblock_offset + in1_index_inner_dim_offset + w;
                            matmul_tiles(mm_in0_id, in1_id, in0_index, in1_index, dst_index);
                            in1_index_inner_dim_offset += in1_per_core_w;
                        }
                        dst_index++;
                    }
                    in0_index_h_offset += in0_block_w;
                }

                tile_regs_commit();
                tile_regs_wait();

                if (last_out) {
#if UNTILIZE_OUT
                    pack_matmul_subblock(final_partials_id, out_subblock_num_tiles);
#else
                    pack_matmul_subblock(out_id, out_subblock_num_tiles);
#endif
                } else {
                    pack_matmul_subblock(partials_id, out_subblock_num_tiles);
                }

                tile_regs_release();

                in1_index_subblock_offset += out_subblock_w;
            }

#if UNTILIZE_OUT
            if (last_out) {
                reblock_and_untilize<out_block_w>(
                    in1_num_subblocks,
                    out_subblock_num_tiles,
                    out_subblock_h,
                    out_subblock_w,
                    final_partials_id,
                    reblock_id,
                    out_id);
                matmul_init(mm_in0_id, in1_id);
            }
#endif

            in0_index_subblock_offset += in0_subblock_num_tiles;
        }

        if (spill) {
            enable_reload = true;
        }

        dfb_mm_in0.pop_front(in0_block_num_tiles);
        dfb_in1.pop_front(in1_block_num_tiles);
    }
}
