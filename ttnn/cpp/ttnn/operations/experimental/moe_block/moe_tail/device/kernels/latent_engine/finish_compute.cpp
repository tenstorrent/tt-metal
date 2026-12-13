// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Combine both K halves in the same order as the original pair, three outputs at a time.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tilize.h"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/output_math.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/resident_blocks.hpp"

constexpr uint32_t row_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);
constexpr uint32_t max_steps = get_named_compile_time_arg_val(moe_tail_named_args::kMaxSteps);
constexpr uint32_t CB_EXCHANGE_RECEIVE = 8, CB_SHARED_EXPERT = 9, CB_OUTPUT = 10;

constexpr uint32_t second_tile = get_named_compile_time_arg_val(moe_tail_named_args::kSecondFinishTile);
constexpr uint32_t groups = second_tile ? 2 : 1;

void kernel_main() {
    // Two adjacent groups of seven FP32 pages. Pages 0..5 are partials and page 6 is the sum of squares.
    constexpr uint32_t finished_count = 3;
#if defined(ARCH_BLACKHOLE) && !defined(DISABLE_SFPLOADMACRO)
    constexpr bool share_scale = DST_SYNC_MODE == DstSync::SyncFull;
#else
    constexpr bool share_scale = false;
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_EXCHANGE_RECEIVE, CB_SHARED_EXPERT, CB_OUTPUT);
    // Visit columns in producer order. The last five-tile group stays local.
    constexpr uint32_t batches = max_steps * row_blocks * groups - (groups - 1);
    for (uint32_t batch = 0; batch < batches; ++batch) {
        cb_wait_front(CB_EXCHANGE_RECEIVE, finish_group_pages);
        for (uint32_t half = 0; half < 2; ++half) {
            const bool two_tiles = batch % groups && half;
            const uint32_t count = two_tiles ? 2 : finished_count;
            cb_wait_front(CB_SHARED_EXPERT, finished_count);
            cb_reserve_back(CB_OUTPUT, finished_count);
            pack_reconfig_data_format(CB_OUTPUT);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_EXCHANGE_RECEIVE);
            copy_init(CB_EXCHANGE_RECEIVE);
            // Both halves normalize the same rows. Tile zero keeps the scale
            // across the pack of tiles 1..3 when the full bank can be reused.
            const bool reuse_scale = share_scale && half == 1;
            if (!reuse_scale) {
                copy_tile(CB_EXCHANGE_RECEIVE, half * 7 + 6, dest_scale);
                copy_tile(CB_EXCHANGE_RECEIVE, (1 - half) * 7 + 6, dest_partner_sum);
            }
            for (uint32_t j = 0; j < count; ++j) {
                copy_tile(CB_EXCHANGE_RECEIVE, (1 - half) * 7 + half * 3 + j, dest_partner + j);
            }
            if (!reuse_scale) {
                tail_mean_tile();
            }
            for (uint32_t j = 0; j < count; ++j) {
                copy_tile(CB_EXCHANGE_RECEIVE, half * 7 + half * 3 + j, dest_mine + j);
            }
            if (two_tiles) {
                scaled_tile<2, true, share_scale || row_blocks == 2>(reuse_scale);
            } else {
                scaled_tile<3, true, share_scale || row_blocks == 2>(reuse_scale);
            }
            reconfig_data_format_srca(CB_SHARED_EXPERT);
            copy_init(CB_SHARED_EXPERT);
            for (uint32_t j = 0; j < count; ++j) {
                copy_tile(CB_SHARED_EXPERT, j, dest_shared_expert + j);
            }
            if (two_tiles) {
                add_residual_tile<2, true>();
            } else {
                add_residual_tile<3, true>();
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < count; ++j) {
                pack_tile(dest_mine + j, CB_OUTPUT);
            }
#if defined(ARCH_BLACKHOLE) && !defined(DISABLE_SFPLOADMACRO)
            if (share_scale && half == 0) {
                // Return the bank after packing without clearing the saved scale.
                PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
            } else
#endif
            {
                tile_regs_release();
            }
            cb_push_back(CB_OUTPUT, finished_count);
            cb_pop_front(CB_SHARED_EXPERT, 3);
        }
        cb_pop_front(CB_EXCHANGE_RECEIVE, finish_group_pages);
    }
}
