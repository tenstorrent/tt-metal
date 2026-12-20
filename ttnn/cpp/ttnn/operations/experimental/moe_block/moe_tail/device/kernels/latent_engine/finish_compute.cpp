// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Combine both K halves in the same order as the original pair, three outputs at a time.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/output_math.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/resident_blocks.hpp"

void kernel_main() {
    using namespace moe_tail_finish;
    static_assert(dest_partner + slot_tiles <= compute_kernel_lib::DEST_AUTO_LIMIT);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_EXCHANGE_RECEIVE, CB_SHARED_EXPERT, CB_OUTPUT);
    constexpr uint32_t batches = max_steps * row_blocks * groups;
    for (uint32_t batch = 0; batch < batches; ++batch) {
        cb_wait_front(CB_EXCHANGE_RECEIVE, group_pages);
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t count = tiles(batch % groups, half);
            cb_wait_front(CB_SHARED_EXPERT, slot_tiles);
            cb_reserve_back(CB_OUTPUT, slot_tiles);
            pack_reconfig_data_format(CB_OUTPUT);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_EXCHANGE_RECEIVE);
            copy_init(CB_EXCHANGE_RECEIVE);
            copy_tile(CB_EXCHANGE_RECEIVE, half * half_pages + partials, dest_scale);
            copy_tile(CB_EXCHANGE_RECEIVE, (1 - half) * half_pages + partials, dest_partner_sum);
            for (uint32_t j = 0; j < count; ++j) {
                copy_tile(CB_EXCHANGE_RECEIVE, (1 - half) * half_pages + half * slot_tiles + j, dest_partner + j);
            }
            for (uint32_t j = 0; j < count; ++j) {
                copy_tile(CB_EXCHANGE_RECEIVE, half * half_pages + half * slot_tiles + j, dest_mine + j);
            }
            finish_group(count);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < count; ++j) {
                pack_tile(dest_mine + j, CB_OUTPUT);
            }
            tile_regs_release();
            cb_push_back(CB_OUTPUT, slot_tiles);
            cb_pop_front(CB_SHARED_EXPERT, slot_tiles);
        }
        cb_pop_front(CB_EXCHANGE_RECEIVE, group_pages);
    }
}
