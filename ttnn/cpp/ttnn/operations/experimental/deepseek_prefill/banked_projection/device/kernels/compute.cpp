// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "plan.hpp"

void kernel_main() {
    using namespace banked_projection;
    constexpr Plan plan{get_compile_time_arg_val(0)};
    const uint32_t width = get_arg_val<uint32_t>(0);
    const uint32_t tiles = mt * width;

    // FP32 DEST holds eight tiles in full-sync mode (WQ-B and Engram: 5 or 6 per part)
    // or four in half-sync mode (WO-A: 3 or 4).
    constexpr uint32_t parts = plan.dense ? 2 : 1;
    const uint32_t first = (width + parts - 1) / parts;
    uint32_t active = first;
    compute_kernel_hw_startup<SrcOrder::Reverse>(input, weight, partial);
    matmul_block_init(input, weight, false, active, 1, plan.block);
    cb_reserve_back(partial, tiles);
    for (uint32_t b = 0; b < plan.kt / plan.block; ++b) {
        cb_wait_front(input, mt * plan.block);
        cb_wait_front(weight, plan.block * plan.pitch);
        pack_reconfig_l1_acc(b > 0);
        for (uint32_t row = 0; row < mt; ++row) {
            for (uint32_t part = 0; part < parts; ++part) {
                const uint32_t col = part * first;
                const uint32_t count = part == 0 ? first : width - first;
                if (active != count) {
                    matmul_block_init(input, weight, false, count, 1, plan.block);
                    active = count;
                }
                tile_regs_acquire();
                for (uint32_t k = 0; k < plan.block; ++k) {
                    matmul_block(
                        input, weight, row * plan.block + k, k * plan.pitch + col, 0, false, count, 1, plan.block);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < count; ++j) {
                    pack_tile<true>(j, partial, row * width + col + j);
                }
                tile_regs_release();
            }
        }
        cb_pop_front(input, mt * plan.block);
        cb_pop_front(weight, plan.block * plan.pitch);
    }
    pack_reconfig_l1_acc(0);
    cb_push_back(partial, tiles);
    cb_wait_front(partial, tiles);
    cb_reserve_back(output, tiles);
    reconfig_data_format_srca(partial);
    pack_reconfig_data_format(output);
    copy_init(partial);
    for (uint32_t i = 0; i < tiles; ++i) {
        tile_regs_acquire();
        copy_tile(partial, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, output);
        tile_regs_release();
    }
    cb_push_back(output, tiles);
    cb_pop_front(partial, tiles);
}
