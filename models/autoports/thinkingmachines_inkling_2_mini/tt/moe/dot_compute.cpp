// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "compute.hpp"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    using namespace ink::moe;
    const uint32_t groups = get_arg_val<uint32_t>(0);
    const uint32_t size = 72 / groups;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    DataflowBuffer x(0), weights(1);
    x.wait_front(72);
    weights.wait_front(72);
    for (uint32_t start = 0; start < groups;) {
        tile_regs_acquire();
        // Keep up to four FP32 sums in DEST. For more groups, bring
        // forward one FP32 tile and form up to three additional sums.
        uint32_t dst = 0;
        if (start > 0) {
            load_scalar_tile<49>(0);
            dst = 1;
        }
#ifdef INK_DOT_LEFT
        // The inner expert coefficient has at most six fractional
        // bits and fits in the first HiFi2 multiplier path on the left.
        reconfig_data_format<SrcOrder::Reverse>(60, 0);
        matmul_block_init<true>(60, 0, 0, 1, 1, 8);
#else
        reconfig_data_format<SrcOrder::Reverse>(60, 1);
        matmul_block_init<true>(60, 1, 0, 1, 1, 8);
#endif
        for (; dst < 4 && start < groups; ++dst, ++start) {
            for (uint32_t j = 0; j < size; ++j) {
                const uint32_t k = start * size + j;
#ifdef INK_DOT_LEFT
                precise_product<1, 0>(k, k, dst);
#else
                precise_product<0, 1>(k, k, dst);
#endif
            }
        }
        if (dst > 1) {
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if (dst == 4) {
                add_binary_tile(2, 3, 2);
            }
            if (dst >= 3) {
                add_binary_tile(0, 2, 0);
            }
        }
        if (start < groups) {
            store_tiles<49>();
        } else {
            // Leave high and low accumulators separate for error attribution.
            store_tiles<16>();
        }
    }
    x.pop_front(72);
    weights.pop_front(72);
}
