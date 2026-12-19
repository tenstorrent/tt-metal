// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"

void kernel_main() {
    // Keep two rows of each of three columns in FP32 DST. The
    // per-column K stream is unchanged, eight slices of twelve tiles.
    compute_kernel_hw_startup<SrcOrder::Reverse>(2, 1, 16);
    matmul_block_init<true>(2, 1, 0, 1, 2, 12);
    pack_untilize_dest_init<1, 3>(16);
#ifndef DSA_STREAM_UP
    cb_wait_front(1, 288);
#endif
    for (uint32_t p = 0; p < 6; ++p) {
        cb_reserve_back(16, 6);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 96; k += 12) {
#ifdef DSA_STREAM_UP
            if (!p) {
                cb_wait_front(1, 3 * (k + 12));
            }
#endif
            cb_wait_front(2, 24);
            for (uint32_t c = 0; c < 3; ++c) {
#ifdef DSA_STREAM_UP
                const auto weight = 3 * k + c * 12;
#else
                const auto weight = c * 96 + k;
#endif
                matmul_block_k<true>(2, 1, 0, weight, 2 * c, 0, 1, 2, 12, 12, 1);
            }
            cb_pop_front(2, 24);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 3; ++c) {
            pack_untilize_dest<1, 3>(16, 2, c, 2 * c);
        }
        tile_regs_release();
        cb_push_back(16, 6);
    }
    cb_pop_front(1, 288);
    pack_untilize_uninit(16);
}
