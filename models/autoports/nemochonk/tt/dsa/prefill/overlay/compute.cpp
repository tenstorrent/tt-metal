// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"

// Preserve the 64-row ordered projection used by dsa_compute.cpp.
// CBs are shared across all four stripes and both projection passes.
template <uint32_t K, uint32_t Cols, uint32_t Chunk>
static inline void project() {
    constexpr uint32_t m = 2;
    static_assert(96 % K == 0 && 192 % (m * K) == 0 && 24 % (m * Cols) == 0);
    for (uint32_t panel = 0; panel < 4 * 8; ++panel) {
        fast_tilize_init<true>(0, K, 2);
        for (uint32_t i = 0; i < m; ++i) {
            cb_wait_front(0, K);
            cb_reserve_back(2, K);
            fast_tilize_block<true>(0, K, 2);
            cb_push_back(2, K);
            cb_pop_front(0, K);
        }
        fast_tilize_uninit<true>(0, 2, K);
        cb_wait_front(2, m * K);
        matmul_block_init<true>(2, 1, 0, 1, m, K);
        pack_reconfig_data_format(16);
        pack_untilize_dest_init<1, Cols>(16);
        cb_reserve_back(16, m * Cols);
        for (uint32_t c = 0; c < Cols; ++c) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < K; k += Chunk) {
                cb_wait_front(1, Chunk);
                matmul_block_k<true>(2, 1, k, 0, 0, 0, 1, m, K, Chunk, 1);
                cb_pop_front(1, Chunk);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<1, Cols>(16, m, c);
            tile_regs_release();
        }
        cb_push_back(16, m * Cols);
        cb_pop_front(2, m * K);
        pack_untilize_uninit(16);
        pack_reconfig_data_format(2);
    }
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 2);
    project<96, 3, 12>();
    project<32, 4, 8>();
}
