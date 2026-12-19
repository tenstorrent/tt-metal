// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"

// Preserve the 64-row ordered projection used by dsa_compute.cpp.
// A pass covers the same four stripes on spare or retired workers.
namespace side {
template <
    uint32_t K,
    uint32_t Cols,
    uint32_t Chunk,
    uint32_t Input = 0,
    uint32_t Weight = 1,
    uint32_t Tiled = 2,
    uint32_t Output = 16>
static inline void project() {
    constexpr uint32_t m = 2;
    constexpr uint32_t input_tiles = Input == 48 ? 32 : 96;
#ifdef DSA_SPARE_ENTRY
    constexpr uint32_t output_tiles = 6;
#else
    constexpr uint32_t output_tiles = Output == 51 ? 16 : 24;
#endif
    static_assert(input_tiles % K == 0 && 192 % (m * K) == 0 && output_tiles % (m * Cols) == 0);
    for (uint32_t panel = 0; panel < 4 * 8; ++panel) {
        fast_tilize_init<true>(Input, K, Tiled);
        for (uint32_t i = 0; i < m; ++i) {
            cb_wait_front(Input, K);
            cb_reserve_back(Tiled, K);
            fast_tilize_block<true>(Input, K, Tiled);
            cb_push_back(Tiled, K);
            cb_pop_front(Input, K);
        }
        fast_tilize_uninit<true>(Input, Tiled, K);
        cb_wait_front(Tiled, m * K);
        matmul_block_init<true>(Tiled, Weight, 0, 1, m, K);
        pack_reconfig_data_format(Output);
        pack_untilize_dest_init<1, Cols>(Output);
        cb_reserve_back(Output, m * Cols);
        for (uint32_t c = 0; c < Cols; ++c) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < K; k += Chunk) {
                cb_wait_front(Weight, Chunk);
                matmul_block_k<true>(Tiled, Weight, k, 0, 0, 0, 1, m, K, Chunk, 1);
                cb_pop_front(Weight, Chunk);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<1, Cols>(Output, m, c);
            tile_regs_release();
        }
        cb_push_back(Output, m * Cols);
        cb_pop_front(Tiled, m * K);
        pack_untilize_uninit(Output);
        pack_reconfig_data_format(Tiled);
    }
}
}  // namespace side
