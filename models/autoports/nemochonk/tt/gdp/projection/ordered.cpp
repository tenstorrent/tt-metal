// SPDX-License-Identifier: Apache-2.0
// Two rows of tiles fit as one full K panel. Retain both destinations
// over all 96 input tiles, including the boundaries between weight reads.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "down.hpp"

void kernel_main() {
    constexpr uint32_t up = get_compile_time_arg_val(2), down = get_compile_time_arg_val(3);
    constexpr uint32_t chunk = get_compile_time_arg_val(6);
    constexpr uint32_t m = NEMO_GDP_K_BLOCK;
    static_assert(m == 2 && chunk == 12);
    const uint32_t rows = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(2, 1, 16);
#ifdef NEMO_PROTECT_V
    const uint32_t w = get_arg_val<uint32_t>(1) ? 19 : 1;
#else
    constexpr uint32_t w = 1;
#endif
    reconfig_data_format<SrcOrder::Reverse>(2, w);
    matmul_block_init<true>(2, w, 0, 1, m, 96);
    pack_untilize_dest_init<1, up>(16);
    for (uint32_t start = 0; start < rows; start += 32 * m) {
        cb_wait_front(2, m * 96);
        cb_reserve_back(16, m * up);
        for (uint32_t c = 0; c < up; ++c) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 96; k += chunk) {
                cb_wait_front(w, chunk);
                matmul_block_k<true>(2, w, k, 0, 0, 0, 1, m, 96, chunk, 1);
                cb_pop_front(w, chunk);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<1, up>(16, m, c);
            tile_regs_release();
        }
        cb_push_back(16, m * up);
        cb_pop_front(2, m * 96);
    }
    pack_untilize_uninit(16);
    if constexpr (get_compile_time_arg_val(5) == 2) {
        project_down<3, down, chunk>(rows);
    }
}
