// SPDX-License-Identifier: Apache-2.0
// Keep both rows of all four columns in FP32 DST for all 96 K tiles.
// Each activation slice is shared across columns, then released immediately.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#ifdef NEMO_GDP_HALF
#include "half_untilize.hpp"
#endif

void kernel_main() {
    constexpr uint32_t m = NEMO_GDP_K_BLOCK;
    constexpr uint32_t up = get_compile_time_arg_val(2), chunk = get_compile_time_arg_val(6);
    static_assert(m == 2 && up == 4 && chunk == 12);
    static_assert(get_compile_time_arg_val(4) == 0 && get_compile_time_arg_val(5) == 1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(2, 1, 16);
#ifdef NEMO_PROTECT_V
    const uint32_t w = get_arg_val<uint32_t>(1) ? 19 : 1;
#else
    constexpr uint32_t w = 1;
#endif
    reconfig_data_format<SrcOrder::Reverse>(2, w);
    matmul_block_init<true>(2, w, 0, 1, m, chunk);
    pack_untilize_dest_init<1, up>(16);
#ifdef NEMO_GDP_HALF
    half_untilize<up>();
#endif
#if defined(NEMO_WAVE_W1) || defined(NEMO_GDP_INPUT)
    const uint32_t waves = get_arg_val<uint32_t>(0) / 64;
#else
    constexpr uint32_t waves = 2;
#endif
#ifdef NEMO_WAVE_PULL_X
    if (w == 1) {
        cb_wait_front(1, 96 * up);
    }
#endif
    for (uint32_t panel = 0; panel < waves; ++panel) {
        cb_reserve_back(16, m * up);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 96; k += chunk) {
            cb_wait_front(2, m * chunk);
            for (uint32_t c = 0; c < up; ++c) {
#ifdef NEMO_WAVE_PULL_X
                if (w == 1) {
                    // Resident slices were placed in K-block, column order.
                    matmul_block_k<true>(2, 1, 0, up * k + c * chunk, m * c, 0, 1, m, chunk, chunk, 1);
                    continue;
                }
#endif
                cb_wait_front(w, chunk);
                matmul_block_k<true>(2, w, 0, 0, m * c, 0, 1, m, chunk, chunk, 1);
                cb_pop_front(w, chunk);
            }
            cb_pop_front(2, m * chunk);
        }
#if NEMO_GDP_HALF == 3
        nearest_history(m * up);
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < up; ++c) {
            pack_untilize_dest<1, up>(16, m, c, m * c);
        }
        tile_regs_release();
        cb_push_back(16, m * up);
    }
#ifdef NEMO_WAVE_PULL_X
    if (w == 1) {
        cb_pop_front(1, 96 * up);
    }
#endif
    pack_untilize_uninit(16);
}
