// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#ifdef NEMO_PACK_STRIPES
#include "api/compute/pack_untilize.h"
#endif
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#include "down.hpp"

void kernel_main() {
    constexpr uint32_t up = get_compile_time_arg_val(2), down = get_compile_time_arg_val(3);
    constexpr uint32_t chunk = get_compile_time_arg_val(6);
    constexpr uint32_t m = NEMO_GDP_K_BLOCK;
    static_assert(m == 2 || m == 4);
    const uint32_t rows = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(2, 1, 18);
#ifdef NEMO_PROTECT_V
    const uint32_t w = get_arg_val<uint32_t>(1) ? 19 : 1;
#else
    constexpr uint32_t w = 1;
#endif
    for (uint32_t start = 0; start < rows; start += 32 * m) {
        reconfig_data_format<SrcOrder::Reverse>(2, w);
        matmul_block_init<true>(2, w, 0, 1, m, chunk);
        pack_reconfig_data_format(18);
        pack_reconfig_l1_acc(0);
        cb_reserve_back(18, m * up);
        for (uint32_t k = 0; k < 96; k += chunk) {
            cb_wait_front(2, m * chunk);
            for (uint32_t c = 0; c < up; ++c) {
                cb_wait_front(w, chunk);
                tile_regs_acquire();
                matmul_block_k<true>(2, w, 0, 0, 0, 0, 1, m, chunk, chunk, 1);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < m; ++i) {
                    pack_tile<true>(i, 18, c * m + i);
                }
                tile_regs_release();
                cb_pop_front(w, chunk);
            }
            // As in Gemma4's routed GEGLU, overwrite on the first iteration,
            // accumulate in-place subsequently, and drain before revisiting.
            if (k == 0) {
                pack_reconfig_l1_acc(1);
            }
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::PACK));
            cb_pop_front(2, m * chunk);
        }
        pack_reconfig_l1_acc(0);
        cb_push_back(18, m * up);
        cb_wait_front(18, m * up);
        reconfig_data_format_srca(18);
        copy_init(18);
        pack_reconfig_data_format(16);
#ifdef NEMO_PACK_STRIPES
        pack_untilize_dest_init<1, up>(16);
        for (uint32_t i = 0; i < m; ++i) {
            cb_reserve_back(16, up);
            for (uint32_t c = 0; c < up; ++c) {
                tile_regs_acquire();
                copy_tile(18, c * m + i, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<1, up>(16, 1, c);
                tile_regs_release();
            }
            cb_push_back(16, up);
        }
        pack_untilize_uninit(16);
#else
        for (uint32_t c = 0; c < up; ++c) {
            cb_reserve_back(16, m);
            tile_regs_acquire();
            for (uint32_t i = 0; i < m; ++i) {
                copy_tile(18, c * m + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < m; ++i) {
                pack_tile(i, 16);
            }
            tile_regs_release();
            cb_push_back(16, m);
        }
#endif
        cb_pop_front(18, m * up);
    }
    if constexpr (get_compile_time_arg_val(5) == 2) {
        project_down<3, down, chunk>(rows);
    }
}
