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

void kernel_main() {
    constexpr uint32_t up = get_compile_time_arg_val(2), down = get_compile_time_arg_val(3);
    constexpr uint32_t chunk = get_compile_time_arg_val(6);
    constexpr uint32_t m = 4, n = 2;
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
    reconfig_data_format<SrcOrder::Reverse>(3, 19);
#ifdef NEMO_PACK_STRIPES
    matmul_block_init<true>(3, 19, 0, 1, 1, chunk);
    pack_untilize_dest_init<down>(17);
#else
    matmul_block_init<true>(3, 19, 0, 1, n, chunk);
#endif
    cb_wait_front(19, down * chunk);
    for (uint32_t start = 0; start < rows; start += 32 * n) {
        cb_wait_front(3, n * chunk);
#ifdef NEMO_PACK_STRIPES
        for (uint32_t i = 0; i < n; ++i) {
            cb_reserve_back(17, down);
            tile_regs_acquire();
            for (uint32_t c = 0; c < down; ++c) {
                matmul_block_k<true>(3, 19, i * chunk, c * chunk, c, 0, 1, 1, chunk, chunk, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<down>(17);
            tile_regs_release();
            cb_push_back(17, down);
        }
#else
        for (uint32_t c = 0; c < down; ++c) {
            cb_reserve_back(16, n);
            tile_regs_acquire();
            matmul_block_k<true>(3, 19, 0, c * chunk, 0, 0, 1, n, chunk, chunk, 1);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, 16);
            }
            tile_regs_release();
            cb_push_back(16, n);
        }
#endif
        cb_pop_front(3, n * chunk);
    }
#ifdef NEMO_PACK_STRIPES
    pack_untilize_uninit(17);
#endif
    cb_pop_front(19, down * chunk);
}
