// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Subsampler Stage 0 + Stage 1 Compute
// Optimizations:
//   1. Early-skips masked units (ho1 >= L1_b) via cb_L (zero wasted compute on ~20% padded frames!).
//   2. Hoists tilize_init/uninit & matmul_init/pack_untilize_dest_init outside the n_sub0 loop in Part A.
//   3. Expands cb_til1 to 72 tiles to run tilize_init/uninit & mul_bcast_rows_init ONCE per unit in Part B
//      (eliminating 9x mid-loop FPU pipeline flushes per row!).

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/tilize.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    const uint32_t core_id = get_arg_val<uint32_t>(0);
    const uint32_t n_cores = get_arg_val<uint32_t>(1);

    constexpr uint32_t Ho1   = get_compile_time_arg_val(0); // 896
    constexpr uint32_t B_VAL = get_compile_time_arg_val(1); // 10

    constexpr uint32_t cb_patch  = 0;
    constexpr uint32_t cb_w0     = 1;
    constexpr uint32_t cb_til0   = 3;  // 6 tiles
    constexpr uint32_t cb_x0     = 4;
    constexpr uint32_t cb_tap    = 5;
    constexpr uint32_t cb_wd1    = 6;
    constexpr uint32_t cb_bd1    = 7;
    constexpr uint32_t cb_wp1    = 8;
    constexpr uint32_t cb_bp1    = 9;
    constexpr uint32_t cb_til1   = 11; // 72 tiles (all 9 taps!)
    constexpr uint32_t cb_acc    = 12;
    constexpr uint32_t cb_dw     = 13;
    constexpr uint32_t cb_pw_out = 14;
    constexpr uint32_t cb_L      = 15; // 128B L1_pair from reader
    constexpr uint32_t cb_out    = 16;

    compute_kernel_hw_startup(cb_patch, cb_w0, cb_til0);
    cb_wait_front(cb_L, 1);
    int32_t L1_arr[16];
    for (uint32_t b = 0; b < 16; ++b) {
        L1_arr[b] = static_cast<int32_t>(read_tile_value(cb_L, 0, b));
    }
    cb_pop_front(cb_L, 1);

    cb_wait_front(cb_w0, 8);
    cb_wait_front(cb_wd1, 72);
    cb_wait_front(cb_bd1, 8);
    cb_wait_front(cb_wp1, 64);
    cb_wait_front(cb_bp1, 8);

    uint32_t cum[17];
    cum[0] = 0;
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t lb = L1_arr[b];
        uint32_t u_lb = (lb > 0) ? static_cast<uint32_t>(lb) : 0u;
        if (u_lb > Ho1) u_lb = Ho1;
        cum[b + 1] = cum[b] + u_lb;
    }
    const uint32_t total_v = cum[B_VAL];
    const uint32_t base_v  = total_v / n_cores;
    const uint32_t rem_v   = total_v - base_v * n_cores;
    const uint32_t v_start = core_id * base_v + (core_id < rem_v ? core_id : rem_v);
    const uint32_t v_end   = v_start + base_v + (core_id < rem_v ? 1u : 0u);

    uint32_t b = 0;
    for (uint32_t v = v_start; v < v_end; ++v) {
        while (v >= cum[b + 1]) ++b;
        uint32_t ho1 = v - cum[b];
        uint32_t n_sub0 = (v == v_start && ho1 > 0) ? 3u : 2u;
        uint32_t n_tiles0 = n_sub0 * 2u;

        // ---- Part A: Compute n_sub0 Stage 0 rows into cb_x0 (1x tilize_init + 1x matmul_init!) ----
        reconfig_data_format_srca(cb_patch);
        pack_reconfig_data_format(cb_til0);
        tilize_init(cb_patch, 1, cb_til0);
        for (uint32_t i = 0; i < n_tiles0; ++i) {
            cb_wait_front(cb_patch, 1);
            cb_reserve_back(cb_til0, 1);
            tilize_block(cb_patch, 1, cb_til0);
            cb_pop_front(cb_patch, 1);
            cb_push_back(cb_til0, 1);
        }
        tilize_uninit(cb_patch, cb_til0);

        reconfig_data_format(cb_til0, cb_w0);
        pack_reconfig_data_format(cb_x0);
        matmul_init(cb_til0, cb_w0);
        silu_tile_init();
        pack_untilize_dest_init<4, 8>(cb_x0);
        for (uint32_t r = 0; r < n_tiles0; ++r) {
            cb_wait_front(cb_til0, 1);
            cb_reserve_back(cb_x0, 8);
            for (uint32_t half = 0; half < 2; ++half) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; ++k) {
                    matmul_tiles(cb_til0, cb_w0, 0, half * 4 + k, k);
                    silu_tile(k);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<4, 8>(cb_x0, 1, half);
                tile_regs_release();
            }
            cb_pop_front(cb_til0, 1);
            cb_push_back(cb_x0, 8);
        }
        pack_untilize_uninit(cb_x0);
#ifdef ARCH_BLACKHOLE
        MATH((llk_math_reconfig_remap(false)));
#endif

        // ---- Part B: Stage 1 DW 3x3 s=2 (1x tilize_init for all 9 taps + 1x mul_bcast_rows_init!) ----
        reconfig_data_format_srca(cb_tap);
        pack_reconfig_data_format(cb_til1);
        tilize_init(cb_tap, 8, cb_til1);
        for (uint32_t t = 0; t < 9; ++t) {
            cb_wait_front(cb_tap, 8);
            cb_reserve_back(cb_til1, 8);
            tilize_block(cb_tap, 8, cb_til1);
            cb_pop_front(cb_tap, 8);
            cb_push_back(cb_til1, 8);
        }
        tilize_uninit(cb_tap, cb_til1);

        cb_wait_front(cb_til1, 72);
        cb_reserve_back(cb_acc, 8);
        reconfig_data_format(cb_til1, cb_wd1);
        mul_bcast_rows_init(cb_til1, cb_wd1);
        pack_reconfig_data_format(cb_acc);
        for (uint32_t t = 0; t < 9; ++t) {
            if (t == 1) pack_reconfig_l1_acc(1);
            uint32_t tbase = t * 8u;
            for (uint32_t half = 0; half < 2; ++half) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; ++k) {
                    uint32_t idx = tbase + half * 4u + k;
                    mul_tiles_bcast_rows(cb_til1, cb_wd1, idx, idx, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; ++k) {
                    pack_tile<true>(k, cb_acc, half * 4u + k);
                }
                tile_regs_release();
            }
        }
        pack_reconfig_l1_acc(0);
        cb_pop_front(cb_til1, 72);
        cb_push_back(cb_acc, 8);

        // ---- Part C: Add DW1 bias -> cb_dw ----
        cb_wait_front(cb_acc, 8);
        cb_reserve_back(cb_dw, 8);
        reconfig_data_format(cb_acc, cb_bd1);
        add_bcast_rows_init(cb_acc, cb_bd1);
        pack_reconfig_data_format(cb_dw);
        for (uint32_t half = 0; half < 2; ++half) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; ++k) {
                add_tiles_bcast_rows(cb_acc, cb_bd1, half * 4 + k, half * 4 + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; ++k) {
                pack_tile(k, cb_dw);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_acc, 8);
        cb_push_back(cb_dw, 8);

        // ---- Part D: PW1 Matmul [32, 256] @ [256, 256] -> cb_pw_out ----
        cb_wait_front(cb_dw, 8);
        cb_reserve_back(cb_pw_out, 8);
        reconfig_data_format(cb_dw, cb_wp1);
        pack_reconfig_data_format(cb_pw_out);
        matmul_init(cb_dw, cb_wp1);
        for (uint32_t half = 0; half < 2; ++half) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; ++k) {
                uint32_t col = half * 4 + k;
                for (uint32_t kt = 0; kt < 8; ++kt) {
                    matmul_tiles(cb_dw, cb_wp1, kt, kt * 8 + col, k);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; ++k) {
                pack_tile(k, cb_pw_out);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_dw, 8);
        cb_push_back(cb_pw_out, 8);

        // ---- Part E: Add PW1 bias + SiLU -> pack_untilize directly to cb_out ----
        cb_wait_front(cb_pw_out, 8);
        cb_reserve_back(cb_out, 8);
        reconfig_data_format(cb_pw_out, cb_bp1);
        add_bcast_rows_init(cb_pw_out, cb_bp1);
        silu_tile_init();
        pack_reconfig_data_format(cb_out);
        pack_untilize_dest_init<4, 8>(cb_out);
        for (uint32_t half = 0; half < 2; ++half) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; ++k) {
                add_tiles_bcast_rows(cb_pw_out, cb_bp1, half * 4 + k, half * 4 + k, k);
                silu_tile(k);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<4, 8>(cb_out, 1, half);
            tile_regs_release();
        }
        pack_untilize_uninit(cb_out);
#ifdef ARCH_BLACKHOLE
        MATH((llk_math_reconfig_remap(false)));
#endif
        cb_pop_front(cb_pw_out, 8);
        cb_push_back(cb_out, 8);
    }

    cb_pop_front(cb_w0, 8);
    cb_pop_front(cb_wd1, 72);
    cb_pop_front(cb_bd1, 8);
    cb_pop_front(cb_wp1, 64);
    cb_pop_front(cb_bp1, 8);
}
