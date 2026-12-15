// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Subsampler Depthwise 3x3 stride-2 + Pointwise 1x1 + SiLU -> RM Compute
// Optimizations:
//   1. Early-skips masked units (ho0 >= Lb) via cb_L (zero wasted compute on ~20% padded frames!).
//   2. Expands cb_til to 72 tiles to run tilize_init/uninit & mul_bcast_rows_init ONCE per unit!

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

    constexpr uint32_t Ho            = get_compile_time_arg_val(0);
    constexpr uint32_t ROWS_PER_UNIT = get_compile_time_arg_val(1);
    constexpr uint32_t B_VAL         = get_compile_time_arg_val(2);

    constexpr uint32_t cb_tap    = 0;  // 8 pages RM bf16 ([32, 256])
    constexpr uint32_t cb_w      = 1;  // 72 tiles TILE bf16 (9 x 8), persistent
    constexpr uint32_t cb_b      = 2;  // 8 tiles TILE bf16, persistent
    constexpr uint32_t cb_til    = 5;  // 72 tiles TILE bf16 (all 9 taps!)
    constexpr uint32_t cb_acc    = 7;  // 8 tiles TILE fp32 (L1 accumulator!)
    constexpr uint32_t cb_dw     = 8;  // 8 tiles TILE bf16 (DW + DW bias)
    constexpr uint32_t cb_pw     = 9;  // 64 tiles TILE bf16 ([256, 256]), persistent
    constexpr uint32_t cb_pb     = 10; // 8 tiles TILE bf16 (PW bias), persistent
    constexpr uint32_t cb_pw_out = 11; // 8 tiles TILE bf16 (DW @ PW)
    constexpr uint32_t cb_L      = 15; // 128B L_pair from reader
    constexpr uint32_t cb_out    = 16; // 8 pages RM bf16 ([32, 256])

    compute_kernel_hw_startup(cb_tap, cb_w, cb_til);
    cb_wait_front(cb_L, 1);
    int32_t L_arr[16];
    for (uint32_t b = 0; b < 16; ++b) {
        L_arr[b] = static_cast<int32_t>(read_tile_value(cb_L, 0, b));
    }
    cb_pop_front(cb_L, 1);

    cb_wait_front(cb_w, 72);
    cb_wait_front(cb_b, 8);
    cb_wait_front(cb_pw, 64);
    cb_wait_front(cb_pb, 8);

    uint32_t total_v = 0;
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t lb = L_arr[b];
        uint32_t u_lb = (lb > 0) ? static_cast<uint32_t>(lb) : 0u;
        if (u_lb > Ho) u_lb = Ho;
        total_v += (u_lb + ROWS_PER_UNIT - 1u) / ROWS_PER_UNIT;
    }
    const uint32_t base_v = total_v / n_cores;
    const uint32_t rem_v  = total_v - base_v * n_cores;
    const uint32_t my_v   = base_v + (core_id < rem_v ? 1u : 0u);

    for (uint32_t v = 0; v < my_v; ++v) {

        // 1. Tilize all 9 DW taps with ONE tilize_init/uninit, then accumulate into cb_acc with ONE mul_bcast_rows_init!
        reconfig_data_format_srca(cb_tap);
        pack_reconfig_data_format(cb_til);
        tilize_init(cb_tap, 8, cb_til);
        for (uint32_t t = 0; t < 9; ++t) {
            cb_wait_front(cb_tap, 8);
            cb_reserve_back(cb_til, 8);
            tilize_block(cb_tap, 8, cb_til);
            cb_pop_front(cb_tap, 8);
            cb_push_back(cb_til, 8);
        }
        tilize_uninit(cb_tap, cb_til);

        cb_wait_front(cb_til, 72);
        cb_reserve_back(cb_acc, 8);
        reconfig_data_format(cb_til, cb_w);
        mul_bcast_rows_init(cb_til, cb_w);
        pack_reconfig_data_format(cb_acc);
        for (uint32_t t = 0; t < 9; ++t) {
            if (t == 1) pack_reconfig_l1_acc(1);
            uint32_t tbase = t * 8u;
            for (uint32_t half = 0; half < 2; ++half) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; ++k) {
                    uint32_t idx = tbase + half * 4u + k;
                    mul_tiles_bcast_rows(cb_til, cb_w, idx, idx, k);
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
        cb_pop_front(cb_til, 72);
        cb_push_back(cb_acc, 8);

        // 2. Add DW bias (cb_acc fp32 + cb_b bf16 -> cb_dw bf16)
        cb_wait_front(cb_acc, 8);
        cb_reserve_back(cb_dw, 8);
        reconfig_data_format(cb_acc, cb_b);
        add_bcast_rows_init(cb_acc, cb_b);
        pack_reconfig_data_format(cb_dw);
        for (uint32_t half = 0; half < 2; ++half) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; ++k) {
                add_tiles_bcast_rows(cb_acc, cb_b, half * 4 + k, half * 4 + k, k);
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

        // 3. Fused PW Matmul: cb_dw [32, 256] @ cb_pw [256, 256] -> cb_pw_out
        cb_wait_front(cb_dw, 8);
        cb_reserve_back(cb_pw_out, 8);
        reconfig_data_format(cb_dw, cb_pw);
        pack_reconfig_data_format(cb_pw_out);
        matmul_init(cb_dw, cb_pw);
        for (uint32_t half = 0; half < 2; ++half) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; ++k) {
                uint32_t col = half * 4 + k;
                for (uint32_t kt = 0; kt < 8; ++kt) {
                    matmul_tiles(cb_dw, cb_pw, kt, kt * 8 + col, k);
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

        // 4. Add PW bias + SiLU -> pack_untilize_dest<4, 8> directly to [32, 256] RM in cb_out!
        cb_wait_front(cb_pw_out, 8);
        cb_reserve_back(cb_out, 8);
        reconfig_data_format(cb_pw_out, cb_pb);
        add_bcast_rows_init(cb_pw_out, cb_pb);
        silu_tile_init();
        pack_reconfig_data_format(cb_out);
        pack_untilize_dest_init<4, 8>(cb_out);
        for (uint32_t half = 0; half < 2; ++half) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; ++k) {
                add_tiles_bcast_rows(cb_pw_out, cb_pb, half * 4 + k, half * 4 + k, k);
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

    cb_pop_front(cb_w, 72);
    cb_pop_front(cb_b, 8);
    cb_pop_front(cb_pw, 64);
    cb_pop_front(cb_pb, 8);
}
