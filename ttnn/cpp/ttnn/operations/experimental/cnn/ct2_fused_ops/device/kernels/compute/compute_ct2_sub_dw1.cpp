// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/circular_buffer.h"

namespace ct2_dw1_sfpu {
#ifdef TRISC_MATH
inline void init_silu_poly() {
    sfpi::vConstFloatPrgm0 = -369.329925537109375f;  // -256 / ln(2)
    sfpi::vConstFloatPrgm1 = 32498.0f;               // centered Schraudolph bias
    sfpi::vConstFloatPrgm2 = 0.99609375f;            // centers Blackhole approx_recip truncation bias
}

inline void calculate_fast_silu() {
#pragma GCC unroll 4
    for (int d = 0; d < 4; d++) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];

        sfpi::vFloat v0 = sfpi::vConstFloatPrgm0 * x0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat v1 = sfpi::vConstFloatPrgm0 * x1 + sfpi::vConstFloatPrgm1;
        sfpi::vUInt u0 = sfpi::convert<sfpi::vUInt16>(v0, sfpi::RoundMode::Nearest);
        sfpi::vUInt u1 = sfpi::convert<sfpi::vUInt16>(v1, sfpi::RoundMode::Nearest);
        sfpi::vFloat e0 = sfpi::as<sfpi::vFloat>(sfpi::shft(u0, 15));
        sfpi::vFloat e1 = sfpi::as<sfpi::vFloat>(sfpi::shft(u1, 15));

        sfpi::dst_reg[0] = sfpi::approx_recip(e0 + sfpi::vConstFloatPrgm2) * x0;
        sfpi::dst_reg[1] = sfpi::approx_recip(e1 + sfpi::vConstFloatPrgm2) * x1;
        sfpi::dst_reg += 2;
    }
}
#endif

ALWI void fast_silu_init() {
    MATH((init_silu_poly()));
}

ALWI void fast_silu_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(calculate_fast_silu, idst, VectorMode::RC)));
}
}  // namespace ct2_dw1_sfpu

void kernel_main() {
    const uint32_t unit_count = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_w_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_e_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_in_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_tmp_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_dw_out_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_pw1_w_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_pw1_b_id = get_compile_time_arg_val(6);
    constexpr uint32_t cb_out_id = get_compile_time_arg_val(7);

    CircularBuffer cb_w(cb_w_id);
    CircularBuffer cb_e(cb_e_id);
    CircularBuffer cb_in(cb_in_id);
    CircularBuffer cb_tmp(cb_tmp_id);
    CircularBuffer cb_dw_out(cb_dw_out_id);
    CircularBuffer cb_pw1_w(cb_pw1_w_id);
    CircularBuffer cb_pw1_b(cb_pw1_b_id);
    CircularBuffer cb_out(cb_out_id);

    compute_kernel_hw_startup(cb_e_id, cb_in_id, cb_tmp_id);
    ct2_dw1_sfpu::fast_silu_init();

    cb_e.wait_front(6);
    cb_w.wait_front(80);
    cb_pw1_w.wait_front(64);
    cb_pw1_b.wait_front(8);

    for (uint32_t u = 0; u < unit_count; ++u) {
        cb_in.wait_front(40);

        // Step A: Build 72 selected tap tiles (8 channels x 9 taps)
        cb_tmp.reserve_back(72);
        matmul_init(cb_e_id, cb_in_id);
        for (uint32_t c = 0; c < 8; ++c) {
            for (uint32_t dh = 0; dh < 3; ++dh) {
                tile_regs_acquire();
                for (uint32_t dw = 0; dw < 3; ++dw) {
                    matmul_tiles(cb_e_id, cb_in_id, dw, dh * 8 + c, dw);
                    matmul_tiles(cb_e_id, cb_in_id, 3 + dw, (dh + 2) * 8 + c, dw);
                }
                tile_regs_commit();
                tile_regs_wait();
                const uint32_t base = c * 9 + dh * 3;
                pack_tile<true>(0, cb_tmp_id, base + 0);
                pack_tile<true>(1, cb_tmp_id, base + 1);
                pack_tile<true>(2, cb_tmp_id, base + 2);
                tile_regs_release();
            }
        }
        cb_tmp.push_back(72);
        cb_in.pop_front(40);

        // Step B: dw1 -> 8 tiles in cb_dw_out
        cb_tmp.wait_front(72);
        cb_dw_out.reserve_back(8);
        for (uint32_t c_blk = 0; c_blk < 2; ++c_blk) {
            const uint32_t c0 = c_blk * 4;
            tile_regs_acquire();
            copy_init(cb_w_id);
            for (uint32_t j = 0; j < 4; ++j) {
                copy_tile(cb_w_id, 9 * 8 + c0 + j, j);
            }
            mul_init(cb_tmp_id, cb_w_id);
            for (uint32_t k = 0; k < 9; ++k) {
                for (uint32_t j = 0; j < 4; ++j) {
                    mul_tiles(cb_tmp_id, cb_w_id, (c0 + j) * 9 + k, k * 8 + c0 + j, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) {
                pack_tile<true>(j, cb_dw_out_id, c0 + j);
            }
            tile_regs_release();
        }
        cb_dw_out.push_back(8);
        cb_tmp.pop_front(72);

        // Step C: Fused in-L1 pw1 (256x256 matmul + bias + fast_silu) -> cb_out (writer applies m2!)
        cb_dw_out.wait_front(8);
        cb_out.reserve_back(8);
        for (uint32_t c_blk = 0; c_blk < 2; ++c_blk) {
            const uint32_t c0 = c_blk * 4;
            tile_regs_acquire();
            copy_init(cb_pw1_b_id);
            for (uint32_t j = 0; j < 4; ++j) {
                copy_tile(cb_pw1_b_id, c0 + j, j);
            }
            matmul_init(cb_dw_out_id, cb_pw1_w_id);
            for (uint32_t k = 0; k < 8; ++k) {
                for (uint32_t j = 0; j < 4; ++j) {
                    matmul_tiles(cb_dw_out_id, cb_pw1_w_id, k, k * 8 + c0 + j, j);
                }
            }
            for (uint32_t j = 0; j < 4; ++j) {
                ct2_dw1_sfpu::fast_silu_tile(j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) {
                pack_tile<true>(j, cb_out_id, c0 + j);
            }
            tile_regs_release();
        }
        cb_out.push_back(8);
        cb_dw_out.pop_front(8);
    }

    cb_pw1_b.pop_front(8);
    cb_pw1_w.pop_front(64);
    cb_w.pop_front(80);
    cb_e.pop_front(6);
}
