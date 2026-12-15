// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

namespace ct2_sub_sfpu {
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
}  // namespace ct2_sub_sfpu

void kernel_main() {
    const uint32_t n_strips = get_arg_val<uint32_t>(0);
    const uint32_t sh_n[2] = {get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2)};

    constexpr uint32_t cb_w0_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w1_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_e_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_patch_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_c0_0_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_c0_1_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_c0_2_id = get_compile_time_arg_val(6);
    constexpr uint32_t cb_tmp_id = get_compile_time_arg_val(7);
    constexpr uint32_t cb_out_id = get_compile_time_arg_val(8);
    constexpr uint32_t cb_pw0_w_id = get_compile_time_arg_val(9);
    constexpr uint32_t cb_pw0_b_id = get_compile_time_arg_val(10);
    constexpr uint32_t cb_dw_out_id = get_compile_time_arg_val(11);

    CircularBuffer cb_w0(cb_w0_id);
    CircularBuffer cb_w1(cb_w1_id);
    CircularBuffer cb_e(cb_e_id);
    CircularBuffer cb_patch(cb_patch_id);
    CircularBuffer cb_tmp(cb_tmp_id);
    CircularBuffer cb_out(cb_out_id);
    CircularBuffer cb_pw0_w(cb_pw0_w_id);
    CircularBuffer cb_pw0_b(cb_pw0_b_id);
    CircularBuffer cb_dw_out(cb_dw_out_id);

    const uint32_t c0_ids[3] = {cb_c0_0_id, cb_c0_1_id, cb_c0_2_id};

    compute_kernel_hw_startup(cb_patch_id, cb_w0_id, cb_c0_0_id);
    ct2_sub_sfpu::fast_silu_init();

    // Wait ONLY for cb_w0 first so conv0 rows 0 & 1 overlap with BRISC loading cb_e/w1/pw0_w/pw0_b!
    cb_w0.wait_front(8);
    bool dw_weights_ready = false;

    auto ensure_dw_weights = [&]() {
        if (!dw_weights_ready) {
            cb_e.wait_front(6);
            cb_w1.wait_front(80);
            cb_pw0_w.wait_front(64);
            cb_pw0_b.wait_front(8);
            dw_weights_ready = true;
        }
    };

    auto compute_conv0_row = [&](uint32_t cb_dst_id) {
        CircularBuffer cb_dst(cb_dst_id);
        cb_patch.wait_front(2);
        cb_dst.reserve_back(16);
        matmul_init(cb_patch_id, cb_w0_id);
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t c_blk = 0; c_blk < 2; ++c_blk) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < 4; ++j) {
                    matmul_tiles(cb_patch_id, cb_w0_id, r, c_blk * 4 + j, j);
                }
                for (uint32_t j = 0; j < 4; ++j) {
                    ct2_sub_sfpu::fast_silu_tile(j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < 4; ++j) {
                    pack_tile<true>(j, cb_dst_id, r * 8 + c_blk * 4 + j);
                }
                tile_regs_release();
            }
        }
        cb_dst.push_back(16);
        cb_patch.pop_front(2);
    };

    auto compute_dw0_row = [&](uint32_t cb_r0_id, uint32_t cb_r1_id, uint32_t cb_r2_id) {
        ensure_dw_weights();
        const uint32_t r_ids[3] = {cb_r0_id, cb_r1_id, cb_r2_id};
        // Step A: select 3x3 stride-2 tiles via E_dw @ R[dh][:, c] -> 72 tiles in cb_tmp
        cb_tmp.reserve_back(72);
        for (uint32_t dh = 0; dh < 3; ++dh) {
            const uint32_t cb_r_id = r_ids[dh];
            matmul_init(cb_e_id, cb_r_id);
            for (uint32_t c = 0; c < 8; ++c) {
                tile_regs_acquire();
                for (uint32_t dw = 0; dw < 3; ++dw) {
                    matmul_tiles(cb_e_id, cb_r_id, dw * 2 + 0, 0 * 8 + c, dw);
                    matmul_tiles(cb_e_id, cb_r_id, dw * 2 + 1, 1 * 8 + c, dw);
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

        // Step B: bias1[c] + sum_{k=0..8} cb_tmp[c*9+k] * w1[k, c] in FP32 DST[0..3] -> cb_dw_out (8 tiles in L1!)
        cb_tmp.wait_front(72);
        cb_dw_out.reserve_back(8);
        for (uint32_t c_blk = 0; c_blk < 2; ++c_blk) {
            const uint32_t c0 = c_blk * 4;
            tile_regs_acquire();
            copy_init(cb_w1_id);
            for (uint32_t j = 0; j < 4; ++j) {
                copy_tile(cb_w1_id, 9 * 8 + c0 + j, j);
            }
            mul_init(cb_tmp_id, cb_w1_id);
            for (uint32_t k = 0; k < 9; ++k) {
                for (uint32_t j = 0; j < 4; ++j) {
                    mul_tiles(cb_tmp_id, cb_w1_id, (c0 + j) * 9 + k, k * 8 + c0 + j, j);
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

        // Step C: Fused in-L1 pw0 (256x256 matmul + bias + fast_silu) -> cb_out
        cb_dw_out.wait_front(8);
        cb_out.reserve_back(8);
        for (uint32_t c_blk = 0; c_blk < 2; ++c_blk) {
            const uint32_t c0 = c_blk * 4;
            tile_regs_acquire();
            copy_init(cb_pw0_b_id);
            for (uint32_t j = 0; j < 4; ++j) {
                copy_tile(cb_pw0_b_id, c0 + j, j);
            }
            matmul_init(cb_dw_out_id, cb_pw0_w_id);
            for (uint32_t k = 0; k < 8; ++k) {
                for (uint32_t j = 0; j < 4; ++j) {
                    matmul_tiles(cb_dw_out_id, cb_pw0_w_id, k, k * 8 + c0 + j, j);
                }
            }
            for (uint32_t j = 0; j < 4; ++j) {
                ct2_sub_sfpu::fast_silu_tile(j);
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
    };

    for (uint32_t si = 0; si < n_strips; ++si) {
        const uint32_t strip_h = sh_n[si];
        compute_conv0_row(c0_ids[0]);
        for (uint32_t s = 0; s < strip_h; ++s) {
            const uint32_t top_slot = (2 * s) % 3;
            const uint32_t mid_slot = (2 * s + 1) % 3;
            const uint32_t bot_slot = (2 * s + 2) % 3;

            compute_conv0_row(c0_ids[mid_slot]);
            compute_conv0_row(c0_ids[bot_slot]);

            CircularBuffer cb_top(c0_ids[top_slot]);
            CircularBuffer cb_mid(c0_ids[mid_slot]);
            CircularBuffer cb_bot(c0_ids[bot_slot]);
            cb_top.wait_front(16);
            cb_mid.wait_front(16);
            cb_bot.wait_front(16);

            compute_dw0_row(c0_ids[top_slot], c0_ids[mid_slot], c0_ids[bot_slot]);

            cb_top.pop_front(16);
            cb_mid.pop_front(16);
        }
        CircularBuffer cb_last(c0_ids[(2 * strip_h) % 3]);
        cb_last.pop_front(16);
    }

    ensure_dw_weights();
    cb_w0.pop_front(8);
    cb_e.pop_front(6);
    cb_w1.pop_front(80);
    cb_pw0_w.pop_front(64);
    cb_pw0_b.pop_front(8);
}
