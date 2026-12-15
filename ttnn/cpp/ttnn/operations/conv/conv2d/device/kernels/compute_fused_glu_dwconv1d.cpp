// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused compute kernel for Conformer conv sublayer (v5 - 8-DST-reg Phase 1 (4/acq) & Phase 2b (7/acq) + SFPI GLU/SiLU!):
//   Phase 1: gl[ti] = (a[ti] * bcast_col(row_mask[ti])) * _sfpu_sigmoid_(b[ti]) -> cb_gl[0..Ht-1]
//   Phase 2: NCRISC shifts cb_gl -> double-buffered cb_shifted via set_state/with_state L1 NoC;
//            TRISC runs 7-tile pure-FPU multiply-accumulate (only 2 acquires/strip!) + SFPI SiLU -> cb_out!

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void glu_lut_init() {
    // 6-entry SFPLUTFP32 FP16 minimax table for 0.5*tanh(u) on |u| = 0.5, 1.0, 1.5, 2.0, 3.0.
    // With u = 0.5*b, sigmoid(b) = lut(0.5*b) + 0.5f (max error 0.00585).
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(0.47143555f, 0.29956055f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.08709717f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(0.14355469f, 0.05886841f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.24096680f, 0.36596680f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(0.01551056f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(0.45288086f, 0.5f);
}

template <int ITERATIONS = 8, bool is_fp32_dest_acc_en = false>
inline void calculate_sfpu_glu(const std::uint32_t dst_a, const std::uint32_t dst_b, const std::uint32_t dst_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    sfpi::vLut16ss s01 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut16ss s23 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut16ss s45 = sfpi::l_reg[sfpi::LRegs::LReg2];
    sfpi::vLut16ii i01 = sfpi::l_reg[sfpi::LRegs::LReg4];
    sfpi::vLut16ii i23 = sfpi::l_reg[sfpi::LRegs::LReg5];
    sfpi::vLut16ii i45 = sfpi::l_reg[sfpi::LRegs::LReg6];
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat hb = sfpi::dst_reg[dst_b * dst_tile_size_sfpi] * 0.5f;
        sfpi::vFloat sig = sfpi::lut(hb, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain) + 0.5f;
        sfpi::vFloat a = sfpi::dst_reg[dst_a * dst_tile_size_sfpi];
        sfpi::vFloat res = a * sig;
        if constexpr (!is_fp32_dest_acc_en) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[dst_out * dst_tile_size_sfpi] = res;
        sfpi::dst_reg++;
    }
    sfpi::l_reg[sfpi::LRegs::LReg0] = s01;
    sfpi::l_reg[sfpi::LRegs::LReg1] = s23;
    sfpi::l_reg[sfpi::LRegs::LReg2] = s45;
    sfpi::l_reg[sfpi::LRegs::LReg4] = i01;
    sfpi::l_reg[sfpi::LRegs::LReg5] = i23;
    sfpi::l_reg[sfpi::LRegs::LReg6] = i45;
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr uint32_t batch_t = get_compile_time_arg_val(2);  // 7 for Ht=14 (2 acquires/strip!)
    const uint32_t start_strip = get_arg_val<uint32_t>(0);
    const uint32_t num_strips = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_a = tt::CBIndex::c_0;
    constexpr uint32_t cb_b = tt::CBIndex::c_1;
    constexpr uint32_t cb_rm = tt::CBIndex::c_2;
    constexpr uint32_t cb_w = tt::CBIndex::c_3;
    constexpr uint32_t cb_bias = tt::CBIndex::c_4;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_gl = tt::CBIndex::c_24;
    constexpr uint32_t cb_sh0 = tt::CBIndex::c_25;
    constexpr uint32_t cb_sh1 = tt::CBIndex::c_26;
    constexpr uint32_t cb_gl_sync = tt::CBIndex::c_27;

    compute_kernel_hw_startup(cb_a, cb_rm, cb_gl);

    // Hoist SFPU LUT init once for the entire kernel!
    mul_binary_tile_init();
    MATH((::ckernel::sfpu::glu_lut_init()));

    uint32_t prev_wt = 0xFFFFFFFFu;

    for (uint32_t s = 0; s < num_strips; ++s) {
        const uint32_t strip_id = start_strip + s;
        const uint32_t wt = strip_id / B;

        if (wt != prev_wt) {
            if (prev_wt != 0xFFFFFFFFu) {
                cb_pop_front(cb_w, 9);
                cb_pop_front(cb_bias, 1);
            }
            cb_wait_front(cb_w, 9);
            cb_wait_front(cb_bias, 1);
            prev_wt = wt;
        }

        // ============================================================
        // Phase 1: 4-pair/acquire (8 DST regs) fused SFPI GLU + row_mask -> cb_gl
        // ============================================================
        cb_wait_front(cb_a, Ht);
        cb_wait_front(cb_b, Ht);
        cb_wait_front(cb_rm, Ht);
        cb_reserve_back(cb_gl, Ht);
        cb_reserve_back(cb_gl_sync, 1);
        reconfig_data_format(cb_a, cb_rm);
        pack_reconfig_data_format(cb_gl);

        for (uint32_t ti = 0; ti < Ht; ti += 4) {
            const uint32_t cnt = (ti + 4 <= Ht) ? 4 : (Ht - ti);
            tile_regs_acquire();
            mul_bcast_cols_init(cb_a, cb_rm);
            for (uint32_t j = 0; j < cnt; ++j) {
                mul_tiles_bcast_cols(cb_a, cb_rm, ti + j, ti + j, j);
            }
            copy_init(cb_b);
            for (uint32_t j = 0; j < cnt; ++j) {
                copy_tile(cb_b, ti + j, 4 + j);
            }
            for (uint32_t j = 0; j < cnt; ++j) {
                MATH((_llk_math_eltwise_binary_sfpu_params_(
                    ::ckernel::sfpu::calculate_sfpu_glu<8, DST_ACCUM_MODE>, j, 4 + j, j, VectorMode::RC)));
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; ++j) {
                pack_tile<true>(j, cb_gl, ti + j);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_a, Ht);
        cb_pop_front(cb_b, Ht);
        cb_pop_front(cb_rm, Ht);
        cb_push_back(cb_gl, Ht);
        cb_push_back(cb_gl_sync, 1);

        // ============================================================
        // Phase 2: 7-tile/acquire pure-FPU Depthwise Conv1d + 1-cycle SFPLUTFP32 SiLU -> cb_out
        // ============================================================
        cb_reserve_back(cb_out, Ht);
        reconfig_data_format(cb_sh0, cb_w);
        pack_reconfig_data_format(cb_out);

        for (uint32_t ti0 = 0; ti0 < Ht; ti0 += batch_t) {
            const uint32_t cnt = (ti0 + batch_t <= Ht) ? batch_t : (Ht - ti0);
            cb_wait_front(cb_sh0, batch_t * 4);
            cb_wait_front(cb_sh1, batch_t * 4);

            tile_regs_acquire();
            copy_init(cb_bias);
            for (uint32_t t = 0; t < cnt; ++t) {
                copy_tile(cb_bias, 0, t);
            }

            // Accumulate in exact tap order w0,w1 -> w2,w3,w5,w6 -> w7,w8 -> w4 (bit-identical to v5!)
            mul_init(cb_sh1, cb_w, true);
            for (uint32_t t = 0; t < cnt; ++t) {
                const uint32_t base = t * 4;
                mul_tiles(cb_sh1, cb_w, base + 0, 0, t);
                mul_tiles(cb_sh1, cb_w, base + 1, 1, t);
            }

            mul_init(cb_sh0, cb_w, true);
            for (uint32_t t = 0; t < cnt; ++t) {
                const uint32_t base = t * 4;
                mul_tiles(cb_sh0, cb_w, base + 0, 2, t);
                mul_tiles(cb_sh0, cb_w, base + 1, 3, t);
                mul_tiles(cb_sh0, cb_w, base + 2, 5, t);
                mul_tiles(cb_sh0, cb_w, base + 3, 6, t);
            }

            mul_init(cb_sh1, cb_w, true);
            for (uint32_t t = 0; t < cnt; ++t) {
                const uint32_t base = t * 4;
                mul_tiles(cb_sh1, cb_w, base + 2, 7, t);
                mul_tiles(cb_sh1, cb_w, base + 3, 8, t);
            }

            // Center tap from cb_gl (weight 4): cb_gl is 2x-buffered and popped by writer, so TRISC indexes slot (s & 1)!
            const uint32_t gl_off = (s & 1u) * Ht;
            mul_init(cb_gl, cb_w, true);
            for (uint32_t t = 0; t < cnt; ++t) {
                mul_tiles(cb_gl, cb_w, gl_off + ti0 + t, 4, t);
            }

            for (uint32_t t = 0; t < cnt; ++t) {
                MATH((_llk_math_eltwise_binary_sfpu_params_(
                    ::ckernel::sfpu::calculate_sfpu_glu<8, DST_ACCUM_MODE>, t, t, t, VectorMode::RC)));
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t t = 0; t < cnt; ++t) {
                pack_tile<true>(t, cb_out, ti0 + t);
            }
            tile_regs_release();

            cb_pop_front(cb_sh0, batch_t * 4);
            cb_pop_front(cb_sh1, batch_t * 4);
        }

        cb_push_back(cb_out, Ht);
    }

    if (prev_wt != 0xFFFFFFFFu) {
        cb_pop_front(cb_w, 9);
        cb_pop_front(cb_bias, 1);
    }
}
