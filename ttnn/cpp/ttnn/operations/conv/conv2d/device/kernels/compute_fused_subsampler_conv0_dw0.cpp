// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Subsampler Stage 0+1 Compute (v2 - 8-DST-reg full-width pass + hoisted silu_tile_init!):
//   conv0 (3x3 stride 2, 1->256) + bias0 + SiLU -> L1 3-row ring (2 acquires/row instead of 4!)
//   dw0   (3x3 stride 2 depthwise, 256->256) + bias1 -> cb_out (all 8 ch tiles in ONE pass, half acquires!)

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void sub_silu_lut_init() {
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(0.94287109f, 0.59912109f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.17419434f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(0.28710938f, 0.11773682f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.48193359f, 0.73193359f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(0.03102112f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(0.90576172f, 1.0f);
}

template <int ITERATIONS = 8>
inline void calculate_sfpu_sub_silu() {
    sfpi::vLut16ss s01 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut16ss s23 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut16ss s45 = sfpi::l_reg[sfpi::LRegs::LReg2];
    sfpi::vLut16ii i01 = sfpi::l_reg[sfpi::LRegs::LReg4];
    sfpi::vLut16ii i23 = sfpi::l_reg[sfpi::LRegs::LReg5];
    sfpi::vLut16ii i45 = sfpi::l_reg[sfpi::LRegs::LReg6];
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat hx = sfpi::dst_reg[0] * 0.5f;
        sfpi::vFloat t = sfpi::lut(hx, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain);
        sfpi::vFloat res = (t + 1.0f) * hx;
        sfpi::dst_reg[0] = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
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
    constexpr uint32_t H2 = get_compile_time_arg_val(0);
    const uint32_t start_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_p = tt::CBIndex::c_0;
    constexpr uint32_t cb_w0 = tt::CBIndex::c_1;
    constexpr uint32_t cb_dw0_w = tt::CBIndex::c_2;
    constexpr uint32_t cb_dw0_b = tt::CBIndex::c_3;
    constexpr uint32_t cb_shift = tt::CBIndex::c_4;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_r0 = tt::CBIndex::c_24;
    constexpr uint32_t cb_r1 = tt::CBIndex::c_25;
    constexpr uint32_t cb_r2 = tt::CBIndex::c_26;
    constexpr uint32_t cb_sliced = tt::CBIndex::c_27;

    const uint32_t cb_r[3] = {cb_r0, cb_r1, cb_r2};

    compute_kernel_hw_startup(cb_p, cb_w0, cb_r0);
    MATH((::ckernel::sfpu::sub_silu_lut_init()));

    // Wait once for constant weights & shift tiles
    cb_wait_front(cb_w0, 8);
    cb_wait_front(cb_dw0_w, 72);
    cb_wait_front(cb_dw0_b, 8);
    cb_wait_front(cb_shift, 6);

    auto compute_conv0_row = [&](uint32_t dst_cb) {
        cb_wait_front(cb_p, 2);
        cb_reserve_back(dst_cb, 16);
        pack_reconfig_data_format(dst_cb);
        matmul_init(cb_p, cb_w0);
        for (uint32_t half_w = 0; half_w < 2; ++half_w) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 8; ++j) {
                matmul_tiles(cb_p, cb_w0, half_w, j, j);
            }
            for (uint32_t j = 0; j < 8; ++j) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ::ckernel::sfpu::calculate_sfpu_sub_silu<8>, j, VectorMode::RC)));
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 8; ++j) {
                pack_tile<true>(j, dst_cb, half_w * 8 + j);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_p, 2);
        cb_push_back(dst_cb, 16);
        cb_wait_front(dst_cb, 16);
    };

    bool populated = false;
    uint32_t s0 = 0, s1 = 1, s2 = 2;

    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint32_t row_id = start_row + i;
        const uint32_t h2 = row_id % H2;

        if (i == 0 || h2 == 0) {
            if (populated) {
                cb_pop_front(cb_r[s0], 16);
                cb_pop_front(cb_r[s1], 16);
                cb_pop_front(cb_r[s2], 16);
            }
            s0 = 0;
            s1 = 1;
            s2 = 2;
            compute_conv0_row(cb_r[s0]);
            compute_conv0_row(cb_r[s1]);
            compute_conv0_row(cb_r[s2]);
            populated = true;
        } else {
            cb_pop_front(cb_r[s0], 16);
            cb_pop_front(cb_r[s1], 16);
            uint32_t old0 = s0, old1 = s1;
            s0 = s2;
            s1 = old0;
            s2 = old1;
            compute_conv0_row(cb_r[s1]);
            compute_conv0_row(cb_r[s2]);
        }

        const uint32_t row_cbs[3] = {cb_r[s0], cb_r[s1], cb_r[s2]};

        // dw0: process ALL 8 channel tiles simultaneously (8 DST regs!)
        cb_reserve_back(cb_sliced, 72);
        pack_reconfig_data_format(cb_sliced);
        for (uint32_t kh = 0; kh < 3; ++kh) {
            matmul_init(cb_shift, row_cbs[kh]);
            for (uint32_t kw = 0; kw < 3; ++kw) {
                const uint32_t tap = kh * 3 + kw;
                tile_regs_acquire();
                for (uint32_t j = 0; j < 8; ++j) {
                    matmul_tiles(cb_shift, row_cbs[kh], 2 * kw, j, j);
                    matmul_tiles(cb_shift, row_cbs[kh], 2 * kw + 1, 8 + j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < 8; ++j) {
                    pack_tile<true>(j, cb_sliced, tap * 8 + j);
                }
                tile_regs_release();
            }
        }
        cb_push_back(cb_sliced, 72);

        // Accumulate dw0_b + sum_{tap=0..8} sliced[tap] * dw0_w[tap] in DST[0..7] -> cb_out[8]
        cb_wait_front(cb_sliced, 72);
        cb_reserve_back(cb_out, 8);
        pack_reconfig_data_format(cb_out);

        tile_regs_acquire();
        copy_init(cb_dw0_b);
        for (uint32_t j = 0; j < 8; ++j) {
            copy_tile(cb_dw0_b, j, j);
        }
        mul_init(cb_sliced, cb_dw0_w, true);
        for (uint32_t tap = 0; tap < 9; ++tap) {
            for (uint32_t j = 0; j < 8; ++j) {
                mul_tiles(cb_sliced, cb_dw0_w, tap * 8 + j, tap * 8 + j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 8; ++j) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();

        cb_pop_front(cb_sliced, 72);
        cb_push_back(cb_out, 8);
    }

    if (populated) {
        cb_pop_front(cb_r[s0], 16);
        cb_pop_front(cb_r[s1], 16);
        cb_pop_front(cb_r[s2], 16);
    }
    cb_pop_front(cb_w0, 8);
    cb_pop_front(cb_dw0_w, 72);
    cb_pop_front(cb_dw0_b, 8);
    cb_pop_front(cb_shift, 6);
}
