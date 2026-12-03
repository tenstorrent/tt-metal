// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LAB E2b P: the combine's partial-to-scale step, batched over 32 routes. Input: one fp32 tile a batch, row r = the
// 32 down cores' partial sums of squares of route r (the 32 trailers stacked); w: an fp32 tile, row r = w_r in every
// column. Output (fp32 tile): row r = w_r x rsqrt(sum_c part[r, c] / H + eps) in every column.
//   PMODE 0  SFPU: copy the partials and w to DEST, sum each row on the SFPU in fp32 (blaze's subvec_sum lane fold),
//            rsqrt (_calculate_sqrt_body_, as batched_row_norm), x w
//   PMODE 1  blaze RowRms / RsqrtScalar: matmul(partials, ones) -> row sums in every column, then the same SFPU
//            rsqrt x w over the whole tile
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/matmul.h"
#include "blaze/kernels/kernel_includes/tt_metal/hw/inc/api/compute/experimental/batched_row_norm.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
sfpi_inline sfpi::vFloat lab_rsqrt(sfpi::vFloat x, uint32_t inv_h_bits, uint32_t eps_bits) {
    x = x * Converter::as_float(inv_h_bits) + Converter::as_float(eps_bits);
    return _calculate_sqrt_body_<false, true, false>(x);
}
// DST[0]: partials (or row sums already), DST[1]: w. Row r of the result in every column of DST[0].
template <bool SUM_ROWS>
[[gnu::noinline]] void lab_rows_rsqrt_w(uint32_t inv_h_bits, uint32_t eps_bits) {
#pragma GCC unroll 1
    for (int h = 0; h < 2; ++h) {  // rows 0-15 (faces 0, 1), rows 16-31 (faces 2, 3)
#pragma GCC unroll 1
        for (int g = 0; g < 4; ++g) {  // 4-row groups
            const int v = h * 16 + 2 * g;
            sfpi::vFloat s;
            if constexpr (SUM_ROWS) {
                sfpi::vFloat a0 = sfpi::dst_reg[v], a1 = sfpi::dst_reg[v + 1];
                sfpi::vFloat a2 = sfpi::dst_reg[v + 8], a3 = sfpi::dst_reg[v + 9];
                s = (a0 + a1) + (a2 + a3);
                s = batched_row_common::subvec_sum(s);
            } else {
                s = sfpi::dst_reg[v];
            }
            sfpi::vFloat wv = sfpi::dst_reg[32 + v];
            s = lab_rsqrt(s, inv_h_bits, eps_bits) * wv;
            sfpi::dst_reg[v] = s;
            sfpi::dst_reg[v + 1] = s;
            sfpi::dst_reg[v + 8] = s;
            sfpi::dst_reg[v + 9] = s;
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t cb_part = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ones = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t R = get_compile_time_arg_val(4);  // batches of 32 routes
    constexpr uint32_t PMODE = get_compile_time_arg_val(5);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(6);
    constexpr uint32_t INV_H_BITS = get_compile_time_arg_val(7);

    compute_kernel_hw_startup(cb_part, cb_w, cb_out);
    cb_reserve_back(cb_w, 1);  // (L1-backed)
    cb_push_back(cb_w, 1);
    cb_wait_front(cb_w, 1);
    if constexpr (PMODE == 1) {
        cb_reserve_back(cb_ones, 1);
        cb_push_back(cb_ones, 1);
        cb_wait_front(cb_ones, 1);
    }
    for (uint32_t b = 0; b < R; ++b) {
        cb_wait_front(cb_part, 1);
        tile_regs_acquire();
        if constexpr (PMODE == 0) {
            reconfig_data_format_srca(cb_part);
            copy_init(cb_part);
            copy_tile(cb_part, 0, 0);
        } else {
            reconfig_data_format(cb_part, cb_ones);
            matmul_init(cb_part, cb_ones, 0);
            matmul_tiles(cb_part, cb_ones, 0, 0, 0);
            reconfig_data_format_srca(cb_w);
        }
        copy_init(cb_w);
        copy_tile(cb_w, 0, 1);
        batched_row_norm_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::lab_rows_rsqrt_w<PMODE == 0>, 0, VectorMode::RC_custom, INV_H_BITS, EPS_BITS)));
        tile_regs_commit();
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_part, 1);
    }
}
