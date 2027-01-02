// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_sfpu_binary_pow.h"
#include "sfpi.h"

namespace ckernel::sfpu {
// ttnn.rpow(exponent, scalar_base) = pow(scalar_base, exponent)
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
inline void calculate_rpow(const uint32_t base_val) {
    sfpi::vFloat base_val_v = Converter::as_float(base_val);
    if constexpr (is_fp32_dest_acc_en) {
        // The base is the same in every row, and so is 2*log2|base| = th + tl, the first and longer half of
        // _sfpu_binary_power_f32_. It is computed once per call and written to two programmable constants (the
        // row body has no LReg to spare for it); a row runs the remaining half (pow * (th + tl), 2**z and the
        // special cases) with the same instructions as before, reading th and tl from the constants.
        // This path reads nothing the init programs and leaves vConstFloatPrgm0/1 changed.
        {
            sfpi::vFloat th, tl;
            _sfpu_log2x2_df_(sfpi::abs(base_val_v), th, tl);
            sfpi::vConstFloatPrgm0 = th;
            sfpi::vConstFloatPrgm1 = tl;
        }
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat pow = sfpi::dst_reg[0];
            sfpi::vFloat z_hi, z_lo;
            _sfpu_pow_z_from_log2x2_df_(sfpi::vConstFloatPrgm0, sfpi::vConstFloatPrgm1, pow, z_hi, z_lo);
            sfpi::vFloat y = _sfpu_pow2_df_(z_hi, z_lo);
            // The store goes through ADDR_MOD_6 (Dest += 2, same step as dst_reg++).
            sfpi::dst_reg[0].mode(ADDR_MOD_6) = _sfpu_binary_power_f32_special_cases_(base_val_v, pow, y);
        }
    } else {
        // Same on a 16-bit Dest: log2|base| of _sfpu_binary_power_21f_ is computed once per call and written to
        // vConstFloatPrgm2, which the init leaves free (it programs vConstFloatPrgm0/1, read here as before).
        sfpi::vFloat absbase;
        sfpi::vConstFloatPrgm2 = _sfpu_binary_power_21f_log2_(base_val_v, absbase);
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat pow = sfpi::dst_reg[0];
            sfpi::dst_reg[0].mode(ADDR_MOD_6) = _sfpu_binary_power_21f_from_log2_<false /*is_fp32_dest_acc_en*/>(
                base_val_v, absbase, sfpi::vConstFloatPrgm2, pow);
        }
    }
}

}  // namespace ckernel::sfpu
