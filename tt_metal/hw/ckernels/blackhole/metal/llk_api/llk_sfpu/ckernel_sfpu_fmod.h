// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel {
namespace sfpu {

template <bool APPROXIMATION_MODE>
inline void init_fmod(const uint value, const uint recip) {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = Converter::as_float(value);
    sfpi::vConstFloatPrgm1 = Converter::as_float(recip);
}

// The last step of a row of calculate_fmod: a result of magnitude |value| is zero. `distance` is |v| - |value|.
sfpi_inline void _fmod_zero_at_divisor_(sfpi::vFloat& v, const sfpi::vFloat& distance) {
    v_if(distance == 0.0f) { v = 0.0f; }
    v_endif;
}

// One row of calculate_fmod. On return v is fmod(val, value) except for its last step (_fmod_zero_at_divisor_),
// and it is not stored yet: the next row, or the caller after the last row, finishes and stores it.
// s is |value| and recip_val is |1 / value|.
//
// The quotient val / value is computed once and truncated in place: it is kept where its exponent is 23 or more,
// set to zero where the exponent is negative, and has its fraction bits shifted out and back in between.
//
// An instruction that reads an SFPMUL/SFPADD/SFPMAD result in the very next cycle is held for one cycle; one that
// does not read it uses the cycle. So the end of the row before is interleaved with the start of this row: the
// load of val sits between |v| - s of the row before and its test, the store of the row before behind this row's
// quotient, the `exp < 23` test behind quotient * s, and a register copy behind the last SFPMAD.
// The store steps Dest to this row through ADDR_MOD_6 (dest += 2), which replaces the dst_reg++ of each row; val
// is loaded before it, from one row ahead.
template <bool FIRST_ROW>
sfpi_inline void _fmod_row_(sfpi::vFloat& v, const sfpi::vFloat& s, const sfpi::vFloat& recip_val) {
    sfpi::vFloat distance;
    if constexpr (!FIRST_ROW) {
        distance = sfpi::abs(v) - s;
    }
    sfpi::vFloat val = sfpi::dst_reg[FIRST_ROW ? 0 : 1];
    if constexpr (!FIRST_ROW) {
        _fmod_zero_at_divisor_(v, distance);
    }
    sfpi::vFloat v_abs = sfpi::abs(val);

    sfpi::vFloat quotient = v_abs * recip_val;
    if constexpr (!FIRST_ROW) {
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = v;
    }
    sfpi::vInt exp = sfpi::exexp(quotient);
    v_if(exp < 0) { quotient = 0.0f; }
    // Since fp32 has 23 mantissa bits, the LSB represents the fractional part when exp < 23.
    // We effectively round off the fractional bits to zero by right shifting using (exp - 23) and then left
    // shifting it back using (0 - (exp - 23)).
    v_elseif(exp < 23) {
        sfpi::vInt shift = exp - 23;
        quotient = sfpi::as<sfpi::vFloat>(shft((shft(sfpi::as<sfpi::vUInt>(quotient), shift)), (0 - shift)));
    }
    v_endif;

    sfpi::vFloat quotient_s = quotient * s;
    v_if(exp < 23 && quotient_s > v_abs) { quotient = quotient - 1; }
    v_endif;
    sfpi::vFloat magnitude = v_abs - quotient * s;

    // SFPSETSGN leaves its result in the register of the sign source, and v has to be in the same register in
    // every row. Naming val's register here makes the compiler copy val into v's register in front of the
    // SFPSETSGN, in the cycle behind the SFPMAD, instead of copying the result back at the end of the row.
    sfpi::l_reg[sfpi::LRegs::LReg3] = val;
    v = sfpi::copysgn(magnitude, sfpi::vFloat(sfpi::l_reg[sfpi::LRegs::LReg3]));

    v_if(s == 0) { v = std::numeric_limits<float>::quiet_NaN(); }
    v_endif;

    constexpr auto iter = 10;
    for (int l = 0; l < iter; l++) {
        v_if(v >= s) { v = v - s; }
        v_endif;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_fmod() {
    static_assert(ITERATIONS >= 1, "calculate_fmod() handles the first row and the last store outside the loop");
    // SFPU microcode
    sfpi::vFloat s = sfpi::abs(sfpi::vConstFloatPrgm0);
    sfpi::vFloat recip_val = sfpi::abs(sfpi::vConstFloatPrgm1);

    // Rows are rotated: row d is finished and stored while row d + 1 starts, and the last row after the loop.
    sfpi::vFloat v;
    _fmod_row_<true /*FIRST_ROW*/>(v, s, recip_val);
#pragma GCC unroll 0
    for (int d = 1; d < ITERATIONS; d++) {
        _fmod_row_<false /*FIRST_ROW*/>(v, s, recip_val);
    }
    sfpi::vFloat distance = sfpi::abs(v) - s;
    _fmod_zero_at_divisor_(v, distance);
    sfpi::dst_reg[0].mode(ADDR_MOD_6) = v;
}

}  // namespace sfpu
}  // namespace ckernel
