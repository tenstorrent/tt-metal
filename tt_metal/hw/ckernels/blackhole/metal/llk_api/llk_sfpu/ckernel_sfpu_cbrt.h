// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "cmath_common.h"

namespace ckernel::sfpu {

// This is a modified version of "Fast Calculation of Cube and Inverse Cube
// Roots Using a Magic Constant and Its Implementation on Microcontrollers" by
// Moroz et al. <https://doi.org/10.3390/en14041058>

// Every row is a chain of multiply-adds in which each one reads the result of the one before.
// A multiply-add result can be read by the second instruction after it, not by the first, so a
// row issued alone waits one cycle per step.  The loops below therefore overlap two rows: the
// first instructions of row r+1 (load, abs, initial guess, first products) are issued between
// the last multiply-adds of row r.  The statement order is the instruction order; do not
// reorder statements without looking at the listing.
//
// Consequences of the overlap:
//  - the row that is started early is read with dst_reg[1], because the store of the row before
//    it, which advances Dest through ADDR_MOD_6 (Dest += 2), has not been issued yet;
//  - the input is loaded a second time for the sign, so that no register has to hold it for the
//    whole row;
//  - what one iteration hands to the next is kept in fixed registers, so that every iteration
//    is the same instruction sequence and can be replayed;
//  - the last row of a call has no row to start early.  The row behind it does not belong to the
//    call and may never have been written, and an SFPLOAD of an undefined Dest row is undefined
//    behaviour on Blackhole (ZEROACC in the ISA documentation).  The loops therefore run
//    ITERATIONS - 1 times, and the last row is written out after them without the statements
//    marked "next row": a call reads and writes its own ITERATIONS rows and nothing else.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_cube_root() {
    static_assert(ITERATIONS >= 1, "calculate_cube_root handles the first row and the last row outside the loop");

    sfpi::vFloat negative_third_256 = -0x1.555556p-10f;

    // Magic constant 0x548c2b4b / 256 + 2^23
    sfpi::vFloat magic = 1418472267.0f / 256.0f + 8388608.0f;

    // Start of the first row: x, the initial guess y, and the first products.
    sfpi::vFloat x = sfpi::dst_reg[0];
    x = sfpi::abs(x);

    // Paper wants i = 0x548c2b4b - i/3.
    // Due to lack of integer division and lack of fp32 to u32 cast, we
    // compute this using two instructions: SFPMAD and SFPSHFT.
    //
    // First, we compute (0x548c2b4b - i/3) in fp32, but we also need to
    // add 2^23 to shift the result into the mantissa bits for extraction
    // as integer.  This only works if (0x548c2b4b - i/3)*k < 2^23, so we
    // divide everything by 2^8.
    //
    // f = (0x548c2b4b - i * 1.0/3.0) / 256.0 + 2^23
    //   = (0x548c2b4b/256.0 - i * 1.0/3.0/256.0) + 2^23

    sfpi::vFloat f = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(x), sfpi::RoundMode::Nearest);

    f = f * negative_third_256 + magic;

    // Now, left-shift by 8 to restore integer result.

    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(f) << 8);
    sfpi::vFloat yy = y * y;

    if constexpr (is_fp32_dest_acc_en) {
        // Per row, with a the input and x = abs(a):
        //   c = (x * y) * (y * y)
        //   y = y * (c * (Prgm2 * c + Prgm1) + Prgm0)
        //   d = x * (y * y)
        //   c = d * y - 1
        //   t = c * (-1/3) + 1
        //   result = copysgn(d, a) * (t * t)
        sfpi::vFloat xy = x * y;

        sfpi::l_reg[sfpi::LRegs::LReg2] = x;
        sfpi::l_reg[sfpi::LRegs::LReg3] = y;
        sfpi::l_reg[sfpi::LRegs::LReg4] = yy;
        sfpi::l_reg[sfpi::LRegs::LReg5] = xy;

#pragma GCC unroll 8
        for (int row = 0; row < ITERATIONS - 1; row++) {
            sfpi::vFloat c = xy * yy;
            sfpi::vFloat a = sfpi::dst_reg[0];  // second load of this row's input, for the sign
            sfpi::vFloat t = sfpi::vConstFloatPrgm2 * c + sfpi::vConstFloatPrgm1;
            sfpi::vFloat negative_third = sfpi::addexp(negative_third_256, 8);
            c = c * t + sfpi::vConstFloatPrgm0;
            y = y * c;
            sfpi::vFloat d = y * y;
            sfpi::vFloat a_next = sfpi::dst_reg[1];  // next row; x is still needed by the next statement
            d = x * d;
            x = sfpi::abs(a_next);  // next row
            c = d * y + -1.0f;
            f = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(x), sfpi::RoundMode::Nearest);  // next row
            t = c * negative_third + 1.0f;
            f = f * negative_third_256 + magic;  // next row
            t = t * t;
            d = sfpi::copysgn(d, a);
            d = d * t;
            y = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(f) << 8);  // next row
            yy = y * y;                                                // next row
            xy = x * y;                                                // next row
            sfpi::dst_reg[0].mode(ADDR_MOD_6) = d;

            sfpi::l_reg[sfpi::LRegs::LReg2] = x;
            sfpi::l_reg[sfpi::LRegs::LReg3] = y;
            sfpi::l_reg[sfpi::LRegs::LReg4] = yy;
            sfpi::l_reg[sfpi::LRegs::LReg5] = xy;
        }

        // Last row: the loop body without the statements that start a next row.
        sfpi::vFloat c = xy * yy;
        sfpi::vFloat a = sfpi::dst_reg[0];  // second load of this row's input, for the sign
        sfpi::vFloat t = sfpi::vConstFloatPrgm2 * c + sfpi::vConstFloatPrgm1;
        sfpi::vFloat negative_third = sfpi::addexp(negative_third_256, 8);
        c = c * t + sfpi::vConstFloatPrgm0;
        y = y * c;
        sfpi::vFloat d = y * y;
        d = x * d;
        c = d * y + -1.0f;
        t = c * negative_third + 1.0f;
        t = t * t;
        d = sfpi::copysgn(d, a);
        d = d * t;
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = d;
    } else {
        // Per row, with a the input and x = abs(a):
        //   d = x * (y * y)
        //   c = d * y
        //   t = c * (Prgm2 * c + Prgm1) + Prgm0
        //   result = copysgn(d, a) * (t * t), rounded to 16 bits
        sfpi::l_reg[sfpi::LRegs::LReg2] = x;
        sfpi::l_reg[sfpi::LRegs::LReg3] = y;
        sfpi::l_reg[sfpi::LRegs::LReg4] = yy;

#pragma GCC unroll 8
        for (int row = 0; row < ITERATIONS - 1; row++) {
            sfpi::vFloat d = x * yy;
            sfpi::vFloat a = sfpi::dst_reg[0];  // second load of this row's input, for the sign
            sfpi::vFloat c = d * y;
            d = sfpi::copysgn(d, a);
            sfpi::vFloat t = sfpi::vConstFloatPrgm2 * c + sfpi::vConstFloatPrgm1;
            x = sfpi::dst_reg[1];  // next row
            t = c * t + sfpi::vConstFloatPrgm0;
            x = sfpi::abs(x);  // next row
            t = t * t;
            f = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(x), sfpi::RoundMode::Nearest);  // next row
            d = d * t;
            f = f * negative_third_256 + magic;  // next row
            d = sfpi::convert<sfpi::vFloat16b>(d, sfpi::RoundMode::Nearest);
            y = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(f) << 8);  // next row
            yy = y * y;                                                // next row
            sfpi::dst_reg[0].mode(ADDR_MOD_6) = d;

            sfpi::l_reg[sfpi::LRegs::LReg2] = x;
            sfpi::l_reg[sfpi::LRegs::LReg3] = y;
            sfpi::l_reg[sfpi::LRegs::LReg4] = yy;
        }

        // Last row: the loop body without the statements that start a next row.
        sfpi::vFloat d = x * yy;
        sfpi::vFloat a = sfpi::dst_reg[0];  // second load of this row's input, for the sign
        sfpi::vFloat c = d * y;
        d = sfpi::copysgn(d, a);
        sfpi::vFloat t = sfpi::vConstFloatPrgm2 * c + sfpi::vConstFloatPrgm1;
        t = c * t + sfpi::vConstFloatPrgm0;
        t = t * t;
        d = d * t;
        d = sfpi::convert<sfpi::vFloat16b>(d, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = d;
    }
}

template <bool APPROXIMATION_MODE>
inline void cube_root_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = 0x1.c09806p0f;
    sfpi::vConstFloatPrgm1 = -0x1.403e6cp0f;
    sfpi::vConstFloatPrgm2 = 0x1.04cdb2p-1f;
}

}  // namespace ckernel::sfpu
