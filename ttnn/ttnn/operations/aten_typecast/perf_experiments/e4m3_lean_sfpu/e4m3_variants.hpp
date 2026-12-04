// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// e4m3_lean_sfpu bake-off: implementations of ONE function, fp32 DEST value -> nearest float8_e4m3fn value (RNE,
// held as fp32), each a chain element E4m3V<Variant> (UnaryOp CRTP: init() + exec_impl(slot_offset)), so a winner
// graduates as-is. Variant ids (keep in sync with VARIANTS in e4m3_bench.py):
//
//   0 base         the current element (integer RNE at a variable bit p = max(141 - e, 20), two v_if fix-ups)
//   1 magic        float "magic number" rounding: r = (|x| + M) - M, M = 2^(max(E, -6) + 20); NaN above 464 (sfpi)
//   2 magic_nonan  as 1 without the NaN fix-up (|x| > 464 gives 480, 512, ... instead of NaN)
//   3 raw1         1's math in raw TTI, one row per step (12 instr / row)
//   4 raw2         1's math in raw TTI, two rows interleaved per step (12 instr / row, MAD latency hidden)
//   5 raw2_nonan   4 without the NaN fix-up (10 instr / row)
//   6 mad2         4 with the 2^20 scaling folded into the two MADs (no DIVP2): 11 instr / row
//   7 mad2_nonan   6 without the NaN fix-up: 9 instr / row
//   8 sgn2         signed 1.5 * 2^k magic constant (no abs on the value, no copysign), NaN via |x| > 464: 10 / row
//   9 sgn2_nonan   8 without the NaN fix-up: 8 instr / row
//  10 sgn2_tile    8 over the whole tile in ONE call (VectorMode::None, 32 rows, one replay recording): the per-face
//                  call + SETRWC overhead of VectorMode::RC is gone; DEST advances linearly through the 4 faces
//  11 sgn2_nonan_tile  9 the same way
//  12 mad2_tile    6 the same way (bit-identical holder output to 0, in and out of the contract)
//  13 sgn2_nonan_and3_tile  11 with abs + setman replaced by one 3-operand SFPAND x & 0x7F800000 (BH's SFPAND
//                  mod1 = 1 form: VD = VB & VC, VB in imm12[3:0]; measured): 7 instr / row
//  14 sfpi2_tile   12's algorithm in plain sfpi (two rows per step, whole tile per call): the no-raw-TTI option
//
// Why the magic variants are exact: they use the SFPU's float adder (SFPMAD, exact product + one rounding) as the
// rounding unit. That is only correct if the adder rounds to nearest even with a full sticky bit; the bench proves it
// on BH by an exhaustive sweep of every float32 |x| <= 464, both signs (test_e4m3_correctness.py).
//
// Raw-LLK note (3-13): no LLK API / helper rounds to the float8_e4m3fn grid (the op's element is already custom sfpi).
// The raw-TTI bodies bypass the sfpi compiler's code generation to (a) interleave two rows so every MAD result is
// consumed >= 2 instructions later, (b) carry the DEST increment on the store (ADDR_MOD_6) instead of a TTINCRWC per
// row, (c) take the NaN mask from the dead sum in place (no SFPMOV), and (d) record the body once per tile.

#include <cstdint>

#include "api/compute/common_globals.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "lltt.h"

namespace ckernel::sfpu {

// ---- 0: base (verbatim copy of the op's calculate_aten_typecast_e4m3) ----------------------------------------------
template <int ITERATIONS = 8>
inline void e4m3_lean_base() {
    constexpr int kNormalDrop = 20;
    constexpr int kSubnormalDropBase = 141;
    constexpr int kTwoPowMinus10 = 0x3A800000;
    constexpr int kTie464 = 0x43E80000;
    constexpr int kQuietNaN = 0x7FC00000;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat x = sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>();
        const sfpi::vUInt a = sfpi::as<sfpi::vUInt>(sfpi::setsgn(x, 0));

        sfpi::vInt np = sfpi::as<sfpi::vInt>(a >> 23) - kSubnormalDropBase;
        v_if(np > -kNormalDrop) { np = -kNormalDrop; }
        v_endif;
        const sfpi::vUInt right_by_p = sfpi::as<sfpi::vUInt>(np);
        const sfpi::vUInt p = sfpi::as<sfpi::vUInt>(-np);

        const sfpi::vUInt odd = ((a | 0x800000u) << right_by_p) & 1u;
        const sfpi::vUInt half_minus_one = (sfpi::vUInt(1) << (p - 1)) - 1;
        sfpi::vUInt r = a + half_minus_one + odd;
        r = (r << right_by_p) << p;

        sfpi::vInt result = sfpi::as<sfpi::vInt>(r);
        const sfpi::vInt ai = sfpi::as<sfpi::vInt>(a);
        v_if(ai <= kTwoPowMinus10) { result = 0; }
        v_elseif(ai > kTie464) { result = kQuietNaN; }
        v_endif;

        sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>() = sfpi::copysgn(sfpi::as<sfpi::vFloat>(result), x);
        sfpi::dst_reg++;
    }
}

// ---- 1 / 2: magic-number rounding through the float adder
// ------------------------------------------------------------ The float8 grid step at |x|'s binade 2^E is 2^(E-3) for
// normals (E >= -6) and 2^-9 below. M = 2^(max(E,-6)+20) has ulp(M) = exactly that step and an even M / step (2^23),
// and |x| < 2^(E+1) <= M, so s = |x| + M lies in [M, 2M]: ONE rounding of the sum to the adder's precision is RNE of
// |x| on the float8 grid (ties to the even float8 mantissa), and s - M is then exact (Sterbenz). Everything below 2^-10
// lands on M (0); 2^-10 is a tie -> 0. |x| in (464, 512) rounds to 480 or 512 (no float8 value): variant 1 turns every
// r > 448 into NaN.
template <bool KeepNaN, int ITERATIONS = 8>
inline void e4m3_lean_magic() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat x = sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>();
        const sfpi::vFloat a = sfpi::abs(x);
        sfpi::vFloat m = sfpi::setman(a, 0);  // 2^E (0 for zero / denormal)
        m = sfpi::max(m, 0.015625f);          // 2^max(E, -6)
        m = sfpi::addexp(m, 20);              // M = 2^(max(E,-6)+20)
        const sfpi::vFloat s = a + m;         // the one rounding
        sfpi::vFloat r = s - m;               // exact
        if constexpr (KeepNaN) {
            const sfpi::vUInt big = sfpi::mask(r > sfpi::vFloat(sfpi::vConstFloatPrgm1));  // r > 448
            r = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(r) | big);                    // -> all-ones NaN
        }
        sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>() = sfpi::copysgn(r, x);
        sfpi::dst_reg++;
    }
}

// ---- 3 / 4 / 5: the magic body in raw TTI (sfpi cannot express two of its savings) ---------------------------------
// Same math as 1, per row: LOAD, ABS, SETMAN, LOADI, SWAP, DIVP2, ADD, ADD(-), [GT, OR], SETSGN, STORE = 12 (10
// without NaN), vs sfpi's 14 for variant 1:
//   - the NaN mask is taken from the dead sum s = M + r (s > 2^28 + 448 <=> r > 448, since M = 2^28 exactly on the
//     only binade that holds both 448 and 480, M >= 2^29 above, M + r < 2^28 below), so SFPGT overwrites s in place:
//     no SFPMOV copy;
//   - the store carries the DEST increment (ADDR_MOD_6, +2), so there is no TTINCRWC per row.
// raw2 interleaves two rows (A at +0, B at +2) so every MAD result is consumed >= 2 instructions later; each
// iteration is recorded once into the replay buffer and replayed.
// Registers: row A uses LREG0-3, row B LREG4-7 (x, a -> r, m -> M, s -> mask).
template <uint32_t X, uint32_t A, uint32_t M, uint32_t S>
struct E4m3RawRow {
    template <uint32_t Off>
    static inline void load() {
        TTI_SFPLOAD(X, InstrModLoadStore::FP32, ADDR_MOD_7, Off);
    }
    static inline void abs() { TTI_SFPABS(0, X, A, 1); }
    static inline void setman() { TTI_SFPSETMAN(0, A, M, 1); }
    // M = max(M, 2^-6). SFPSWAP writes BOTH operands (VD gets the min), so 2^-6 is reloaded into the (still free)
    // s register each row: measured on BH, a swap against the constant register LREG12 overwrites it.
    static inline void cst() { TTI_SFPLOADI(S, 0 /*FLOATB*/, 0x3C80); }  // 2^-6 as bfloat16
    static inline void swap() { TTI_SFPSWAP(0, M, S, 1); }
    static inline void divp2() { TTI_SFPDIVP2(20, M, M, 1); }
    static inline void add() { TTI_SFPADD(p_sfpu::LCONST_1, A, M, S, 0); }  // s = a + M
    static inline void sub() { TTI_SFPADD(p_sfpu::LCONST_1, M, S, A, 1); }  // r = s - M
    static inline void gt() { TTI_SFPGT(0, p_sfpu::LREG13, S, 8); }         // s = (s > 2^28 + 448) ? ~0 : 0
    static inline void orr() { TTI_SFPOR(0, S, A, 0); }                     // r |= mask
    static inline void sgn() { TTI_SFPSETSGN(0, A, X, 0); }                 // x = copysign(r, x)
    static inline void store() { TTI_SFPSTORE(X, InstrModLoadStore::FP32, ADDR_MOD_6, 0); }  // DEST += 2
};
using RowA = E4m3RawRow<p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LREG3>;
using RowB = E4m3RawRow<p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG6, p_sfpu::LREG7>;

template <bool KeepNaN>
inline void e4m3_raw1_row() {
    RowA::load<0>();
    RowA::abs();
    RowA::setman();
    RowA::cst();
    RowA::swap();
    RowA::divp2();
    RowA::add();
    RowA::sub();
    if constexpr (KeepNaN) {
        RowA::gt();
        RowA::orr();
    }
    RowA::sgn();
    RowA::store();
}

template <bool KeepNaN>
inline void e4m3_raw2_rows() {
    RowA::load<0>();
    RowB::load<2>();
    RowA::abs();
    RowB::abs();
    RowA::setman();
    RowB::setman();
    RowA::cst();
    RowB::cst();
    RowA::swap();
    RowB::swap();
    RowA::divp2();
    RowB::divp2();
    RowA::add();
    RowB::add();
    RowA::sub();
    RowB::sub();
    if constexpr (KeepNaN) {
        RowA::gt();
        RowB::gt();
        RowA::orr();
        RowB::orr();
    }
    RowA::sgn();
    RowB::sgn();
    RowA::store();  // DEST += 2: row B is now at +0
    RowB::store();
}

template <bool KeepNaN, int Rows, int ITERATIONS = 8>
inline void e4m3_lean_raw() {
    static_assert(ITERATIONS % Rows == 0, "e4m3_lean_raw: ITERATIONS must be a multiple of Rows");
    constexpr uint32_t kLen = (KeepNaN ? 12u : 10u) * Rows;
    lltt::record<lltt::Exec>(0, kLen);
    if constexpr (Rows == 1) {
        e4m3_raw1_row<KeepNaN>();
    } else {
        e4m3_raw2_rows<KeepNaN>();
    }
#pragma GCC unroll 8
    for (int d = Rows; d < ITERATIONS; d += Rows) {
        lltt::replay(0, kLen);
    }
}

// ---- 6 / 7: abs-based, the DIVP2 fused into the MAD ----------------------------------------------------------------
// s = m * 2^20 + a (one MAD: the product is exact, the sum rounds once = the same single rounding as a + M), and
// r = s - m * 2^20 (MAD with the product negated, exact). LREG12 = 2^20. Per row 11 (NaN) / 9.
//
// ---- 8 / 9: signed, the classic 1.5 * 2^k magic constant: no abs on the value, no copysign -------------------------
// s = m * (1.5 * 2^20) + x for either sign of x: |x| < 2^(E+1) and 1.5 * M +- |x| stays inside [M, 2M), so the grid is
// still ulp(M) = the float8 step and 1.5 * M / step = 3 * 2^22 is even (ties to even); r = s - m * 1.5 * 2^20 is the
// signed result. A negative underflow is +0.0 in DEST (torch: -0.0); the Float16_b holder reads +0.0 for both (base
// never writes 0x8000 either, measured). NaN (8): the mask a > 464 (all ones) is ORed into x before the MADs, so s
// and r are NaN; its sign is not x's, so above 464 the holder's +-inf sign can differ from base (outside the contract).
// LREG12 = 1.5 * 2^20, LREG13 = 464. Per row 10 (NaN) / 8.
template <uint32_t X, uint32_t A, uint32_t M, uint32_t S>
struct E4m3MadRow {
    template <uint32_t Off>
    static inline void load() {
        TTI_SFPLOAD(X, InstrModLoadStore::FP32, ADDR_MOD_7, Off);
    }
    static inline void abs() { TTI_SFPABS(0, X, A, 1); }
    static inline void setman() { TTI_SFPSETMAN(0, A, M, 1); }  // m = 2^E
    static inline void cst() { TTI_SFPLOADI(S, 0 /*FLOATB*/, 0x3C80); }
    static inline void swap() { TTI_SFPSWAP(0, M, S, 1); }  // m = max(m, 2^-6)
    // abs-based (6 / 7): s = m * K + a, r -> A, mask from s, sign last
    static inline void mad_s_abs() { TTI_SFPMAD(M, p_sfpu::LREG12, A, S, 0); }
    static inline void mad_r_abs() { TTI_SFPMAD(M, p_sfpu::LREG12, S, A, 1); }  // r = -(m * K) + s
    static inline void gt_s() { TTI_SFPGT(0, p_sfpu::LREG13, S, 8); }           // s = (s > 2^28 + 448) ? ~0 : 0
    static inline void or_r() { TTI_SFPOR(0, S, A, 0); }
    static inline void sgn() { TTI_SFPSETSGN(0, A, X, 0); }  // x = copysign(r, x)
    // signed (8 / 9): mask from a, ORed into x; s = m * K + x, r -> X
    static inline void gt_a() { TTI_SFPGT(0, p_sfpu::LREG13, A, 8); }  // a = (a > 464) ? ~0 : 0
    static inline void or_x() { TTI_SFPOR(0, A, X, 0); }
    static inline void mad_s_sgn() { TTI_SFPMAD(M, p_sfpu::LREG12, X, S, 0); }
    static inline void mad_r_sgn() { TTI_SFPMAD(M, p_sfpu::LREG12, S, X, 1); }
    static inline void store() { TTI_SFPSTORE(X, InstrModLoadStore::FP32, ADDR_MOD_6, 0); }  // DEST += 2
    // probe (13): m = x & 0x7F800000 (LREG14) in one non-destructive 3-operand SFPAND, if BH's mod1 = 1 is VD = VB & VC
    static inline void and3() { TTI_SFPAND(X, p_sfpu::LREG14, M, 1); }
};
using MadA = E4m3MadRow<p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LREG3>;
using MadB = E4m3MadRow<p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG6, p_sfpu::LREG7>;

template <bool Signed, bool KeepNaN, bool And3 = false>
inline void e4m3_mad2_rows() {
    MadA::load<0>();
    MadB::load<2>();
    if constexpr (And3) {
        MadA::and3();
        MadB::and3();
    } else {
        MadA::abs();
        MadB::abs();
        MadA::setman();
        MadB::setman();
    }
    MadA::cst();
    MadB::cst();
    MadA::swap();
    MadB::swap();
    if constexpr (Signed) {
        if constexpr (KeepNaN) {
            MadA::gt_a();
            MadB::gt_a();
            MadA::or_x();
            MadB::or_x();
        }
        MadA::mad_s_sgn();
        MadB::mad_s_sgn();
        MadA::mad_r_sgn();
        MadB::mad_r_sgn();
    } else {
        MadA::mad_s_abs();
        MadB::mad_s_abs();
        MadA::mad_r_abs();
        MadB::mad_r_abs();
        if constexpr (KeepNaN) {
            MadA::gt_s();
            MadB::gt_s();
            MadA::or_r();
            MadB::or_r();
        }
        MadA::sgn();
        MadB::sgn();
    }
    MadA::store();  // DEST += 2: row B is now at +0
    MadB::store();
}

template <bool Signed, bool KeepNaN, int ITERATIONS = 8, bool And3 = false>
inline void e4m3_lean_mad2() {
    static_assert(ITERATIONS % 2 == 0, "e4m3_lean_mad2: ITERATIONS must be even");
    static_assert(!And3 || (Signed && !KeepNaN), "And3 only replaces abs + setman in the signed NaN-free body");
    constexpr uint32_t kRow = (Signed ? (KeepNaN ? 10u : 8u) : (KeepNaN ? 11u : 9u)) - (And3 ? 1u : 0u);
    constexpr uint32_t kLen = 2 * kRow;
    lltt::record<lltt::Exec>(0, kLen);
    e4m3_mad2_rows<Signed, KeepNaN, And3>();
#pragma GCC unroll 8
    for (int d = 2; d < ITERATIONS; d += 2) {
        lltt::replay(0, kLen);
    }
}

// ---- 14: mad2's algorithm in plain sfpi (no raw TTI), two rows per step, whole tile per call ----------------------
// The non-raw candidate: the same math as 12 (abs-based, 2^20 folded into the MADs, NaN mask from s, copysign last),
// left to the sfpi compiler's register allocation, scheduling and replay.
template <int ITERATIONS = 32>
inline void e4m3_lean_sfpi2() {
    const sfpi::vFloat k = sfpi::vConstFloatPrgm0;  // 2^20
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d += 2) {
        const sfpi::vFloat x0 = sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>();
        const sfpi::vFloat x1 = sfpi::dst_reg[1].mode<sfpi::DataLayout::F32>();
        const sfpi::vFloat a0 = sfpi::abs(x0);
        const sfpi::vFloat a1 = sfpi::abs(x1);
        sfpi::vFloat m0 = sfpi::max(sfpi::setman(a0, 0), 0.015625f);
        sfpi::vFloat m1 = sfpi::max(sfpi::setman(a1, 0), 0.015625f);
        const sfpi::vFloat s0 = m0 * k + a0;
        const sfpi::vFloat s1 = m1 * k + a1;
        sfpi::vFloat r0 = s0 - m0 * k;
        sfpi::vFloat r1 = s1 - m1 * k;
        const sfpi::vUInt b0 = sfpi::mask(s0 > sfpi::vFloat(sfpi::vConstFloatPrgm1));
        const sfpi::vUInt b1 = sfpi::mask(s1 > sfpi::vFloat(sfpi::vConstFloatPrgm1));
        r0 = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(r0) | b0);
        r1 = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(r1) | b1);
        sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>() = sfpi::copysgn(r0, x0);
        sfpi::dst_reg[1].mode<sfpi::DataLayout::F32>() = sfpi::copysgn(r1, x1);
        sfpi::dst_reg += 2;
    }
}

template <int V>
inline void e4m3_lean_init() {
    if constexpr (V == 1 || V == 2) {
        sfpi::vConstFloatPrgm0 = 0.015625f;  // 2^-6
        sfpi::vConstFloatPrgm1 = 448.0f;
    } else if constexpr (V >= 3) {
        if constexpr (V == 6 || V == 7 || V == 12 || V == 14) {
            sfpi::vConstFloatPrgm0 = 1048576.0f;  // LREG12 = 2^20
        } else if constexpr (V == 8 || V == 9 || V == 10 || V == 11) {
            sfpi::vConstFloatPrgm0 = 1572864.0f;  // LREG12 = 1.5 * 2^20
        }
        if constexpr (V == 13) {
            sfpi::vConstFloatPrgm0 = 1572864.0f;  // LREG12 = 1.5 * 2^20
            sfpi::vConstIntPrgm2 = 0x7F800000;    // LREG14 = exponent mask
        }
        if constexpr (V == 8 || V == 9 || V == 10 || V == 11 || V == 13) {
            sfpi::vConstFloatPrgm1 = 464.0f;  // LREG13 = 464 (the last tie that rounds to 448)
        } else {
            sfpi::vConstFloatPrgm1 = 268435904.0f;  // LREG13 = 2^28 + 448 (exact in fp32)
        }
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    }
}

template <int V, int ITERATIONS = 8>
inline void e4m3_lean_calc() {
    if constexpr (V == 0) {
        e4m3_lean_base<ITERATIONS>();
    } else if constexpr (V == 1) {
        e4m3_lean_magic<true, ITERATIONS>();
    } else if constexpr (V == 2) {
        e4m3_lean_magic<false, ITERATIONS>();
    } else if constexpr (V == 3) {
        e4m3_lean_raw<true, 1, ITERATIONS>();
    } else if constexpr (V == 4) {
        e4m3_lean_raw<true, 2, ITERATIONS>();
    } else if constexpr (V == 5) {
        e4m3_lean_raw<false, 2, ITERATIONS>();
    } else if constexpr (V == 6) {
        e4m3_lean_mad2<false, true, ITERATIONS>();
    } else if constexpr (V == 7) {
        e4m3_lean_mad2<false, false, ITERATIONS>();
    } else if constexpr (V == 8) {
        e4m3_lean_mad2<true, true, ITERATIONS>();
    } else if constexpr (V == 9) {
        e4m3_lean_mad2<true, false, ITERATIONS>();
    } else if constexpr (V == 10) {
        e4m3_lean_mad2<true, true, 32>();  // whole tile in one call (VectorMode::None)
    } else if constexpr (V == 11) {
        e4m3_lean_mad2<true, false, 32>();
    } else if constexpr (V == 12) {
        e4m3_lean_mad2<false, true, 32>();
    } else if constexpr (V == 13) {
        e4m3_lean_mad2<true, false, 32, true>();
    } else if constexpr (V == 14) {
        e4m3_lean_sfpi2<32>();
    } else {
        static_assert(V <= 14, "e4m3_lean: unknown variant");
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace e4m3_lean {

using compute_kernel_lib::Dst;
using compute_kernel_lib::to_u32;
using compute_kernel_lib::UnaryOp;

template <int V, Dst Slot = Dst::D0>
struct E4m3V : UnaryOp<E4m3V<V, Slot>, Slot> {
    static constexpr bool kWholeTile = V >= 10;  // 10..13  // one call covers all 4 faces
    static ALWI void init() { MATH(SFPU_UNARY_INIT_FN(unused, ckernel::sfpu::e4m3_lean_init, (V))); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            e4m3_lean_calc,
            (V, 8),
            to_u32(Slot) + slot_offset,
            kWholeTile ? VectorMode::None : VectorMode::RC));
    }
};

}  // namespace e4m3_lean
