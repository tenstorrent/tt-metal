// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// fuse_i2f_round bake-off: int32 -> float8_e4m3fn (torch: int -> fp32 RNE, then fp32 -> e4m3 RNE; |x| > 464 -> NaN)
// as ONE DEST-only chain element, value held as fp32 (the Float16_b holder pack is then exact). Blackhole only.
//
// RAW LLK — helpers bypassed: compute_kernel_lib::Typecast<Int32, Float32> (calculate_typecast_int32_to_fp32) +
// the round's e4m3 element (mad3nan_lm_tile, e4m3_loadmacro). Two elements = two inits per DEST group and two DEST
// round trips; the fused element runs both steps in LRegs under one init.
//
// int -> fp32 is NOT the SFPCAST path: the only finite e4m3 results come from |v| <= 464, which fp32 holds exactly, so
// the first rounding only has to be exact there and land at |x| > 464 (or inf / NaN) everywhere else:
//     s1 = v + 0x4B400000          SFPIADD (two's complement, wraps)
//     x  = F(s1) - 1.5 * 2^23      SFPMAD (0x4B400000 IS 1.5 * 2^23: one constant register serves both)
// exact for |v| <= 2^22; for every other int32 (INT_MIN included) |x| > 464 or x is inf / NaN (host_model/
// check_algos.py, all 2^32 inputs). No INT_MIN special case, no SFPCAST / ABS / SETSGN.
// Then the round's mad3 + NaN tail on x (e4m3_loadmacro: exact for |x| <= 464, NaN above):
//     t = x & 0x7F800000;  M = t * (2^20 - 32) + 2^14;  s = M + x;  r = s - M;  u = r * c;  o = u * 0 + r
//
// Variants (FUSE_VARIANT):
//   2 fused_plain : plain SFPU instructions, two rows interleaved (no MAD stalls), VectorMode::RC.
//   3 fused_lm7   : SFPLOADMACRO-scheduled, period 7 issue slots / row (6 MADs / row: MAD-bound would be 6; the
//   4-template
//                   and 1-MAD-per-macro limits make it 7), one 32-row pipeline per tile (VectorMode::None).

#include <cstdint>
#include <utility>

#include "api/compute/common_globals.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_addrmod.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {
namespace fi2e {
constexpr uint32_t kMask = p_sfpu::LREG12;     // 0x7F800000
constexpr uint32_t kK = p_sfpu::LREG13;        // 2^20 - 32
constexpr uint32_t kC = p_sfpu::LREG14;        // 2^14
constexpr uint32_t kMagic = p_sfpu::LREG4;     // 0x4B400000 = 1.5 * 2^23 (int add / float subtract)
constexpr uint32_t kNanScale = p_sfpu::LREG7;  // ~1.1 * 2^119
constexpr uint32_t kFp32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t kMadNegA = 1;
constexpr uint32_t kMadNegC = 2;
constexpr uint32_t kAndUseVB = 1;

inline void common_init() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstIntPrgm0 = static_cast<int>(0x7F800000);
    sfpi::vConstFloatPrgm1 = 1048544.0f;
    sfpi::vConstFloatPrgm2 = 16384.0f;
    TTI_SFPNOP;
}

inline void load_call_constants() {
    TTI_SFPLOADI(kMagic, sfpi::SFPLOADI_MOD0_UPPER, 0x4B40);
    TTI_SFPLOADI(kMagic, sfpi::SFPLOADI_MOD0_LOWER, 0x0000);
    TTI_SFPLOADI(kNanScale, sfpi::SFPLOADI_MOD0_UPPER, 0x7B0C);
    TTI_SFPLOADI(kNanScale, sfpi::SFPLOADI_MOD0_LOWER, 0xCCCD);
}
}  // namespace fi2e

template <bool APPROXIMATION_MODE>
inline void fi2e_plain_init() {
    fi2e::common_init();
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void fi2e_plain() {
    using namespace fi2e;
    constexpr uint32_t a0 = p_sfpu::LREG0, b0 = p_sfpu::LREG1, a1 = p_sfpu::LREG2, b1 = p_sfpu::LREG3;
    load_call_constants();
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS / 2; d++) {
        TTI_SFPLOAD(a0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPLOAD(a1, InstrModLoadStore::INT32, ADDR_MOD_7, 2);
        TTI_SFPIADD(0, kMagic, a0, sfpi::SFPIADD_MOD1_CC_NONE);  // s1 = v + 0x4B400000
        TTI_SFPIADD(0, kMagic, a1, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPMAD(a0, p_sfpu::LCONST_1, kMagic, a0, kMadNegC);  // x = F(s1) - 1.5 * 2^23
        TTI_SFPMAD(a1, p_sfpu::LCONST_1, kMagic, a1, kMadNegC);
        TTI_SFPAND(a0, kMask, b0, kAndUseVB);  // t = x & 0x7F800000
        TTI_SFPAND(a1, kMask, b1, kAndUseVB);
        TTI_SFPMAD(kK, b0, kC, b0, 0);  // M = K * t + C
        TTI_SFPMAD(kK, b1, kC, b1, 0);
        TTI_SFPMAD(b0, p_sfpu::LCONST_1, a0, a0, 0);  // s = M + x
        TTI_SFPMAD(b1, p_sfpu::LCONST_1, a1, a1, 0);
        TTI_SFPMAD(b0, p_sfpu::LCONST_1, a0, a0, kMadNegA);  // r = s - M
        TTI_SFPMAD(b1, p_sfpu::LCONST_1, a1, a1, kMadNegA);
        TTI_SFPMAD(a0, kNanScale, p_sfpu::LCONST_0, b0, 0);  // u = r * c  (inf iff |r| >= 480)
        TTI_SFPMAD(a1, kNanScale, p_sfpu::LCONST_0, b1, 0);
        TTI_SFPMAD(b0, p_sfpu::LCONST_0, a0, a0, 0);  // o = u * 0 + r
        TTI_SFPMAD(b1, p_sfpu::LCONST_0, a1, a1, 0);
        TTI_SFPSTORE(a0, kFp32, ADDR_MOD_6, 0);
        TTI_SFPSTORE(a1, kFp32, ADDR_MOD_6, 0);
    }
}

// ---- 3 fused_lm7 ----------------------------------------------------------------------------------------------------
// Period P = 7 issue slots per row (6 MADs per row: the MAD sub-unit is the floor), one 32-row pipeline per tile.
//
//   off | issue (explicit)               | scheduled                               | unit
//    0  | LMA: [a] = v    (dest += 2)    |                                         | load
//    1  |                                | IADD  [a] = a + 0x4B400000   (LMA, d0)  | Simple
//    2  |                                | x     [a] = a * 1 - 1.5*2^23 (LMA, d1)  | MAD
//    4  | AND  T = a & 0x7F800000        |                                         | Simple
//    6  | MAD  T = K * T + C   (M)       |                                         | MAD
//    8  | MAD  a = T + a       (s)       |                                         | MAD
//    9  | LMZ: [z] = 0  (Mod0 ZERO, row k's address: offset -4)                  | load
//   10  | MAD  R = -T + a      (r)       |                                         | MAD
//   12  | MAD  U = R * c       (u)       |                                         | MAD
//   14  |                                | o     L16 = U * z(=0) + R    (LMZ, d4)  | MAD
//   16  |                                | store L16 -> row k           (LMZ, d6)  | Store
//
// LMZ loads ZERO (no Dst data): it only hosts the late tail, whose operands are the fixed U / R, and the store (its
// address is row k's). o = U * 0 + R is NaN iff U is inf (|r| >= 480), else R. Residues mod 7: issue {0,4,6,1,2,3,5};
// Simple {1,4}; MAD {2,6,1,3,5,0}. Registers: a alternates L0 / L1 (live 0..10), z = L2 (9..14), T = L3 (4..10),
// R = L4 (10..14), U = L5 (12..14); L6 = 0x4B400000, L7 = c. Every MAD result is read >= 2 slots later.
namespace fi2e {
constexpr uint32_t kZ = p_sfpu::LREG2;
constexpr uint32_t kT = p_sfpu::LREG3;
constexpr uint32_t kR = p_sfpu::LREG4;
constexpr uint32_t kU = p_sfpu::LREG5;
constexpr uint32_t kMagic7 = p_sfpu::LREG6;
constexpr uint32_t kFmtZero = 11;  // SFPLOAD MOD0_FMT_ZERO (Blackhole): the load writes 0, reads no Dst data
constexpr uint32_t kA(int k) { return (k & 1) ? p_sfpu::LREG1 : p_sfpu::LREG0; }

template <int S, int N>
ALWI void lm7_slot() {
    constexpr int r = S % 7;
    if constexpr (r == 0) {
        constexpr int k = S / 7;
        if constexpr (k < N) {
            TTI_SFPLOADMACRO((0 << 2) | (kA(k) & 3), InstrModLoadStore::INT32, ADDR_MOD_6, (kA(k) >> 2));
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 4) {
        constexpr int k = (S - 4) / 7;
        if constexpr (k < N) {
            TTI_SFPAND(kA(k), kMask, kT, kAndUseVB);  // T = x & 0x7F800000
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 6) {
        constexpr int k = (S - 6) / 7;
        if constexpr (k < N) {
            TTI_SFPMAD(kK, kT, kC, kT, 0);  // M = K * t + C
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 1) {
        if constexpr (S >= 8 && (S - 8) / 7 < N) {
            constexpr int k = (S - 8) / 7;
            TTI_SFPMAD(kT, p_sfpu::LCONST_1, kA(k), kA(k), 0);  // s = M + x
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 2) {
        if constexpr (S >= 9 && (S - 9) / 7 < N) {
            constexpr int k = (S - 9) / 7;
            constexpr int advanced = (k + 2 < N) ? (k + 2) : N;
            constexpr int offset = 2 * k - 2 * advanced;
            TTI_SFPLOADMACRO((1 << 2) | (kZ & 3), kFmtZero, ADDR_MOD_7, ((offset & 0x3FF) & ~1) | (kZ >> 2));
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 3) {
        if constexpr (S >= 10 && (S - 10) / 7 < N) {
            constexpr int k = (S - 10) / 7;
            TTI_SFPMAD(kT, p_sfpu::LCONST_1, kA(k), kR, kMadNegA);  // r = s - M
        } else {
            TTI_SFPNOP;
        }
    } else {
        if constexpr (S >= 12 && (S - 12) / 7 < N) {
            TTI_SFPMAD(kR, kNanScale, p_sfpu::LCONST_0, kU, 0);  // u = r * c
        } else {
            TTI_SFPNOP;
        }
    }
}

template <int N, int... Ss>
ALWI void lm7_slots(std::integer_sequence<int, Ss...>) {
    (lm7_slot<Ss, N>(), ...);
}
}  // namespace fi2e

template <bool APPROXIMATION_MODE>
inline void fi2e_lm7_init() {
    using namespace fi2e;
    common_init();
    // Instruction templates (VD = 12 + i writes InstructionTemplate[i]).
    TTI_SFPIADD(0, kMagic7, 12, sfpi::SFPIADD_MOD1_CC_NONE);  // T0: VD = L6 + VB      (VB <- macro VD)
    TTI_SFPMAD(p_sfpu::LCONST_1, 0, kMagic7, 13, kMadNegC);   // T1: VD = 1 * VB - L6  (VB <- macro VD)
    TTI_SFPMAD(kU, 0, kR, 14, 0);                             // T2: VD = U * VB + R   (VB <- macro VD)
    TTI_SFPNOP;
    constexpr uint32_t T0 = 4, T1 = 5, T2 = 6, STORE = 3, VB_IS_VD = 0x80, TO_L16 = 0x40;
    {
        // Macro 0 (LMA): IADD at d0, x at d1.
        constexpr uint32_t simple_bits = VB_IS_VD | (0 << 3) | T0;
        constexpr uint32_t mad_bits = VB_IS_VD | (1 << 3) | T1;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }
    {
        // Macro 1 (LMZ): o -> L16 at d4, store L16 at d6.
        constexpr uint32_t mad_bits = VB_IS_VD | TO_L16 | (4 << 3) | T2;
        constexpr uint32_t store_bits = TO_L16 | (6 << 3) | STORE;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | 0);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | 0);
        TTI_SFPCONFIG(0, 4 + 1, 0);
    }
    TTI_SFPCONFIG(0xF00 | InstrModLoadStore::FP32, 8, 1);
    TTI_SFPNOP;
}

template <bool APPROXIMATION_MODE>
inline void fi2e_lm7_tile() {
    using namespace fi2e;
    constexpr int N = 32;
    TTI_SFPLOADI(kMagic7, sfpi::SFPLOADI_MOD0_UPPER, 0x4B40);
    TTI_SFPLOADI(kMagic7, sfpi::SFPLOADI_MOD0_LOWER, 0x0000);
    TTI_SFPLOADI(kNanScale, sfpi::SFPLOADI_MOD0_UPPER, 0x7B0C);
    TTI_SFPLOADI(kNanScale, sfpi::SFPLOADI_MOD0_LOWER, 0xCCCD);
    // Slots 0 .. 7(N-1) + 12 (the last u), then 4 issues for the last row's o / store and 1 of margin.
    lm7_slots<N>(std::make_integer_sequence<int, 7 * (N - 1) + 13>{});
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace fuse_bench {

using compute_kernel_lib::Dst;
using compute_kernel_lib::to_u32;
using compute_kernel_lib::UnaryOp;

// Int32 DEST -> fp32 DEST holding torch's int32 -> float8_e4m3fn value (NaN for |v| > 464).
template <int IMPL, Dst Slot = Dst::D0>
struct I2fE4m3 : UnaryOp<I2fE4m3<IMPL, Slot>, Slot> {
    // IMPL 2 = fused_plain, anything else = fused_lm7 (kernel_main is not a template: every branch is instantiated).
    static ALWI void init() {
        if constexpr (IMPL == 2) {
            MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::fi2e_plain_init, (APPROX)));
        } else {
            MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::fi2e_lm7_init, (APPROX)));
        }
    }
    static ALWI void exec_impl(uint32_t slot_offset) {
        if constexpr (IMPL == 2) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, fi2e_plain, (APPROX, 8), to_u32(Slot) + slot_offset, VectorMode::RC));
        } else {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, fi2e_lm7_tile, (APPROX), to_u32(Slot) + slot_offset, VectorMode::None));
        }
    }
};

}  // namespace fuse_bench
