// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// e4m3_loadmacro bake-off — fp32 DEST value -> nearest float8_e4m3fn value (RNE), held as fp32.
//
// Variants (E4M3_IMPL selects one as aten_typecast::E4m3Sel):
//   0  baseline        the op's current sfpi element (integer RNE at bit p = max(141 - e, 20)), verbatim.
//   1  mad3_plain      new algorithm, raw TTI, no load macros, two rows interleaved (6 issued instr / row).
//   2  mad3_lm         new algorithm, SFPLOADMACRO-scheduled, VectorMode::RC (one call per face, 8 rows).
//   3  mad3_lm_tile    as 2, one 32-row stream per tile (VectorMode::None): the pipeline fills once per tile.
//   4  mad3nan_plain   1 + NaN tail (|x| > 464 / inf / NaN -> NaN), 8 issued instr / row.
//   5  mad3nan_lm_tile 3 + NaN tail, macro-scheduled, 6 instr / row.
//
// The new algorithm ("mad3"), exact for every finite |x| <= 464 (checked over all 2^32 fp32 inputs with the
// bit-exact Blackhole SFPMAD model, host_model/check_algos.c):
//     t = x & 0x7F800000                  // 2^E, the binade of x (0 for zero / denormal)
//     M = t * (2^20 - 32) + 2^14          // = 2^(E+20) + 2^14 - 2^(E+5): a magic number whose binade has ulp
//                                         //   = the float8 grid step of x's binade (2^(E-3) for E >= -6, the
//                                         //   subnormal step 2^-9 below), even in that ulp, exact for E >= -10
//     s = x * 1 + M                       // ONE RNE rounding of x onto the float8 grid (ties to even)
//     r = s - M                           // exact (Sterbenz)
// |x| <= 2^-10 lands on M itself (2^-10 is a tie, to even 0). Negative underflow gives +0.0 (torch: -0.0;
// equal as values). |x| in (464, 2^107) gives a finite multiple of the binade step (e.g. 480, 512); |x| >= 2^107,
// inf and NaN give NaN. The NaN tail (variants 4, 5) adds  u = r * c (c ~ 1.1 * 2^119: inf iff |r| >= 480),
// v = u * 0 + r  (0 * inf = NaN), so every |x| > 464 / inf / NaN gives NaN, as torch.
//
// Why raw LLK (helper-first policy): no LLK API / helper element rounds to the float8_e4m3fn grid; the baseline is
// a custom sfpi element already. The load-macro variants additionally bypass sfpi codegen to reach SFPLOADMACRO:
// the SFPU's load / simple / MAD / store sub-units run in parallel across rows, which sfpi cannot express.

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

// ------------------------------------------------------------------------------------------------------------------
// 0. baseline — verbatim copy of aten_typecast's calculate_aten_typecast_e4m3 (the honest baseline).
// ------------------------------------------------------------------------------------------------------------------
template <int ITERATIONS = 8>
inline void e4m3x_baseline() {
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

// ------------------------------------------------------------------------------------------------------------------
// Shared constants of the mad3 family (programmed by every mad3 init; LREG12..14 are the programmable constants).
// ------------------------------------------------------------------------------------------------------------------
namespace e4m3x {
constexpr uint32_t kLMask = p_sfpu::LREG12;     // 0x7F800000 (exponent mask)
constexpr uint32_t kLK = p_sfpu::LREG13;        // 2^20 - 32 = 1048544.0
constexpr uint32_t kLC = p_sfpu::LREG14;        // 2^14 = 16384.0
constexpr uint32_t kLNanScale = p_sfpu::LREG7;  // ~1.1 * 2^119 (NaN-tail variants only)
constexpr uint32_t kFp32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t kMadNegA = 1;   // SFPMAD_MOD1_NEGATE_VA
constexpr uint32_t kAndUseVB = 1;  // SFPAND_MOD1_USE_VB

inline void program_constants(bool nan_tail) {
    sfpi::vConstIntPrgm0 = static_cast<int>(0x7F800000);
    sfpi::vConstFloatPrgm1 = 1048544.0f;
    sfpi::vConstFloatPrgm2 = 16384.0f;
    if (nan_tail) {
        TTI_SFPLOADI(kLNanScale, sfpi::SFPLOADI_MOD0_UPPER, 0x7B0C);
        TTI_SFPLOADI(kLNanScale, sfpi::SFPLOADI_MOD0_LOWER, 0xCCCD);
    }
}

inline void common_addrmod() {
    // ADDR_MOD_6: dest += 2 after the access (one SFPU row); ADDR_MOD_7 (dest += 0) is set by the SFPU init.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    math::reset_counters(p_setrwc::SET_ABD_F);
}
}  // namespace e4m3x

// ------------------------------------------------------------------------------------------------------------------
// 1 / 4. mad3_plain / mad3nan_plain — raw TTI, two rows interleaved so every MAD result is read 2 instructions
// later (no auto-stall). Registers: a0 = L0, b0 = L1, a1 = L2, b1 = L3 (a: x -> s -> r [-> v], b: t -> M [-> u]).
// ------------------------------------------------------------------------------------------------------------------
template <bool NAN_TAIL, int ITERATIONS = 8>
inline void e4m3x_mad3_plain() {
    using namespace e4m3x;
    constexpr uint32_t a0 = p_sfpu::LREG0, b0 = p_sfpu::LREG1, a1 = p_sfpu::LREG2, b1 = p_sfpu::LREG3;
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS / 2; d++) {
        TTI_SFPLOAD(a0, kFp32, ADDR_MOD_7, 0);
        TTI_SFPLOAD(a1, kFp32, ADDR_MOD_7, 2);
        TTI_SFPAND(a0, kLMask, b0, kAndUseVB);               // b0 = x0 & mask
        TTI_SFPAND(a1, kLMask, b1, kAndUseVB);               // b1 = x1 & mask
        TTI_SFPMAD(kLK, b0, kLC, b0, 0);                     // M0 = K * t0 + C
        TTI_SFPMAD(kLK, b1, kLC, b1, 0);                     // M1
        TTI_SFPMAD(b0, p_sfpu::LCONST_1, a0, a0, 0);         // s0 = M0 + x0
        TTI_SFPMAD(b1, p_sfpu::LCONST_1, a1, a1, 0);         // s1
        TTI_SFPMAD(b0, p_sfpu::LCONST_1, a0, a0, kMadNegA);  // r0 = s0 - M0
        TTI_SFPMAD(b1, p_sfpu::LCONST_1, a1, a1, kMadNegA);  // r1
        if constexpr (NAN_TAIL) {
            TTI_SFPMAD(a0, kLNanScale, p_sfpu::LCONST_0, b0, 0);  // u0 = r0 * c  (inf iff |r0| >= 480)
            TTI_SFPMAD(a1, kLNanScale, p_sfpu::LCONST_0, b1, 0);  // u1
            TTI_SFPMAD(b0, p_sfpu::LCONST_0, a0, a0, 0);          // v0 = u0 * 0 + r0
            TTI_SFPMAD(b1, p_sfpu::LCONST_0, a1, a1, 0);          // v1
        }
        TTI_SFPSTORE(a0, kFp32, ADDR_MOD_6, 0);  // row 2d (dest += 2 after)
        TTI_SFPSTORE(a1, kFp32, ADDR_MOD_6, 0);  // row 2d + 1
    }
}

inline void e4m3x_mad3_plain_init(bool nan_tail) {
    e4m3x::common_addrmod();
    e4m3x::program_constants(nan_tail);
}

// ------------------------------------------------------------------------------------------------------------------
// 2 / 3. mad3_lm — SFPLOADMACRO schedule, 4 issued instructions per row (period 4), all sub-unit delays counted in
// issued instructions (robust to stalls of the issuing thread).
//
// Notation: [x] = scheduled by SFPLOADMACRO with VD = x. Row d starts at slot T = 4d. b = L(d & 1), a = L(2 + d % 3).
//
//   slot | Load / issue          | Simple          | MAD                      | Store
//   T+0  | A: [b] = x            |                 |                          |
//   T+1  | B: [a] = x  (dest+=2) | [b] = b & mask  |                          |
//   T+2  | SFPNOP                |                 | [b] = K * b + C   (M)    |
//   T+3  | r of row d-1 (expl.)  |                 | (explicit MAD)           |
//   T+5  |                       |                 | [a] = b * 1 + a   (s)    |
//   T+7  | r = -b * 1 + a (expl.)|                 | (explicit MAD)           |
//   T+9  |                       |                 |                          | [a]  (row d)
//
// MAD-unit residues mod 4: M at 2, s at 1, r at 3 -> no collision. b is read last at T+7 and reloaded at T+8
// (2 registers); a is stored at T+9 and reloaded at T+13 (3 registers). The s-MAD must name b, which alternates,
// so it lives in two templates (2 for b = L0, 3 for b = L1) and B is macro 1 or 2 by the row's parity.
// Templates: 0 = SFPAND (b & L12), 1 = SFPMAD (L13 * b + L14), 2 = SFPMAD (L0 * 1 + a), 3 = SFPMAD (L1 * 1 + a).
// Disabled sub-units use delays that land on slots no other macro uses for that sub-unit.
// ------------------------------------------------------------------------------------------------------------------
namespace e4m3x {
template <int D>
struct Rows {
    static constexpr uint32_t b = D & 1;
    static constexpr uint32_t a = 2 + (D % 3);
};

template <int D, int N>
ALWI void lm_slot_group() {
    if constexpr (D < N) {
        constexpr uint32_t b = Rows<D>::b, a = Rows<D>::a;
        TTI_SFPLOADMACRO((0 << 2) | (b & 3), kFp32, ADDR_MOD_7, (b >> 2));
        TTI_SFPLOADMACRO(((1 + b) << 2) | (a & 3), kFp32, ADDR_MOD_6, (a >> 2));
    } else {
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
    TTI_SFPNOP;
    if constexpr (D >= 1 && D - 1 < N) {
        constexpr uint32_t pb = Rows<D - 1>::b, pa = Rows<D - 1>::a;
        TTI_SFPMAD(pb, p_sfpu::LCONST_1, pa, pa, kMadNegA);  // r = s - M
    } else {
        TTI_SFPNOP;
    }
}

template <int N, int... Ds>
ALWI void lm_rows(std::integer_sequence<int, Ds...>) {
    (lm_slot_group<Ds, N>(), ...);
    // Row N-1's store fires 2 slots after the last explicit MAD; then 2 more instructions before anything else
    // may touch this half of DEST (store counts instructions).
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}
}  // namespace e4m3x

template <int ROWS>
inline void e4m3x_mad3_lm() {
    e4m3x::lm_rows<ROWS>(std::make_integer_sequence<int, ROWS + 1>{});
}

inline void e4m3x_mad3_lm_init() {
    using namespace e4m3x;
    common_addrmod();
    program_constants(false);

    // Instruction templates (VD = 12 + i writes InstructionTemplate[i]).
    TTI_SFPAND(0, kLMask, 12, 0);                           // [0] VD = VB(=macro VD) & L12
    TTI_SFPMAD(kLK, 0, kLC, 13, 0);                         // [1] VD = L13 * VB(=macro VD) + L14
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_1, 0, 14, 0);  // [2] VD = L0 * 1 + VC(=macro VD)
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LCONST_1, 0, 15, 0);  // [3] VD = L1 * 1 + VC(=macro VD)

    constexpr uint32_t off = 7 << 3;  // disabled sub-unit, delay 7: lands on a slot nobody uses for it
    // Macro 0 (A): [b] load; Simple: AND at +0; MAD: M at +1.
    {
        constexpr uint32_t simple_bits = 0x80 | (0 << 3) | (4 + 0);
        constexpr uint32_t mad_bits = 0x80 | (1 << 3) | (4 + 1);
        constexpr uint32_t round_bits = off;
        constexpr uint32_t store_bits = off;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }
    // Macros 1 / 2 (B, b = L0 / L1): [a] load; MAD: s at +3 (template 2 / 3); Store: [a] at +7.
    // Simple disabled at delay 0 (slot T+2: no Simple op there); Round unused.
    for (uint32_t m = 1; m <= 2; m++) {
        const uint32_t simple_bits = 0;
        const uint32_t mad_bits = (3 << 3) | (4 + 1 + m);
        const uint32_t round_bits = 0;
        const uint32_t store_bits = (7 << 3) | 3;
        TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TT_SFPCONFIG(0, 4 + m, 0);
    }
    // Misc: StoreMod0 = FP32, UsesLoadMod0ForStore = 0, UnitDelayKind = all four sub-units count instructions.
    TTI_SFPCONFIG(0xF00 | kFp32, 8, 1);
    TTI_SFPNOP;
}

// ------------------------------------------------------------------------------------------------------------------
// 5. mad3nan_lm — the NaN tail on top of mad3_lm. Period 6, the store is explicit (the chain is too long for a
// macro store's 7-instruction reach).
//
//   slot | issue                   | MAD unit                   (residues mod 6: M 2, s 0, r 3, u 5, v 4)
//   T+0  | A: [b] = x              |
//   T+1  | B: [a] = x  (dest+=2)   | Simple: [b] = b & mask (A, +0)
//   T+2  | SFPSTORE r of row d-3   | [b] = K * b + C (A, +1)
//   T+3  | r of row d-1            |
//   T+4  | v of row d-2            |
//   T+5  | u of row d-1            |
//   T+6  |                         | [a] = b * 1 + a  (B, +4)
//   T+9  | r = -b + a      (d)     |
//   T+11 | u = r * c -> uu (d)     |
//   T+16 | v = uu * 0 + a  (d)     |
//   T+20 | SFPSTORE a -> row d     |
// b: 2 registers (last read T+9, reload T+12). a: 4 registers (last read T+20, reload T+25). uu: L6 (written T+11,
// read T+16, rewritten T+17).
// ------------------------------------------------------------------------------------------------------------------
namespace e4m3x {
template <int D>
struct NRows {
    static constexpr uint32_t b = D & 1;
    static constexpr uint32_t a = 2 + (D % 4);
};
constexpr uint32_t kLU = p_sfpu::LREG6;

template <int D, int N>
ALWI void nlm_slot_group() {
    // slot 6D+0, 6D+1
    if constexpr (D < N) {
        constexpr uint32_t b = NRows<D>::b, a = NRows<D>::a;
        TTI_SFPLOADMACRO((0 << 2) | (b & 3), kFp32, ADDR_MOD_7, (b >> 2));
        TTI_SFPLOADMACRO(((1 + b) << 2) | (a & 3), kFp32, ADDR_MOD_6, (a >> 2));
    } else {
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
    // slot 6D+2: store row D-3 (RWC now points at row min(D, N) -> offset -(2 * (min(D,N) - (D-3))))
    if constexpr (D >= 3 && D - 3 < N) {
        constexpr int loaded = D < N ? D + 1 : N;  // rows whose B has advanced the RWC
        constexpr int back = 2 * (loaded - (D - 3));
        TTI_SFPSTORE(NRows<D - 3>::a, kFp32, ADDR_MOD_7, (-back) & 0x3ff);
    } else {
        TTI_SFPNOP;
    }
    // slot 6D+3: r of row D-1
    if constexpr (D >= 1 && D - 1 < N) {
        TTI_SFPMAD(NRows<D - 1>::b, p_sfpu::LCONST_1, NRows<D - 1>::a, NRows<D - 1>::a, kMadNegA);
    } else {
        TTI_SFPNOP;
    }
    // slot 6D+4: v of row D-2
    if constexpr (D >= 2 && D - 2 < N) {
        TTI_SFPMAD(kLU, p_sfpu::LCONST_0, NRows<D - 2>::a, NRows<D - 2>::a, 0);
    } else {
        TTI_SFPNOP;
    }
    // slot 6D+5: u of row D-1
    if constexpr (D >= 1 && D - 1 < N) {
        TTI_SFPMAD(NRows<D - 1>::a, kLNanScale, p_sfpu::LCONST_0, kLU, 0);
    } else {
        TTI_SFPNOP;
    }
}

template <int N, int... Ds>
ALWI void nlm_rows(std::integer_sequence<int, Ds...>) {
    (nlm_slot_group<Ds, N>(), ...);
    TTI_SFPNOP;
    TTI_SFPNOP;
}
}  // namespace e4m3x

template <int ROWS>
inline void e4m3x_mad3nan_lm() {
    e4m3x::nlm_rows<ROWS>(std::make_integer_sequence<int, ROWS + 3>{});
}

inline void e4m3x_mad3nan_lm_init() {
    using namespace e4m3x;
    common_addrmod();
    program_constants(true);
    TTI_SFPAND(0, kLMask, 12, 0);
    TTI_SFPMAD(kLK, 0, kLC, 13, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_1, 0, 14, 0);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LCONST_1, 0, 15, 0);
    constexpr uint32_t off = 7 << 3;
    {
        // A: AND at +0 (slot T+1), M at +1 (slot T+2).
        constexpr uint32_t simple_bits = 0x80 | (0 << 3) | (4 + 0);
        constexpr uint32_t mad_bits = 0x80 | (1 << 3) | (4 + 1);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (off << 8) | off);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }
    for (uint32_t m = 1; m <= 2; m++) {
        // B: s at +4 (slot T+6); no store (explicit).
        const uint32_t mad_bits = (4 << 3) | (4 + 1 + m);
        TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | 0);
        TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (off << 8) | 0);
        TT_SFPCONFIG(0, 4 + m, 0);
    }
    TTI_SFPCONFIG(0xF00 | kFp32, 8, 1);
    TTI_SFPNOP;
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

#ifndef E4M3_IMPL
#define E4M3_IMPL 0
#endif

namespace aten_typecast {

using compute_kernel_lib::Dst;
using compute_kernel_lib::to_u32;
using compute_kernel_lib::UnaryOp;

template <Dst Slot = Dst::D0>
struct E4m3Sel : UnaryOp<E4m3Sel<Slot>, Slot> {
    static ALWI void init() {
#if E4M3_IMPL == 0
        MATH(SFPU_UNARY_INIT(unused));
#elif E4M3_IMPL == 1
        MATH(SFPU_UNARY_INIT(unused));
        MATH(ckernel::sfpu::e4m3x_mad3_plain_init(false));
#elif E4M3_IMPL == 2 || E4M3_IMPL == 3
        MATH(SFPU_UNARY_INIT(unused));
        MATH(ckernel::sfpu::e4m3x_mad3_lm_init());
#elif E4M3_IMPL == 4
        MATH(SFPU_UNARY_INIT(unused));
        MATH(ckernel::sfpu::e4m3x_mad3_plain_init(true));
#elif E4M3_IMPL == 5
        MATH(SFPU_UNARY_INIT(unused));
        MATH(ckernel::sfpu::e4m3x_mad3nan_lm_init());
#else
#error "unknown E4M3_IMPL"
#endif
    }
    static ALWI void exec_impl(uint32_t slot_offset) {
#if E4M3_IMPL == 0
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, e4m3x_baseline, (8), to_u32(Slot) + slot_offset, VectorMode::RC));
#elif E4M3_IMPL == 1
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, e4m3x_mad3_plain, (false, 8), to_u32(Slot) + slot_offset, VectorMode::RC));
#elif E4M3_IMPL == 2
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, e4m3x_mad3_lm, (8), to_u32(Slot) + slot_offset, VectorMode::RC));
#elif E4M3_IMPL == 3
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, e4m3x_mad3_lm, (32), to_u32(Slot) + slot_offset, VectorMode::None));
#elif E4M3_IMPL == 4
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, e4m3x_mad3_plain, (true, 8), to_u32(Slot) + slot_offset, VectorMode::RC));
#elif E4M3_IMPL == 5
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, e4m3x_mad3nan_lm, (32), to_u32(Slot) + slot_offset, VectorMode::None));
#endif
    }
};

}  // namespace aten_typecast
