// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// e4m3_nan_lean bake-off (perf tournament round 2): a cheaper float8_e4m3fn rounding element that keeps NaN above 464.
// Blackhole only. Selected by E4M3_NL_IMPL as aten_typecast::E4m3NL<>:
//
//   0  baseline   the op's E4m3 (mad3nan_lm_tile, period 6): mad3 rounding + MAD NaN tail (u = r*c, v = u*0 + r);
//                 calls the op's own aten_typecast_e4m3_init / _tile (aten_typecast_lm_elements.hpp), unchanged.
//   1  lenan5     period 5: mad3 rounding + a CC-free overflow mask on the Round / Simple sub-units (no MAD):
//                   y = x << 1                (SFPSHFT2 SHFT_IMM, Round sub-unit: drops the sign bit)
//                   m = (y <=sm Y) ? -1 : 0   (SFPLE SET_VD, sign-magnitude order, Y = 0x87D00002
//                                              = (bits(464) + 1) << 1: m = -1 iff |x| > 464, inf or NaN, exactly)
//                   v = r | m                 (SFPOR: 0xFFFFFFFF, a NaN, where m = -1; r itself elsewhere)
//                 Bit-identical to the baseline on |x| <= 464; NaN (sign set) on every other input. Proven over all
//                 2^32 fp32 inputs (host_model/check_lenan.c, BH SFPMAD model + SFPLE functional model).
//   2  mad3_nonan period 4 (round 1's mad3_lm_tile): mad3 without the NaN tail — the cost floor. BREAKS the contract
//                 (finite 480 / 512 / ... above 464); reference only.
//
// RAW LLK — helper bypass justification: no LLK / compute_kernel_lib helper rounds to the float8_e4m3fn grid (the op's
// E4m3 is already a raw SFPLOADMACRO element). lenan5 additionally relies on what only raw TTI reaches: SFPLOADMACRO
// scheduling of SFPSHFT2 (SHFT_IMM is macro-only) and of the BH SFPLE compare with SET_VD on the Round / Simple
// sub-units, so the NaN test costs no MAD slot and the rounding's 3 MADs no longer share the MAD sub-unit with a
// 2-MAD tail. The schedule fits the 4 instruction templates (AND, M, SHFT2, LE) with s / r / OR issued explicitly.
//
// lenan5 schedule (period 5, row d's ops at absolute slot 5d + k; b = L(d & 1) holds x -> t -> M; a = L(2 + (d & 1))
// holds x -> y -> m -> v; S = L4 holds s -> r; Y = L5; L12 mask, L13 K, L14 C as the baseline):
//   issue slots per period p:  5p LMA(p) | 5p+1 r(p-1) | 5p+2 LMB(p) | 5p+3 OR(p-1) | 5p+4 s(p)
//   k=0 LMA [b] = x               k=1 AND b &= mask (LMA d0, Simple)     k=2 M b = K*b + C (LMA d1, MAD)
//   k=2 LMB [a] = x (dest += 2)   k=4 s: S = b * 1 + a (explicit MAD)     k=5 SHFT2 a <<= 1 (LMB d2, Round)
//   k=6 r: S = -b * 1 + S         k=7 LE a = (a <= Y) ? -1 : 0 (LMB d4)   k=8 OR a |= S (explicit Simple)
//   k=9 store a -> row d (LMB d6, address captured at LMB)
// Sub-unit residues mod 5: MAD M 2 / s 4 / r 1; Simple AND 1 / LE 2 / OR 3; Round SHFT2 0 (never with a Simple op);
// Store 4; Load 0, 2. Every macro MAD / Simple op lands on a slot whose issued instruction uses another sub-unit.
// MAD results are read >= 2 slots later; Simple / Round results >= 1 slot later. b / a: 2 registers each (reloaded
// 10 slots later, last read <= 9); S: read by OR at k=8, rewritten by s(d+1) at k=9.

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
namespace e4m3_nl {

constexpr uint32_t kRows = 32;
constexpr uint32_t kFp32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t kMadNegA = 1;
constexpr uint32_t kLMask = p_sfpu::LREG12;  // 0x7F800000
constexpr uint32_t kLK = p_sfpu::LREG13;     // 2^20 - 32
constexpr uint32_t kLC = p_sfpu::LREG14;     // 2^14
constexpr uint32_t kS = p_sfpu::LREG4;       // s, then r
constexpr uint32_t kY = p_sfpu::LREG5;       // 0x87D00002
constexpr uint32_t kLeSetVd = 8;             // SFPLE_MOD1_SET_VD

inline void common_init() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstIntPrgm0 = static_cast<int>(0x7F800000);
    sfpi::vConstFloatPrgm1 = 1048544.0f;
    sfpi::vConstFloatPrgm2 = 16384.0f;
}

inline void write_sequence(uint32_t macro, uint32_t simple, uint32_t mad, uint32_t round, uint32_t store) {
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad << 8) | simple);
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store << 8) | round);
    TT_SFPCONFIG(0, 4 + macro, 0);
    TTI_SFPNOP;
}

// ------------------------------------------------------------------------------------------------- lenan5 (impl 1)
template <int D>
struct Rows {
    static constexpr uint32_t b = D & 1;
    static constexpr uint32_t a = 2 + (D & 1);
};

template <int P, int N>
ALWI void lenan5_period() {
    // 5p: LMA(p)
    if constexpr (P < N) {
        TTI_SFPLOADMACRO((0 << 2) | (Rows<P>::b & 3), kFp32, ADDR_MOD_7, (Rows<P>::b >> 2));
    } else {
        TTI_SFPNOP;
    }
    // 5p+1: r(p-1): S = -M * 1 + s
    if constexpr (P >= 1 && P - 1 < N) {
        TTI_SFPMAD(Rows<P - 1>::b, p_sfpu::LCONST_1, kS, kS, kMadNegA);
    } else {
        TTI_SFPNOP;
    }
    // 5p+2: LMB(p) (dest += 2 after)
    if constexpr (P < N) {
        TTI_SFPLOADMACRO((1 << 2) | (Rows<P>::a & 3), kFp32, ADDR_MOD_6, (Rows<P>::a >> 2));
    } else {
        TTI_SFPNOP;
    }
    // 5p+3: OR(p-1): a = a | r   (a = 0 or -1 from SFPLE)
    if constexpr (P >= 1 && P - 1 < N) {
        TTI_SFPOR(0, kS, Rows<P - 1>::a, 0);
    } else {
        TTI_SFPNOP;
    }
    // 5p+4: s(p): S = M * 1 + x
    if constexpr (P < N) {
        TTI_SFPMAD(Rows<P>::b, p_sfpu::LCONST_1, Rows<P>::a, kS, 0);
    } else {
        TTI_SFPNOP;
    }
}

template <int N, int... Ps>
ALWI void lenan5_periods(std::integer_sequence<int, Ps...>) {
    (lenan5_period<Ps, N>(), ...);
}

inline void lenan5_init() {
    common_init();
    TTI_SFPNOP;
    TTI_SFPAND(0, kLMask, 12, 0);                          // T0: VD = VB(=macro VD) & L12
    TTI_SFPMAD(kLK, 0, kLC, 13, 0);                        // T1: VD = L13 * VB(=macro VD) + L14
    TTI_SFPSHFT2(1, 0, 14, sfpi::SFPSHFT2_MOD1_SHFT_IMM);  // T2: VD = VB(=macro VD) << 1
    TTI_SFPLE(0, kY, 15, kLeSetVd);                        // T3: VD = (VB(=macro VD) <=sm L5) ? -1 : 0
    TTI_SFPNOP;
    // Macro 0 (LMA, on b): Simple AND d0, MAD M d1.
    write_sequence(0, 0x80 | (0 << 3) | 4, 0x80 | (1 << 3) | 5, 0, 0);
    // Macro 1 (LMB, on a): Round SHFT2 d2, Simple LE d4, Store a d6.
    write_sequence(1, 0x80 | (4 << 3) | 7, 0, 0x80 | (2 << 3) | 6, (6 << 3) | 3);
    // Misc: StoreMod0 = FP32, UsesLoadMod0ForStore = 0, UnitDelayKind = every sub-unit counts issued instructions.
    TTI_SFPCONFIG(0xF00 | kFp32, 8, 1);
    TTI_SFPNOP;
}

inline void lenan5_tile() {
    TTI_SFPLOADI(kY, sfpi::SFPLOADI_MOD0_UPPER, 0x87D0);
    TTI_SFPLOADI(kY, sfpi::SFPLOADI_MOD0_LOWER, 0x0002);
    lenan5_periods<kRows>(std::make_integer_sequence<int, kRows + 1>{});
    // Row N-1's store fires with the last slot of period N; margin before anything else touches this half of DEST.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// -------------------------------------------------------------------------------- mad3_nonan (impl 2, reference)
// Round 1's mad3_lm_tile (e4m3_loadmacro variant 3): period 4, no NaN tail. Breaks the contract above 464.
template <int D>
struct NRows {
    static constexpr uint32_t b = D & 1;
    static constexpr uint32_t a = 2 + (D % 3);
};

template <int D, int N>
ALWI void nonan_group() {
    if constexpr (D < N) {
        constexpr uint32_t b = NRows<D>::b, a = NRows<D>::a;
        TTI_SFPLOADMACRO((0 << 2) | (b & 3), kFp32, ADDR_MOD_7, (b >> 2));
        TTI_SFPLOADMACRO(((1 + b) << 2) | (a & 3), kFp32, ADDR_MOD_6, (a >> 2));
    } else {
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
    TTI_SFPNOP;
    if constexpr (D >= 1 && D - 1 < N) {
        TTI_SFPMAD(NRows<D - 1>::b, p_sfpu::LCONST_1, NRows<D - 1>::a, NRows<D - 1>::a, kMadNegA);
    } else {
        TTI_SFPNOP;
    }
}

template <int N, int... Ds>
ALWI void nonan_groups(std::integer_sequence<int, Ds...>) {
    (nonan_group<Ds, N>(), ...);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

inline void nonan_init() {
    common_init();
    TTI_SFPNOP;
    TTI_SFPAND(0, kLMask, 12, 0);
    TTI_SFPMAD(kLK, 0, kLC, 13, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_1, 0, 14, 0);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LCONST_1, 0, 15, 0);
    TTI_SFPNOP;
    write_sequence(0, 0x80 | (0 << 3) | 4, 0x80 | (1 << 3) | 5, 7 << 3, 7 << 3);
    for (uint32_t m = 1; m <= 2; m++) {
        write_sequence(m, 0, (3 << 3) | (4 + 1 + m), 0, (7 << 3) | 3);
    }
    TTI_SFPCONFIG(0xF00 | kFp32, 8, 1);
    TTI_SFPNOP;
}

inline void nonan_tile() { nonan_groups<kRows>(std::make_integer_sequence<int, kRows + 1>{}); }

}  // namespace e4m3_nl

#ifndef E4M3_NL_IMPL
#define E4M3_NL_IMPL 1
#endif

template <bool APPROXIMATION_MODE>
inline void e4m3_nl_init() {
#if E4M3_NL_IMPL == 0
    aten_typecast_e4m3_init<APPROXIMATION_MODE>();
#elif E4M3_NL_IMPL == 1
    e4m3_nl::lenan5_init();
#elif E4M3_NL_IMPL == 2
    e4m3_nl::nonan_init();
#else
#error "unknown E4M3_NL_IMPL"
#endif
}

template <bool APPROXIMATION_MODE>
inline void e4m3_nl_tile() {
#if E4M3_NL_IMPL == 0
    aten_typecast_e4m3_tile<APPROXIMATION_MODE>();
#elif E4M3_NL_IMPL == 1
    e4m3_nl::lenan5_tile();
#elif E4M3_NL_IMPL == 2
    e4m3_nl::nonan_tile();
#endif
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace aten_typecast {

// fp32 DEST -> fp32 on the float8_e4m3fn grid; one whole tile per call (VectorMode::None).
template <compute_kernel_lib::Dst Slot = compute_kernel_lib::Dst::D0>
struct E4m3NL : compute_kernel_lib::UnaryOp<E4m3NL<Slot>, Slot> {
    static ALWI void init() { MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::e4m3_nl_init, (APPROX))); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            e4m3_nl_tile,
            (APPROX),
            compute_kernel_lib::to_u32(Slot) + slot_offset,
            VectorMode::None));
    }
};

}  // namespace aten_typecast
