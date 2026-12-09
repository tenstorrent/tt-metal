// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_cumsum compute of regime `stream_outer_slab` (dim_kind outer when the tile positions fill the grid less than
// twice; perf round 1, perf_experiments/outer_multistep): a SLAB-SLICED scan with the carry in SFPU registers.
// Measured (Blackhole p150b): (8, 4, 32, 64) dim 0 8.70 -> 2.82 us; (64, 2, 64, 32) D = 64 57.2 -> 7.65 us; (8, 1, 320,
// 384) 120 positions 23.3 -> 20.1 us. Positions >= 2 x grid cores keep `stream_outer` (aten_cumsum_compute.cpp): its
// whole-page DRAM transfers measured faster there ((4, 2, 320, 384) 21.5 vs 22.2-22.6 us, (16, 2, 320, 384) 84.8 vs
// 91.5 us).
//
// Work unit = (tile position p, slab s) of x viewed as (outer_lead, D, inner) tiles, a slab = R consecutive DEST rows
// of the 64-row fp32 tile image (R = 64: the whole tile; 16: a face; 8: half a face; 4: a quarter: 4 rows x 16
// columns). The reader lands slab s of the unit's steps k = 0..D-1 back to back in consecutive CB tiles (64 / R steps
// per tile), so in DEST step k of a unit whose first tile sits at slot t is the R-row block at SFPU address 64 t + R k;
// its R / 2 SFPU vectors (32 elements each) are at + 2 v (walked through the RWC, INCRWC 2 per vector). (The first
// version of this file was R = 16 only: "face-sliced".)
//
// Per DEST window (<= 4 fp32 tiles, half sync): copy the window's tiles, convert x elementwise (Numerics), then ONE
// SFPU pass per unit: per vector v the carry (hi, lo) stays in two LREGs across every step of the unit in the window --
// no carry tile, no pack -> L1 -> unpack between steps, and per step only x is loaded and out stored. Then the
// elementwise output passes (bfloat16 rounding, narrow wrap) and the edge zeroing, and one pack of the window's tiles.
//   CARRY-FREE (T = ceil(D R / 64) <= 4): a unit's steps all fit one window; UPW = 4 / T units per window.
//   CARRY MODE (else; R <= 16): a unit is walked in windows of WSTEPS = 3 * 64 / R steps (3 x tiles) + one carry tile
//   in DEST slot 3 (hi at rows 0.., lo at rows 32..), packed to / unpacked from cb_carry once per window (not per
//   step).
//
// The per-element arithmetic is the baseline's (outer_two_sum_face): s = hi + x; b = s - hi; e = (hi - (s - b)) +
// (x - b); hi = s; lo += e; lo = 0 where s is not finite; out = s + lo -- the same SFPMAD forms with the same operand
// order, so the output is bit-identical. Integer sums: hi += x (wrapping), out = hi. Products: hi = hi * x (+0),
// out = hi; int: int_mul. Step 0: out = x (DEST untouched), hi = x, lo = 0.
//
// Raw LLK and why (helper bypassed: compute_kernel_lib::eltwise_chain): the chain's elements run per tile (one DEST
// slot per exec); this scan is ONE SFPU pass across all the tiles of a window (a unit's steps are 4 per tile), with
// register state spanning them, which a per-tile element cannot express. The window lifecycle is the plain compute API
// (copy_tile / tile_regs_* / pack_tile); the SFPU code is TTI on fixed LREGs (template: the op's outer_two_sum_face).
//
// Two-sum schedule (software-pipelined, 14 issue slots per step, no NOPs in steady state; MAD results are read no
// earlier than 2 slots later): LO = L1 persistent; s_J alternates L2 / L3 (s_J is hi for step J + 1, so hi = s needs
// no move); X = L0 (x_J, then x_{J+1} loaded early); B = L4; T = L5 (t1 / t2 / e); T3 = L6 (t3, then out); E = L7.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common_globals.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "aten_cumsum_args.hpp"

#ifdef TRISC_MATH
#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#endif

// Compile-time arg `narrow` (aten_cumsum_args.hpp, shared with the program factory).
constexpr uint32_t kNarrowNone = aten_cumsum::narrow::NONE;
constexpr uint32_t kNarrowInt16 = aten_cumsum::narrow::INT16;
constexpr uint32_t kNarrowInt8 = aten_cumsum::narrow::INT8;
constexpr uint32_t kNarrowUint8 = aten_cumsum::narrow::UINT8;

constexpr uint32_t kTileAddr = 64;                          // SFPU address units (DEST rows) per 32-bit tile
constexpr uint32_t kCarrySlot = 3;                          // carry mode: DEST slot of the carry tile
constexpr uint32_t kCarryHi = kCarrySlot * kTileAddr;       // rows 0.. (R / 2 vectors, R <= 16)
constexpr uint32_t kCarryLo = kCarrySlot * kTileAddr + 32;  // rows 32..

#ifdef TRISC_MATH
namespace om_sfpu {

using namespace ckernel;

constexpr uint32_t L0 = p_sfpu::LREG0;
constexpr uint32_t L1 = p_sfpu::LREG1;
constexpr uint32_t L2 = p_sfpu::LREG2;
constexpr uint32_t L3 = p_sfpu::LREG3;
constexpr uint32_t L4 = p_sfpu::LREG4;
constexpr uint32_t L5 = p_sfpu::LREG5;
constexpr uint32_t L6 = p_sfpu::LREG6;
constexpr uint32_t L7 = p_sfpu::LREG7;
constexpr uint32_t ONE = p_sfpu::LCONST_1;
constexpr uint32_t NEG1 = p_sfpu::LCONST_neg1;
constexpr uint32_t ZERO = p_sfpu::LCONST_0;

#define OM_ALL_LANES_ON() TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI)
#define OM_ADD(a, c, d) TTI_SFPMAD(ONE, (a), (c), (d), 0)        // d = 1 * a + c
#define OM_SUB_FROM(a, c, d) TTI_SFPMAD(NEG1, (a), (c), (d), 0)  // d = -1 * a + c
#define OM_MUL(a, b, d) TTI_SFPMAD((a), (b), ZERO, (d), 0)       // d = a * b + 0

template <bool INT>
constexpr InstrModLoadStore data_mode = INT ? InstrModLoadStore::INT32 : InstrModLoadStore::DEFAULT;

// ---- int32 wrapping multiply (the op's int_mul, verbatim) ----
template <uint32_t A, uint32_t B, uint32_t T1, uint32_t T2>
inline void int_mul() {
    TTI_SFPSHFT((-23) & 0xFFF, A, T1, 5);
    TTI_SFPSHFT((-23) & 0xFFF, B, T2, 5);
    TTI_SFPMUL24(T1, B, ZERO, T1, sfpi::SFPMUL24_MOD1_LOWER);
    TTI_SFPMUL24(A, T2, ZERO, T2, sfpi::SFPMUL24_MOD1_LOWER);
    TTI_SFPNOP;
    TTI_SFPIADD(0, T2, T1, sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPMUL24(B, A, ZERO, T2, sfpi::SFPMUL24_MOD1_UPPER);
    TTI_SFPNOP;
    TTI_SFPIADD(0, T2, T1, sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPMUL24(A, B, ZERO, T2, sfpi::SFPMUL24_MOD1_LOWER);
    TTI_SFPSHFT(23, T1, T1, 5);
    TTI_SFPIADD(0, T2, T1, sfpi::SFPIADD_MOD1_CC_NONE);
}

// ---- the scan of one unit's steps in one window, per SFPU vector ----
// Step J of the window: J = 0 is the carry (CARRY_IN: hi / lo from the carry tile) or x_0 (else: hi = x_0, lo = 0,
// out_0 = x_0 left in DEST). x of step J (J >= 1) is at address R (J - CARRY_IN). N = steps + CARRY_IN (J < N).
template <uint32_t J>
constexpr uint32_t sreg = (J % 2 == 0) ? L2 : L3;  // the LREG holding s_J (= hi after step J)

template <uint32_t J, bool CARRY_IN, uint32_t R>
constexpr uint32_t xaddr = (J - (CARRY_IN ? 1 : 0)) * R;

constexpr uint32_t X = L0;
constexpr uint32_t LO = L1;
constexpr uint32_t B = L4;
constexpr uint32_t T = L5;
constexpr uint32_t T3 = L6;
constexpr uint32_t E = L7;

// Float sum, step J (1 <= J < N): on entry X = x_J and s_J = hi + x_J issued >= 2 slots ago; out_{J-1} in T3 (stored
// here when STORE_PREV). Slots numbered as the baseline's outer_two_sum_face where they coincide.
template <uint32_t J, uint32_t N, bool CARRY_IN, uint32_t R>
inline void two_sum_steps() {
    constexpr uint32_t HI = sreg<J - 1>;
    constexpr uint32_t S = sreg<J>;
    // out_{J-1} is stored here from J = 2 on: step 0 is x_0 itself (out_0 = x_0 stays in DEST) or the carry.
    constexpr bool kStorePrevC = J >= 2;
    OM_SUB_FROM(HI, S, B);  // b = s - hi
    if constexpr (kStorePrevC) {
        TTI_SFPSTORE(T3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, (xaddr<J - 1, CARRY_IN, R>));  // out_{J-1}
    }
    TTI_SFPEXEXP(0, S, E, sfpi::SFPEXEXP_MOD1_NODEBIAS);  // biased exponent of s
    OM_SUB_FROM(B, S, T);                                 // t1 = s - b
    OM_SUB_FROM(B, X, T3);                                // t3 = x - b
    OM_SUB_FROM(T, HI, T);                                // t2 = hi - t1
    if constexpr (J + 1 < N) {
        TTI_SFPLOAD(X, InstrModLoadStore::DEFAULT, ADDR_MOD_7, (xaddr<J + 1, CARRY_IN, R>));  // x_{J+1}
    } else {
        TTI_SFPNOP;
    }
    OM_ADD(T, T3, T);  // e = t2 + t3
    if constexpr (J + 1 < N) {
        OM_ADD(S, X, (sreg<J + 1>));  // s_{J+1} = hi' + x_{J+1} (into the old hi register)
    } else {
        TTI_SFPNOP;
    }
    OM_ADD(LO, T, LO);                                                                           // lo = lo + e
    TTI_SFPIADD((-255) & 0xFFF, E, E, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);  // s not finite
    TTI_SFPMOV(0, ZERO, LO, 0);                                                                  // lo = 0 there
    OM_ALL_LANES_ON();
    OM_ADD(S, LO, T3);  // out = s + lo
    if constexpr (J + 1 < N) {
        two_sum_steps<J + 1, N, CARRY_IN, R>();
    }
}

template <uint32_t N, bool CARRY_IN, bool CARRY_OUT, uint32_t R>
inline void two_sum_vector() {
    // Prologue: s_0 (hi), lo, x_1, s_1.
    if constexpr (CARRY_IN) {
        TTI_SFPLOAD((sreg<0>), InstrModLoadStore::DEFAULT, ADDR_MOD_7, kCarryHi);
        TTI_SFPLOAD(LO, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kCarryLo);
    } else {
        TTI_SFPLOAD((sreg<0>), InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);  // hi = x_0
        TTI_SFPMOV(0, ZERO, LO, 0);                                         // lo = 0
    }
    TTI_SFPLOAD(X, InstrModLoadStore::DEFAULT, ADDR_MOD_7, (xaddr<1, CARRY_IN, R>));
    OM_ADD((sreg<0>), X, (sreg<1>));  // s_1 = hi + x_1
    TTI_SFPNOP;
    two_sum_steps<1, N, CARRY_IN, R>();
    TTI_SFPNOP;
    TTI_SFPSTORE(T3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, (xaddr<N - 1, CARRY_IN, R>));  // out of the last step
    if constexpr (CARRY_OUT) {
        TTI_SFPSTORE((sreg<N - 1>), InstrModLoadStore::DEFAULT, ADDR_MOD_7, kCarryHi);
        TTI_SFPSTORE(LO, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kCarryLo);
    }
}

// Integer sum: hi += x (wrapping), out = hi.
template <uint32_t J, uint32_t N, bool CARRY_IN, uint32_t R>
inline void int_add_steps() {
    TTI_SFPLOAD(X, InstrModLoadStore::INT32, ADDR_MOD_7, (xaddr<J, CARRY_IN, R>));
    TTI_SFPIADD(0, X, L2, sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPSTORE(L2, InstrModLoadStore::INT32, ADDR_MOD_7, (xaddr<J, CARRY_IN, R>));
    if constexpr (J + 1 < N) {
        int_add_steps<J + 1, N, CARRY_IN, R>();
    }
}

// Float product: hi = hi * x (+0), out = hi. Per step: MAD, load of the next x, store (3 slots).
template <uint32_t J, uint32_t N, bool CARRY_IN, uint32_t R>
inline void mul_steps() {
    OM_MUL(L2, X, L2);  // hi = hi * x
    if constexpr (J + 1 < N) {
        TTI_SFPLOAD(X, InstrModLoadStore::DEFAULT, ADDR_MOD_7, (xaddr<J + 1, CARRY_IN, R>));
    } else {
        TTI_SFPNOP;
    }
    TTI_SFPSTORE(L2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, (xaddr<J, CARRY_IN, R>));
    if constexpr (J + 1 < N) {
        mul_steps<J + 1, N, CARRY_IN, R>();
    }
}

// Integer product: hi = hi * x (wrapping int_mul), out = hi.
template <uint32_t J, uint32_t N, bool CARRY_IN, uint32_t R>
inline void int_mul_steps() {
    TTI_SFPLOAD(X, InstrModLoadStore::INT32, ADDR_MOD_7, (xaddr<J, CARRY_IN, R>));
    int_mul<L2, X, L3, L4>();  // L3 = hi * x
    TTI_SFPMOV(0, L3, L2, 0);
    TTI_SFPSTORE(L2, InstrModLoadStore::INT32, ADDR_MOD_7, (xaddr<J, CARRY_IN, R>));
    if constexpr (J + 1 < N) {
        int_mul_steps<J + 1, N, CARRY_IN, R>();
    }
}

// One unit's steps of one window: STEPS steps (x of the window), the carry in / out of the carry tile. Called once per
// unit with the DEST base at the unit's first tile (VectorMode::RC_custom); walks the slab's R / 2 vectors.
template <uint32_t STEPS, bool CARRY_IN, bool CARRY_OUT, bool INT, bool PROD, uint32_t R>
inline void scan_unit() {
    static_assert(!(CARRY_IN || CARRY_OUT) || R <= 16, "the carry tile holds R / 2 <= 8 vectors per half");
    constexpr uint32_t N = STEPS + (CARRY_IN ? 1 : 0);
    [[maybe_unused]] constexpr InstrModLoadStore mode = data_mode<INT>;
    OM_ALL_LANES_ON();
#pragma GCC unroll 1
    for (uint32_t v = 0; v < R / 2; ++v) {
        if constexpr (!INT && !PROD) {
            two_sum_vector<N, CARRY_IN, CARRY_OUT, R>();
        } else {
            if constexpr (CARRY_IN) {
                TTI_SFPLOAD(L2, mode, ADDR_MOD_7, kCarryHi);
            } else {
                TTI_SFPLOAD(L2, mode, ADDR_MOD_7, 0);  // hi = x_0
            }
            if constexpr (N > 1) {
                if constexpr (!INT && PROD) {
                    TTI_SFPLOAD(X, mode, ADDR_MOD_7, (xaddr<1, CARRY_IN, R>));
                    TTI_SFPNOP;
                    mul_steps<1, N, CARRY_IN, R>();
                } else if constexpr (INT && PROD) {
                    int_mul_steps<1, N, CARRY_IN, R>();
                } else {
                    int_add_steps<1, N, CARRY_IN, R>();
                }
            }
            if constexpr (CARRY_OUT) {
                TTI_SFPNOP;
                TTI_SFPSTORE(L2, mode, ADDR_MOD_7, kCarryHi);
            }
        }
        TTI_INCRWC(0, 2, 0, 0);
    }
}

// ---- elementwise passes (the op's, verbatim; per face, VectorMode::RC) ----
inline void round_bf16_rne_face() {
    TTI_SFPLOADI(L2, sfpi::SFPLOADI_MOD0_LOWER, 0x0000);
    TTI_SFPLOADI(L2, sfpi::SFPLOADI_MOD0_UPPER, 0xFFFF);
    TTI_SFPLOADI(L3, sfpi::SFPLOADI_MOD0_USHORT, 0x7FFF);
#pragma GCC unroll 8
    for (int v = 0; v < 8; ++v) {
        TTI_SFPLOAD(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPSHFT(15, L0, L1, 5);
        TTI_SFPSHFT((-31) & 0xFFF, 0, L1, 1);
        TTI_SFPIADD(0, L3, L1, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(0, L1, L0, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPAND(0, L2, L0, 0);
        TTI_SFPSTORE(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_INCRWC(0, 2, 0, 0);
    }
}

inline void int32_to_fp32_face() {
    OM_ALL_LANES_ON();
#pragma GCC unroll 8
    for (int v = 0; v < 8; ++v) {
        TTI_SFPLOAD(L0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPABS(0, L0, L1, 0);
        TTI_SFPCAST(L1, L2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPSETSGN(0, L2, L0, 0);
        TTI_SFPSETCC(0, L1, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPADDI(0xcf00, L0, 0);
        OM_ALL_LANES_ON();
        TTI_SFPSTORE(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_INCRWC(0, 2, 0, 0);
    }
}

inline void fp32_to_int32_face() {
    OM_ALL_LANES_ON();
#pragma GCC unroll 8
    for (int v = 0; v < 8; ++v) {
        TTI_SFPLOAD(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPLOADI(L1, sfpi::SFPLOADI_MOD0_USHORT, 0);
        TTI_SFPEXEXP(0, L0, L2, sfpi::SFPEXEXP_MOD1_SET_CC_SGN_EXP | sfpi::SFPEXEXP_MOD1_SET_CC_COMP_EXP);
        TTI_SFPLOADI(L1, sfpi::SFPLOADI_MOD0_FLOATB, 0x8000);
        TTI_SFPIADD((-31) & 0xFFF, L2, L2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
        TTI_SFPIADD(8, L2, L2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPEXMAN(0, L0, L1, 0);
        TTI_SFPSHFT(0, L2, L1, 0);
        OM_ALL_LANES_ON();
        TTI_SFPSETCC(0, L0, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPIADD(0, ZERO, L1, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPCOMPC(0, 0, 0, 0);
        TTI_SFPSETCC(0, L1, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPIADD((-1) & 0xFFF, L1, L1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        OM_ALL_LANES_ON();
        TTI_SFPSTORE(L1, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_INCRWC(0, 2, 0, 0);
    }
}

template <uint32_t KIND>
inline void narrow_int_face() {
    constexpr bool kSigned = KIND != kNarrowUint8;
    constexpr uint32_t kBits = KIND == kNarrowInt16 ? 16 : 8;
    constexpr uint32_t kLowMask = (1u << kBits) - 1;
    OM_ALL_LANES_ON();
    TTI_SFPLOADI(L2, sfpi::SFPLOADI_MOD0_USHORT, kLowMask);
    if constexpr (kSigned) {
        TTI_SFPLOADI(L3, sfpi::SFPLOADI_MOD0_LOWER, (~kLowMask) & 0xFFFF);
        TTI_SFPLOADI(L3, sfpi::SFPLOADI_MOD0_UPPER, 0xFFFF);
    }
#pragma GCC unroll 8
    for (int v = 0; v < 8; ++v) {
        TTI_SFPLOAD(L0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        if constexpr (kSigned) {
            TTI_SFPSHFT(32 - kBits, L0, L1, 5);
        }
        TTI_SFPAND(0, L2, L0, 0);
        if constexpr (kSigned) {
            TTI_SFPSETCC(0, L1, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
            TTI_SFPOR(0, L3, L0, 0);
            OM_ALL_LANES_ON();
        }
        TTI_SFPSTORE(L0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_INCRWC(0, 2, 0, 0);
    }
}

// ---- edge zeroing (by selection: a lane-masked move of 0, as the op's zero_rows_from / zero_cols_from) ----
// One DEST tile of a unit (VectorMode::RC_custom): its 16 4-row blocks; block b (SFPU address 4b) holds rows
// rif .. rif + 3 of face fb of the position: R = 64: fb = b / 4, rif = 4 (b % 4); R <= 16 (every block is a row group
// of the unit's slab, whose face f / first row ro are runtime): fb = f, rif = ro + 4b % R.
// Lane l of the vector at 4b + 2p holds face row rif + l / 8, face column 2 (l % 8) + p (LTILEID = 2 l). Padding:
// position row 16 (fb / 2) + rif + l / 8 >= h_lim, or position column 16 (fb % 2) + 2 (l % 8) + p >= w_lim
// (h_lim / w_lim = h_tail / w_tail on an edge position, 32 otherwise).
template <bool INT, uint32_t ADDR, int32_t PAR>
inline void zero_vec(const int32_t hr, const int32_t wc) {
    constexpr InstrModLoadStore mode = data_mode<INT>;
    TTI_SFPLOAD(L0, mode, ADDR_MOD_7, ADDR);
    if (hr < 4) {
        TT_SFPIADD((-16 * hr) & 0xFFF, L5, L7, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);
        TTI_SFPMOV(0, ZERO, L0, 0);
        OM_ALL_LANES_ON();
    }
    if (wc - PAR < 16) {
        TT_SFPIADD((PAR - wc) & 0xFFF, L6, L7, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);
        TTI_SFPMOV(0, ZERO, L0, 0);
        OM_ALL_LANES_ON();
    }
    TTI_SFPSTORE(L0, mode, ADDR_MOD_7, ADDR);
}

template <bool INT, uint32_t B, uint32_t R>
inline void zero_block(const uint32_t f, const uint32_t ro, const int32_t h_lim, const int32_t w_lim) {
    const uint32_t fb = (R == 64) ? B / 4 : f;
    const uint32_t rif = (R == 64) ? 4 * (B % 4) : ro + (4 * B) % R;
    int32_t hr = h_lim - static_cast<int32_t>(16 * (fb / 2) + rif);  // lanes with l / 8 >= hr are padding rows
    int32_t wc = w_lim - static_cast<int32_t>(16 * (fb % 2));        // lanes with 2 (l % 8) + p >= wc
    hr = hr < 0 ? 0 : (hr > 4 ? 4 : hr);
    wc = wc < 0 ? 0 : (wc > 16 ? 16 : wc);
    if (hr >= 4 && wc >= 16) {
        return;
    }
    zero_vec<INT, 4 * B, 0>(hr, wc);
    zero_vec<INT, 4 * B + 2, 1>(hr, wc);
}

template <bool INT, uint32_t B, uint32_t R>
inline void zero_blocks(const uint32_t f, const uint32_t ro, const int32_t h_lim, const int32_t w_lim) {
    zero_block<INT, B, R>(f, ro, h_lim, w_lim);
    if constexpr (B + 1 < 16) {
        zero_blocks<INT, B + 1, R>(f, ro, h_lim, w_lim);
    }
}

template <bool INT, uint32_t R>
inline void zero_tile_pad(const uint32_t f, const uint32_t ro, const int32_t h_lim, const int32_t w_lim) {
    OM_ALL_LANES_ON();
    TTI_SFPMOV(0, p_sfpu::LTILEID, L5, 0);  // L5 = 2 l
    TTI_SFPMOV(0, p_sfpu::LTILEID, L6, 0);
    TTI_SFPLOADI(L7, sfpi::SFPLOADI_MOD0_USHORT, 14);
    TTI_SFPAND(0, L7, L6, 0);  // L6 = 2 (l % 8)
    zero_blocks<INT, 0, R>(f, ro, h_lim, w_lim);
}

}  // namespace om_sfpu
#endif  // TRISC_MATH

// ---------------------------------------------------------------------------------------------------------------
// Numerics (the op's flags)
// ---------------------------------------------------------------------------------------------------------------
template <
    bool X_VIA_SRCA,
    bool ROUND_INPUT,
    bool ROUND_OUTPUT,
    bool INT_SCAN,
    bool X_INT_TO_FLOAT,
    bool X_FLOAT_TO_INT,
    uint32_t NARROW,
    bool PROD>
struct Numerics {
    static constexpr bool x_via_srca = X_VIA_SRCA;
    static constexpr bool round_input = ROUND_INPUT;
    static constexpr bool round_output = ROUND_OUTPUT;
    static constexpr bool int_scan = INT_SCAN;
    static constexpr bool x_int_to_float = X_INT_TO_FLOAT;
    static constexpr bool x_float_to_int = X_FLOAT_TO_INT;
    static constexpr uint32_t narrow = NARROW;
    static constexpr bool prod = PROD;
    static constexpr bool x_differs_from_acc = X_VIA_SRCA || X_INT_TO_FLOAT || X_FLOAT_TO_INT;
};

template <class NUM>
ALWI void convert_input_tile([[maybe_unused]] uint32_t slot) {
    if constexpr (NUM::x_int_to_float) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(om_sfpu::int32_to_fp32_face, slot, ckernel::VectorMode::RC)));
    }
    if constexpr (NUM::x_float_to_int) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(om_sfpu::fp32_to_int32_face, slot, ckernel::VectorMode::RC)));
    }
    if constexpr (NUM::round_input) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(om_sfpu::round_bf16_rne_face, slot, ckernel::VectorMode::RC)));
    }
}

template <class NUM>
ALWI void output_tile_passes([[maybe_unused]] uint32_t slot) {
    if constexpr (NUM::round_output) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(om_sfpu::round_bf16_rne_face, slot, ckernel::VectorMode::RC)));
    }
    if constexpr (NUM::narrow != kNarrowNone) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            om_sfpu::narrow_int_face<NUM::narrow>, slot, ckernel::VectorMode::RC)));
    }
}

template <uint32_t STEPS, bool CARRY_IN, bool CARRY_OUT, class NUM, uint32_t R>
ALWI void scan_unit_at([[maybe_unused]] uint32_t slot) {
    if constexpr (STEPS + (CARRY_IN ? 1 : 0) > 1) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            om_sfpu::scan_unit<STEPS, CARRY_IN, CARRY_OUT, NUM::int_scan, NUM::prod, R>,
            slot,
            ckernel::VectorMode::RC_custom)));
    }
}

// Edge geometry of a unit (position p = u / S, slab s = u % S; S = 64 / R slabs per tile): its face f and first face
// row ro (R <= 16), and the position's padding limits (h_lim / w_lim = h_tail / w_tail on an edge, else 32).
template <uint32_t R>
struct EdgeGeom {
    static constexpr uint32_t S = 64 / R;
    uint32_t w_tiles, h_tiles, w_tail, h_tail, P;  // P > 0: slab-major unit order over P positions
    ALWI bool unit(uint32_t u, uint32_t& f, uint32_t& ro, int32_t& h_lim, int32_t& w_lim) const {
        const uint32_t p = P ? u % P : u / S;
        const uint32_t s = P ? u / P : u % S;
        const uint32_t mt = p % (w_tiles * h_tiles);
        const bool w_edge = (mt % w_tiles) == w_tiles - 1 && w_tail < 32;
        const bool h_edge = (mt / w_tiles) == h_tiles - 1 && h_tail < 32;
        f = (R == 64) ? 0 : (s * R) / 16;
        ro = (R == 64) ? 0 : (s * R) % 16;
        h_lim = h_edge ? static_cast<int32_t>(h_tail) : 32;
        w_lim = w_edge ? static_cast<int32_t>(w_tail) : 32;
        return w_edge || h_edge;
    }
};

template <class NUM, uint32_t R>
ALWI void zero_unit_tiles(const EdgeGeom<R>& g, uint32_t u, uint32_t first_slot, uint32_t ntiles) {
    uint32_t f, ro;
    int32_t h_lim, w_lim;
    if (g.unit(u, f, ro, h_lim, w_lim)) {
        for (uint32_t t = 0; t < ntiles; ++t) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                om_sfpu::zero_tile_pad<NUM::int_scan, R>,
                first_slot + t,
                ckernel::VectorMode::RC_custom,
                f,
                ro,
                h_lim,
                w_lim)));
        }
    }
}

ALWI void wait_in_zoned(DataflowBuffer& buf, const uint32_t tiles) {
#ifdef TRISC_UNPACK
    MaybeDeviceZoneScope("cmp_wait_in");
#endif
    buf.wait_front(tiles);
}
ALWI void reserve_out_zoned(DataflowBuffer& buf, const uint32_t tiles) {
#ifdef TRISC_PACK
    MaybeDeviceZoneScope("cmp_reserve_out");
#endif
    buf.reserve_back(tiles);
}

void kernel_main() {
    namespace ct = aten_cumsum::slab_compute_ct;
    constexpr uint32_t cb_in = get_compile_time_arg_val(ct::CB_IN);
    constexpr uint32_t cb_out = get_compile_time_arg_val(ct::CB_OUT);
    constexpr uint32_t cb_carry = get_compile_time_arg_val(ct::CB_CARRY);
    constexpr uint32_t D = get_compile_time_arg_val(ct::D);
    constexpr uint32_t T = get_compile_time_arg_val(ct::T);           // face-tiles per unit (carry-free)
    constexpr uint32_t UPW = get_compile_time_arg_val(ct::UPW);       // units per window (carry-free)
    constexpr bool CARRY = get_compile_time_arg_val(ct::CARRY) != 0;  // D > 16: windows of WSTEPS steps + a carry tile
    constexpr uint32_t WSTEPS = get_compile_time_arg_val(ct::WSTEPS);
    constexpr uint32_t BLOCK_TILES = get_compile_time_arg_val(ct::BLOCK_TILES);
    constexpr bool HAS_EDGES = get_compile_time_arg_val(ct::HAS_EDGES) != 0;
    using NUM = Numerics<
        get_compile_time_arg_val(ct::X_VIA_SRCA) != 0,
        get_compile_time_arg_val(ct::ROUND_INPUT) != 0,
        get_compile_time_arg_val(ct::ROUND_OUTPUT) != 0,
        get_compile_time_arg_val(ct::INT_SCAN) != 0,
        get_compile_time_arg_val(ct::X_INT_TO_FLOAT) != 0,
        get_compile_time_arg_val(ct::X_FLOAT_TO_INT) != 0,
        get_compile_time_arg_val(ct::NARROW),
        get_compile_time_arg_val(ct::OP_PROD) != 0>;
    // out format != the carry's (acc) format
    constexpr bool kPackDiffers = get_compile_time_arg_val(ct::PACK_DIFFERS) != 0;
    constexpr uint32_t R = get_compile_time_arg_val(ct::R);  // slab rows (64 / 16 / 8 / 4)
    static_assert(R == 64 || R == 16 || R == 8 || R == 4, "slab rows");
    static_assert(!CARRY || R <= 16, "carry mode: R <= 16");

    const uint32_t n_units = get_arg_val<uint32_t>(aten_cumsum::slab_compute_rt::N_UNITS);
    const uint32_t start_unit = get_arg_val<uint32_t>(aten_cumsum::slab_compute_rt::START_UNIT);
    const EdgeGeom<R> geom{
        get_common_arg_val<uint32_t>(aten_cumsum::slab_compute_common::W_TILES),
        get_common_arg_val<uint32_t>(aten_cumsum::slab_compute_common::H_TILES),
        get_common_arg_val<uint32_t>(aten_cumsum::slab_compute_common::W_TAIL),
        get_common_arg_val<uint32_t>(aten_cumsum::slab_compute_common::H_TAIL),
        get_common_arg_val<uint32_t>(aten_cumsum::slab_compute_common::ORDER)};

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(ckernel::sfpu::unused_init)));

    DataflowBuffer in_buf(cb_in);
    DataflowBuffer out_buf(cb_out);

    MaybeDeviceZoneScope("cmp_outer");
    if constexpr (!CARRY) {
        for (uint32_t w0 = 0; w0 < n_units; w0 += UPW) {
            const uint32_t nu = (n_units - w0) < UPW ? (n_units - w0) : UPW;
            const uint32_t ntiles = nu * T;
            wait_in_zoned(in_buf, BLOCK_TILES);
            reserve_out_zoned(out_buf, BLOCK_TILES);
            tile_regs_acquire();
            for (uint32_t t = 0; t < ntiles; ++t) {
                copy_tile(cb_in, t, t);
            }
            for (uint32_t t = 0; t < ntiles; ++t) {
                convert_input_tile<NUM>(t);
            }
            for (uint32_t i = 0; i < nu; ++i) {
                scan_unit_at<D, false, false, NUM, R>(i * T);
            }
            for (uint32_t t = 0; t < ntiles; ++t) {
                output_tile_passes<NUM>(t);
            }
            if constexpr (HAS_EDGES) {
                for (uint32_t i = 0; i < nu; ++i) {
                    zero_unit_tiles<NUM, R>(geom, start_unit + w0 + i, i * T, T);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < ntiles; ++t) {
                pack_tile(t, cb_out);
            }
            tile_regs_release();
            out_buf.push_back(BLOCK_TILES);
            in_buf.pop_front(BLOCK_TILES);
        }
    } else {
        constexpr uint32_t NW = (D + WSTEPS - 1) / WSTEPS;  // windows per unit (>= 2: D > 16)
        constexpr uint32_t LAST = D - (NW - 1) * WSTEPS;    // steps of the last window
        static_assert(!CARRY || NW >= 2, "carry mode spans >= 2 windows");
        DataflowBuffer carry_buf(cb_carry);
        for (uint32_t i = 0; i < n_units; ++i) {
            const uint32_t u = start_unit + i;
            for (uint32_t w = 0; w < NW; ++w) {
                const bool first = (w == 0);
                const bool last = (w + 1 == NW);
                const uint32_t steps = last ? LAST : WSTEPS;
                constexpr uint32_t kStepsPerTile = 64 / R;
                const uint32_t ntx = (steps + kStepsPerTile - 1) / kStepsPerTile;
                wait_in_zoned(in_buf, BLOCK_TILES);
                reserve_out_zoned(out_buf, BLOCK_TILES);
                tile_regs_acquire();
                for (uint32_t t = 0; t < ntx; ++t) {
                    copy_tile(cb_in, t, t);
                }
                if (!first) {
                    carry_buf.wait_front(1);
                    if constexpr (NUM::x_differs_from_acc) {
                        reconfig_data_format_srca(cb_in, cb_carry);
                    }
                    copy_init(cb_carry);
                    copy_tile(cb_carry, 0, kCarrySlot);
                    if constexpr (NUM::x_differs_from_acc) {
                        reconfig_data_format_srca(cb_carry, cb_in);
                    }
                    copy_init(cb_in);
                    carry_buf.pop_front(1);
                }
                for (uint32_t t = 0; t < ntx; ++t) {
                    convert_input_tile<NUM>(t);
                }
                if (first) {
                    scan_unit_at<WSTEPS, false, true, NUM, (R <= 16 ? R : 16)>(0);
                } else if (!last) {
                    scan_unit_at<WSTEPS, true, true, NUM, (R <= 16 ? R : 16)>(0);
                } else {
                    scan_unit_at<LAST, true, false, NUM, (R <= 16 ? R : 16)>(0);
                }
                for (uint32_t t = 0; t < ntx; ++t) {
                    output_tile_passes<NUM>(t);
                }
                if constexpr (HAS_EDGES) {
                    zero_unit_tiles<NUM, R>(geom, u, 0, ntx);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < ntx; ++t) {
                    pack_tile(t, cb_out);
                }
                if (!last) {
                    carry_buf.reserve_back(1);
                    if constexpr (kPackDiffers) {
                        pack_reconfig_data_format(cb_out, cb_carry);
                    }
                    pack_tile(kCarrySlot, cb_carry);
                    if constexpr (kPackDiffers) {
                        pack_reconfig_data_format(cb_carry, cb_out);
                    }
                    carry_buf.push_back(1);
                }
                tile_regs_release();
                out_buf.push_back(BLOCK_TILES);
                in_buf.pop_front(BLOCK_TILES);
            }
        }
    }
}
