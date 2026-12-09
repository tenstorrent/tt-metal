// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// shifted_exp: exp(x - s) on the SFPU, float32, for the softmax family's only exp shape — every caller passes s >= x
// (x - row max, m_j - M, L_old - L_new), so the argument is <= 0. Three entry points share one exp core:
//   - ShiftedExpOp<In0, In1, Out>: an eltwise_chain element (a compute_kernel_lib::BinaryOp, like SubBinary):
//     DEST[Out] = exp(DEST[In0] - DEST[In1]);
//   - aten_softmax_shifted_exp_tile<x, shift, out>(): the same on compile-time DEST slots, for the op's own DEST
//     windows (fold_tiles_elementwise.hpp);
//   - exp_lane_sum_lines() / exp_lane_sum_rows(): the resident exp pass as one block operation (below), whose SFPU
//     pass exponentiates up to `lanes` tiles of a line against the line's max (broadcast or whole-tile) and leaves
//     their lane-wise sum in the max's DEST slot.
//
// Why not the library's chain (SubBinary + Exp<Approx::Exact>): exp_tile's exact float32 routine (Juffa,
// _sfpu_exp_fp32_accurate_, ~7e-8 relative) costs ~1.1 us per tile per core and was 62% of the op's compute
// (op_design.md perf lamp "Exp accuracy vs cost"; R3 ablation: removing it takes (1,16,128,1024) f32 from 106 to
// 71 us). The op's bound is ~1e-6 relative, and its argument is never positive, so the core:
//   - fuses the subtraction (one DEST load / store pass instead of two SFPU ops with their own inits);
//   - clamps the argument at A_MIN = -88 instead of the overflow / underflow / NaN guards (v_if blocks): a <= -88
//     (and -inf: masked elements, an all -inf row's x - (-FLT_MAX)) lands on j = -127, whose scale 2^j is encoded as
//     the float32 bit pattern 0, so exp is exactly 0 there — no branch;
//   - rounds j = round(a / ln2) with the 1.5 * 2^23 (+ 127 exponent bias) trick: t = a * log2e + ROUND_BIAS holds
//     j + 127 in its low mantissa bits, so j = t - ROUND_BIAS and 2^j = as_float((as_int(t) << 23)) (the shift drops
//     ROUND_BIAS's high bits) — 2 MADs and one shift, no int conversions;
//   - reduces with a two-part Cody-Waite ln2 (LN2_HI bf16-exact: j * LN2_HI and a - j * LN2_HI are exact for
//     |j| <= 127), so |f| <= ~0.365 (LOG2E is fp16-rounded: it only steers the rounding of j);
//   - evaluates exp(f) as 1 + f + f^2 (C2 + f (C3 + f (C4 + f C5))), a degree-5 minimax for relative error on
//     [-0.3666, 0.3666] with C0 = C1 = 1 (so exp(0) = 1 exactly; the safe_softmax sum clamp at 1 stays an identity),
//     C5 fp16-exact. Emulated float32 (fused MAD) max relative error over [-87.3, 0]: 2.2e-7 (vs the bound ~1e-6).
//     (Estrin's re-association measured no faster: the pass is issue-bound, not MAD-latency-bound.)
// Valid domain: [-88, 88.3] (j + 127 must fit the 9 low bits). NaN arguments are not propagated (softmax of a NaN
// row is undefined here; the max fold already decides it).
//
// DEST tiles are addressed relative to the SFPU dispatch base (the unary SFPU params' start), so every offset is
// compile-time and each SFPLOAD / SFPSTORE is an immediate instruction rather than one the RISC-V assembles and
// pushes per row. init() programs the three fp32 polynomial constants into vConstFloatPrgm0..2.

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/stats_tile.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/row_scope_sfpu.hpp"

// Perf 1: the exp core is the hand-scheduled two-chain "pair" core (below) on Blackhole, except where the host compiles
// ATEN_SOFTMAX_EXP_SFPI — a measured carve-out (aten_softmax_program_descriptor.py exp_core_sfpi: float32
// softmax / safe_softmax on multi-block last_resident, where the faster exp moves block 0's output writes into block
// 1's reads and the op measured 3-5 % slower) — and on other architectures (the TTI encodings are Blackhole's). Both
// cores compute the same float32 sequence, bit for bit.
#if defined(ARCH_BLACKHOLE) && !defined(ATEN_SOFTMAX_EXP_SFPI)
#define ATEN_SOFTMAX_EXP_PAIR 1
#endif

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

namespace aten_softmax_exp {
constexpr float A_MIN = -88.0f;                        // bf16-exact; a <= A_MIN -> j = -127 -> 2^j encoded as 0
constexpr float LOG2E = 1.4423828125f;                 // fp16-exact log2(e); only rounds j
constexpr float ROUND_BIAS = 12583039.0f;              // 1.5 * 2^23 + 127
constexpr float NEG_LN2_HI = -0.69140625f;             // -ln2, high part (bf16-exact)
constexpr float NEG_LN2_LO = -1.7409305599452862e-3f;  // -(ln2 - 0.69140625)
constexpr float C2 = 0.49999046325683594f;
constexpr float C3 = 0.16667243838310242f;
constexpr float C4 = 0.04191606864333153f;
constexpr float C5 = 0.00830841064453125f;   // fp16-exact
constexpr std::uint32_t DST_TILE_ROWS = 32;  // SFPU rows per DEST tile
}  // namespace aten_softmax_exp

#if defined(ATEN_SOFTMAX_EXP_PAIR)
// Perf 2 (exp_sfpu_loadmacro, "lm"): the same float32 math as aten_softmax_exp_core below (clamp at -88, the
// rounding trick for j and 2^j, two-part Cody-Waite ln2, degree-5 polynomial with C0 = C1 = 1, the same lane-sum
// order), hand-scheduled in TTI with two independent SFPU rows ("chains") in lockstep (Perf 1's pair core), plus:
//   - the clamp's SFPSWAP leaves the instruction stream: each x load is an SFPLOADMACRO that schedules the SWAP (and
//     the MAD-unit SFPNOP the ISA requires next to a scheduled SWAP) on the simple sub-unit. A regular SWAP costs 2
//     issue cycles (it blocks the next one); the scheduled one costs none, and its two shadow cycles carry the
//     PREVIOUS pair's tail (y stores and lane-sum adds / store), deferred one pair inside a two-row step;
//   - -ln2_lo and C4 (fp32: two SFPLOADIs each) are parked in LoadMacroConfig.InstructionTemplate[1..2] and fetched
//     with one SFPMOV (FROM_SPECIAL) each; a pair with nothing deferred loads C4 into the free L7 in its shadows.
// Bit-identical to the SFPI core and to Perf 1's pair core. Measured (perf_experiments/exp_sfpu_loadmacro, Blackhole,
// 1 core): lane-sum window SFPU 520.5 -> 468.6 ns per tile, single-tile exp 510.3 -> 446.2 ns per tile.
// Register plan: chain A = L0 (x, a, f) / L1 (t, 2^j) / L2 (j, r, y); chain B = L3 / L4 / L5; L6 = the shared
// constant; L7 = the running lane sum (or C4 where no sum is live). L12 = C2, L13 = C3, L14 = -88 (the clamp's
// SFPSWAP writes its min into L14, a constant register: the write is dropped); L11 = ROUND_BIAS per SFPU call
// (aten_softmax_exp_call_begin / _end restore LCONST_neg1).
// Pair schedule (slot: regular instruction [scheduled]): s0 SFPLOAD shift | s1 LOADMACRO x_A -> L0 | s2 LOADMACRO
// x_B -> L3 | s3 a_A = x_A - s | s4 a_B | s5 SFPLOADI log2e [SWAP_A + MAD NOP] | s6 X [SWAP_A 2nd cycle: no simple /
// round instruction] | s7 Y [SWAP_B + MAD NOP: no MAD / simple instruction] | s8 t_A [SWAP_B 2nd] | s9 t_B | (rest of
// the deferred tail) | j_A | j_B | ... Delays count issued SFPU instructions (UnitDelayKind = instructions for the
// simple and MAD units), so a regular-stream auto-stall cannot slide a scheduled SWAP onto a MAD.
// LoadMacroConfig is (re)programmed by every exp init (aten_softmax_shifted_exp_tile_init), which every exp call site
// issues before its SFPU call; the other SFPLOADMACRO users (binary_max_tile, recip_tile) program their own config in
// their inits, which their call sites issue before use.
// Raw-LLK justification (bypassed: the SFPI-compiled core through the compiler's register allocator): SFPLOADMACRO
// sequences, instruction templates and SFPMOV-from-config are not expressible in SFPI, and the lockstep two-chain
// schedule needs all 8 LREGs plus the programmable constant registers ("too few lregs" in SFPI, R3). Hazards: every
// SFPSWAP / SFPSHFT consuming a MAD result is separated by one independent instruction; a scheduled SWAP's input is
// produced >= 2 cycles earlier and its output consumed >= 2 cycles later. The TTI encodings are Blackhole's: other
// architectures compile the SFPI core (aten_softmax_exp_core).
namespace aten_softmax_exp_pair {
using namespace aten_softmax_exp;
constexpr float NEG_LN2 = -0.6931471805599453f;
constexpr std::uint32_t bits(float x) { return __builtin_bit_cast(std::uint32_t, x); }
constexpr std::uint32_t lo16(float x) { return bits(x) & 0xFFFFu; }
constexpr std::uint32_t hi16(float x) { return bits(x) >> 16; }

// LREG names
constexpr std::uint32_t L0 = 0, L1 = 1, L2 = 2, L3 = 3, L4 = 4, L5 = 5, L6 = 6, L7 = 7;
constexpr std::uint32_t LC0 = 9;    // 0.0
constexpr std::uint32_t LC1 = 10;   // 1.0
constexpr std::uint32_t LRB = 11;   // ROUND_BIAS (programmed; normally LCONST_neg1)
constexpr std::uint32_t LC2 = 12;   // C2
constexpr std::uint32_t LC3 = 13;   // C3
constexpr std::uint32_t LMIN = 14;  // A_MIN
constexpr std::uint32_t AM = 7;     // ADDR_MOD_7: no auto-increment (set by the unary SFPU init)

constexpr std::uint32_t LOADI_BF16 = 0, LOADI_FP16 = 1, LOADI_UPPER = 8, LOADI_LOWER = 10;
constexpr std::uint32_t FP16_LOG2E = 0x3DC5;  // 1.4423828125
constexpr std::uint32_t FP16_C5 = 0x2041;     // 0.00830841064453125
constexpr std::uint32_t BF16_NEG_LN2_HI = 0xBF31;

// LoadMacroConfig slots
constexpr std::uint32_t TPL_SWAP = 0;   // InstructionTemplate[0]: SFPSWAP(VC = L14, mod1 9), the clamp
constexpr std::uint32_t SPC_LN2LO = 1;  // InstructionTemplate[1]: bits of -ln2_lo
constexpr std::uint32_t SPC_C4 = 2;     // InstructionTemplate[2]: bits of C4
constexpr std::uint32_t MOV_FROM_SPECIAL = 8;
constexpr std::uint32_t SEQ_A = 0, SEQ_B = 1;  // macro 0: SWAP with the 4th next slot; macro 1: with the 5th

#define ATEN_SOFTMAX_EXP_SET_CREG(creg, value)                        \
    TTI_SFPLOADI(0, LOADI_LOWER, aten_softmax_exp_pair::lo16(value)); \
    TTI_SFPLOADI(0, LOADI_UPPER, aten_softmax_exp_pair::hi16(value)); \
    TTI_SFPCONFIG(0, creg, 0);

inline void set_config_word(std::uint32_t slot, std::uint32_t word) {
    TTI_SFPLOADI(0, LOADI_LOWER, word & 0xFFFFu);
    TTI_SFPLOADI(0, LOADI_UPPER, word >> 16);
    TTI_SFPCONFIG(0, slot, 0);
}

// L12..L14 + LoadMacroConfig for the pass; L11 (LCONST_neg1 everywhere else) is programmed per SFPU call by
// pair_set_round_bias() and restored right after it, so it never differs from -1 outside an exp call.
inline void pair_init() {
    ATEN_SOFTMAX_EXP_SET_CREG(LC2, C2)
    ATEN_SOFTMAX_EXP_SET_CREG(LC3, C3)
    ATEN_SOFTMAX_EXP_SET_CREG(LMIN, A_MIN)
    set_config_word(SPC_LN2LO, bits(NEG_LN2_LO));
    set_config_word(SPC_C4, bits(C4));
    set_config_word(TPL_SWAP, TT_OP_SFPSWAP(0, LMIN, 0, 9));  // VD overridden by the macro; VC = L14 kept (0x80)
    // Sequence bytes [simple | mad << 8]: simple = keep VC (0x80) | delay << 3 | template 0 (4); mad = delay | NOP (2)
    TTI_SFPCONFIG((0x80 | (3 << 3) | (4 + TPL_SWAP)) | (((3 << 3) | 2) << 8), 4 + SEQ_A, 1);
    TTI_SFPCONFIG((0x80 | (4 << 3) | (4 + TPL_SWAP)) | (((4 << 3) | 2) << 8), 4 + SEQ_B, 1);
    TTI_SFPCONFIG(0x300, 8, 1);  // Misc: delays count instructions on the simple (bit 8) and MAD (bit 9) units
}

inline void pair_set_round_bias() { ATEN_SOFTMAX_EXP_SET_CREG(LRB, ROUND_BIAS) }

inline void restore_lconst_neg1() {
    TTI_SFPLOADI(L0, LOADI_BF16, 0xBF80);  // -1.0
    TTI_SFPCONFIG(0x5555, 11, 8);
}

enum SumOp : int { SUM_NONE = 0, SUM_SELF = 1, SUM_INIT = 2, SUM_ADD = 3, SUM_ADD_STORE = 4 };
enum C4Mode : int { C4_MOV = 0, C4_L7_LOAD = 1, C4_L7_KEEP = 2 };

// A pair's tail (y_A in L2, y_B in L5): the y stores and what each chain does with the lane sum in L7.
template <int OPA, int OPB, std::uint32_t SA, std::uint32_t OA, std::uint32_t SB, std::uint32_t OB>
inline __attribute__((always_inline)) void tail_inline() {
    TTI_SFPSTORE(L5, 0, AM, OB);
    TTI_SFPSTORE(L2, 0, AM, OA);
    if constexpr (OPA == SUM_SELF) {
        TTI_SFPSTORE(L2, 0, AM, SA);  // a one-tile line: the lane sum is the exp itself
    }
    if constexpr (OPB == SUM_SELF) {
        TTI_SFPSTORE(L5, 0, AM, SB);
    }
    if constexpr (OPA == SUM_INIT && (OPB == SUM_ADD || OPB == SUM_ADD_STORE)) {
        TTI_SFPADD(LC1, L2, L5, L7, 0);  // sum = y_A + y_B
        if constexpr (OPB == SUM_ADD_STORE) {
            TTI_SFPSTORE(L7, 0, AM, SB);
        }
    }
    if constexpr (OPA == SUM_ADD && (OPB == SUM_ADD || OPB == SUM_ADD_STORE)) {
        TTI_SFPADD(LC1, L2, L7, L7, 0);
        TTI_SFPADD(LC1, L5, L7, L7, 0);
        if constexpr (OPB == SUM_ADD_STORE) {
            TTI_SFPSTORE(L7, 0, AM, SB);
        }
    }
    if constexpr (OPA == SUM_ADD_STORE && OPB == SUM_INIT) {
        TTI_SFPADD(LC1, L2, L7, L7, 0);  // row A's sum complete
        TTI_SFPSTORE(L7, 0, AM, SA);
        TTI_SFPMOV(0, L5, L7, 0);  // row B's sum starts at y_B
    }
}

// The previous pair's tail, deferred into this pair's front: X (SWAP_A's 2nd cycle: no simple / round instruction),
// Y (SWAP_B's 1st cycle: no MAD / simple instruction), rest (any unit; before j_A / j_B overwrite L2 / L5).
struct NoPrev {
    static constexpr bool active = false;
};
template <int OPA, int OPB, std::uint32_t SA, std::uint32_t OA, std::uint32_t SB, std::uint32_t OB>
struct Prev {
    static constexpr bool active = true;
    static constexpr bool sum_add = (OPA == SUM_INIT || OPA == SUM_ADD || OPA == SUM_ADD_STORE);
    static ALWI void x() {
        if constexpr (OPA == SUM_INIT) {
            TTI_SFPADD(LC1, L2, L5, L7, 0);
        } else if constexpr (sum_add) {
            TTI_SFPADD(LC1, L2, L7, L7, 0);
        } else {
            TTI_SFPSTORE(L5, 0, AM, OB);
        }
    }
    static ALWI void y() {
        if constexpr (sum_add) {
            TTI_SFPSTORE(L5, 0, AM, OB);
        } else {
            TTI_SFPSTORE(L2, 0, AM, OA);
        }
    }
    static ALWI void rest() {
        if constexpr (!sum_add) {
            if constexpr (OPA == SUM_SELF) {
                TTI_SFPSTORE(L2, 0, AM, SA);
            }
            if constexpr (OPB == SUM_SELF) {
                TTI_SFPSTORE(L5, 0, AM, SB);
            }
        } else if constexpr (OPA == SUM_INIT) {
            TTI_SFPSTORE(L2, 0, AM, OA);
            if constexpr (OPB == SUM_ADD_STORE) {
                TTI_SFPSTORE(L7, 0, AM, SB);
            }
        } else if constexpr (OPA == SUM_ADD) {
            TTI_SFPADD(LC1, L5, L7, L7, 0);
            TTI_SFPSTORE(L2, 0, AM, OA);
            if constexpr (OPB == SUM_ADD_STORE) {
                TTI_SFPSTORE(L7, 0, AM, SB);
            }
        } else {  // SUM_ADD_STORE, SUM_INIT
            TTI_SFPSTORE(L2, 0, AM, OA);
            TTI_SFPSTORE(L7, 0, AM, SA);
            TTI_SFPMOV(0, L5, L7, 0);
        }
    }
};

// One pair of chains. X*: x offset, S*: shift offset, O*: output offset (dest address units, relative to the
// current dest RWC; one SFPU row = 2, one tile = 64). OPA / OPB: what each chain does with the lane sum in L7.
template <
    std::uint32_t XA,
    std::uint32_t SA,
    std::uint32_t OA,
    std::uint32_t XB,
    std::uint32_t SB,
    std::uint32_t OB,
    int OPA,
    int OPB,
    class PREV,
    bool INLINE_TAIL,
    int C4M>
inline __attribute__((always_inline)) void pair_chain() {
    constexpr std::uint32_t SHB = (SA == SB) ? L6 : L4;
    if constexpr (SA != SB) {
        TTI_SFPLOAD(L4, 0, AM, SB);  // shift (B); L4 is free until t_B
    }
    TTI_SFPLOAD(L6, 0, AM, SA);                      // s0 shift (A)
    TTI_SFPLOADMACRO((SEQ_A << 2) | L0, 0, AM, XA);  // s1 x_A -> L0; SWAP_A fires with s5
    TTI_SFPLOADMACRO((SEQ_B << 2) | L3, 0, AM, XB);  // s2 x_B -> L3; SWAP_B fires with s7
    TTI_SFPADD(LC1, L6, L0, L0, 1);                  // s3 a_A = x_A - s_A
    TTI_SFPADD(LC1, SHB, L3, L3, 1);                 // s4 a_B = x_B - s_B
    TTI_SFPLOADI(L6, LOADI_FP16, FP16_LOG2E);        // s5 [SWAP_A: a_A = max(a_A, -88), MAD NOP]
    if constexpr (PREV::active) {                    // s6 [SWAP_A 2nd cycle]
        PREV::x();
    } else if constexpr (C4M == C4_L7_LOAD) {
        TTI_SFPLOADI(L7, LOADI_LOWER, lo16(C4));
    } else {
        TTI_SFPNOP;
    }
    if constexpr (PREV::active) {  // s7 [SWAP_B, MAD NOP]
        PREV::y();
    } else if constexpr (C4M == C4_L7_LOAD) {
        TTI_SFPLOADI(L7, LOADI_UPPER, hi16(C4));
    } else {
        TTI_SFPNOP;
    }
    TTI_SFPMAD(L0, L6, LRB, L1, 0);  // s8 t_A = a_A * log2e + RB [SWAP_B 2nd cycle]
    TTI_SFPMAD(L3, L6, LRB, L4, 0);  // s9 t_B
    if constexpr (PREV::active) {
        PREV::rest();
    }
    TTI_SFPADD(LC1, LRB, L1, L2, 1);  // j_A = t_A - RB
    TTI_SFPADD(LC1, LRB, L4, L5, 1);  // j_B
    TTI_SFPSHFT(23, L1, L1, 7);       // 2^j_A = as_float(t_A << 23)
    TTI_SFPSHFT(23, L4, L4, 7);       // 2^j_B
    TTI_SFPLOADI(L6, LOADI_BF16, BF16_NEG_LN2_HI);
    TTI_SFPMAD(L2, L6, L0, L0, 0);  // f_A = j_A * -ln2_hi + a_A
    TTI_SFPMAD(L5, L6, L3, L3, 0);  // f_B
    TTI_SFPMOV(0, SPC_LN2LO, L6, MOV_FROM_SPECIAL);
    TTI_SFPMAD(L2, L6, L0, L0, 0);  // f_A += j_A * -ln2_lo
    TTI_SFPMAD(L5, L6, L3, L3, 0);  // f_B
    TTI_SFPLOADI(L6, LOADI_FP16, FP16_C5);
    constexpr std::uint32_t C4R = (C4M == C4_MOV) ? L2 : L7;
    if constexpr (C4M == C4_MOV) {
        TTI_SFPMOV(0, SPC_C4, L2, MOV_FROM_SPECIAL);  // C4 into j_A's register (dead)
    }
    TTI_SFPMAD(L3, L6, C4R, L5, 0);  // r_B = f_B * C5 + C4   (reads C4 before r_A overwrites L2)
    TTI_SFPMAD(L0, L6, C4R, L2, 0);  // r_A
    TTI_SFPMAD(L5, L3, LC3, L5, 0);  // r_B = r_B * f_B + C3
    TTI_SFPMAD(L2, L0, LC3, L2, 0);  // r_A
    TTI_SFPMAD(L5, L3, LC2, L5, 0);  // + C2
    TTI_SFPMAD(L2, L0, LC2, L2, 0);
    TTI_SFPMAD(L5, L3, LC1, L5, 0);  // + 1
    TTI_SFPMAD(L2, L0, LC1, L2, 0);
    TTI_SFPMAD(L5, L3, LC1, L5, 0);  // + 1
    TTI_SFPMAD(L2, L0, LC1, L2, 0);
    TTI_SFPMAD(L5, L4, LC0, L5, 0);  // y_B = r_B * 2^j_B
    TTI_SFPMAD(L2, L1, LC0, L2, 0);  // y_A
    if constexpr (INLINE_TAIL) {
        tail_inline<OPA, OPB, SA, OA, SB, OB>();
    }
}

// N tiles at relative slots 0..N-1 against one (row-broadcast) shift tile at SHIFT_REL; the shift tile becomes the
// N exps' lane-wise sum. Two SFPU rows per step; inside a step each pair takes the previous pair's tail.
template <bool TWO_PART, std::uint32_t N, std::uint32_t SHIFT_REL>
inline __attribute__((always_inline)) void pair_exp_sum_step() {
    static_assert(TWO_PART, "lm: two-part ln2 only");
    constexpr std::uint32_t S = SHIFT_REL * 64;
    if constexpr (N == 1) {
        pair_chain<0, S, 0, 2, S + 2, 2, SUM_SELF, SUM_SELF, NoPrev, true, C4_L7_LOAD>();
    } else if constexpr (N == 2) {
        pair_chain<0, S, 0, 64, S, 64, SUM_INIT, SUM_ADD_STORE, NoPrev, false, C4_L7_LOAD>();
        pair_chain<
            2,
            S + 2,
            2,
            66,
            S + 2,
            66,
            SUM_INIT,
            SUM_ADD_STORE,
            Prev<SUM_INIT, SUM_ADD_STORE, S, 0, S, 64>,
            true,
            C4_MOV>();
    } else {
        static_assert(N == 3, "pair: 1..3 tiles");
        pair_chain<0, S, 0, 64, S, 64, SUM_INIT, SUM_ADD, NoPrev, false, C4_L7_LOAD>();
        pair_chain<
            128,
            S,
            128,
            2,
            S + 2,
            2,
            SUM_ADD_STORE,
            SUM_INIT,
            Prev<SUM_INIT, SUM_ADD, S, 0, S, 64>,
            false,
            C4_MOV>();
        pair_chain<
            66,
            S + 2,
            66,
            130,
            S + 2,
            130,
            SUM_ADD,
            SUM_ADD_STORE,
            Prev<SUM_ADD_STORE, SUM_INIT, S, 128, S + 2, 2>,
            true,
            C4_MOV>();
    }
    TTI_INCRWC(0, 4, 0, 0);
}

// COMPACT = true keeps the two-row step as a loop body (code size); false unrolls the face's steps. Not inlined: one
// copy per (N, slot, ITERATIONS) however many block operations, CBs and row scopes call it.
template <bool TWO_PART, std::uint32_t N, std::uint32_t SHIFT_REL, int ITERATIONS = 8, bool COMPACT = false>
__attribute__((noinline)) void pair_exp_sum() {
    static_assert(ITERATIONS % 2 == 0, "pair: two rows per step");
    if constexpr (COMPACT) {
#pragma GCC unroll 1
        for (int d = 0; d < ITERATIONS; d += 2) {
            pair_exp_sum_step<TWO_PART, N, SHIFT_REL>();
        }
    } else {
#pragma GCC unroll 4
        for (int d = 0; d < ITERATIONS; d += 2) {
            pair_exp_sum_step<TWO_PART, N, SHIFT_REL>();
        }
    }
}

// One tile against a whole shift tile: DEST[OUT] = exp(DEST[IN0] - DEST[IN1]). Two row groups (4 SFPU rows) per
// step: the second pair takes the first pair's y stores in its shadows; L7 (no lane sum here) holds C4.
template <std::uint32_t IN0_REL, std::uint32_t IN1_REL, std::uint32_t OUT_REL>
inline __attribute__((always_inline)) void pair_exp_tile_step2() {
    constexpr std::uint32_t X = IN0_REL * 64, S = IN1_REL * 64, O = OUT_REL * 64;
    pair_chain<X, S, O, X + 2, S + 2, O + 2, SUM_NONE, SUM_NONE, NoPrev, false, C4_L7_LOAD>();
    pair_chain<
        X + 4,
        S + 4,
        O + 4,
        X + 6,
        S + 6,
        O + 6,
        SUM_NONE,
        SUM_NONE,
        Prev<SUM_NONE, SUM_NONE, 0, O, 0, O + 2>,
        true,
        C4_L7_KEEP>();
    TTI_INCRWC(0, 8, 0, 0);
}

template <std::uint32_t IN0_REL, std::uint32_t IN1_REL, std::uint32_t OUT_REL>
inline __attribute__((always_inline)) void pair_exp_tile_step1() {
    constexpr std::uint32_t X = IN0_REL * 64, S = IN1_REL * 64, O = OUT_REL * 64;
    pair_chain<X, S, O, X + 2, S + 2, O + 2, SUM_NONE, SUM_NONE, NoPrev, true, C4_L7_LOAD>();
    TTI_INCRWC(0, 4, 0, 0);
}

template <
    bool TWO_PART,
    std::uint32_t IN0_REL,
    std::uint32_t IN1_REL,
    std::uint32_t OUT_REL,
    int ITERATIONS = 8,
    bool COMPACT = false>
__attribute__((noinline)) void pair_exp_tile() {
    static_assert(TWO_PART, "lm: two-part ln2 only");
    static_assert(ITERATIONS % 2 == 0, "pair: two rows per step");
    if constexpr (COMPACT) {
#pragma GCC unroll 1
        for (int d = 0; d + 4 <= ITERATIONS; d += 4) {
            pair_exp_tile_step2<IN0_REL, IN1_REL, OUT_REL>();
        }
    } else {
#pragma GCC unroll 2
        for (int d = 0; d + 4 <= ITERATIONS; d += 4) {
            pair_exp_tile_step2<IN0_REL, IN1_REL, OUT_REL>();
        }
    }
    if constexpr (ITERATIONS % 4 == 2) {
        pair_exp_tile_step1<IN0_REL, IN1_REL, OUT_REL>();
    }
}

}  // namespace aten_softmax_exp_pair
#endif  // ATEN_SOFTMAX_EXP_PAIR

inline void aten_softmax_shifted_exp_init() {
#if defined(ATEN_SOFTMAX_EXP_PAIR)
    aten_softmax_exp_pair::pair_init();
#else
    sfpi::vConstFloatPrgm0 = aten_softmax_exp::C2;
    sfpi::vConstFloatPrgm1 = aten_softmax_exp::C3;
    sfpi::vConstFloatPrgm2 = aten_softmax_exp::C4;
#endif
}

// Around every SFPU call of the exp core (Blackhole: program L11 = ROUND_BIAS, then restore LCONST_neg1).
inline void aten_softmax_exp_call_begin() {
#if defined(ATEN_SOFTMAX_EXP_PAIR)
    aten_softmax_exp_pair::pair_set_round_bias();
#endif
}
inline void aten_softmax_exp_call_end() {
#if defined(ATEN_SOFTMAX_EXP_PAIR)
    aten_softmax_exp_pair::restore_lconst_neg1();
#endif
}

// exp(x - shift), x <= shift. The constants a MAD needs in a register come in as LREG-held arguments.
sfpi_inline sfpi::vFloat aten_softmax_exp_core(
    sfpi::vFloat x,
    sfpi::vFloat shift,
    sfpi::vFloat log2e,
    sfpi::vFloat round_bias,
    sfpi::vFloat neg_ln2_hi,
    sfpi::vFloat neg_ln2_lo) {
    namespace k = aten_softmax_exp;
    sfpi::vFloat a = x - shift;
    a = sfpi::max(a, k::A_MIN);
    const sfpi::vFloat t = a * log2e + round_bias;
    const sfpi::vFloat j = t - round_bias;
    const sfpi::vFloat scale = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(t) << 23);  // 2^j (0 at j = -127)
    sfpi::vFloat f = j * neg_ln2_hi + a;
    f = j * neg_ln2_lo + f;
    sfpi::vFloat r = f * k::C5 + sfpi::vConstFloatPrgm2;
    r = r * f + sfpi::vConstFloatPrgm1;
    r = r * f + sfpi::vConstFloatPrgm0;
    r = r * f + 1.0f;
    r = r * f + 1.0f;
    return r * scale;
}

// One tile: DEST[OUT] = exp(DEST[IN0] - DEST[IN1]) (offsets relative to the dispatch base).
template <std::uint32_t IN0_REL, std::uint32_t IN1_REL, std::uint32_t OUT_REL, int ITERATIONS = 8>
inline void calculate_aten_softmax_shifted_exp() {
#if defined(ATEN_SOFTMAX_EXP_PAIR)
    aten_softmax_exp_pair::pair_exp_tile<true, IN0_REL, IN1_REL, OUT_REL, ITERATIONS>();
#else
    namespace k = aten_softmax_exp;
    const sfpi::vFloat log2e = k::LOG2E;
    const sfpi::vFloat round_bias = k::ROUND_BIAS;
    const sfpi::vFloat neg_ln2_hi = k::NEG_LN2_HI;
    const sfpi::vFloat neg_ln2_lo = k::NEG_LN2_LO;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat x = sfpi::dst_reg[IN0_REL * k::DST_TILE_ROWS];
        const sfpi::vFloat shift = sfpi::dst_reg[IN1_REL * k::DST_TILE_ROWS];
        sfpi::dst_reg[OUT_REL * k::DST_TILE_ROWS] =
            aten_softmax_exp_core(x, shift, log2e, round_bias, neg_ln2_hi, neg_ln2_lo);
        sfpi::dst_reg++;
    }
#endif
}

// N tiles at relative slots 0..N-1 against one shift tile at SHIFT_REL, row by row: each tile is replaced by
// exp(tile - shift) and the shift tile by the N exps' lane-wise sum (the shift row is read once per row, before any
// write). One SFPU pass for the window: the sum costs one SFPADD per tile row instead of a reduce pass that unpacks
// every exp tile again.
template <std::uint32_t N, std::uint32_t SHIFT_REL, int ITERATIONS = 8>
inline void calculate_aten_softmax_shifted_exp_sum() {
    namespace k = aten_softmax_exp;
    static_assert(N >= 1 && N <= SHIFT_REL, "aten_softmax: exp tiles sit below the shift slot");
#if defined(ATEN_SOFTMAX_EXP_PAIR)
    // COMPACT: the window pass measured the same looped as unrolled (520.6 vs 521.9 ns / tile), at ~1/4 of the code —
    // the row scope instantiates it per (N, ITERATIONS) and the kernel binary is near its limit.
    aten_softmax_exp_pair::pair_exp_sum<true, N, SHIFT_REL, ITERATIONS, /*COMPACT=*/true>();
#else
    // The shift row and the running sum stay live across the row's tiles, so only the two-SFPLOADI constants are
    // held in LREGs; log2e and ln2_hi (one SFPLOADI each) are re-materialized per use.
    const sfpi::vFloat round_bias = k::ROUND_BIAS;
    const sfpi::vFloat neg_ln2_lo = k::NEG_LN2_LO;
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat shift = sfpi::dst_reg[SHIFT_REL * k::DST_TILE_ROWS];
        const sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat sum = aten_softmax_exp_core(x0, shift, k::LOG2E, round_bias, k::NEG_LN2_HI, neg_ln2_lo);
        sfpi::dst_reg[0] = sum;
#pragma GCC unroll 4
        for (std::uint32_t t = 1; t < N; ++t) {
            const sfpi::vFloat xt = sfpi::dst_reg[t * k::DST_TILE_ROWS];
            const sfpi::vFloat y = aten_softmax_exp_core(xt, shift, k::LOG2E, round_bias, k::NEG_LN2_HI, neg_ln2_lo);
            sfpi::dst_reg[t * k::DST_TILE_ROWS] = y;
            sum += y;
        }
        sfpi::dst_reg[SHIFT_REL * k::DST_TILE_ROWS] = sum;
        sfpi::dst_reg++;
    }
#endif
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

ALWI void aten_softmax_shifted_exp_tile_init() {
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(ckernel::sfpu::aten_softmax_shifted_exp_init)));
}

// DEST[base + OUT_REL] = exp(DEST[base + IN0_REL] - DEST[base + IN1_REL]), DEST[base + IN1_REL] >= DEST[base + IN0_REL]
// (in place is fine: every row is read before it is written).
// H < 32 (Perf 1, row_scope_sfpu.hpp): only the SFPU vectors of rows 0..H-1.
template <uint32_t IN0_REL, uint32_t IN1_REL, uint32_t OUT_REL, uint32_t H = 32>
ALWI void aten_softmax_shifted_exp_tile(uint32_t base) {
    MATH((ckernel::sfpu::aten_softmax_exp_call_begin()));
    if constexpr (aten_softmax::row_scope::is_full(H)) {
        MATH((SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_aten_softmax_shifted_exp,
            (IN0_REL, IN1_REL, OUT_REL, 8 /* ITERATIONS */),
            base,
            VectorMode::RC)));
    } else {
#ifdef TRISC_MATH
        aten_softmax::row_scope::unary<H>(
            base, []<int IT>() { ckernel::sfpu::calculate_aten_softmax_shifted_exp<IN0_REL, IN1_REL, OUT_REL, IT>(); });
#endif
    }
    MATH((ckernel::sfpu::aten_softmax_exp_call_end()));
}

// Absolute compile-time DEST slots.
template <uint32_t idst_x, uint32_t idst_shift, uint32_t odst = idst_x, uint32_t H = 32>
ALWI void aten_softmax_shifted_exp_tile() {
    constexpr uint32_t lo =
        idst_x < idst_shift ? (idst_x < odst ? idst_x : odst) : (idst_shift < odst ? idst_shift : odst);
    aten_softmax_shifted_exp_tile<idst_x - lo, idst_shift - lo, odst - lo, H>(lo);
}

// DEST[0..N) = exp(DEST[0..N) - DEST[shift_slot]); DEST[shift_slot] = their lane-wise sum. N in [1, shift_slot].
template <uint32_t N, uint32_t shift_slot, uint32_t H = 32>
ALWI void aten_softmax_shifted_exp_sum_tiles() {
    MATH((ckernel::sfpu::aten_softmax_exp_call_begin()));
    if constexpr (aten_softmax::row_scope::is_full(H)) {
        MATH((SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_aten_softmax_shifted_exp_sum,
            (N, shift_slot, 8 /* ITERATIONS */),
            0,
            VectorMode::RC)));
    } else {
#ifdef TRISC_MATH
        aten_softmax::row_scope::unary<H>(
            0, []<int IT>() { ckernel::sfpu::calculate_aten_softmax_shifted_exp_sum<N, shift_slot, IT>(); });
#endif
    }
    MATH((ckernel::sfpu::aten_softmax_exp_call_end()));
}

// Runtime tile count n in [1, shift_slot] (a row's ragged last window) -> the compile-time instantiation.
template <uint32_t shift_slot, uint32_t H = 32>
ALWI void aten_softmax_shifted_exp_sum_tiles(uint32_t n) {
    static_assert(shift_slot >= 1 && shift_slot <= 3, "aten_softmax: up to 3 exp tiles per DEST window");
    if (n == shift_slot) {
        aten_softmax_shifted_exp_sum_tiles<shift_slot, shift_slot, H>();
    } else if constexpr (shift_slot >= 2) {
        if (n == 1) {
            aten_softmax_shifted_exp_sum_tiles<1, shift_slot, H>();
        } else if constexpr (shift_slot >= 3) {
            aten_softmax_shifted_exp_sum_tiles<2, shift_slot, H>();
        }
    }
}

namespace aten_softmax {

// eltwise_chain element: DEST[Out] = exp(DEST[In0] - DEST[In1]).
// H < 32 (Perf 1): row-scoped to rows 0..H-1 (row_scope_sfpu.hpp).
template <compute_kernel_lib::Dst In0, compute_kernel_lib::Dst In1, compute_kernel_lib::Dst Out = In0, uint32_t H = 32>
struct ShiftedExpOp : compute_kernel_lib::BinaryOp<ShiftedExpOp<In0, In1, Out, H>, In0, In1, Out> {
    static constexpr uint32_t in0 = compute_kernel_lib::to_u32(In0);
    static constexpr uint32_t in1 = compute_kernel_lib::to_u32(In1);
    static constexpr uint32_t out = compute_kernel_lib::to_u32(Out);
    static constexpr uint32_t base = in0 < in1 ? (in0 < out ? in0 : out) : (in1 < out ? in1 : out);
    static ALWI void init() { aten_softmax_shifted_exp_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        aten_softmax_shifted_exp_tile<in0 - base, in1 - base, out - base, H>(base + slot_offset);
    }
};

// eltwise_chain element: DEST[Out] = DEST[In0] * DEST[In1], row-scoped to rows 0..H-1 for H < 32 (Perf 1,
// row_scope_sfpu.hpp; compute_kernel_lib::MulBinary hardcodes the whole tile). H = 32: MulBinary's own call.
template <compute_kernel_lib::Dst In0, compute_kernel_lib::Dst In1, compute_kernel_lib::Dst Out = In0, uint32_t H = 32>
struct MulBinaryOp : compute_kernel_lib::BinaryOp<MulBinaryOp<In0, In1, Out, H>, In0, In1, Out> {
    static ALWI void init() { mul_binary_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        row_scope::mul_binary_tile<H>(
            compute_kernel_lib::to_u32(In0) + slot_offset,
            compute_kernel_lib::to_u32(In1) + slot_offset,
            compute_kernel_lib::to_u32(Out) + slot_offset);
    }
};

// exp_lane_sum_lines — the resident exp pass and the row sum's per-tile fold as ONE block operation (op_design.md →
// Block Operation Realization, shifted_exp_block + row_denominator_block's fold), for `extent` lines of `tiles` tiles:
//   for each line r (tile t of line r at r * line_stride + t * elem_stride of cb_x; the line's max at tile r of
//   cb_max):
//     exp(x - max) -> cb_exp (in line order, when keep_exp), and the lane-wise sum over the line's tiles -> tile r of
//     cb_lane_sum, so the line sum is at most ONE within-tile reduce of that tile instead of a reduce over `tiles` exp
//     tiles (outer: no reduce at all, the lane sum IS the sum).
// A line is a tile row (dim_kind last: strides (tiles, 1), max broadcast along rows), a tile column (second_last:
// strides (1, extent) over the row-major block, max broadcast down columns) or one tile position (outer: strides
// (1, extent), the max a whole tile) — `bcast` (load_stats_tile, stats_tile.hpp).
// DEST window: `lanes` x tiles in slots 0..lanes-1 and the line's max in slot `lanes` (one stats unpack per window,
// not per tile); one SFPU pass (aten_softmax_shifted_exp_sum_tiles) leaves the window's lane sum in the max slot; the
// packer folds it onto the line's cb_lane_sum tile with L1 accumulation (the line's first window seeds it). One
// accumulating pack per window, so two packs never fold onto the same L1 tile back to back.
// Raw-LLK justification (helper-first policy): eltwise_chain rejects an L1-accumulating PackTile next to an ordinary
// one (chain.inl: "L1 accumulation cannot mix ordinary and accumulating PackTile elements") and keeps no SFPU
// state across DEST windows; the reduce helper cannot emit the exp tiles. So this op owns its DEST windows, its
// unpack / SFPU inits and its packer L1-accumulation toggles.
// CB contract: cb_x holds the block's extent*tiles tiles and cb_max its extent max tiles (the caller has waited for
// both, and pops them per its mode afterwards). cb_exp (keep_exp) is reserved for extent*tiles and pushed once;
// cb_lane_sum is reserved for extent tiles and pushed once.
// Row scope (Perf 1, row_scope_sfpu.hpp): line r with rows_padded(r) has only its first H rows valid, and its SFPU pass
// runs on those rows' vectors only (H = 32, the default: every line full, the stock pass).
template <
    uint32_t cb_x,
    uint32_t cb_max,
    uint32_t cb_exp,
    uint32_t cb_lane_sum,
    uint32_t lanes,
    bool keep_exp,
    BroadcastType bcast,
    uint32_t H = 32,
    class DataflowBufferT,
    class RowsPadded = row_scope::NoPaddedRows>
ALWI void exp_lane_sum_lines(
    uint32_t extent,
    uint32_t tiles,
    uint32_t line_stride,
    uint32_t elem_stride,
    DataflowBufferT& dfb_exp,
    DataflowBufferT& dfb_lane_sum,
    RowsPadded rows_padded = {}) {
    static_assert(lanes >= 1 && lanes <= 3, "aten_softmax: lanes x tiles + the max must fit fp32 half-sync DEST");
    if constexpr (keep_exp) {
        dfb_exp.reserve_back(extent * tiles);
    }
    dfb_lane_sum.reserve_back(extent);
    pack_reconfig_data_format(cb_lane_sum);  // cb_exp and cb_lane_sum are both Float32 pages
    for (uint32_t r = 0; r < extent; ++r) {
        const bool padded = rows_padded(r);
        for (uint32_t t0 = 0; t0 < tiles; t0 += lanes) {
            const uint32_t n = (tiles - t0) < lanes ? (tiles - t0) : lanes;
            tile_regs_acquire();
            reconfig_data_format_srca(cb_x);
            copy_init(cb_x);
            for (uint32_t i = 0; i < n; ++i) {
                copy_tile(cb_x, r * line_stride + (t0 + i) * elem_stride, i);
            }
            row_scope::dispatch<H>(padded, [&]<uint32_t HH>() { load_stats_tile_rows<bcast, cb_max, HH>(r, lanes); });
            aten_softmax_shifted_exp_tile_init();
            row_scope::dispatch<H>(padded, [&]<uint32_t HH>() { aten_softmax_shifted_exp_sum_tiles<lanes, HH>(n); });
            tile_regs_commit();

            tile_regs_wait();
            if constexpr (keep_exp) {
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile(i, cb_exp);
                }
            }
            const bool seed = t0 == 0;
            if (!seed) {
                pack_reconfig_l1_acc(1);
            }
            pack_tile<true>(lanes, cb_lane_sum, r);
            if (!seed) {
                pack_reconfig_l1_acc(0);
            }
            tile_regs_release();
        }
    }
    if constexpr (keep_exp) {
        dfb_exp.push_back(extent * tiles);
    }
    dfb_lane_sum.push_back(extent);
}

// exp_lane_sum_rows — dim_kind last: lines are tile rows of `tiles` contiguous tiles, the max broadcast along rows.
template <
    uint32_t cb_x,
    uint32_t cb_max,
    uint32_t cb_exp,
    uint32_t cb_lane_sum,
    uint32_t lanes,
    bool keep_exp,
    uint32_t H = 32,
    class DataflowBufferT,
    class RowsPadded = row_scope::NoPaddedRows>
ALWI void exp_lane_sum_rows(
    uint32_t extent,
    uint32_t tiles,
    DataflowBufferT& dfb_exp,
    DataflowBufferT& dfb_lane_sum,
    RowsPadded rows_padded = {}) {
    exp_lane_sum_lines<cb_x, cb_max, cb_exp, cb_lane_sum, lanes, keep_exp, BroadcastType::COL, H>(
        extent, tiles, tiles, 1, dfb_exp, dfb_lane_sum, rows_padded);
}

}  // namespace aten_softmax
