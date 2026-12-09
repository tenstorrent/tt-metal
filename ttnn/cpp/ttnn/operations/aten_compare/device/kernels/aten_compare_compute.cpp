// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_compare compute — block operation `compare_block` (tile_stream and row1_gather regimes).
//
// row1_gather (gather_tiles != 0): the operand pages are working tiles (row j = row 0 of the j-th output tile of a
// working tile, aten_compare_walk.hpp walk_working_tile), so compare_block runs once per working tile — the same
// element over the same full tile; only the page count changes. A resident operand's page (a scalar expansion) is
// pinned across the working tiles of its run and popped when the run ends, exactly as in tile_stream.
//
// One eltwise_chain call per block (the binary_sfpu convenience shape: CopyTile a -> D0, CopyTile b -> D1,
// CompareBits, PackTile D0 -> cb_out_tiles), with the block's CB handshake paid once: both inputs waited
// Upfront / popped AtEnd, the output reserved Upfront / pushed AtEnd. DEST windows are the chain's subblocks.
// A broadcast (row / col / scalar) operand arrives as one expanded page per run of output tiles (the reader's
// expand_bcast_block): it is pinned (Upfront wait, no pop, InputTileMapping::Scalar) and popped when its run ends, so a
// block splits into segments at run ends — one chain call per segment. The compute itself never broadcasts.
//
// Raw-SFPU element (documented helper deviation): the library's comparison elements
// (LtBinary / GtBinary / LeBinary / GeBinary / EqBinary / NeBinary -> calculate_binary_comp_fp32) load the operands in
// a float format and test "both zero" with SFPMAD(|a| + |b|), which flushes subnormals (2^-149 == 0 reads true) —
// and a bf16 operand held as UInt16 bits is not a float-format DEST value at all. LtIntBinary & co. order int32 but
// have no NaN / +-0 semantics on float patterns and no eq / ne. So the element below, CompareBits, is a custom chain
// element (BinaryOp CRTP base) comparing the operands' raw bit patterns with integer-only SFPU operations.
// The number variant likewise: the library's UnaryEq ... UnaryLe take a float-valued scalar on a float compare path
// (same subnormal problem, no int32 key, no number_class), so CompareNumber is a custom UnaryOp element with runtime
// state, inside the same eltwise_chain call (CopyTile a -> D0, CompareNumber, PackTile).
// The logical ops likewise: the library's Nez / LogicalNot test zero on a float load (subnormals must read true) and
// take a separate DEST pass per operand; truth is read on the bits inside CompareBits instead.
// The mixed conversions are load kinds of CompareBits rather than a library Typecast element before it: the library
// has no bf16-bits widening (its uint16 -> float32 typecast converts the integer value), its int32 -> bfloat16 rounds
// the second step with SFP_STOCH_RND's nearest mode (ties away on Blackhole, not torch's nearest-even), and a separate
// element would add a DEST store / reload pass per tile; only int32 -> float32 has a faithful library twin.
// What would close the gap: a library bit-exact IEEE compare element on integer-loaded patterns.
//
// Raw LLK for the bf16 holder (Perf 1, documented helper / sfpi bypass — do not "fix" back to sfpi): every bf16-holder
// program (all nine ops, tensor or number b) runs a TTI_* body instead of the sfpi key sequence. Mechanism: the INT16
// load leaves each bf16 datum as a 32-bit sign-magnitude integer, which Blackhole's SFPGT / SFPLE order in
// sign-magnitude total order (IEEE order except -0 < +0 and NaNs ordered beyond +-inf; probed on device), so no
// two's-complement key is built: one SET_CC compare per predicate, two range tests against +-inf exclude NaN, the +-0
// tie is fixed by moving one operand's zero across under CC, and the result is a hardware constant stored by default
// then overwritten by the other constant under CC (no shift + and). 11-12 SFPU instructions per DEST row instead of
// 22 (a number b: 6, an interval test whose bounds the TRISC derives once). Measured (Blackhole p150b, device kernel
// ns, golden cells): (64,4096) le bf16 4793 -> 4321, (2,3,64,512) eq 4209 -> 3679, (1,16,128,128) eq col 5356 ->
// 4625, logical_and row 3322 -> 2674; compute-bound (DM stubbed) -39..-56 % per op. The sfpi form cannot express it:
// sfpi's Blackhole mask() uses only the SET_VD form of SFPGT / SFPLE, and smag_to_int is a 4-instruction predicated
// negate (Blackhole's SFPCAST has no sign-magnitude -> int mode).
//
// Raw LLK for the 32-bit DEST domains (Perf 1, documented helper / sfpi bypass — do not "fix" back to sfpi):
// float32, int32 and every mixed load kind (BF16_WIDE, INT32_TO_FLOAT32, INT32_TO_BF16), tensor or number b, all nine
// ops, replacing the sfpi key sequence (two's-complement keys, the int32 subtract-fold, NaN on magnitudes) and, as
// before, the library's LtBinary ... EqBinary / LtIntBinary elements. Mechanism (probed on Blackhole,
// test_probe_hw.py): SFPGT / SFPLE order the raw INT32-loaded 32-bit patterns in sign-magnitude total order over the
// full 31-bit magnitude (0 mismatches on 62k pairs, random patterns included), and a float32 pattern IS a
// sign-magnitude integer, so no two's-complement key is built: one SET_CC compare, two range tests against +-inf (NaN),
// a 3-instruction +-0 fix and a CC-predicated store of LCONST_0 / LCONST_1 (11 instructions per row for lt / le / gt /
// ge, 12 for eq / ne, 8-9 for the logical ops, vs 21-29 for the sfpi body). int32 enters that order by flipping the low
// 31 bits of BOTH operands where x < 0 (one CC block) and one SET_VD compare (9 vs 12-13). A number b is an interval of
// the order (or its complement) whose bounds the TRISC derives once: 6 instructions per row (16-24 before). int32 ->
// float32 is abs / clamp(-2^31 -> 2^31 - 1) / SFPCAST / setsgn — SFPCAST INT32_TO_SM32 maps -2^31 to sign-magnitude -0
// (probed), so the 2-cast path is wrong at INT_MIN. The constant registers (LREG4-7) are loaded once by the element's
// init (no other SFPU code runs in the chain). sfpi cannot express it: its Blackhole mask() only uses the SET_VD form
// of SFPGT / SFPLE (no CC compare in sign-magnitude order), mode<SM32> is an INT32 load + 4-instruction predicated
// negate, and it re-materialises the INF_KEY constant inside the replayed loop body. Measured (Blackhole p150b, device
// kernel ns, golden cells): (2,3,64,512) ge f32 6727 -> 5567, bf16 lt f32 col 4803 -> 3794, int32 eq f32 5553 -> 4782,
// logical_xor f32 5130 -> 4482, bool or int64 row 3304 -> 2787; compute-bound (DM stubbed) f32 ge 4096 tiles 35779 ->
// 19477.
//
// Raw LLK, SFPLOADMACRO-pipelined bodies (Perf 2, documented helper / sfpi bypass — do not "fix" back to sfpi or to the
// replayed bodies): one call per tile runs the 32 DEST rows as a software pipeline in which each SFPLOADMACRO also
// schedules a simple-unit op and a store for a later slot (UnitDelayKind = instructions). The CC chain is unchanged:
// loads sit in all-lanes slots, the hit store in the closing-ENCC slot; 1.0 is stored from LREG0, 0.0 from a dummy
// FMT_ZERO macro register or from LReg16 cleared by a scheduled SFPMUL24. SFPU instructions per row: bf16 lt / le / gt
// / ge 11 -> 7, eq / ne 12 -> 8, number b 6 -> 3, float32 7-8, int32 lt / le / gt / ge 9 -> 6, int32 -> float32 eq 16
// -> 12. Measured (Blackhole p150b, device kernel ns): compute-bound (DM stubbed, 4096 tiles): bf16 lt 14470 -> 11393,
// eq 15105 -> 12376, f32 ge 19519 -> 16943, int32 lt 17775 -> 15581, int32 eq f32 24590 -> 22057, bf16 number 8796 ->
// 6816 (at the copy / pack floor); golden cells (medians of 3 paired runs): (1,16,128,128) eq col 4586 -> 4436, int32
// eq f32 4885 -> 4730, lt row 4837 -> 4598, causal mask 3528 -> 3385. No helper or sfpi construct exposes SFPLOADMACRO
// scheduling. Which programs run them: lm_body() / lm_number() (every bf16 compare, every number b of an own-holder
// kind, float32 / bf16-widened lt / le / gt / ge, float32 eq / ne, int32 lt / le / gt / ge, int32 -> float32 eq / ne);
// the rest (logical ops with a tensor b, int32 eq / ne, the other conversion kinds) keep the replayed Perf 1 bodies.
// Carve-out (feasibility): under DISABLE_SFPLOADMACRO (the simulator: TT_METAL_DISABLE_SFPLOADMACRO) every program
// runs the replayed bodies. The macro config (4 templates, 3 sequences, Misc), LREG0 = 1.0, LREG4-7, LReg16 and replay
// entries [0, 24) are (re)set by the element's init on every chain call; no other SFPU code runs in the chain.
//
// Per element (op_design.md, "Bit-level comparison contract"). Every operand value is read with an integer SFPU load
// (never through a float format, never through the 19-bit source registers) as its raw bit pattern and compared in
// Blackhole's sign-magnitude total order (SFPGT / SFPLE), which is IEEE order on bf16 / float32 patterns except that
// -0 < +0 and NaNs lie beyond +-inf; int32 (two's complement) enters that order by flipping the low 31 bits where it is
// negative. So subnormals are ordinary numbers and nothing is flushed:
//   lt(x, y) = x < y in the order with y's +0 moved to -0 (so -0 < +0 is not true), -inf <= x, y <= +inf (no NaN)
//   le(x, y) = x <= y in the order with x's +0 moved to -0, and neither NaN;  gt / ge swap the operands
//   eq       = the patterns match or both are +-0, and x is not NaN;  ne = !eq (true whenever either is NaN)
// result: the hardware constant 1.0 or +0.0 (never -0.0) stored by default and the other under the CC chain, in DEST's
// own float layout (FP16B in the 16-bit DEST, FP32 in the 32-bit DEST); the packer emits BFLOAT16 0x3f80 / 0x0000.
// No float arithmetic on values.
//
// Refinement 4 — the logical ops and mixed dtypes, in the same element (no extra pass, no extra CB):
//   logical_and / or / xor (op codes 6-8): truth(x) = the pattern without its sign bit != 0 (float) / x != 0 (int32),
//   each in its operand's OWN holder (float: +-0 false; NaN, inf, subnormals true; int32: -2^31 true), combined in CC.
//   mixed (promotion "mixed"): each operand has a compile-time load kind (KIND_*): its own holder, or a conversion into
//   the float32 domain (bf16 widened exactly; int32 rounded to float32, or to bfloat16 through float32). Every
//   mixed program runs a 32-bit DEST; its bf16 operand stays a UInt16 CB (see KIND_BF16_WIDE).
//
// A Python number b (b_is_number): no cb_b_tiles. The host converts the number to the comparison dtype's bits (and,
// for an int32 comparison, classifies an int past int32's range as above / below every element); the bits and class
// are common runtime args (never a CB, a define or a CT arg, so every number shares one program). The CompareNumber
// element (UnaryOp base, runtime state) turns `x OP n` once on the TRISC into an interval of the order (or its
// complement), so every element is one interval test; a number past int32's range resolves to a constant result.

#include <cstdint>
#include <type_traits>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/operations/aten_compare/device/kernels/aten_compare_args.hpp"

// The SFPLOADMACRO-pipelined element bodies (Perf 2, see the file header): on wherever SFPLOADMACRO is available;
// DISABLE_SFPLOADMACRO (the simulator) keeps the replayed Perf 1 bodies for every program.
#ifndef DISABLE_SFPLOADMACRO
#define ATEN_CMP_LM 1
#define ATEN_CMP_LM_W32 1
#endif

namespace ckl = compute_kernel_lib;

// Compile-time variant codes, comparison domains (the `holder` CT arg), operand load kinds (KIND_*: kinds 0-2 the
// domain's own holder, 3-5 the conversions of a mixed pair) and number classes: the args header's.
using aten_compare::CMP_EQ;
using aten_compare::CMP_GE;
using aten_compare::CMP_GT;
using aten_compare::CMP_LE;
using aten_compare::CMP_LT;
using aten_compare::CMP_NE;
using aten_compare::HOLDER_BF16_AS_UINT16;
using aten_compare::HOLDER_FLOAT32;
using aten_compare::HOLDER_INT32;
using aten_compare::KIND_BF16_SM16;
using aten_compare::KIND_BF16_WIDE;
using aten_compare::KIND_FLOAT32;
using aten_compare::KIND_INT32;
using aten_compare::KIND_INT32_TO_BF16;
using aten_compare::KIND_INT32_TO_FLOAT32;
using aten_compare::LOGICAL_AND;
using aten_compare::LOGICAL_OR;
using aten_compare::LOGICAL_XOR;
using aten_compare::NUMBER_ABOVE_ALL;
using aten_compare::NUMBER_BELOW_ALL;
using aten_compare::NUMBER_IN_RANGE;

// gt / ge are lt / le with the operands swapped.
template <uint32_t OP>
constexpr bool swaps_operands() {
    return OP == CMP_GT || OP == CMP_GE;
}

template <uint32_t OP>
constexpr bool is_logical() {
    return OP == LOGICAL_AND || OP == LOGICAL_OR || OP == LOGICAL_XOR;
}

// The key of a holder's bit pattern, on the scalar side (a Python number's bits, converted by the host).
template <uint32_t HOLDER>
constexpr int32_t aten_compare_scalar_key(uint32_t bits) {
    if constexpr (HOLDER == HOLDER_INT32) {
        return static_cast<int32_t>(bits);
    } else if constexpr (HOLDER == HOLDER_FLOAT32) {
        const int32_t mag = static_cast<int32_t>(bits & 0x7FFFFFFFu);
        return (bits >> 31) != 0 ? -mag : mag;
    } else {
        static_assert(HOLDER == HOLDER_BF16_AS_UINT16, "aten_compare: unknown holder");
        const uint32_t b16 = bits >> 16;  // the number arrives as the float32 pattern bf16_bits << 16
        const int32_t mag = static_cast<int32_t>(b16 & 0x7FFFu);
        return (b16 >> 15) != 0 ? -mag : mag;
    }
}

#ifdef ATEN_CMP_LM
// Which SFPLOADMACRO body a binary program runs (LM_NONE: the replayed raw body above).
constexpr uint32_t LM_NONE = 0, LM_BF16_CMP = 1, LM_BF16_EQ = 2, LM_W32_CMP = 3, LM_W32_INT = 4, LM_W32_I2F_EQ = 5,
                   LM_W32_EQ = 6;
template <uint32_t OP, uint32_t HOLDER, uint32_t A_KIND, uint32_t B_KIND>
constexpr uint32_t lm_body() {
    constexpr bool cmp = OP == CMP_LT || OP == CMP_LE || OP == CMP_GT || OP == CMP_GE;
    constexpr bool eqne = OP == CMP_EQ || OP == CMP_NE;
    if constexpr (HOLDER == HOLDER_BF16_AS_UINT16) {
        return cmp ? LM_BF16_CMP : eqne ? LM_BF16_EQ : LM_NONE;
    }
#ifdef ATEN_CMP_LM_W32
    constexpr bool fk_a = A_KIND == KIND_FLOAT32 || A_KIND == KIND_BF16_WIDE;
    constexpr bool fk_b = B_KIND == KIND_FLOAT32 || B_KIND == KIND_BF16_WIDE;
    if constexpr (
        HOLDER == HOLDER_FLOAT32 && cmp && fk_a && fk_b && !(A_KIND == KIND_BF16_WIDE && B_KIND == KIND_BF16_WIDE)) {
        return LM_W32_CMP;
    }
    if constexpr (HOLDER == HOLDER_INT32 && cmp) {
        return LM_W32_INT;
    }
    if constexpr (HOLDER == HOLDER_FLOAT32 && eqne && A_KIND == KIND_FLOAT32 && B_KIND == KIND_FLOAT32) {
        return LM_W32_EQ;
    }
    if constexpr (
        HOLDER == HOLDER_FLOAT32 && eqne &&
        ((A_KIND == KIND_INT32_TO_FLOAT32 && B_KIND == KIND_FLOAT32) ||
         (A_KIND == KIND_FLOAT32 && B_KIND == KIND_INT32_TO_FLOAT32))) {
        return LM_W32_I2F_EQ;
    }
#endif
    return LM_NONE;
}
// The bodies want a fixed operand in the output slot D0: lt / le style bodies the operand loaded in the row's own
// window, int32 the result operand, int32 -> float32 eq the converted operand. compare_segment loads a / b into the
// other slots where that operand is b.
template <uint32_t OP, uint32_t HOLDER, uint32_t A_KIND, uint32_t B_KIND>
constexpr bool lm_swap() {
    constexpr uint32_t body = lm_body<OP, HOLDER, A_KIND, B_KIND>();
    if constexpr (body == LM_BF16_CMP || body == LM_W32_CMP) {
        return OP == CMP_GT || OP == CMP_LE;
    } else if constexpr (body == LM_W32_INT) {
        return OP == CMP_LT || OP == CMP_GE;
    } else if constexpr (body == LM_W32_I2F_EQ) {
        return A_KIND != KIND_INT32_TO_FLOAT32;
    } else {
        return false;
    }
}

// number b: bf16 holder, and (ATEN_CMP_LM_W32) a 32-bit holder's own kind (float32 / int32: no conversion)
template <uint32_t HOLDER, uint32_t KIND>
constexpr bool lm_number() {
#ifdef ATEN_CMP_LM_W32
    return HOLDER == HOLDER_BF16_AS_UINT16 || KIND == KIND_FLOAT32 || KIND == KIND_INT32;
#else
    return HOLDER == HOLDER_BF16_AS_UINT16;
#endif
}
#endif  // ATEN_CMP_LM

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

// The constant result of an int32 comparison against a number past int32's range (the only sfpi body left): 1.0 /
// +0.0 through the FP32 store, which the packer emits as BFLOAT16 0x3f80 / 0x0000.
template <uint32_t HOLDER>
sfpi_inline void aten_compare_store_result(uint32_t dst_row, sfpi::vInt sel) {
    static_assert(HOLDER != HOLDER_BF16_AS_UINT16, "aten_compare: the bf16 holder runs the raw body");
    const sfpi::vInt one_or_zero = (sel >> 31) & sfpi::vInt(0x3F800000);  // arithmetic shift: 0 or all ones
    sfpi::dst_reg[dst_row].mode<sfpi::DataLayout::F32>() = sfpi::vFloat(one_or_zero.get());
}

// A constant result over the element's DEST tile (a number past int32's range).
template <uint32_t HOLDER, int ITERATIONS>
inline void calculate_aten_compare_constant(const uint32_t value) {
    const sfpi::vInt sel = value != 0 ? -1 : 0;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        aten_compare_store_result<HOLDER>(0, sel);
        sfpi::dst_reg++;
    }
}

// ---- bf16 holder: raw body (see the file header, "Raw LLK for the bf16 holder") ----
// The INT16 load leaves each bf16 datum as a 32-bit sign-magnitude integer X (sign bit 31, |x| in bits 14:0); SFPGT /
// SFPLE order such patterns in sign-magnitude total order: -0 < +0, and a NaN (|x| > 0x7F80) lies beyond +-inf. The
// result is a default hardware constant (0.0 / 1.0, FP16B store: 0x0000 / 0x3F80) overwritten by the other constant
// where the CC chain holds. The row's last store auto-increments DEST (ADDR_MOD_6: dest += 2, configured by the init
// for SfpuType::lt / unary_max), so one row body is recorded and replayed for the face's other rows.
constexpr uint32_t BF16_RX = p_sfpu::LREG0, BF16_RY = p_sfpu::LREG1, BF16_RT = p_sfpu::LREG2;
constexpr uint32_t BF16_RA = p_sfpu::LREG4, BF16_RB = p_sfpu::LREG5;  // tensor: +inf / -inf; number: interval hi / lo
constexpr uint32_t BF16_C0 = p_sfpu::LCONST_0, BF16_C1 = p_sfpu::LCONST_1;
constexpr uint32_t BF16_LOAD = SFPLOAD_MOD0_FMT_INT16;    // 16-bit sign-magnitude datum -> SM32
constexpr uint32_t BF16_STORE = SFPSTORE_MOD0_FMT_FP16B;  // LCONST 1.0f -> 0x3F80, 0.0f -> 0x0000
constexpr uint32_t SFPGTLE_MOD1_SET_CC = 1;               // CC &= (VC > VD) / (VC <= VD), sign-magnitude order
constexpr uint32_t SFPGTLE_MOD1_SET_VD = 8;               // VD = predicate ? -1 : 0
constexpr uint32_t SFPSHFT_MOD1_IMM = 1;                  // VD <<= imm (the LLK's SFPSHFT_MOD1_ARG_IMM)
constexpr uint32_t SFPSHFT_MOD1_IMM_FROM_VC = 5;          // VD = VC << imm
constexpr uint32_t SFPSETSGN_MOD1_IMM = 1;                // VD = VC with its sign bit = imm
constexpr uint32_t BF16_PINF_SM = 0x00007F80u, BF16_NINF_SM = 0x80007F80u;

ALWI void aten_compare_bf16_loadi32(uint32_t lreg, uint32_t v) {
    TT_SFPLOADI(lreg, SFPLOADI_MOD0_LOWER, v & 0xFFFF);
    TT_SFPLOADI(lreg, SFPLOADI_MOD0_UPPER, v >> 16);
}

// Instructions per row (the replay length) of each op's body.
template <uint32_t OP>
constexpr uint32_t aten_compare_bf16_row_len() {
    return (OP == CMP_LT || OP == CMP_GT || OP == CMP_LE || OP == CMP_GE) ? 11
           : (OP == CMP_EQ || OP == CMP_NE)                               ? 12
           : OP == LOGICAL_AND                                            ? 9
           : OP == LOGICAL_OR                                             ? 8
                                                                          : 9;
}

// One DEST row: x at ox, y at oy (gt / ge: the caller swapped them), the result at oo.
template <uint32_t OP>
ALWI void aten_compare_bf16_row(const uint32_t ox, const uint32_t oy, const uint32_t oo) {
    TT_SFPLOAD(BF16_RX, BF16_LOAD, ADDR_MOD_7, ox);
    TT_SFPLOAD(BF16_RY, BF16_LOAD, ADDR_MOD_7, oy);
    if constexpr (OP == CMP_LT || OP == CMP_GT) {  // x < y
        TT_SFPSTORE(BF16_C0, BF16_STORE, ADDR_MOD_7, oo);
        TTI_SFPSETCC(0, BF16_RY, 0, SFPSETCC_MOD1_LREG_EQ0);     // y == +0 ...
        TTI_SFPSETSGN(1, BF16_RY, BF16_RY, SFPSETSGN_MOD1_IMM);  // ... -> -0, so (-0, +0) is not x < y
        TTI_SFPENCC(0, 0, 0, 0);
        TTI_SFPGT(0, BF16_RX, BF16_RY, SFPGTLE_MOD1_SET_CC);  // y > x (total order)
        TTI_SFPLE(0, BF16_RX, BF16_RB, SFPGTLE_MOD1_SET_CC);  // -inf <= x (x is no negative NaN)
        TTI_SFPLE(0, BF16_RA, BF16_RY, SFPGTLE_MOD1_SET_CC);  // y <= +inf (y is no positive NaN)
        TT_SFPSTORE(BF16_C1, BF16_STORE, ADDR_MOD_6, oo);
        TTI_SFPENCC(0, 0, 0, 0);
    } else if constexpr (OP == CMP_LE || OP == CMP_GE) {  // x <= y
        TT_SFPSTORE(BF16_C0, BF16_STORE, ADDR_MOD_7, oo);
        TTI_SFPSETCC(0, BF16_RX, 0, SFPSETCC_MOD1_LREG_EQ0);     // x == +0 ...
        TTI_SFPSETSGN(1, BF16_RX, BF16_RX, SFPSETSGN_MOD1_IMM);  // ... -> -0, so (+0, -0) is x <= y
        TTI_SFPENCC(0, 0, 0, 0);
        TTI_SFPLE(0, BF16_RY, BF16_RX, SFPGTLE_MOD1_SET_CC);  // x <= y (total order)
        TTI_SFPLE(0, BF16_RX, BF16_RB, SFPGTLE_MOD1_SET_CC);  // -inf <= x
        TTI_SFPLE(0, BF16_RA, BF16_RY, SFPGTLE_MOD1_SET_CC);  // y <= +inf
        TT_SFPSTORE(BF16_C1, BF16_STORE, ADDR_MOD_6, oo);
        TTI_SFPENCC(0, 0, 0, 0);
    } else if constexpr (OP == CMP_EQ || OP == CMP_NE) {
        // D = x ^ y, its sign cleared where x is +-0 (so D == 0 iff the bits match or both are +-0); NaN is tested on
        // T = |x| << 1 (0 iff x is +-0, > 0xFF00 iff x is NaN) with one SFPLE against RA = |+inf| << 1.
        constexpr uint32_t c_def = OP == CMP_EQ ? BF16_C0 : BF16_C1;
        constexpr uint32_t c_hit = OP == CMP_EQ ? BF16_C1 : BF16_C0;
        TT_SFPSTORE(c_def, BF16_STORE, ADDR_MOD_7, oo);
        TTI_SFPSHFT(1, BF16_RX, BF16_RT, SFPSHFT_MOD1_IMM_FROM_VC);  // T = x << 1: drops the sign
        TTI_SFPXOR(0, BF16_RX, BF16_RY, 0);                          // D = y ^ x
        TTI_SFPSETCC(0, BF16_RT, 0, SFPSETCC_MOD1_LREG_EQ0);         // x is +-0 ...
        TTI_SFPSETSGN(0, BF16_RY, BF16_RY, SFPSETSGN_MOD1_IMM);      // ... -> D's sign cleared
        TTI_SFPENCC(0, 0, 0, 0);
        TTI_SFPSETCC(0, BF16_RY, 0, SFPSETCC_MOD1_LREG_EQ0);  // D == 0
        TTI_SFPLE(0, BF16_RA, BF16_RT, SFPGTLE_MOD1_SET_CC);  // T <= 0xFF00: x is no NaN
        TT_SFPSTORE(c_hit, BF16_STORE, ADDR_MOD_6, oo);
        TTI_SFPENCC(0, 0, 0, 0);
    } else if constexpr (OP == LOGICAL_AND) {
        TT_SFPSTORE(BF16_C0, BF16_STORE, ADDR_MOD_7, oo);
        TTI_SFPSHFT(1, 0, BF16_RX, SFPSHFT_MOD1_IMM);  // x << 1: 0 iff x is +-0
        TTI_SFPSHFT(1, 0, BF16_RY, SFPSHFT_MOD1_IMM);
        TTI_SFPSETCC(0, BF16_RX, 0, SFPSETCC_MOD1_LREG_NE0);
        TTI_SFPSETCC(0, BF16_RY, 0, SFPSETCC_MOD1_LREG_NE0);
        TT_SFPSTORE(BF16_C1, BF16_STORE, ADDR_MOD_6, oo);
        TTI_SFPENCC(0, 0, 0, 0);
    } else if constexpr (OP == LOGICAL_OR) {
        TT_SFPSTORE(BF16_C0, BF16_STORE, ADDR_MOD_7, oo);
        TTI_SFPOR(0, BF16_RY, BF16_RX, 0);             // x | y
        TTI_SFPSHFT(1, 0, BF16_RX, SFPSHFT_MOD1_IMM);  // 0 iff both are +-0
        TTI_SFPSETCC(0, BF16_RX, 0, SFPSETCC_MOD1_LREG_NE0);
        TT_SFPSTORE(BF16_C1, BF16_STORE, ADDR_MOD_6, oo);
        TTI_SFPENCC(0, 0, 0, 0);
    } else {
        static_assert(OP == LOGICAL_XOR, "aten_compare: unknown op");
        TTI_SFPSHFT(1, 0, BF16_RX, SFPSHFT_MOD1_IMM);
        TTI_SFPSHFT(1, 0, BF16_RY, SFPSHFT_MOD1_IMM);
        TTI_SFPGT(0, BF16_C0, BF16_RX, SFPGTLE_MOD1_SET_VD);  // x = truth(x) ? -1 : 0
        TTI_SFPGT(0, BF16_C0, BF16_RY, SFPGTLE_MOD1_SET_VD);
        TTI_SFPXOR(0, BF16_RY, BF16_RX, 0);
        TTI_SFPAND(0, BF16_C1, BF16_RX, 0);  // -1 & 1.0f bits = 0x3F800000
        TT_SFPSTORE(BF16_RX, BF16_STORE, ADDR_MOD_6, oo);
    }
}

template <uint32_t OP, int ITERATIONS>
inline void calculate_aten_compare_bf16(const uint32_t in0, const uint32_t in1, const uint32_t out) {
    constexpr bool swap = swaps_operands<OP>();
    constexpr uint32_t dst_tile_size = 64;  // DEST rows per tile (SFPLOAD / SFPSTORE address units)
    const uint32_t ox = (swap ? in1 : in0) * dst_tile_size;
    const uint32_t oy = (swap ? in0 : in1) * dst_tile_size;
    const uint32_t oo = out * dst_tile_size;
    if constexpr (OP == CMP_EQ || OP == CMP_NE) {
        TTI_SFPLOADI(BF16_RA, SFPLOADI_MOD0_USHORT, BF16_PINF_SM << 1);  // |+inf| << 1
    } else if constexpr (!is_logical<OP>()) {
        TTI_SFPLOADI(BF16_RA, SFPLOADI_MOD0_USHORT, BF16_PINF_SM);
        aten_compare_bf16_loadi32(BF16_RB, BF16_NINF_SM);
    }
    constexpr uint32_t len = aten_compare_bf16_row_len<OP>();
    lltt::record<lltt::Exec>(0, len);
    aten_compare_bf16_row<OP>(ox, oy, oo);
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        lltt::replay(0, len);
    }
}

// Number b: every op is "x in [lo, hi]" of the total order (NaN outside every interval) or its complement, the bounds
// derived once on the TRISC (aten_compare_bf16_number_interval); 6 instructions per row.
template <int ITERATIONS>
inline void calculate_aten_compare_bf16_number(
    const uint32_t lo, const uint32_t hi, const uint32_t c_def, const uint32_t c_hit) {
    constexpr uint32_t oo = 0;
    aten_compare_bf16_loadi32(BF16_RB, lo);
    aten_compare_bf16_loadi32(BF16_RA, hi);
    lltt::record<lltt::Exec>(0, 6);
    TT_SFPLOAD(BF16_RX, BF16_LOAD, ADDR_MOD_7, oo);
    TT_SFPSTORE(c_def, BF16_STORE, ADDR_MOD_7, oo);
    TTI_SFPLE(0, BF16_RX, BF16_RB, SFPGTLE_MOD1_SET_CC);  // lo <= x
    TTI_SFPLE(0, BF16_RA, BF16_RX, SFPGTLE_MOD1_SET_CC);  // x <= hi
    TT_SFPSTORE(c_hit, BF16_STORE, ADDR_MOD_6, oo);
    TTI_SFPENCC(0, 0, 0, 0);
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        lltt::replay(0, 6);
    }
}

// ---- 32-bit DEST domains: raw body (see the file header, "Raw LLK for the 32-bit DEST domains") ----
// The float32 / int32 holders and every mixed load kind. Mechanism: the INT32 load leaves the raw
// 32-bit pattern; a float32 pattern IS a sign-magnitude integer, which Blackhole's SFPGT / SFPLE order in
// sign-magnitude total order (IEEE order except -0 < +0 and NaNs beyond +-inf), so — as in the bf16 holder's raw
// body — one SET_CC compare per predicate, two range tests against +-inf for NaN, the +-0 tie fixed by moving one
// operand's +0 to -0 under CC, and a CC-predicated store of the hardware constants. int32 (two's complement) is put
// into the same order by flipping the low 31 bits of BOTH operands where x < 0 (one CC block, 4 instructions), then
// one SET_VD compare. A Python number b is an interval of that order whose bounds the TRISC derives once (6
// instructions per row, no key). Mixed kinds convert to the float32 sign-magnitude pattern directly (no signed key).
constexpr uint32_t W_RX = p_sfpu::LREG0, W_RY = p_sfpu::LREG1, W_RT = p_sfpu::LREG2, W_RU = p_sfpu::LREG3;
constexpr uint32_t W_RA = p_sfpu::LREG4, W_RB = p_sfpu::LREG5;  // tensor: +inf / -inf; number: interval hi / lo
constexpr uint32_t W_RK = p_sfpu::LREG6, W_RM = p_sfpu::LREG7;  // int32: 0x7FFFFFFF; int -> bf16: 0x7FFF / 0xFFFF0000
constexpr uint32_t W_C0 = p_sfpu::LCONST_0, W_C1 = p_sfpu::LCONST_1;
constexpr uint32_t W_LOAD = SFPLOAD_MOD0_FMT_INT32;   // the raw 32-bit DEST word
constexpr uint32_t W_STORE = SFPSTORE_MOD0_FMT_FP32;  // LCONST 1.0f -> 0x3F800000, 0.0f -> 0x00000000
constexpr uint32_t W_PINF = 0x7F800000u, W_NINF = 0xFF800000u;
constexpr uint32_t W_SETCC_LT0 = 0, W_SETCC_NE0 = 2, W_SETCC_EQ0 = 6;
constexpr uint32_t W_IADD_SUB = 6;                     // VD = VC - VD, CC untouched
constexpr uint32_t W_IADD_ADD = 4;                     // VD = VD + VC, CC untouched
constexpr uint32_t W_SHFT_IMM = 1, W_SHFT_IMM_VC = 5;  // VD <<= imm; VD = VC << imm (negative imm: logical >>)

// One SFPU instruction of a row body: counted (C) or issued.
#define W32_I(...)         \
    do {                   \
        if constexpr (C) { \
            ++n;           \
        } else {           \
            __VA_ARGS__;   \
        }                  \
    } while (0)

constexpr bool w32_may_nan(uint32_t k) { return k == KIND_FLOAT32 || k == KIND_BF16_WIDE; }
constexpr bool w32_may_negzero(uint32_t k) { return k == KIND_FLOAT32 || k == KIND_BF16_WIDE; }

// The operand's float32 sign-magnitude pattern (its "order" form) in register R.
template <bool C, uint32_t KIND, uint32_t R>
ALWI uint32_t w32_load_ord(const uint32_t off) {
    uint32_t n = 0;
    W32_I(TT_SFPLOAD(R, W_LOAD, ADDR_MOD_7, off));
    if constexpr (KIND == KIND_BF16_WIDE) {
        W32_I(TTI_SFPSHFT(16, 0, R, W_SHFT_IMM));  // bf16 bits in the word's low half -> float32 pattern
    } else if constexpr (KIND == KIND_INT32_TO_FLOAT32 || KIND == KIND_INT32_TO_BF16) {
        W32_I(TTI_SFPABS(0, R, W_RU, 0));                              // |x| (-2^31: 0x80000000)
        W32_I(TTI_SFPSHFT((-31) & 0xfff, W_RU, W_RT, W_SHFT_IMM_VC));  // 1 only for -2^31
        W32_I(TTI_SFPIADD(0, W_RU, W_RT, W_IADD_SUB));                 // |x| - that: -2^31 -> 2^31 - 1 (same float)
        W32_I(TTI_SFPCAST(W_RT, W_RT, 0));                             // -> float32 magnitude, nearest even
        W32_I(TTI_SFPSETSGN(0, W_RT, R, 0));                           // x's sign, the float magnitude
        if constexpr (KIND == KIND_INT32_TO_BF16) {          // float32 -> bfloat16, nearest even (on the magnitude)
            W32_I(TTI_SFPSHFT(15, R, W_RU, W_SHFT_IMM_VC));  // bit 16 ...
            W32_I(TTI_SFPSHFT((-31) & 0xfff, 0, W_RU, W_SHFT_IMM));  // ... as 0 / 1
            W32_I(TTI_SFPIADD(0, W_RU, R, W_IADD_ADD));
            W32_I(TTI_SFPIADD(0, W_RK, R, W_IADD_ADD));  // + 0x7FFF
            W32_I(TTI_SFPAND(0, W_RM, R, 0));            // & 0xFFFF0000
        }
    }
    return n;
}

// Truth normalisation for the logical ops, in the operand's own holder. Z: the pattern is 0 iff the value is false
// (+-0 / int 0). S: additionally sign-magnitude non-negative, so `S > +0` (SFPGT SET_VD) is the truth mask.
template <bool C, uint32_t KIND, uint32_t R>
ALWI uint32_t w32_truth_z() {
    uint32_t n = 0;
    if constexpr (KIND == KIND_FLOAT32) {
        W32_I(TTI_SFPSHFT(1, 0, R, W_SHFT_IMM));  // drops the sign
    } else if constexpr (KIND == KIND_BF16_WIDE) {
        W32_I(TTI_SFPSHFT(17, 0, R, W_SHFT_IMM));  // the bf16 bits without their sign
    } else {
        static_assert(KIND == KIND_INT32, "logical ops: own-holder kinds");
    }
    return n;
}
template <bool C, uint32_t KIND, uint32_t R>
ALWI uint32_t w32_truth_s(const uint32_t off) {
    uint32_t n = 0;
    W32_I(TT_SFPLOAD(R, W_LOAD, ADDR_MOD_7, off));
    if constexpr (KIND == KIND_FLOAT32) {
        W32_I(TTI_SFPSETSGN(0, R, R, 1));  // |x|
    } else if constexpr (KIND == KIND_BF16_WIDE) {
        W32_I(TTI_SFPSHFT(16, 0, R, W_SHFT_IMM));
        W32_I(TTI_SFPSETSGN(0, R, R, 1));
    } else {
        static_assert(KIND == KIND_INT32, "logical ops: own-holder kinds");
        W32_I(TTI_SFPSHFT((-1) & 0xfff, R, W_RT, W_SHFT_IMM_VC));  // x >> 1 (logical)
        W32_I(TTI_SFPOR(0, W_RT, R, 0));                           // -2^31 keeps a bit below the sign
        W32_I(TTI_SFPSETSGN(0, R, R, 1));
    }
    return n;
}

// One DEST row: x at ox, y at oy (gt / ge: the caller swapped them), the result at oo. Returns the instruction count.
template <bool C, uint32_t OP, uint32_t HOLDER, uint32_t XK, uint32_t YK>
ALWI uint32_t w32_row(const uint32_t ox, const uint32_t oy, const uint32_t oo) {
    uint32_t n = 0;
    constexpr bool lt_like = OP == CMP_LT || OP == CMP_GT;
    constexpr bool le_like = OP == CMP_LE || OP == CMP_GE;
    if constexpr (OP == LOGICAL_AND) {
        W32_I(TT_SFPLOAD(W_RX, W_LOAD, ADDR_MOD_7, ox));
        W32_I(TT_SFPLOAD(W_RY, W_LOAD, ADDR_MOD_7, oy));
        W32_I(TT_SFPSTORE(W_C0, W_STORE, ADDR_MOD_7, oo));
        n += w32_truth_z<C, XK, W_RX>();
        n += w32_truth_z<C, YK, W_RY>();
        W32_I(TTI_SFPSETCC(0, W_RX, 0, W_SETCC_NE0));
        W32_I(TTI_SFPSETCC(0, W_RY, 0, W_SETCC_NE0));
        W32_I(TT_SFPSTORE(W_C1, W_STORE, ADDR_MOD_6, oo));
        W32_I(TTI_SFPENCC(0, 0, 0, 0));
    } else if constexpr (OP == LOGICAL_OR) {
        if constexpr (XK == YK) {  // one normalisation of x | y
            W32_I(TT_SFPLOAD(W_RX, W_LOAD, ADDR_MOD_7, ox));
            W32_I(TT_SFPLOAD(W_RY, W_LOAD, ADDR_MOD_7, oy));
            W32_I(TT_SFPSTORE(W_C0, W_STORE, ADDR_MOD_7, oo));
            W32_I(TTI_SFPOR(0, W_RX, W_RY, 0));
            if constexpr (XK == KIND_FLOAT32) {
                W32_I(TTI_SFPSHFT(1, 0, W_RY, W_SHFT_IMM));
            } else if constexpr (XK == KIND_BF16_WIDE) {
                W32_I(TTI_SFPSHFT(17, 0, W_RY, W_SHFT_IMM));
            }
        } else {
            W32_I(TT_SFPLOAD(W_RX, W_LOAD, ADDR_MOD_7, ox));
            W32_I(TT_SFPLOAD(W_RY, W_LOAD, ADDR_MOD_7, oy));
            W32_I(TT_SFPSTORE(W_C0, W_STORE, ADDR_MOD_7, oo));
            n += w32_truth_z<C, XK, W_RX>();
            n += w32_truth_z<C, YK, W_RY>();
            W32_I(TTI_SFPOR(0, W_RX, W_RY, 0));
        }
        W32_I(TTI_SFPSETCC(0, W_RY, 0, W_SETCC_NE0));
        W32_I(TT_SFPSTORE(W_C1, W_STORE, ADDR_MOD_6, oo));
        W32_I(TTI_SFPENCC(0, 0, 0, 0));
    } else if constexpr (OP == LOGICAL_XOR) {
        if constexpr (XK != KIND_INT32 && YK != KIND_INT32) {  // truth masks by SET_VD, xor, and 1.0
            n += w32_truth_s<C, XK, W_RX>(ox);
            n += w32_truth_s<C, YK, W_RY>(oy);
            W32_I(TTI_SFPGT(0, W_C0, W_RX, SFPGTLE_MOD1_SET_VD));
            W32_I(TTI_SFPGT(0, W_C0, W_RY, SFPGTLE_MOD1_SET_VD));
            W32_I(TTI_SFPXOR(0, W_RY, W_RX, 0));
            W32_I(TTI_SFPAND(0, W_C1, W_RX, 0));
            W32_I(TT_SFPSTORE(W_RX, W_STORE, ADDR_MOD_6, oo));
        } else {  // two CC branches: (x && !y), (!x && y)
            W32_I(TT_SFPLOAD(W_RX, W_LOAD, ADDR_MOD_7, ox));
            W32_I(TT_SFPLOAD(W_RY, W_LOAD, ADDR_MOD_7, oy));
            W32_I(TT_SFPSTORE(W_C0, W_STORE, ADDR_MOD_7, oo));
            n += w32_truth_z<C, XK, W_RX>();
            n += w32_truth_z<C, YK, W_RY>();
            W32_I(TTI_SFPSETCC(0, W_RX, 0, W_SETCC_NE0));
            W32_I(TTI_SFPSETCC(0, W_RY, 0, W_SETCC_EQ0));
            W32_I(TT_SFPSTORE(W_C1, W_STORE, ADDR_MOD_7, oo));
            W32_I(TTI_SFPENCC(0, 0, 0, 0));
            W32_I(TTI_SFPSETCC(0, W_RX, 0, W_SETCC_EQ0));
            W32_I(TTI_SFPSETCC(0, W_RY, 0, W_SETCC_NE0));
            W32_I(TT_SFPSTORE(W_C1, W_STORE, ADDR_MOD_6, oo));
            W32_I(TTI_SFPENCC(0, 0, 0, 0));
        }
    } else if constexpr (HOLDER == HOLDER_INT32) {
        W32_I(TT_SFPLOAD(W_RX, W_LOAD, ADDR_MOD_7, ox));
        W32_I(TT_SFPLOAD(W_RY, W_LOAD, ADDR_MOD_7, oy));
        if constexpr (lt_like || le_like) {
            // two's complement -> sign-magnitude total order: flip the low 31 bits of both where x < 0 (both
            // negative: the order of their magnitudes reverses; signs differ: the sign still decides)
            W32_I(TTI_SFPSETCC(0, W_RX, 0, W_SETCC_LT0));
            W32_I(TTI_SFPXOR(0, W_RK, W_RX, 0));
            W32_I(TTI_SFPXOR(0, W_RK, W_RY, 0));
            W32_I(TTI_SFPENCC(0, 0, 0, 0));
            if constexpr (lt_like) {
                W32_I(TTI_SFPGT(0, W_RX, W_RY, SFPGTLE_MOD1_SET_VD));  // y = (y > x) ? -1 : 0
                W32_I(TTI_SFPAND(0, W_C1, W_RY, 0));
                W32_I(TT_SFPSTORE(W_RY, W_STORE, ADDR_MOD_6, oo));
            } else {
                W32_I(TTI_SFPLE(0, W_RY, W_RX, SFPGTLE_MOD1_SET_VD));  // x = (x <= y) ? -1 : 0
                W32_I(TTI_SFPAND(0, W_C1, W_RX, 0));
                W32_I(TT_SFPSTORE(W_RX, W_STORE, ADDR_MOD_6, oo));
            }
        } else {
            constexpr uint32_t c_def = OP == CMP_EQ ? W_C0 : W_C1;
            constexpr uint32_t c_hit = OP == CMP_EQ ? W_C1 : W_C0;
            W32_I(TT_SFPSTORE(c_def, W_STORE, ADDR_MOD_7, oo));
            W32_I(TTI_SFPXOR(0, W_RX, W_RY, 0));
            W32_I(TTI_SFPSETCC(0, W_RY, 0, W_SETCC_EQ0));
            W32_I(TT_SFPSTORE(c_hit, W_STORE, ADDR_MOD_6, oo));
            W32_I(TTI_SFPENCC(0, 0, 0, 0));
        }
    } else {
        static_assert(HOLDER == HOLDER_FLOAT32, "aten_compare: 32-bit domains only");
        n += w32_load_ord<C, XK, W_RX>(ox);
        n += w32_load_ord<C, YK, W_RY>(oy);
        constexpr bool x_nan = w32_may_nan(XK), y_nan = w32_may_nan(YK);
        if constexpr (lt_like || le_like) {
            W32_I(TT_SFPSTORE(W_C0, W_STORE, ADDR_MOD_7, oo));
            if constexpr (lt_like && w32_may_negzero(XK)) {  // (-0, +0) is not x < y: y's +0 -> -0
                W32_I(TTI_SFPSETCC(0, W_RY, 0, W_SETCC_EQ0));
                W32_I(TTI_SFPSETSGN(1, W_RY, W_RY, 1));
                W32_I(TTI_SFPENCC(0, 0, 0, 0));
            } else if constexpr (le_like && w32_may_negzero(YK)) {  // (+0, -0) is x <= y: x's +0 -> -0
                W32_I(TTI_SFPSETCC(0, W_RX, 0, W_SETCC_EQ0));
                W32_I(TTI_SFPSETSGN(1, W_RX, W_RX, 1));
                W32_I(TTI_SFPENCC(0, 0, 0, 0));
            }
            if constexpr (lt_like) {
                W32_I(TTI_SFPGT(0, W_RX, W_RY, SFPGTLE_MOD1_SET_CC));  // y > x (total order)
            } else {
                W32_I(TTI_SFPLE(0, W_RY, W_RX, SFPGTLE_MOD1_SET_CC));  // x <= y (total order)
            }
            if constexpr (x_nan) {
                W32_I(TTI_SFPLE(0, W_RX, W_RB, SFPGTLE_MOD1_SET_CC));  // -inf <= x
            }
            if constexpr (y_nan) {
                W32_I(TTI_SFPLE(0, W_RA, W_RY, SFPGTLE_MOD1_SET_CC));  // y <= +inf
            }
            W32_I(TT_SFPSTORE(W_C1, W_STORE, ADDR_MOD_6, oo));
            W32_I(TTI_SFPENCC(0, 0, 0, 0));
        } else {
            static_assert(OP == CMP_EQ || OP == CMP_NE, "aten_compare: unknown op");
            constexpr uint32_t c_def = OP == CMP_EQ ? W_C0 : W_C1;
            constexpr uint32_t c_hit = OP == CMP_EQ ? W_C1 : W_C0;
            W32_I(TT_SFPSTORE(c_def, W_STORE, ADDR_MOD_7, oo));
            W32_I(TTI_SFPSETSGN(0, W_RX, W_RT, 1));  // T = |x|
            W32_I(TTI_SFPXOR(0, W_RX, W_RY, 0));     // D = x ^ y
            W32_I(TTI_SFPSETCC(0, W_RT, 0, W_SETCC_EQ0));
            W32_I(TTI_SFPSETSGN(0, W_RY, W_RY, 1));  // x is +-0: D's sign cleared (+0 == -0)
            W32_I(TTI_SFPENCC(0, 0, 0, 0));
            W32_I(TTI_SFPSETCC(0, W_RY, 0, W_SETCC_EQ0));  // D == 0
            if constexpr (x_nan && y_nan) {
                W32_I(TTI_SFPLE(0, W_RA, W_RT, SFPGTLE_MOD1_SET_CC));  // |x| <= +inf: x is no NaN
            }
            W32_I(TT_SFPSTORE(c_hit, W_STORE, ADDR_MOD_6, oo));
            W32_I(TTI_SFPENCC(0, 0, 0, 0));
        }
    }
    return n;
}

// The tensor body's constant registers (+-inf: one FLOATB load each under HOIST, the bf16 -> fp32 widening is exact).
template <uint32_t OP, uint32_t HOLDER, uint32_t A_KIND, uint32_t B_KIND>
ALWI void aten_compare_w32_constants() {
    if constexpr (!is_logical<OP>()) {
        if constexpr (HOLDER == HOLDER_INT32) {
            aten_compare_bf16_loadi32(W_RK, 0x7FFFFFFFu);
        } else {
            TTI_SFPLOADI(W_RA, 0 /* FLOATB */, 0x7F80);
            TTI_SFPLOADI(W_RB, 0 /* FLOATB */, 0xFF80);
            if constexpr (A_KIND == KIND_INT32_TO_BF16 || B_KIND == KIND_INT32_TO_BF16) {
                aten_compare_bf16_loadi32(W_RK, 0x7FFFu);
                aten_compare_bf16_loadi32(W_RM, 0xFFFF0000u);
            }
        }
    }
}

template <uint32_t OP, uint32_t HOLDER, uint32_t A_KIND, uint32_t B_KIND, int ITERATIONS>
inline void calculate_aten_compare_w32(const uint32_t in0, const uint32_t in1, const uint32_t out) {
    constexpr bool swap = swaps_operands<OP>();
    constexpr uint32_t xk = swap ? B_KIND : A_KIND;
    constexpr uint32_t yk = swap ? A_KIND : B_KIND;
    constexpr uint32_t dst_tile_size = 64;
    const uint32_t ox = (swap ? in1 : in0) * dst_tile_size;
    const uint32_t oy = (swap ? in0 : in1) * dst_tile_size;
    const uint32_t oo = out * dst_tile_size;
    const uint32_t len = w32_row<true, OP, HOLDER, xk, yk>(0, 0, 0);  // folds to a constant

    lltt::record<lltt::Exec>(0, len);
    w32_row<false, OP, HOLDER, xk, yk>(ox, oy, oo);
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        lltt::replay(0, len);
    }
}

// Number b: `x in [lo, hi]` of the order (or its complement), bounds derived once on the TRISC; 6 instructions per
// row plus the element kind's conversion.
template <bool C, uint32_t KIND, bool LOGICAL>
ALWI uint32_t w32_number_row(const uint32_t c_def, const uint32_t c_hit) {
    uint32_t n = 0;
    if constexpr (LOGICAL || KIND == KIND_FLOAT32 || KIND == KIND_INT32) {
        W32_I(TT_SFPLOAD(W_RX, W_LOAD, ADDR_MOD_7, 0));
    } else {
        n += w32_load_ord<C, KIND, W_RX>(0);
    }
    W32_I(TT_SFPSTORE(c_def, W_STORE, ADDR_MOD_7, 0));
    W32_I(TTI_SFPLE(0, W_RX, W_RB, SFPGTLE_MOD1_SET_CC));  // lo <= x
    W32_I(TTI_SFPLE(0, W_RA, W_RX, SFPGTLE_MOD1_SET_CC));  // x <= hi
    W32_I(TT_SFPSTORE(c_hit, W_STORE, ADDR_MOD_6, 0));
    W32_I(TTI_SFPENCC(0, 0, 0, 0));
    return n;
}

template <uint32_t KIND, bool LOGICAL, int ITERATIONS>
inline void calculate_aten_compare_w32_number(
    const uint32_t lo, const uint32_t hi, const uint32_t c_def, const uint32_t c_hit) {
    const uint32_t len = w32_number_row<true, KIND, LOGICAL>(0, 0);
    lltt::record<lltt::Exec>(0, len);
    w32_number_row<false, KIND, LOGICAL>(c_def, c_hit);
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        lltt::replay(0, len);
    }
}

#undef W32_I

#ifdef ATEN_CMP_LM
// ==== SFPLOADMACRO-pipelined bf16 bodies (Perf 2, sfpu_loadmacro_compare) ====
// One call per tile (VectorMode::None): the 32 DEST rows run as a software pipeline in which an SFPLOADMACRO load
// also schedules up to one simple-unit op and one store for a later instruction slot, so a row costs one issue slot
// per simple-unit op (the loads and stores ride along): lt / le / gt / ge 7 (was 11), eq / ne 8 (was 12), number 3
// (was 6). Every scheduled op counts issued SFPU instructions (UnitDelayKind = WaitForElapsedInstructions), so the
// schedule is exact in instruction slots; a scheduled op executes in the same cycle as the instruction it is aligned
// with and sees the lane flags as they were before that cycle (as the in-tree int32 max / min macro schedule relies
// on). The CC chain is unchanged: a load (and the default store) sits in a slot where every lane is enabled, the hit
// store in the slot of the row's closing ENCC. A pair "issued load + scheduled CC op in the same slot" is never the
// first instruction of a replay (no issue gap can split it).
//   * 1.0 is stored from LREG0 (store byte bit 7: VD as in the template = LREG0), 0.0 from LREG6, the register of a
//     dummy SFPLOADMACRO of the output row in MOD0_FMT_ZERO (it exists to carry a second store per row and the
//     closing ENCC), or from LReg16 cleared by a scheduled SFPMUL24 (0 * x).
//   * gt / le load their operands into the other DEST slots (compare_segment), so the operand in the output slot D0
//     is always the one loaded in the row's own window: lt / gt = "F < Z", le / ge = "Z <= F".
constexpr uint32_t LM_VB = 0x80, LM_L16 = 0x40, LM_ST = 3, LM_T0 = 4;
constexpr uint32_t lm_seq(uint32_t kind, uint32_t delay, uint32_t flags = 0) { return flags | (delay << 3) | kind; }
constexpr uint32_t LM_MOD0_ZERO = 11;  // SFPLOAD MOD0_FMT_ZERO
constexpr uint32_t LM_ONE = p_sfpu::LREG0, LM_F = p_sfpu::LREG1, LM_A = p_sfpu::LREG2, LM_B = p_sfpu::LREG3;
constexpr uint32_t LM_RA = p_sfpu::LREG4, LM_RB = p_sfpu::LREG5, LM_Z0 = p_sfpu::LREG6;
constexpr uint32_t LM_M0 = 0, LM_M1 = 1, LM_M2 = 2;

template <uint32_t MACRO, uint32_t SIMPLE, uint32_t MAD, uint32_t ROUND, uint32_t STORE>
ALWI void lm_macro() {
    TTI_SFPLOADI(0, SFPLOADI_MOD0_LOWER, (MAD << 8) | SIMPLE);
    TTI_SFPLOADI(0, SFPLOADI_MOD0_UPPER, (STORE << 8) | ROUND);
    TTI_SFPCONFIG(0, 4 + MACRO, 0);
}
template <uint32_t STORE_MOD0>
ALWI void lm_misc() {
    // StoreMod0, UsesLoadMod0ForStore = 0, UnitDelayKind = 0xF (every sub-unit counts issued instructions)
    TTI_SFPCONFIG(0xF00 | STORE_MOD0, 8, 1);
    TTI_SFPNOP;
}
template <uint32_t MACRO, uint32_t VD, uint32_t MOD0, uint32_t AM>
ALWI void lm_load(const uint32_t addr) {
    TT_SFPLOADMACRO((MACRO << 2) | (VD & 3), MOD0, AM, addr | (VD >> 2));
}
// The predecessor of a sign-magnitude pattern in the total order (lo <= x  <=>  x > pred(lo)); bf16 / float bounds
// lie in [-inf, +inf], so it exists.
constexpr uint32_t lm_sm_pred(uint32_t p) { return p == 0 ? 0x80000000u : (p & 0x80000000u) ? p + 1 : p - 1; }

// Load / store formats and the order's constants per DEST width (W: the 32-bit DEST, INT32 loads, FP32 stores).
template <bool W>
constexpr uint32_t lm_load_mod0() {
    return W ? SFPLOAD_MOD0_FMT_INT32 : SFPLOAD_MOD0_FMT_INT16;
}
template <bool W>
constexpr uint32_t lm_store_mod0() {
    return W ? SFPSTORE_MOD0_FMT_FP32 : SFPSTORE_MOD0_FMT_FP16B;
}
template <bool W>
constexpr uint32_t lm_pinf() {
    return W ? 0x7F800000u : BF16_PINF_SM;
}
template <bool W>
constexpr uint32_t lm_ninf() {
    return W ? 0xFF800000u : BF16_NINF_SM;
}

// ---- lt / gt (LTZ: x = F in D0, y = Z in D1; y's +0 -> -0) and le / ge (LEZ: y = F in D0, x = Z in D1) ----
// unit of row i (7 slots; FC / ZC: a bf16-in-32-bit operand's widening, F's after the zero fix, Z's first):
//   u0 M_D(i)  dummy (ZERO) at oo           | ENCC(i-1) [M_D(i-1)], hit(i-1) = 1.0 [M_F(i-1)]
//  [ZC  SHFT   Z(i) <<= 16]
//   uF M_F(i)  F <- D0, RWC += 2            | SETCC(Z(i) == 0) [M_Z(i)]
//      SETSGN  Z(i) +0 -> -0 (under CC)
//      ENCC
//  [FC  SHFT   F <<= 16]
//   uZ M_Z(i+1) Z' <- D1 (alternating reg)  | NaN test on F [M_F(i)], default(i) = 0.0 [M_D(i)]
//      main compare (SET_CC)
//      NaN test on Z (SET_CC)
template <bool FC, bool ZC>
struct LmCmpSlots {
    static constexpr uint32_t uF = 1 + ZC, uZ = uF + 3 + FC, P = uZ + 3;
    static constexpr uint32_t d_nanf = uZ - uF - 1, d_hit = P - uF - 1;  // M_F
    static constexpr uint32_t d_def = uZ - 1, d_encc = P - 1;            // M_D
    static constexpr uint32_t d_setcc = (P - uZ - 1) + uF;               // M_Z
    static_assert(d_hit <= 7 && d_encc <= 7 && d_setcc <= 7, "aten_compare: macro delay > 7");
};

template <bool W, bool LEZ, bool FC, bool ZC, uint32_t PAR, bool LAST>
ALWI void lm_cmp_unit(const uint32_t oF, const uint32_t oZ, const uint32_t oo) {
    constexpr uint32_t Zi = PAR ? LM_B : LM_A, Zn = PAR ? LM_A : LM_B;
    lm_load<LM_M2, LM_Z0, LM_MOD0_ZERO, ADDR_MOD_7>(oo);
    if constexpr (ZC) {
        TTI_SFPSHFT(16, 0, Zi, SFPSHFT_MOD1_IMM);
    }
    lm_load<LM_M0, LM_F, lm_load_mod0<W>(), ADDR_MOD_6>(oF);
    TTI_SFPSETSGN(1, Zi, Zi, 1);
    TTI_SFPENCC(0, 0, 0, 0);
    if constexpr (FC) {
        TTI_SFPSHFT(16, 0, LM_F, SFPSHFT_MOD1_IMM);
    }
    if constexpr (LAST) {
        TTI_SFPNOP;
    } else {
        lm_load<LM_M1, Zn, lm_load_mod0<W>(), ADDR_MOD_7>(oZ);
    }
    if constexpr (LEZ) {
        TTI_SFPLE(0, LM_F, Zi, SFPGTLE_MOD1_SET_CC);   // x <= y  (Z <= F)
        TTI_SFPLE(0, Zi, LM_RB, SFPGTLE_MOD1_SET_CC);  // -inf <= x
    } else {
        TTI_SFPGT(0, LM_F, Zi, SFPGTLE_MOD1_SET_CC);   // y > x  (Z > F)
        TTI_SFPLE(0, LM_RA, Zi, SFPGTLE_MOD1_SET_CC);  // y <= +inf
    }
}

template <bool W, bool LEZ, bool FC, bool ZC>
ALWI void lm_cmp_init() {
    using S = LmCmpSlots<FC, ZC>;
    TTI_SFPSETCC(0, 0, 12, SFPSETCC_MOD1_LREG_EQ0);  // T0: VC (= the macro's VD) == 0
    if constexpr (LEZ) {
        TTI_SFPLE(0, LM_RA, 13, SFPGTLE_MOD1_SET_CC);  // T1: F <= +inf (VB = the macro's VD)
    } else {
        TTI_SFPGT(0, LM_RB, 13, SFPGTLE_MOD1_SET_CC);  // T1: F > pred(-inf), i.e. -inf <= F
    }
    TTI_SFPENCC(0, 0, 14, 0);                                                                      // T2
    lm_macro<LM_M0, lm_seq(LM_T0 + 1, S::d_nanf, LM_VB), 0, 0, lm_seq(LM_ST, S::d_hit, LM_VB)>();  // hit = LREG0
    lm_macro<LM_M1, lm_seq(LM_T0 + 0, S::d_setcc), 0, 0, 0>();
    lm_macro<LM_M2, lm_seq(LM_T0 + 2, S::d_encc), 0, 0, lm_seq(LM_ST, S::d_def)>();  // default = LREG6 (0)
    lm_misc<lm_store_mod0<W>()>();
    TTI_SFPLOADI(LM_ONE, SFPLOADI_MOD0_FLOATB, 0x3F80);
    aten_compare_bf16_loadi32(LM_RA, lm_pinf<W>());
    aten_compare_bf16_loadi32(LM_RB, LEZ ? lm_ninf<W>() : lm_ninf<W>() + 1);
    TTI_SFPENCC(0, 0, 0, 0);
}

template <bool W, bool LEZ, bool FC, bool ZC>
inline void calculate_aten_compare_lm_cmp(const uint32_t in0, const uint32_t in1, const uint32_t out) {
    constexpr uint32_t dst_tile_size = 64;
    constexpr uint32_t P = LmCmpSlots<FC, ZC>::P;
    const uint32_t oF = in0 * dst_tile_size, oZ = in1 * dst_tile_size, oo = out * dst_tile_size;
    lltt::record<lltt::NoExec>(0, 3 * P);
    lm_cmp_unit<W, LEZ, FC, ZC, 0, false>(oF, oZ, oo);
    lm_cmp_unit<W, LEZ, FC, ZC, 1, false>(oF, oZ, oo);
    lm_cmp_unit<W, LEZ, FC, ZC, 1, true>(oF, oZ, oo);
    // prologue (row -1's uZ .. P - 1): Z(0) ahead
    lm_load<LM_M1, LM_A, lm_load_mod0<W>(), ADDR_MOD_7>(oZ);
    TTI_SFPNOP;
    TTI_SFPNOP;
#pragma GCC unroll 0
    for (int r = 0; r < 15; ++r) {
        lltt::replay(0, 2 * P);  // rows 0 .. 29
    }
    lltt::replay(0, P);      // row 30
    lltt::replay(2 * P, P);  // row 31: no next-row loads
    TTI_SFPNOP;              // ENCC(31), hit(31)
    TTI_SFPNOP;              // scheduled stores write DEST ~3 cycles late: keep other DEST clients off this half
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// ---- eq / ne (bf16): D = x ^ y, T = x << 1 (x in D0 = the output slot, fixed reg; y alternating) ----
// unit of row i (8 slots):
//   u0 M_D(i)  dummy (ZERO) at oo, RWC += 2 | ENCC(i-1), hit(i-1) [M_D(i-1)]
//   u1 XOR     D(i) = y ^ x                  | default(i) [M_X(i)]
//   u2 SHFT    T = x << 1 (in place)
//   u3 M_Y(i+1)                              | SETCC(T == 0) [M_Y(i)]
//   u4 SETSGN  D's sign cleared (under CC)
//   u5 ENCC
//   u6 M_X(i+1)                              | LE(T <= |inf| << 1) [M_X(i)]   (M_X(i+1)'s MUL24: L16 = 0 at u7)
//   u7 SETCC   D == 0
template <bool W, bool NE, uint32_t PAR, bool LAST>
ALWI void lm_eq_unit(const uint32_t ox, const uint32_t oy, const uint32_t oo) {
    constexpr uint32_t Yi = PAR ? LM_B : LM_A, Yn = PAR ? LM_A : LM_B;
    lm_load<LM_M2, LM_Z0, LM_MOD0_ZERO, ADDR_MOD_6>(oo);
    TTI_SFPXOR(0, LM_F, Yi, 0);
    if constexpr (W) {
        TTI_SFPSETSGN(0, LM_F, LM_F, SFPSETSGN_MOD1_IMM);  // T = |x| (in place)
    } else {
        TTI_SFPSHFT(1, 0, LM_F, SFPSHFT_MOD1_IMM);  // T = x << 1 (in place)
    }
    if constexpr (LAST) {
        TTI_SFPNOP;
    } else {
        lm_load<LM_M1, Yn, lm_load_mod0<W>(), ADDR_MOD_7>(oy);
    }
    TTI_SFPSETSGN(0, Yi, Yi, SFPSETSGN_MOD1_IMM);
    TTI_SFPENCC(0, 0, 0, 0);
    if constexpr (LAST) {
        TTI_SFPNOP;
    } else {
        lm_load<LM_M0, LM_F, lm_load_mod0<W>(), ADDR_MOD_7>(ox);
    }
    TTI_SFPSETCC(0, Yi, 0, SFPSETCC_MOD1_LREG_EQ0);
}

template <bool W, bool NE>
ALWI void lm_eq_init() {
    TTI_SFPSETCC(0, LM_F, 12, SFPSETCC_MOD1_LREG_EQ0);  // T0: T == 0 (bit 7: VC stays LM_F)
    TTI_SFPLE(0, LM_RA, 13, SFPGTLE_MOD1_SET_CC);       // T1: T <= |+inf| << 1 (VB = the macro's VD)
    TTI_SFPENCC(0, 0, 14, 0);                           // T2
    if constexpr (!NE) {
        TTI_SFPMUL24(p_sfpu::LCONST_0, 0, p_sfpu::LCONST_0, 15, SFPMUL24_MOD1_LOWER);  // T3: L16 = 0 * x = 0
        lm_macro<
            LM_M0,
            lm_seq(LM_T0 + 1, 7, LM_VB),
            lm_seq(LM_T0 + 3, 0, LM_VB | LM_L16),
            0,
            lm_seq(LM_ST, 2, LM_L16)>();  // M_X: LE, L16 = 0, default = 0.0 (L16)
        lm_macro<LM_M2, lm_seq(LM_T0 + 2, 7), 0, 0, lm_seq(LM_ST, 7, LM_VB)>();  // M_D: ENCC, hit = 1.0 (LREG0)
    } else {
        lm_macro<LM_M0, lm_seq(LM_T0 + 1, 7, LM_VB), 0, 0, lm_seq(LM_ST, 2, LM_VB)>();  // default = 1.0 (LREG0)
        lm_macro<LM_M2, lm_seq(LM_T0 + 2, 7), 0, 0, lm_seq(LM_ST, 7)>();                // hit = 0.0 (LREG6)
    }
    lm_macro<LM_M1, lm_seq(LM_T0 + 0, 7, LM_VB), 0, 0, 0>();  // M_Y: SETCC(T == 0)
    lm_misc<lm_store_mod0<W>()>();
    TTI_SFPLOADI(LM_ONE, SFPLOADI_MOD0_FLOATB, 0x3F80);
    aten_compare_bf16_loadi32(LM_RA, W ? 0x7F800000u : BF16_PINF_SM << 1);  // the NaN bound of T
    TTI_SFPENCC(0, 0, 0, 0);
}

template <bool W, bool NE>
inline void calculate_aten_compare_eq_lm(const uint32_t in0, const uint32_t in1, const uint32_t out) {
    constexpr uint32_t dst_tile_size = 64;
    const uint32_t ox = in0 * dst_tile_size, oy = in1 * dst_tile_size, oo = out * dst_tile_size;
    lltt::record<lltt::NoExec>(0, 24);
    lm_eq_unit<W, NE, 0, false>(ox, oy, oo);
    lm_eq_unit<W, NE, 1, false>(ox, oy, oo);
    lm_eq_unit<W, NE, 1, true>(ox, oy, oo);
    // prologue (row -1's u3 .. u7)
    lm_load<LM_M1, LM_A, lm_load_mod0<W>(), ADDR_MOD_7>(oy);
    TTI_SFPNOP;
    TTI_SFPNOP;
    lm_load<LM_M0, LM_F, lm_load_mod0<W>(), ADDR_MOD_7>(ox);
    TTI_SFPNOP;
#pragma GCC unroll 0
    for (int r = 0; r < 15; ++r) {
        lltt::replay(0, 16);
    }
    lltt::replay(0, 8);
    lltt::replay(16, 8);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// ---- number b: x in [lo, hi] (or its complement); x alternating ----
//   u0 M_D(i)  dummy (ZERO) at oo, RWC += 2 | ENCC(i-1), hit(i-1)
//   u1 M_X(i+1)                              | lo <= x(i) [M_X(i)], default(i)
//   u2 LE      x(i) <= hi
template <bool W, uint32_t PAR, bool LAST>
ALWI void lm_num_unit(const uint32_t oo) {
    constexpr uint32_t Xi = PAR ? LM_B : LM_A, Xn = PAR ? LM_A : LM_B;
    lm_load<LM_M2, LM_Z0, LM_MOD0_ZERO, ADDR_MOD_6>(oo);
    if constexpr (LAST) {
        TTI_SFPNOP;
    } else {
        lm_load<LM_M0, Xn, lm_load_mod0<W>(), ADDR_MOD_7>(oo);
    }
    TTI_SFPLE(0, LM_RA, Xi, SFPGTLE_MOD1_SET_CC);
}

// lo <= x is x > pred(lo); the int32 domain's lowest pattern 0xFFFFFFFF has no predecessor: then lo <= x is always
// true, x <= 0x7FFFFFFF.
template <bool W>
ALWI void lm_num_init(const uint32_t lo, const uint32_t hi, const bool complement) {
    const bool lo_is_min = lo == 0xFFFFFFFFu;
    if (lo_is_min) {
        TTI_SFPLE(0, LM_RB, 12, SFPGTLE_MOD1_SET_CC);  // T0: x <= 0x7FFFFFFF (always)
    } else {
        TTI_SFPGT(0, LM_RB, 12, SFPGTLE_MOD1_SET_CC);  // T0: x > pred(lo) (VB = the macro's VD)
    }
    TTI_SFPENCC(0, 0, 13, 0);  // T1
    if (complement) {          // default 1.0 (M_X, LREG0), hit 0.0 (M_D, LREG6)
        lm_macro<LM_M0, lm_seq(LM_T0 + 0, 2, LM_VB), 0, 0, lm_seq(LM_ST, 2, LM_VB)>();
        lm_macro<LM_M2, lm_seq(LM_T0 + 1, 2), 0, 0, lm_seq(LM_ST, 2)>();
    } else {  // default 0.0 (M_D), hit 1.0 (M_X)
        lm_macro<LM_M0, lm_seq(LM_T0 + 0, 2, LM_VB), 0, 0, lm_seq(LM_ST, 4, LM_VB)>();
        lm_macro<LM_M2, lm_seq(LM_T0 + 1, 2), 0, 0, lm_seq(LM_ST, 0)>();
    }
    lm_misc<lm_store_mod0<W>()>();
    TTI_SFPLOADI(LM_ONE, SFPLOADI_MOD0_FLOATB, 0x3F80);
    aten_compare_bf16_loadi32(LM_RA, hi);
    aten_compare_bf16_loadi32(LM_RB, lo_is_min ? 0x7FFFFFFFu : lm_sm_pred(lo));
    TTI_SFPENCC(0, 0, 0, 0);
}

template <bool W>
inline void calculate_aten_compare_number_lm() {
    constexpr uint32_t oo = 0;
    lltt::record<lltt::NoExec>(0, 9);
    lm_num_unit<W, 0, false>(oo);
    lm_num_unit<W, 1, false>(oo);
    lm_num_unit<W, 1, true>(oo);
    lm_load<LM_M0, LM_A, lm_load_mod0<W>(), ADDR_MOD_7>(oo);  // prologue (row -1's u1, u2)
    TTI_SFPNOP;
#pragma GCC unroll 0
    for (int r = 0; r < 15; ++r) {
        lltt::replay(0, 6);
    }
    lltt::replay(0, 3);
    lltt::replay(6, 3);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// ---- int32 lt / le / gt / ge: R (the result operand, D0) and O (D1); flip the low 31 bits of both where O < 0, one
// SET_VD compare into R, R &= 1.0, store R (unpredicated). lt / gt: R = y, R > O; le / ge: R = x, R <= O.
// unit of row i (6 slots, starts after the row's load so no issued-load + scheduled-CC pair opens a replay):
//   p1 XOR  O ^= 0x7FFFFFFF (under O < 0)
//   p2 XOR  R ^= 0x7FFFFFFF (under O < 0)
//   p3 ENCC
//   p4 CMP  R = (R > O) / (R <= O) ? -1 : 0  (SET_VD)
//   p5 M_O(i+1)                    | R &= 1.0 [M_R(i)]
//   p0' M_R(i+1), RWC += 2         | SETCC(O(i+1) < 0) [M_O(i+1)], store(i) = R [M_R(i)]
constexpr uint32_t LM_R = p_sfpu::LREG1, LM_O = p_sfpu::LREG2, LM_K = p_sfpu::LREG7;
template <bool LE, bool LAST>
ALWI void lm_int_unit(const uint32_t oR, const uint32_t oO) {
    TTI_SFPXOR(0, LM_K, LM_O, 0);
    TTI_SFPXOR(0, LM_K, LM_R, 0);
    TTI_SFPENCC(0, 0, 0, 0);
    if constexpr (LE) {
        TTI_SFPLE(0, LM_O, LM_R, SFPGTLE_MOD1_SET_VD);
    } else {
        TTI_SFPGT(0, LM_O, LM_R, SFPGTLE_MOD1_SET_VD);
    }
    if constexpr (LAST) {
        TTI_SFPNOP;
        TTI_SFPNOP;
    } else {
        lm_load<LM_M1, LM_O, SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7>(oO);
        lm_load<LM_M0, LM_R, SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_6>(oR);
    }
}

ALWI void lm_int_init() {
    TTI_SFPSETCC(0, 0, 12, SFPSETCC_MOD1_LREG_LT0);                          // T0: VC (= the macro's VD) < 0
    TTI_SFPAND(0, p_sfpu::LCONST_1, 13, 0);                                  // T1: VD &= 1.0 (VB = the macro's VD)
    lm_macro<LM_M0, lm_seq(LM_T0 + 1, 4, LM_VB), 0, 0, lm_seq(LM_ST, 5)>();  // M_R: AND, store R
    lm_macro<LM_M1, lm_seq(LM_T0 + 0, 0), 0, 0, 0>();                        // M_O: SETCC(O < 0)
    lm_misc<SFPSTORE_MOD0_FMT_FP32>();
    aten_compare_bf16_loadi32(LM_K, 0x7FFFFFFFu);
    TTI_SFPENCC(0, 0, 0, 0);
}

template <bool LE>
inline void calculate_aten_compare_int_lm(const uint32_t in0, const uint32_t in1, const uint32_t /*out*/) {
    constexpr uint32_t dst_tile_size = 64;
    const uint32_t oR = in0 * dst_tile_size, oO = in1 * dst_tile_size;
    lltt::record<lltt::NoExec>(0, 14);
    lm_load<LM_M1, LM_O, SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7>(oO);  // prologue: O(0), R(0)
    lm_load<LM_M0, LM_R, SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_6>(oR);
    lm_int_unit<LE, false>(oR, oO);
    lm_int_unit<LE, true>(oR, oO);
    lltt::replay(0, 2);
#pragma GCC unroll 0
    for (int r = 0; r < 31; ++r) {
        lltt::replay(2, 6);  // rows 0 .. 30
    }
    lltt::replay(8, 6);  // row 31
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// ---- eq / ne of an int32 operand rounded to float32 (X, D0) and a float32 operand (Y, D1) ----
// x's conversion as in w32_load_ord; T, the converted magnitude, doubles as the "x is +-0" key (no NaN: x never is).
// unit of row i (12 slots):
//   0 ABS U = |X|                  | default(i) [M_X(i)]
//   1 SHFT T = U >> 31
//   2 IADD T = U - T
//   3 CAST T
//   4 SETSGN X = {X.sign, T}
//   5 XOR X ^= Y (D)
//   6 M_Y(i+1)                     | SETCC(T == 0) [M_X(i)]
//   7 SETSGN D's sign cleared (under CC)
//   8 ENCC
//   9 M_D(i), RWC += 2
//  10 M_X(i+1)                     | SETCC(D == 0) [M_D(i)]
//  11 NOP (last row: ENCC)         | ENCC [M_Y(i+1)], hit(i) [M_D(i)]
constexpr uint32_t LM_IX = p_sfpu::LREG1, LM_IY = p_sfpu::LREG2, LM_IU = p_sfpu::LREG3, LM_IT = p_sfpu::LREG5;
template <bool LAST>
ALWI void lm_i2f_eq_unit(const uint32_t ox, const uint32_t oy, const uint32_t oo) {
    TTI_SFPABS(0, LM_IX, LM_IU, 0);
    TTI_SFPSHFT((-31) & 0xfff, LM_IU, LM_IT, W_SHFT_IMM_VC);
    TTI_SFPIADD(0, LM_IU, LM_IT, W_IADD_SUB);
    TTI_SFPCAST(LM_IT, LM_IT, 0);
    TTI_SFPSETSGN(0, LM_IT, LM_IX, 0);
    TTI_SFPXOR(0, LM_IY, LM_IX, 0);
    if constexpr (LAST) {
        TTI_SFPNOP;
    } else {
        lm_load<LM_M1, LM_IY, SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7>(oy + 2);
    }
    TTI_SFPSETSGN(0, LM_IX, LM_IX, 1);
    TTI_SFPENCC(0, 0, 0, 0);
    lm_load<LM_M2, LM_Z0, LM_MOD0_ZERO, ADDR_MOD_6>(oo);
    if constexpr (LAST) {
        TTI_SFPNOP;
        TTI_SFPENCC(0, 0, 0, 0);
    } else {
        lm_load<LM_M0, LM_IX, SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7>(ox);
        TTI_SFPNOP;
    }
}

template <bool NE>
ALWI void lm_i2f_eq_init() {
    TTI_SFPSETCC(0, LM_IT, 12, SFPSETCC_MOD1_LREG_EQ0);  // T0: T == 0 (bit 7: VC stays)
    TTI_SFPSETCC(0, LM_IX, 13, SFPSETCC_MOD1_LREG_EQ0);  // T1: D == 0
    TTI_SFPENCC(0, 0, 14, 0);                            // T2
    if constexpr (!NE) {
        TTI_SFPMUL24(p_sfpu::LCONST_0, 0, p_sfpu::LCONST_0, 15, SFPMUL24_MOD1_LOWER);  // T3: L16 = 0
        lm_macro<
            LM_M0,
            lm_seq(LM_T0 + 0, 7, LM_VB),
            lm_seq(LM_T0 + 3, 0, LM_VB | LM_L16),
            0,
            lm_seq(LM_ST, 1, LM_L16)>();                                                // default 0.0
        lm_macro<LM_M2, lm_seq(LM_T0 + 1, 0, LM_VB), 0, 0, lm_seq(LM_ST, 1, LM_VB)>();  // hit 1.0
    } else {
        lm_macro<LM_M0, lm_seq(LM_T0 + 0, 7, LM_VB), 0, 0, lm_seq(LM_ST, 1, LM_VB)>();  // default 1.0
        lm_macro<LM_M2, lm_seq(LM_T0 + 1, 0, LM_VB), 0, 0, lm_seq(LM_ST, 1)>();         // hit 0.0
    }
    lm_macro<LM_M1, lm_seq(LM_T0 + 2, 4), 0, 0, 0>();  // M_Y: the previous row's closing ENCC
    lm_misc<SFPSTORE_MOD0_FMT_FP32>();
    TTI_SFPLOADI(LM_ONE, SFPLOADI_MOD0_FLOATB, 0x3F80);
    TTI_SFPENCC(0, 0, 0, 0);
}

template <bool NE>
inline void calculate_aten_compare_i2f_eq_lm(const uint32_t in0, const uint32_t in1, const uint32_t out) {
    constexpr uint32_t dst_tile_size = 64;
    const uint32_t ox = in0 * dst_tile_size, oy = in1 * dst_tile_size, oo = out * dst_tile_size;
    lltt::record<lltt::NoExec>(0, 24);
    lm_i2f_eq_unit<false>(ox, oy, oo);
    lm_i2f_eq_unit<true>(ox, oy, oo);
    // prologue (row -1's slots 6 .. 11): Y(0), X(0); M_Y(0)'s ENCC lands on the last NOP (CC already clear)
    lm_load<LM_M1, LM_IY, SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7>(oy);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    lm_load<LM_M0, LM_IX, SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7>(ox);
    TTI_SFPNOP;
#pragma GCC unroll 0
    for (int r = 0; r < 31; ++r) {
        lltt::replay(0, 12);
    }
    lltt::replay(12, 12);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}
#endif  // ATEN_CMP_LM

}  // namespace ckernel::sfpu

template <uint32_t OP>
ALWI void aten_compare_bf16_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_aten_compare_bf16,
        (OP, 8 /* ITERATIONS */),
        idst0,
        idst1,
        odst,
        VectorMode::RC);
}

#ifdef ATEN_CMP_LM
template <uint32_t OP, uint32_t HOLDER, uint32_t A_KIND, uint32_t B_KIND>
ALWI void aten_compare_lm_init() {
    constexpr uint32_t body = lm_body<OP, HOLDER, A_KIND, B_KIND>();
    constexpr bool swap = lm_swap<OP, HOLDER, A_KIND, B_KIND>();
    constexpr uint32_t K0 = swap ? B_KIND : A_KIND, K1 = swap ? A_KIND : B_KIND;  // the kinds in D0 / D1
    constexpr bool lez = OP == CMP_LE || OP == CMP_GE;
    if constexpr (body == LM_BF16_CMP) {
        ckernel::sfpu::lm_cmp_init<false, lez, false, false>();
    } else if constexpr (body == LM_BF16_EQ) {
        ckernel::sfpu::lm_eq_init<false, OP == CMP_NE>();
    } else if constexpr (body == LM_W32_EQ) {
        ckernel::sfpu::lm_eq_init<true, OP == CMP_NE>();
    } else if constexpr (body == LM_W32_CMP) {
        ckernel::sfpu::lm_cmp_init<true, lez, K0 == KIND_BF16_WIDE, K1 == KIND_BF16_WIDE>();
    } else if constexpr (body == LM_W32_INT) {
        ckernel::sfpu::lm_int_init();
    } else if constexpr (body == LM_W32_I2F_EQ) {
        ckernel::sfpu::lm_i2f_eq_init<OP == CMP_NE>();
    }
}

template <uint32_t OP, uint32_t HOLDER, uint32_t A_KIND, uint32_t B_KIND>
ALWI void aten_compare_lm_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    constexpr uint32_t body = lm_body<OP, HOLDER, A_KIND, B_KIND>();
    constexpr bool swap = lm_swap<OP, HOLDER, A_KIND, B_KIND>();
    constexpr uint32_t K0 = swap ? B_KIND : A_KIND, K1 = swap ? A_KIND : B_KIND;
    constexpr bool lez = OP == CMP_LE || OP == CMP_GE;
    constexpr bool fc = K0 == KIND_BF16_WIDE, zc = K1 == KIND_BF16_WIDE;
    if constexpr (body == LM_BF16_CMP) {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_aten_compare_lm_cmp,
            (false, lez, false, false),
            idst0,
            idst1,
            odst,
            VectorMode::None);
    } else if constexpr (body == LM_BF16_EQ) {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_aten_compare_eq_lm,
            (false, OP == CMP_NE),
            idst0,
            idst1,
            odst,
            VectorMode::None);
    } else if constexpr (body == LM_W32_EQ) {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_aten_compare_eq_lm,
            (true, OP == CMP_NE),
            idst0,
            idst1,
            odst,
            VectorMode::None);
    } else if constexpr (body == LM_W32_CMP) {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_aten_compare_lm_cmp,
            (true, lez, fc, zc),
            idst0,
            idst1,
            odst,
            VectorMode::None);
    } else if constexpr (body == LM_W32_INT) {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_aten_compare_int_lm, (lez), idst0, idst1, odst, VectorMode::None);
    } else if constexpr (body == LM_W32_I2F_EQ) {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_aten_compare_i2f_eq_lm,
            (OP == CMP_NE),
            idst0,
            idst1,
            odst,
            VectorMode::None);
    }
}

template <bool W>
ALWI void aten_compare_number_lm_tile(uint32_t idst) {
    SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_aten_compare_number_lm, (W), idst, VectorMode::None);
}
#endif

ALWI void aten_compare_bf16_number_tile(uint32_t idst, uint32_t lo, uint32_t hi, uint32_t c_def, uint32_t c_hit) {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_aten_compare_bf16_number,
        (8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        lo,
        hi,
        c_def,
        c_hit);
}

template <uint32_t HOLDER>
ALWI void aten_compare_constant_tile(uint32_t idst, uint32_t value) {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_aten_compare_constant,
        (HOLDER, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        value);
}

template <uint32_t OP, uint32_t HOLDER, uint32_t A_KIND, uint32_t B_KIND>
ALWI void aten_compare_w32_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_aten_compare_w32,
        (OP, HOLDER, A_KIND, B_KIND, 8 /* ITERATIONS */),
        idst0,
        idst1,
        odst,
        VectorMode::RC);
}

template <uint32_t KIND, bool LOGICAL>
ALWI void aten_compare_w32_number_tile(uint32_t idst, uint32_t lo, uint32_t hi, uint32_t c_def, uint32_t c_hit) {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_aten_compare_w32_number,
        (KIND, LOGICAL, 8 /* ITERATIONS */),
        idst,
        VectorMode::RC,
        lo,
        hi,
        c_def,
        c_hit);
}
#endif  // TRISC_MATH

// ---- 32-bit DEST domains: number b as an interval of the 32-bit order (TRISC side) ----
// Float domain (float32 holder, kinds FLOAT32 / INT32_TO_FLOAT32): ranks of the sign-magnitude total order (+m -> m,
// -m -> -m - 1), the bounds clipped to [-inf, +inf] (NaN outside every interval). int32 domain: the raw two's
// complement pattern read in that order — non-negatives ascend, negatives descend from -1 (0xFFFFFFFF, lowest) to
// -2^31 (0x80000000 = -0, highest) — so an int interval [lo, hi] is one SM interval, or the complement of one, for
// every set an op produces (lo = INT_MIN or hi = INT_MAX or lo == hi).
struct W32Interval {
    uint32_t lo = 1, hi = 0;  // SM32 patterns of the bounds (lo > hi: empty)
    bool complement = false;
};
constexpr uint32_t w32_rank_to_sm(int64_t r) { return r >= 0 ? uint32_t(r) : (0x80000000u | uint32_t(-r - 1)); }
constexpr W32Interval w32_f_interval(int64_t lo, int64_t hi, bool complement) {
    constexpr int64_t RANK_NINF = -0x7F800001LL, RANK_PINF = 0x7F800000LL;
    lo = lo < RANK_NINF ? RANK_NINF : lo;
    hi = hi > RANK_PINF ? RANK_PINF : hi;
    if (lo > hi) {
        return W32Interval{1, 0, complement};
    }
    return W32Interval{w32_rank_to_sm(lo), w32_rank_to_sm(hi), complement};
}
constexpr int64_t w32_maxrank(int64_t k) { return k >= 0 ? k : k - 1; }  // greatest rank whose key <= k
constexpr int64_t w32_minrank(int64_t k) { return k > 0 ? k : k - 1; }   // least rank whose key >= k
constexpr uint32_t w32_bits(int64_t v) { return uint32_t(int32_t(v)); }
constexpr W32Interval w32_i_interval(int64_t lo, int64_t hi, bool complement) {
    constexpr int64_t IMIN = -2147483648LL, IMAX = 2147483647LL;
    lo = lo < IMIN ? IMIN : lo;
    hi = hi > IMAX ? IMAX : hi;
    if (lo > hi) {
        return W32Interval{1, 0, complement};
    }
    if (lo >= 0) {
        return W32Interval{w32_bits(lo), w32_bits(hi), complement};
    }
    if (hi < 0) {
        return W32Interval{w32_bits(hi), w32_bits(lo), complement};
    }
    if (lo == IMIN) {
        return W32Interval{0xFFFFFFFFu, w32_bits(hi), complement};
    }
    // hi == IMAX (every op's set): the complement of [INT_MIN, lo - 1]
    return W32Interval{w32_bits(lo - 1), 0x80000000u, !complement};
}
template <uint32_t OP, uint32_t HOLDER, uint32_t KIND>
constexpr W32Interval w32_number_interval(int32_t key) {
    if constexpr (is_logical<OP>()) {
        // the element's zero set in its own holder: float {-0, +0}; int32 {0} (-2^31 reads as -0: true)
        const W32Interval zero = KIND == KIND_INT32 ? W32Interval{0, 0, false} : W32Interval{0x80000000u, 0, false};
        const W32Interval nonzero{zero.lo, zero.hi, true};
        const bool truth = key != 0;
        switch (OP) {
            case LOGICAL_AND: return truth ? nonzero : W32Interval{1, 0, false};
            case LOGICAL_OR: return truth ? W32Interval{1, 0, true} : nonzero;
            default: return truth ? zero : nonzero;  // logical_xor
        }
    } else if constexpr (HOLDER == HOLDER_INT32) {
        constexpr int64_t IMIN = -2147483648LL, IMAX = 2147483647LL;
        const int64_t n = key;
        switch (OP) {
            case CMP_LT: return w32_i_interval(IMIN, n - 1, false);
            case CMP_LE: return w32_i_interval(IMIN, n, false);
            case CMP_GT: return w32_i_interval(n + 1, IMAX, false);
            case CMP_GE: return w32_i_interval(n, IMAX, false);
            case CMP_EQ: return w32_i_interval(n, n, false);
            default: return w32_i_interval(n, n, true);  // ne
        }
    } else {
        constexpr int64_t ALL_LO = -(1LL << 40), ALL_HI = 1LL << 40;  // clipped to [-inf, +inf]
        const int64_t kn = key;
        const bool nan = kn > 0x7F800000LL || kn < -0x7F800000LL;
        switch (OP) {
            case CMP_LT: return nan ? w32_f_interval(1, 0, false) : w32_f_interval(ALL_LO, w32_maxrank(kn - 1), false);
            case CMP_LE: return nan ? w32_f_interval(1, 0, false) : w32_f_interval(ALL_LO, w32_maxrank(kn), false);
            case CMP_GT: return nan ? w32_f_interval(1, 0, false) : w32_f_interval(w32_minrank(kn + 1), ALL_HI, false);
            case CMP_GE: return nan ? w32_f_interval(1, 0, false) : w32_f_interval(w32_minrank(kn), ALL_HI, false);
            case CMP_EQ:
                return nan ? w32_f_interval(1, 0, false) : w32_f_interval(w32_minrank(kn), w32_maxrank(kn), false);
            default: return nan ? w32_f_interval(1, 0, true) : w32_f_interval(w32_minrank(kn), w32_maxrank(kn), true);
        }
    }
}

// Number b, bf16 holder: the set of x with `x OP n` true is an interval of the sign-magnitude total order (rank: +m ->
// m, -m -> -m - 1, so -0 is rank -1 and +0 rank 0), clipped to [-inf, +inf] (a NaN x lies outside), or the complement
// of one (ne; the logical ops' truth). n's key kn merges +-0 (aten_compare_scalar_key). Derived once on the TRISC.
struct Bf16Interval {
    uint32_t lo = 1, hi = 0;  // SM32 patterns of the bounds (lo > hi: empty)
    bool complement = false;
};
constexpr uint32_t bf16_rank_to_sm(int32_t r) { return r >= 0 ? uint32_t(r) : (0x80000000u | uint32_t(-r - 1)); }
constexpr int32_t bf16_maxrank(int32_t k) { return k >= 0 ? k : k - 1; }  // greatest rank whose key <= k
constexpr int32_t bf16_minrank(int32_t k) { return k > 0 ? k : k - 1; }   // least rank whose key >= k
constexpr Bf16Interval bf16_interval(int32_t lo, int32_t hi, bool complement) {
    constexpr int32_t RANK_NINF = -0x7F81, RANK_PINF = 0x7F80;
    lo = lo < RANK_NINF ? RANK_NINF : lo;
    hi = hi > RANK_PINF ? RANK_PINF : hi;
    if (lo > hi) {
        lo = 1;
        hi = 0;
    }
    return Bf16Interval{bf16_rank_to_sm(lo), bf16_rank_to_sm(hi), complement};
}
template <uint32_t OP>
constexpr Bf16Interval bf16_number_interval(int32_t kn) {
    constexpr int32_t ALL_LO = -0x8000, ALL_HI = 0x8000;  // clipped to [-inf, +inf]
    const bool nan = kn > 0x7F80 || kn < -0x7F80;
    const bool truth = kn != 0;
    switch (OP) {
        case CMP_LT: return nan ? bf16_interval(1, 0, false) : bf16_interval(ALL_LO, bf16_maxrank(kn - 1), false);
        case CMP_LE: return nan ? bf16_interval(1, 0, false) : bf16_interval(ALL_LO, bf16_maxrank(kn), false);
        case CMP_GT: return nan ? bf16_interval(1, 0, false) : bf16_interval(bf16_minrank(kn + 1), ALL_HI, false);
        case CMP_GE: return nan ? bf16_interval(1, 0, false) : bf16_interval(bf16_minrank(kn), ALL_HI, false);
        case CMP_EQ: return nan ? bf16_interval(1, 0, false) : bf16_interval(bf16_minrank(kn), bf16_maxrank(kn), false);
        case CMP_NE: return nan ? bf16_interval(1, 0, true) : bf16_interval(bf16_minrank(kn), bf16_maxrank(kn), true);
        case LOGICAL_AND: return truth ? bf16_interval(-1, 0, true) : bf16_interval(1, 0, false);
        case LOGICAL_OR: return truth ? bf16_interval(1, 0, true) : bf16_interval(-1, 0, true);
        default: return truth ? bf16_interval(-1, 0, false) : bf16_interval(-1, 0, true);  // logical_xor
    }
}

// The chain element: DEST D0 (a) and D1 (b) in, the 1.0 / 0.0 result in place over D0.
template <
    uint32_t OpCode,
    uint32_t Holder,
    uint32_t AKind,
    uint32_t BKind,
    ckl::Dst In0 = ckl::Dst::D0,
    ckl::Dst In1 = ckl::Dst::D1,
    ckl::Dst Out = ckl::Dst::D0>
struct CompareBits : ckl::BinaryOp<CompareBits<OpCode, Holder, AKind, BKind, In0, In1, Out>, In0, In1, Out> {
    // the bf16 holder's raw body (every operand bf16: both kinds KIND_BF16_SM16)
    static constexpr bool raw_bf16 = Holder == HOLDER_BF16_AS_UINT16;
    static_assert(!raw_bf16 || (AKind == KIND_BF16_SM16 && BKind == KIND_BF16_SM16), "bf16 holder: both bf16");
#ifdef ATEN_CMP_LM
    static constexpr bool lm = lm_body<OpCode, Holder, AKind, BKind>() != LM_NONE;
#else
    static constexpr bool lm = false;
#endif
    static ALWI void init() {
        MATH((SFPU_BINARY_INIT(lt)));  // ADDR_MOD_6 = dest += 2: the raw body's last store per row
#ifdef ATEN_CMP_LM
        if constexpr (lm) {
            MATH((aten_compare_lm_init<OpCode, Holder, AKind, BKind>()));
            return;
        }
#endif
        if constexpr (!raw_bf16) {
            // the 32-bit body's constant registers (LREG4-7), once per chain call: no other SFPU code runs in it
            MATH((ckernel::sfpu::aten_compare_w32_constants<OpCode, Holder, AKind, BKind>()));
        }
    }
    static ALWI void exec_impl([[maybe_unused]] uint32_t slot_offset) {
#ifndef ATEN_COMPARE_ABLATE_SFPU  // perf-ablation hook (off by default): drop the element, keep copies / pack / sync
        if constexpr (lm) {
#ifdef ATEN_CMP_LM
            MATH((aten_compare_lm_tile<OpCode, Holder, AKind, BKind>(
                ckl::to_u32(In0) + slot_offset, ckl::to_u32(In1) + slot_offset, ckl::to_u32(Out) + slot_offset)));
#endif
        } else if constexpr (raw_bf16) {
            MATH((aten_compare_bf16_tile<OpCode>(
                ckl::to_u32(In0) + slot_offset, ckl::to_u32(In1) + slot_offset, ckl::to_u32(Out) + slot_offset)));
        } else {
            MATH((aten_compare_w32_tile<OpCode, Holder, AKind, BKind>(
                ckl::to_u32(In0) + slot_offset, ckl::to_u32(In1) + slot_offset, ckl::to_u32(Out) + slot_offset)));
        }
#endif
    }
};

// The number chain element: DEST D0 (a, of load kind Kind) in, the 1.0 / 0.0 result in place. Runtime state (the
// number's key and the interval form of `x OP n`, derived once here on the TRISC, and its class), so it overrides exec
// and init instead of static ones.
// A logical op reads the number's truth: its key (nonzero iff the converted number is), or -1 for an int past int32's
// range (nonzero by definition) — always through the element, never the constant.
template <uint32_t OpCode, uint32_t Holder, uint32_t Kind, ckl::Dst Slot = ckl::Dst::D0>
struct CompareNumber : ckl::UnaryOp<CompareNumber<OpCode, Holder, Kind, Slot>, Slot> {
    // the bf16 holder's raw body; its number is always in range (a bf16 holder compares in bfloat16: promote())
    static constexpr bool raw_bf16 = Holder == HOLDER_BF16_AS_UINT16;
    static_assert(!raw_bf16 || Kind == KIND_BF16_SM16, "bf16 holder: a bf16 operand");
    int32_t number_key;
    uint32_t number_class;
    uint32_t constant;      // the result for every element when the number is past int32's range
    Bf16Interval interval;  // raw_bf16: the interval form of `x OP n`
    W32Interval w32;        // 32-bit domains: the interval form of `x OP n` in the 32-bit order

    CompareNumber(uint32_t bits, uint32_t cls) :
        number_key(is_logical<OpCode>() && cls != NUMBER_IN_RANGE ? -1 : aten_compare_scalar_key<Holder>(bits)),
        number_class(is_logical<OpCode>() ? NUMBER_IN_RANGE : cls),
        // above_all: x < n for every x; below_all: x > n
        constant(
            cls == NUMBER_ABOVE_ALL ? (OpCode == CMP_LT || OpCode == CMP_LE || OpCode == CMP_NE)
                                    : (OpCode == CMP_GT || OpCode == CMP_GE || OpCode == CMP_NE)),
        interval(raw_bf16 ? bf16_number_interval<OpCode>(number_key) : Bf16Interval{}),
        w32(raw_bf16 ? W32Interval{} : w32_number_interval<OpCode, Holder, Kind>(number_key)) {}

    ALWI void init() const {
        MATH((SFPU_UNARY_INIT(unary_max)));  // ADDR_MOD_6 = dest += 2: the raw body's last store per row
#ifdef ATEN_CMP_LM
        if constexpr (raw_bf16) {
            MATH((ckernel::sfpu::lm_num_init<false>(interval.lo, interval.hi, interval.complement)));
            return;
        } else if constexpr (lm_number<Holder, Kind>()) {
            MATH((ckernel::sfpu::lm_num_init<true>(w32.lo, w32.hi, w32.complement)));
            return;
        }
#endif
        if constexpr (!raw_bf16) {
            // the 32-bit body's interval bounds (LREG5 / LREG4), once per chain call
            MATH((ckernel::sfpu::aten_compare_bf16_loadi32(ckernel::sfpu::W_RB, w32.lo)));
            MATH((ckernel::sfpu::aten_compare_bf16_loadi32(ckernel::sfpu::W_RA, w32.hi)));
        }
    }
    ALWI void exec(uint32_t /*i*/, [[maybe_unused]] uint32_t slot_offset) const {
#ifndef ATEN_COMPARE_ABLATE_SFPU
        if constexpr (raw_bf16) {
#ifdef ATEN_CMP_LM
            MATH((aten_compare_number_lm_tile<false>(ckl::to_u32(Slot) + slot_offset)));
            return;
#endif
            MATH((aten_compare_bf16_number_tile(
                ckl::to_u32(Slot) + slot_offset,
                interval.lo,
                interval.hi,
                interval.complement ? p_sfpu::LCONST_1 : p_sfpu::LCONST_0,
                interval.complement ? p_sfpu::LCONST_0 : p_sfpu::LCONST_1)));
        } else if (number_class == NUMBER_IN_RANGE) {
#ifdef ATEN_CMP_LM
            if constexpr (lm_number<Holder, Kind>()) {
                MATH((aten_compare_number_lm_tile<true>(ckl::to_u32(Slot) + slot_offset)));
                return;
            }
#endif
            MATH((aten_compare_w32_number_tile<Kind, is_logical<OpCode>()>(
                ckl::to_u32(Slot) + slot_offset,
                w32.lo,
                w32.hi,
                w32.complement ? p_sfpu::LCONST_1 : p_sfpu::LCONST_0,
                w32.complement ? p_sfpu::LCONST_0 : p_sfpu::LCONST_1)));
        } else {
            MATH((aten_compare_constant_tile<Holder>(ckl::to_u32(Slot) + slot_offset, constant)));
        }
#endif
    }
};

// ---- The output's tile padding: zeroed by the PACKER's edge mask (Perf 2, writer_zero_pad) ----
// Raw LLK (documented helper bypass — do not move the padding back to the writer): every element of an edge output
// tile outside rows [0, valid_rows) x cols [0, valid_cols) is packed as 0 while the tile is packed, so the writer does
// no padding work at all. No compute API / kernel_lib element exposes the packer edge mask except the reduce helpers'
// llk_pack_reduce_mask_config, which applies one fixed row / col / scalar pattern to every face and takes no runtime
// valid rows / cols (it cannot express a partial-rows x partial-cols corner), and the configuration must come after
// the chain's own pack reconfig. Mechanism (Blackhole ISA, Packers/EdgeMasking): each DEST row the packer reads gets a
// 16-bit datum mask PCK_EDGE_OFFSET_SEC[c].mask, c = TILE_ROW_SET_MAPPING[b].row_set_mapping[Y]; with
// PCK_EDGE_TILE_FACE_SET_SELECT_enable, b = TILE_FACE_SET_MAPPING[0].face_set_mapping[Z]. With
// pack_reads_per_xy_plane = 16, Y is the row inside the face and Z the face (reset by the tile's closing PACR), so each
// face gets its own row mapping; a cleared mask bit packs 0. Masks: SEC0 0xffff (the default, untouched), SEC1 0
// (padding), SEC2 the partial face's columns ((1 << (valid_cols % 16)) - 1); row mappings: mapping 0 stays all-SEC0
// (the default: every interior tile and every other op), mappings 1..3 hold an edge kind's distinct non-default face
// mappings (at most 3). Per edge tile run: set inside the chain call (an element's init, after the chain's pack
// reconfig, which asserts pack_reads_per_xy_plane == 1 under --dev) and cleared right after it (enable off, pack reads
// 1). Measured (Blackhole p150b, device kernel ns, medians of 3): (3,50,200) ne (3,50,1) 3090 -> 2561 (no padding work
// at all: 2574), corner-only 200 tiles 5756 -> 4250, col 1792 tiles 22710 -> 20267, row 640 tiles 8538 -> 7453; the
// writer's RISC-V stores instead: 3831 (+24 %).
namespace edge_mask {
using aten_compare::WALK_DIMS;
constexpr uint32_t FACE = 16;

// Valid rows of the output's last tile-row / cols of its last tile-col (32: that edge is whole).
struct Geometry {
    uint32_t valid_rows;
    uint32_t valid_cols;
};

// Edge kind of the tile at the walk's position: bit 0 = last tile-row of a partial height, bit 1 = last tile-col of a
// partial width (0: an interior tile, packed unmasked).
template <uint32_t HT_LEVEL>
inline uint32_t kind(const aten_compare::Walk& walk, const Geometry& g) {
    constexpr uint32_t WT_LEVEL = HT_LEVEL == WALK_DIMS - 1 ? WALK_DIMS - 2 : WALK_DIMS - 1;
    uint32_t k = 0;
    if (g.valid_rows < 32 && walk.ctr[HT_LEVEL] + 1 == walk.ext[HT_LEVEL]) {
        k |= 1u;
    }
    if (g.valid_cols < 32 && walk.ctr[WT_LEVEL] + 1 == walk.ext[WT_LEVEL]) {
        k |= 2u;
    }
    return k;
}

inline uint32_t clamp_face(uint32_t valid, uint32_t start) {
    return valid <= start ? 0 : (valid - start < FACE ? valid - start : FACE);
}
// One face's row mapping: rows < `rows` -> mask index `cls`, the rest -> 1 (cleared).
inline uint32_t row_mapping(uint32_t rows, uint32_t cls) {
    if (rows == 0 || cls == 1) {
        return 0x55555555u;
    }
    uint32_t v = 0;
    for (uint32_t r = 0; r < FACE; ++r) {
        v |= (r < rows ? cls : 1u) << (2 * r);
    }
    return v;
}
struct KindCfg {
    uint32_t map[3];  // TILE_ROW_SET_MAPPING_1..3
    uint32_t faces;   // TILE_FACE_SET_MAPPING_0 byte 0: face f -> mapping (2 bits each)
};
inline KindCfg make_cfg(uint32_t k, const Geometry& g) {
    KindCfg cfg{{0, 0, 0}, 0};
    const uint32_t rows_t = (k & 1) ? g.valid_rows : 32;
    const uint32_t cols_t = (k & 2) ? g.valid_cols : 32;
    uint32_t used = 0;
    for (uint32_t f = 0; f < 4; ++f) {
        const uint32_t rows = clamp_face(rows_t, (f >> 1) * FACE);
        const uint32_t cols = clamp_face(cols_t, (f & 1) * FACE);
        const uint32_t cls = cols == FACE ? 0 : (cols == 0 ? 1 : 2);
        const uint32_t v = (rows == FACE && cls == 0) ? 0u : row_mapping(rows, cls);
        uint32_t idx = 0;
        if (v != 0) {
            for (idx = 1; idx <= used; ++idx) {
                if (cfg.map[idx - 1] == v) {
                    break;
                }
            }
            if (idx > used) {
                cfg.map[used++] = v;  // at most 3 distinct non-default mappings per kind
            }
        }
        cfg.faces |= idx << (2 * f);
    }
    return cfg;
}

#ifdef TRISC_PACK
inline KindCfg kind_cfg[4];
inline uint32_t programmed_kind = 0;  // the kind whose mappings 1..3 / face set are in the config (0: none yet)

// Once, after compute_kernel_hw_startup (pack thread): the per-kind mappings, SEC1 = 0, SEC2 = the partial columns,
// face-set select 0, disabled.
ALWI void program_once(const Geometry& g) {
    for (uint32_t k = 0; k < 4; ++k) {
        kind_cfg[k] = make_cfg(k, g);
    }
    programmed_kind = 0;  // mappings 1..3 / the face set hold another program's values until the first edge tile
    const uint32_t partial_cols = (g.valid_cols % FACE) == 0 ? 0xffffu : ((1u << (g.valid_cols % FACE)) - 1u);
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG, ckernel::p_stall::PACK);
    ckernel::cfg_reg_rmw_tensix<PCK_EDGE_OFFSET_SEC1_mask_RMW>(0);
    ckernel::cfg_reg_rmw_tensix<PCK_EDGE_OFFSET_SEC2_mask_RMW>(partial_cols);
    ckernel::cfg_reg_rmw_tensix<PCK_EDGE_TILE_FACE_SET_SELECT_select_RMW>(0);
    ckernel::cfg_reg_rmw_tensix<PCK_EDGE_TILE_FACE_SET_SELECT_enable_RMW>(0);
    TTI_NOP;
    TTI_NOP;
}
ALWI void set(uint32_t k) {
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG, ckernel::p_stall::PACK);
    if (k != programmed_kind) {
        const KindCfg& cfg = kind_cfg[k];
        ckernel::cfg_reg_rmw_tensix<TILE_ROW_SET_MAPPING_1_row_set_mapping_0_ADDR32, 0, 0xffffffff>(cfg.map[0]);
        ckernel::cfg_reg_rmw_tensix<TILE_ROW_SET_MAPPING_2_row_set_mapping_0_ADDR32, 0, 0xffffffff>(cfg.map[1]);
        ckernel::cfg_reg_rmw_tensix<TILE_ROW_SET_MAPPING_3_row_set_mapping_0_ADDR32, 0, 0xffffffff>(cfg.map[2]);
        ckernel::cfg_reg_rmw_tensix<TILE_FACE_SET_MAPPING_0_face_set_mapping_0_ADDR32, 0, 0xff>(cfg.faces);
        programmed_kind = k;
    }
    ckernel::cfg_reg_rmw_tensix<PCK_EDGE_TILE_FACE_SET_SELECT_enable_RMW>(1);
    ckernel::cfg_reg_rmw_tensix<PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_RMW>(FACE);
    TTI_NOP;
    TTI_NOP;
}
ALWI void clear() {
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG, ckernel::p_stall::PACK);
    ckernel::cfg_reg_rmw_tensix<PCK_EDGE_TILE_FACE_SET_SELECT_enable_RMW>(0);
    ckernel::cfg_reg_rmw_tensix<PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_RMW>(1);
    TTI_NOP;
    TTI_NOP;
}
#endif

// Arms the packer's mask after compute_kernel_hw_startup (every thread calls it; only pack acts).
ALWI void startup(const Geometry& g) { PACK((program_once(g))); }
ALWI void after_chain(uint32_t k) {
    if (k != 0) {
        PACK((clear()));
    }
}

// Splits a block of `extent` tiles starting at the walk's position into runs of one edge kind (one chain call each:
// the packer's mask is per call); seg(len, kind) per run. Leaves the walk at the next tile when tiles remain.
template <uint32_t HT_LEVEL, typename Seg>
ALWI void segments(
    aten_compare::Walk& walk,
    const Geometry& g,
    uint32_t extent,
    uint32_t& tiles_done,
    uint32_t core_tiles,
    Seg&& seg) {
    uint32_t start = 0;
    uint32_t k = kind<HT_LEVEL>(walk, g);
    for (uint32_t t = 0; t < extent; ++t) {
        uint32_t next = k;
        if (++tiles_done < core_tiles) {
            walk.advance();
            next = kind<HT_LEVEL>(walk, g);
        }
        if (t + 1 == extent || next != k) {
            seg(t + 1 - start, k);
            start = t + 1;
        }
        k = next;
    }
}
}  // namespace edge_mask

// The chain element that arms the edge mask for a run of edge tiles of one kind: no DEST work; its init (per chain
// call, after the chain's pack reconfig) programs the packer on the pack thread.
struct PackEdgeMask : ckl::UnaryOp<PackEdgeMask, ckl::Dst::D0> {
    uint32_t kind;
    explicit PackEdgeMask(uint32_t k) : kind(k) {}
    ALWI void init() const {
        if (kind != 0) {
            PACK((edge_mask::set(kind)));
        }
    }
    ALWI void exec(uint32_t /*i*/, uint32_t /*slot_offset*/) const {}
};

// The input spec of one operand: a stream operand's block pages are waited upfront and popped at the end of the
// segment; a resident (broadcast) page is waited upfront, read as tile 0 for every output tile of the segment, and left
// in the CB (the kernel pops it when its run ends).
template <bool Resident, uint32_t cb>
constexpr ckl::InputSpec operand_input() {
    return Resident ? ckl::input(cb, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, ckl::InputTileMapping::Scalar)
                    : ckl::input(cb, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block);
}

template <uint32_t cb_out_tiles>
constexpr ckl::OutputSpec block_output() {
    return ckl::output(cb_out_tiles, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd);
}

// The load of one operand into its DEST slot: a plain CopyTile, or — bcast_in_compute (BcastDim != None) — the
// library's UnaryBcast, which broadcasts the operand's valid row / column / element while loading it (the reader then
// only reads those source bytes and expands nothing in L1). 32-bit holders take the unpack-to-DEST broadcast
// (MOVD2B / MOVB2D in 16-bit halves: bit moves), a bf16 UInt16 page in a 16-bit DEST the srcB broadcast. The host
// enables it only where that load leaves the same DEST datum as CopyTile of the L1-expanded page (not for a UInt16
// page in a 32-bit DEST, whose broadcast path places the datum differently from CopyTile; see the descriptor).
template <uint32_t BcastDim, ckl::InputSpec Input, ckl::Dst Slot>
struct OperandLoadCopy {
    using type = ckl::CopyTile<Input, Slot>;
};
template <uint32_t BcastDim, ckl::InputSpec Input, ckl::Dst Slot>
struct OperandLoadBcast {
    using type = ckl::UnaryBcast<static_cast<ckl::BroadcastDim>(BcastDim), Input, Slot>;
};
template <uint32_t BcastDim, ckl::InputSpec Input, ckl::Dst Slot>
using OperandLoad = typename std::conditional_t<
    BcastDim == static_cast<uint32_t>(ckl::BroadcastDim::None),
    OperandLoadCopy<BcastDim, Input, Slot>,
    OperandLoadBcast<BcastDim, Input, Slot>>::type;

// The DEST slots of the operands (ATEN_CMP_LM: some bodies want b in the output slot D0, see lm_swap).
template <uint32_t OpCode, uint32_t Holder, uint32_t AKind, uint32_t BKind>
constexpr bool lm_swap_slots() {
#ifdef ATEN_CMP_LM
    return lm_swap<OpCode, Holder, AKind, BKind>();
#else
    return false;
#endif
}

// compare_block (one segment): `extent` consecutive output tiles of this core's run over which every resident operand
// keeps one page; one chain call, the CB handshake paid once for the segment.
template <
    uint32_t OpCode,
    uint32_t Holder,
    uint32_t AKind,
    uint32_t BKind,
    uint32_t cb_a_tiles,
    uint32_t cb_b_tiles,
    uint32_t cb_out_tiles,
    bool a_resident,
    bool b_resident,
    uint32_t a_bcast,
    uint32_t b_bcast,
    bool padded = false>
ALWI void compare_segment(
    uint32_t extent,
    uint32_t block_tiles,
    DataflowBuffer& a_buf,
    DataflowBuffer& b_buf,
    DataflowBuffer& out_buf,
    [[maybe_unused]] uint32_t edge_kind = 0) {
    // Per-stage zones (permanent; perf_instrumentation.hpp). The chain waits / reserves upfront itself; the same
    // waits are issued first in their own zones (idempotent: the chain's then return at once), so cmp_chain is the
    // payload alone. cmp_wait_in is meaningful on unpack (starved on the reader), cmp_reserve_out on pack
    // (back-pressure from the writer).
    {
        MaybeDeviceZoneScope("cmp_wait_in");
        a_buf.wait_front(a_resident ? 1 : extent);
        b_buf.wait_front(b_resident ? 1 : extent);
    }
    {
        MaybeDeviceZoneScope("cmp_reserve_out");
        out_buf.reserve_back(extent);
    }
    MaybeDeviceZoneScope("cmp_chain");
    // the binary_sfpu convenience shape (CopyTile a -> D0, CopyTile b -> D1, element, PackTile), each load possibly a
    // broadcast (OperandLoad); a padded output's edge tiles arm the packer's edge mask (PackEdgeMask) for the call
    using ALoad = OperandLoad<
        a_bcast,
        operand_input<a_resident, cb_a_tiles>(),
        lm_swap_slots<OpCode, Holder, AKind, BKind>() ? ckl::Dst::D1 : ckl::Dst::D0>;
    using BLoad = OperandLoad<
        b_bcast,
        operand_input<b_resident, cb_b_tiles>(),
        lm_swap_slots<OpCode, Holder, AKind, BKind>() ? ckl::Dst::D0 : ckl::Dst::D1>;
    if constexpr (padded) {
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(extent).block_size(block_tiles),
            ALoad{a_buf},
            BLoad{b_buf},
            CompareBits<OpCode, Holder, AKind, BKind>{},
            PackEdgeMask(edge_kind),
            ckl::PackTile<block_output<cb_out_tiles>()>{out_buf});
        edge_mask::after_chain(edge_kind);
    } else {
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(extent).block_size(block_tiles),
            ALoad{a_buf},
            BLoad{b_buf},
            CompareBits<OpCode, Holder, AKind, BKind>{},
            ckl::PackTile<block_output<cb_out_tiles>()>{out_buf});
    }
}

void kernel_main() {
    namespace ct = aten_compare::compute_ct;
    namespace rt = aten_compare::compute_rt;
    namespace common_slot = aten_compare::compute_common;
    constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
    constexpr uint32_t op_code = get_compile_time_arg_val(ct::OP_CODE);
    constexpr uint32_t holder = get_compile_time_arg_val(ct::HOLDER);
    constexpr uint32_t cb_a_tiles = get_compile_time_arg_val(ct::CB_A);
    constexpr uint32_t cb_b_tiles = get_compile_time_arg_val(ct::CB_B);
    constexpr uint32_t cb_out_tiles = get_compile_time_arg_val(ct::CB_OUT);
    constexpr bool a_resident = get_compile_time_arg_val(ct::A_RESIDENT) != 0;
    constexpr bool b_resident = get_compile_time_arg_val(ct::B_RESIDENT) != 0;
    constexpr bool b_is_number = get_compile_time_arg_val(ct::B_IS_NUMBER) != 0;
    // row1_gather: output tiles per working tile (0: tile_stream); a working tile ends at an output row's end
    constexpr uint32_t gather_tiles = get_compile_time_arg_val(ct::GATHER_TILES);
    constexpr bool gather_breaks = get_compile_time_arg_val(ct::GATHER_BREAKS) != 0;
    // each operand's load kind (KIND_*): its own holder, or the conversion of a mixed pair
    constexpr uint32_t a_kind = get_compile_time_arg_val(ct::A_KIND);
    constexpr uint32_t b_kind = get_compile_time_arg_val(ct::B_KIND);
    // per operand: the broadcast the load applies (ckl::BroadcastDim: 0 none — a stream page, or a page the reader
    // expanded in L1; 1 col, 2 row, 3 scalar — bcast_in_compute)
    constexpr uint32_t a_bcast = get_compile_time_arg_val(ct::A_BCAST);
    constexpr uint32_t b_bcast = get_compile_time_arg_val(ct::B_BCAST);
    // a padded output (tile_stream): its edge tiles' padding is zeroed by the packer's edge mask; the walk level of the
    // tile-row axis locates the edges
    constexpr bool padded = get_compile_time_arg_val(ct::PADDED) != 0;
    constexpr uint32_t ht_level = get_compile_time_arg_val(ct::HT_LEVEL);
    constexpr bool gather = gather_tiles != 0;
    static_assert(!padded || !gather, "row1_gather zeroes its padding in the writer's staging pages");
    static_assert((a_bcast == 0 || a_resident) && (b_bcast == 0 || b_resident), "a broadcast load is a resident page");
    static_assert(!gather || block_tiles == 1, "row1_gather: one working tile per block");
    static_assert(!gather_breaks || a_resident || b_resident, "row1_gather breaks at row ends only for a resident run");

    const uint32_t core_tiles = get_arg_val<uint32_t>(rt::CORE_TILES);
    // Blocks of this core: tile_stream — block_tiles output tiles each (the last ragged); row1_gather — one working
    // tile each (gather_tiles output tiles; with no resident operand nothing else ends one early, so the count is
    // closed form; with one, the resident branch below walks the same segmentation as the reader and writer).
    const uint32_t num_blocks =
        gather ? (core_tiles + gather_tiles - 1) / gather_tiles : (core_tiles + block_tiles - 1) / block_tiles;

    static_assert(
        !b_is_number || (!a_resident && !b_resident), "aten_compare: a number's partner has the output's shape");

    using aten_compare::WALK_DIMS;
    // padded: the output's edge geometry (common RT args) and, for the stream / number paths, the walk of this core's
    // run (a padded output never takes the cyclic split, so the run is contiguous); the resident path walks its own
    [[maybe_unused]] const edge_mask::Geometry edge_geometry{
        padded ? get_common_arg_val<uint32_t>(common_slot::LAST_ROW_VALID_ROWS) : aten_compare::TILE_DIM,
        padded ? get_common_arg_val<uint32_t>(common_slot::LAST_COL_VALID_COLS) : aten_compare::TILE_DIM};
    [[maybe_unused]] uint32_t edge_tiles_done = 0;
    [[maybe_unused]] aten_compare::Walk edge_walk;
    if constexpr (padded && (b_is_number || (!a_resident && !b_resident))) {
        aten_compare::load_array(
            edge_walk.ext, [](uint32_t i) { return get_common_arg_val<uint32_t>(i); }, common_slot::EXT);
        aten_compare::load_array(edge_walk.ctr, [](uint32_t i) { return get_arg_val<uint32_t>(i); }, rt::CTR);
    }

    if constexpr (b_is_number) {
        // compare_block against a number: a is the output's shape (a stream operand), one chain call per block.
        compute_kernel_hw_startup(cb_a_tiles, cb_out_tiles);
        if constexpr (padded) {
            edge_mask::startup(edge_geometry);
        }
        DataflowBuffer a_buf(cb_a_tiles);
        DataflowBuffer out_buf(cb_out_tiles);
        const CompareNumber<op_code, holder, a_kind> element(
            get_common_arg_val<uint32_t>(common_slot::NUMBER_BITS),
            get_common_arg_val<uint32_t>(common_slot::NUMBER_CLASS));
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const uint32_t first = block_idx * block_tiles;
            const uint32_t extent =
                gather ? 1 : ((core_tiles - first) < block_tiles ? (core_tiles - first) : block_tiles);
            {
                MaybeDeviceZoneScope("cmp_wait_in");
                a_buf.wait_front(extent);
            }
            {
                MaybeDeviceZoneScope("cmp_reserve_out");
                out_buf.reserve_back(extent);
            }
            MaybeDeviceZoneScope("cmp_chain");
            if constexpr (padded) {
                // one chain call per run of one edge kind (the packer's mask is per call)
                edge_mask::segments<ht_level>(
                    edge_walk, edge_geometry, extent, edge_tiles_done, core_tiles, [&](uint32_t len, uint32_t kind) {
                        ckl::eltwise_chain(
                            ckl::IterationShape::tiles(len).block_size(block_tiles),
                            ckl::CopyTile<operand_input<false, cb_a_tiles>()>{a_buf},
                            element,
                            PackEdgeMask(kind),
                            ckl::PackTile<block_output<cb_out_tiles>()>{out_buf});
                        edge_mask::after_chain(kind);
                    });
            } else {
                ckl::eltwise_chain(
                    ckl::IterationShape::tiles(extent).block_size(block_tiles),
                    ckl::CopyTile<operand_input<false, cb_a_tiles>()>{a_buf},
                    element,
                    ckl::PackTile<block_output<cb_out_tiles>()>{out_buf});
            }
        }
        return;
    }

    compute_kernel_hw_startup(cb_a_tiles, cb_b_tiles, cb_out_tiles);
    if constexpr (padded) {
        edge_mask::startup(edge_geometry);
    }

    DataflowBuffer a_buf(cb_a_tiles);
    DataflowBuffer b_buf(cb_b_tiles);
    DataflowBuffer out_buf(cb_out_tiles);

    if constexpr (!a_resident && !b_resident) {
        // Stream operands only: one segment per block.
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const uint32_t first = block_idx * block_tiles;
            const uint32_t extent =
                gather ? 1 : ((core_tiles - first) < block_tiles ? (core_tiles - first) : block_tiles);
            if constexpr (padded) {
                // one segment per run of one edge kind (the packer's mask is per chain call)
                edge_mask::segments<ht_level>(
                    edge_walk, edge_geometry, extent, edge_tiles_done, core_tiles, [&](uint32_t len, uint32_t kind) {
                        compare_segment<
                            op_code,
                            holder,
                            a_kind,
                            b_kind,
                            cb_a_tiles,
                            cb_b_tiles,
                            cb_out_tiles,
                            false,
                            false,
                            0,
                            0,
                            true>(len, block_tiles, a_buf, b_buf, out_buf, kind);
                    });
            } else {
                compare_segment<
                    op_code,
                    holder,
                    a_kind,
                    b_kind,
                    cb_a_tiles,
                    cb_b_tiles,
                    cb_out_tiles,
                    false,
                    false,
                    0,
                    0>(extent, block_tiles, a_buf, b_buf, out_buf);
            }
        }
    } else if constexpr (gather) {
        // row1_gather with a resident operand: one segment per working tile; the resident page is popped when its run
        // ends (its page id changes past the working tile, or the core's run ends).
        using aten_compare::WALK_DIMS;
        aten_compare::Walk walk;
        aten_compare::TileIndex a_page;
        aten_compare::TileIndex b_page;
        auto common = [](uint32_t i) { return get_common_arg_val<uint32_t>(i); };
        aten_compare::load_array(walk.ext, common, common_slot::EXT);
        aten_compare::load_array(a_page.delta, common, common_slot::A_DELTA);
        aten_compare::load_array(b_page.delta, common, common_slot::B_DELTA);
        aten_compare::load_array(walk.ctr, [](uint32_t i) { return get_arg_val<uint32_t>(i); }, rt::CTR);
        a_page.idx = get_arg_val<uint32_t>(rt::A_IDX);
        b_page.idx = get_arg_val<uint32_t>(rt::B_IDX);

        uint32_t tiles_left = core_tiles;
        while (tiles_left != 0) {
            const uint32_t a_run = a_page.idx;
            const uint32_t b_run = b_page.idx;
            aten_compare::walk_working_tile(
                walk,
                tiles_left,
                gather_tiles,
                gather_breaks,
                [](uint32_t) {},
                [&](uint32_t level) {
                    a_page.step(level);
                    b_page.step(level);
                });
            compare_segment<
                op_code,
                holder,
                a_kind,
                b_kind,
                cb_a_tiles,
                cb_b_tiles,
                cb_out_tiles,
                a_resident,
                b_resident,
                a_bcast,
                b_bcast>(1, block_tiles, a_buf, b_buf, out_buf);
            if (a_resident && (tiles_left == 0 || a_page.idx != a_run)) {
                a_buf.pop_front(1);
            }
            if (b_resident && (tiles_left == 0 || b_page.idx != b_run)) {
                b_buf.pop_front(1);
            }
        }
    } else {
        // A resident operand's run ends where its page id changes along the walk (or at the core's last tile): the
        // reader pushed one page per run counting the same way, so splitting blocks there keeps the handshakes even.
        using aten_compare::WALK_DIMS;
        aten_compare::Walk walk;
        aten_compare::TileIndex a_page;
        aten_compare::TileIndex b_page;
        auto common = [](uint32_t i) { return get_common_arg_val<uint32_t>(i); };
        aten_compare::load_array(walk.ext, common, common_slot::EXT);
        aten_compare::load_array(a_page.delta, common, common_slot::A_DELTA);
        aten_compare::load_array(b_page.delta, common, common_slot::B_DELTA);
        aten_compare::load_array(walk.ctr, [](uint32_t i) { return get_arg_val<uint32_t>(i); }, rt::CTR);
        a_page.idx = get_arg_val<uint32_t>(rt::A_IDX);
        b_page.idx = get_arg_val<uint32_t>(rt::B_IDX);

        uint32_t tiles_done = 0;
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const uint32_t first = block_idx * block_tiles;
            const uint32_t extent = (core_tiles - first) < block_tiles ? (core_tiles - first) : block_tiles;
            uint32_t segment_start = 0;
            for (uint32_t t = 0; t < extent; ++t) {
                // padded: the edge kind of this tile (0 elsewhere)
                const uint32_t edge_kind = padded ? edge_mask::kind<ht_level>(walk, edge_geometry) : 0u;
                bool a_run_ends = a_resident;
                bool b_run_ends = b_resident;
                if (++tiles_done < core_tiles) {
                    const uint32_t a_prev = a_page.idx;
                    const uint32_t b_prev = b_page.idx;
                    const uint32_t level = walk.advance();
                    a_page.step(level);
                    b_page.step(level);
                    a_run_ends = a_resident && a_page.idx != a_prev;
                    b_run_ends = b_resident && b_page.idx != b_prev;
                }
                // a segment also ends where the edge kind changes (the packer's mask is per chain call)
                const bool kind_changes =
                    padded && tiles_done < core_tiles && edge_mask::kind<ht_level>(walk, edge_geometry) != edge_kind;
                if (t + 1 == extent || a_run_ends || b_run_ends || kind_changes) {
                    compare_segment<
                        op_code,
                        holder,
                        a_kind,
                        b_kind,
                        cb_a_tiles,
                        cb_b_tiles,
                        cb_out_tiles,
                        a_resident,
                        b_resident,
                        a_bcast,
                        b_bcast,
                        padded>(t + 1 - segment_start, block_tiles, a_buf, b_buf, out_buf, edge_kind);
                    if (a_run_ends) {
                        a_buf.pop_front(1);
                    }
                    if (b_run_ends) {
                        b_buf.pop_front(1);
                    }
                    segment_start = t + 1;
                }
            }
        }
    }
}
