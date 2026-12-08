// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_where — the select as raw SFPU passes (Perf 1). Two passes, one per operand kind; the compute kernel picks one
// at compile time from the operand modes. Plus the row / col / scalar broadcast expansion in DEST (Perf 2,
// bcast_expand).
//
// RAW LLK — helper bypass, deliberate and measured (do not "fix" back to ckl::Where + a mask element):
//   kernel_lib `ckl::Where` (where_tile, tt-llk ckernel_sfpu_where.h) needs all three operands as DEST tiles and tests
//   the raw word, so the op paid (1) a separate SFPU sweep that ANDs the cond with its mask (bitwise_and_tile: -0.0 is
//   false) and (2) for a Python number, a reader-filled CB page that the unpacker copied into DEST every output tile.
//   - fused_select (three tensor operands): the cond mask always keeps the low n bits (bf16 holder 0x7FFF, f32
//     0x7FFFFFFF), so (cond & mask) == 0  <=>  (cond << (32 - n)) == 0 in a 32-bit LREG. The left shift runs in the
//     SFPU Round unit, which where_tile's SFPLOADMACRO schedule leaves idle: one software-pipelined sweep at
//     where_tile's 3 cycles/row tests the masked cond and selects. Measured (perf_experiments/fused_select, Blackhole):
//     masked_fill bf16 3691 -> 3539 ns, compute-only -4..-10% on all four compute paths.
//   - number_select (a Python number in a and/or b): the number's DEST word sits in an LREG (two SFPLOADIs) and a
//     lane-predicated SFPSTORE writes it into the tensor operand's DEST slot (the cond AND fused into the same row
//     loop): no number page, no reader fill, two DEST tiles per output tile instead of three, one CopyTile fewer.
//     Measured (perf_experiments/number_lreg): masked_fill bf16 3624 -> 3111 ns, int32-cond bf16 4272 -> 3861 ns,
//     L1 masked_fill f32 4869 -> 3861 ns. A one-element tensor's element takes the same path (Perf 2,
//     perf_experiments/elem_lreg: its word read once from L1 by compute instead of a replicated tile CopyTile'd into
//     DEST every output tile).
//   - bcast_expand (a row / col / scalar broadcast operand): kernel_lib has no DEST-to-DEST broadcast element. Its
//     broadcasts (UnaryBcast / BinaryFpu bcast, unary_bcast) go through srcB, 19 bits wide: a float32 / int32 word
//     loses bits there (and a UInt16 word in a 32-bit DEST is not the word the select reads); tt-llk's SFPU
//     binary_bcast fuses a float add / sub / mul into its broadcast (ROW / COL only), which is not bit-exact on
//     NaN / -0.0 / subnormal words. So the reader replicated the operand in L1 (RISC-V stores + NoC fan-out) on the
//     critical chain before compute's first tile. Here the reader lands only the valid row / column / element, and the
//     math thread spreads it over the tile in DEST with integer lane moves (SFPTRANSP, SFPSHFT2 rotations, AND / OR).
//     Measured (perf_experiments/compute_side_bcast, device ns, median of 3): colrow f32 5358 -> 4403, nonaligned bf16
//     col 2630 -> 2476, scalarrow f32 (one-element cond picking a row) 3250 -> 2994; every other golden cell flat.
//     A `ckl::BcastExpand<Kind, Dst>` element (raw-word SFPU broadcast of row 0 / column 0 / element (0,0), MOD0 from
//     the DEST width) would close it.
// Bits: values move as raw DEST words with where_tile's own load / store modes (INT32 in a 32-bit DEST, LO16 in a
// 16-bit DEST) and the zero test is an integer test, so every path stays bit-exact (golden check_exact).

#pragma once

#include <cstdint>
#include <utility>

#include "api/compute/common_globals.h"
#include "api/compute/eltwise_unary/where.h"
#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_where.h"
#include "llk_math_eltwise_ternary_sfpu_macros.h"
#endif

namespace aten_where_sfpu {
// Which value operands are Python numbers (number_select).
enum class NumPos : uint32_t { A = 0, B = 1, BOTH = 2 };
}  // namespace aten_where_sfpu

#ifdef TRISC_MATH
// SFPU_TERNARY_CALL / SFPU_TERNARY_INIT_FN resolve the pass in ckernel::sfpu.
namespace ckernel::sfpu {
using aten_where_sfpu::NumPos;

// ---------------------------------------------------------------------------------------------------------------------
// fused_select: one software-pipelined SFPLOADMACRO sweep, 3 cycles/row (+5 prologue / epilogue cycles per tile).
//
// [x] = scheduled by SFPLOADMACRO with VD = x. C = LREG2 holds the cond, L0 the value. Row r, period 3r:
//   t     | Load              | Simple             | Round        | Store
//   3r    | [L0] = a_r        |                    | [C] <<= k    | (store_{r-1} [L0] -> out_{r-1})
//   3r+1  | [C]  = c_{r+1}    | SETCC C == 0 (r)   |              |
//   3r+2  | L0   = b_r (cc)   | ENCC               |              |
//   3r+3  | [L0] = a_{r+1}    |                    | [C] <<= k    | [L0] -> a slot row r
// The CC window of row r is exactly cycle 3r+2 (only b_r's load is predicated); row r+1's shift runs at 3r+3, after the
// window. Same-cycle read-before-write (SETCC reads C while c_{r+1} loads it; the store reads L0 while a_{r+1} loads
// it) is where_tile's own schedule assumption.
// Macro 0 (cond, VD = C):  Round = Template 2 (C <<= k) delay 1; Simple = Template 0 (SETCC C EQ0) delay 2.
// Macro 1 (a,    VD = L0): Simple = Template 1 (ENCC) delay 1; Store L0 delay 2 to the macro's own address: the
//                          output lands in the a slot, which the caller packs.
// ---------------------------------------------------------------------------------------------------------------------
template <bool APPROXIMATION_MODE, InstrModLoadStore MOD0, int ITERATIONS>
inline void aw_fused_select(const uint32_t d_cond, const uint32_t d_a, const uint32_t d_b, const uint32_t) {
    static_assert(ITERATIONS >= 2, "the pipelined schedule needs at least two rows");
    constexpr int C = p_sfpu::LREG2;
    const int off_c = (d_cond * 32) << 1;
    const int off_a = (d_a * 32) << 1;
    const int off_b = (d_b * 32) << 1;

    // Prologue: cond row 0 (its shift / SETCC land on the first period's cycles 0 / 1).
    TT_SFPLOADMACRO((0 << 2) | (C & 3), MOD0, ADDR_MOD_7, off_c | (C >> 2));
    TTI_SFPNOP;
    // Steady state: rows 0 .. ITERATIONS-2 (each period also loads the next row's cond).
    load_replay_buf(0, 3, [off_c, off_a, off_b] {
        TT_SFPLOADMACRO((1 << 2) | 0, MOD0, ADDR_MOD_7, off_a);
        TT_SFPLOADMACRO((0 << 2) | (C & 3), MOD0, ADDR_MOD_7, (off_c + 2) | (C >> 2));
        TT_SFPLOAD(p_sfpu::LREG0, MOD0, ADDR_MOD_6, off_b);
    });
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS - 1; d++) {
        lltt::replay(0, 3);
    }
    // Last row: no next cond.
    TT_SFPLOADMACRO((1 << 2) | 0, MOD0, ADDR_MOD_7, off_a);
    TTI_SFPNOP;
    TT_SFPLOAD(p_sfpu::LREG0, MOD0, ADDR_MOD_6, off_b);
    // Drain: the last row's store (delay 2 after its a load) plus slack.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

template <bool APPROXIMATION_MODE, int SHIFT>
inline void aw_fused_select_init() {
    constexpr int C = p_sfpu::LREG2;
    // InstructionTemplate[0]: SETCC LaneEnabled = (C == 0)
    TTI_SFPSETCC(0, C, 12, sfpi::SFPSETCC_MOD1_LREG_EQ0);
    // InstructionTemplate[1]: ENCC (LaneEnabled = true)
    TTI_SFPENCC(0, 0, 13, 0);
    // InstructionTemplate[2]: C <<= SHIFT (Round unit)
    TTI_SFPSHFT2(SHIFT & 0xfff, C, 14, sfpi::SFPSHFT2_MOD1_SHFT_IMM);

    // Macro 0: the cond load (VD = C).
    {
        constexpr uint32_t simple_bits = 0x00 | 0x00 | (2 << 3) | 4;
        constexpr uint32_t mad_bits = 0;
        constexpr uint32_t round_bits = SHIFT > 0 ? (0x80 | 0x00 | (1 << 3) | 6) : 0;
        constexpr uint32_t store_bits = 0;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }
    // Macro 1: the a load (VD = L0).
    {
        constexpr uint32_t simple_bits = 0x00 | 0x00 | (1 << 3) | 5;
        constexpr uint32_t mad_bits = 0;
        constexpr uint32_t round_bits = 0;
        constexpr uint32_t store_bits = 0x00 | 0x00 | (2 << 3) | 3;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 1, 0);
    }
    // Misc: UsesLoadMod0ForStore {1,1}, UnitDelayKind {1,1} (WaitForElapsedInstructions)
    TTI_SFPCONFIG(0x330, 8, 1);
}

// ---------------------------------------------------------------------------------------------------------------------
// number_select: per DEST row (32 per tile; ADDR_MOD_6 advances DEST by 2 rows after the store), replayed:
//   SFPLOAD   L0 = cond                                   (MOD0 as where_tile)
//   [SFPAND   L0 &= Lmask]                                (the cond mask; none for an int32 cond)
//   SFPSETCC  L0 NE0 (number in a) | EQ0 (number in b)    (where_tile's zero test)
//   SFPSTORE  value slot = Lnum                           (predicated: only the lanes the number wins)
//   SFPENCC
// Both numbers: SFPSTORE cond slot = Lb unpredicated, then SETCC NE0 and SFPSTORE cond slot = La.
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t AW_LREG_NUM_A = p_sfpu::LREG4;
constexpr uint32_t AW_LREG_NUM_B = p_sfpu::LREG5;
constexpr uint32_t AW_LREG_MASK = p_sfpu::LREG6;

inline void aw_load_word(uint32_t lreg, uint32_t word) {
    TT_SFPLOADI(lreg, sfpi::SFPLOADI_MOD0_LOWER, word & 0xFFFF);
    TT_SFPLOADI(lreg, sfpi::SFPLOADI_MOD0_UPPER, word >> 16);
}

template <InstrModLoadStore MOD0, NumPos POS, bool MASK>
inline void aw_number_select(uint32_t cond_idx, uint32_t val_idx, uint32_t word_a, uint32_t word_b, uint32_t mask) {
    const int off_c = (cond_idx * 32) << 1;
    const int off_v = (val_idx * 32) << 1;
    if constexpr (POS != NumPos::B) {
        aw_load_word(AW_LREG_NUM_A, word_a);
    }
    if constexpr (POS != NumPos::A) {
        aw_load_word(AW_LREG_NUM_B, word_b);
    }
    if constexpr (MASK) {
        aw_load_word(AW_LREG_MASK, mask);
    }
    constexpr uint32_t len = (POS == NumPos::BOTH ? 5u : 4u) + (MASK ? 1u : 0u);
    load_replay_buf(0, len, [off_c, off_v] {
        TT_SFPLOAD(p_sfpu::LREG0, MOD0, ADDR_MOD_7, off_c);
        if constexpr (MASK) {
            TTI_SFPAND(0, AW_LREG_MASK, p_sfpu::LREG0, 0);
        }
        if constexpr (POS == NumPos::A) {
            TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
            TT_SFPSTORE(AW_LREG_NUM_A, MOD0, ADDR_MOD_6, off_v);
        } else if constexpr (POS == NumPos::B) {
            TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
            TT_SFPSTORE(AW_LREG_NUM_B, MOD0, ADDR_MOD_6, off_v);
        } else {
            TT_SFPSTORE(AW_LREG_NUM_B, MOD0, ADDR_MOD_7, off_c);
            TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
            TT_SFPSTORE(AW_LREG_NUM_A, MOD0, ADDR_MOD_6, off_c);
        }
        TTI_SFPENCC(0, 0, 0, sfpi::SFPENCC_MOD1_EU_R1);
    });
#pragma GCC unroll 8
    for (int d = 0; d < 32; d++) {
        lltt::replay(0, len);
    }
}

template <InstrModLoadStore MOD0, NumPos POS, bool MASK>
inline void aw_llk_number_select(uint32_t cond_idx, uint32_t val_idx, uint32_t word_a, uint32_t word_b, uint32_t mask) {
    _llk_math_eltwise_sfpu_start_(0);
    aw_number_select<MOD0, POS, MASK>(cond_idx, val_idx, word_a, word_b, mask);
    _llk_math_eltwise_sfpu_done_();
}

// ---------------------------------------------------------------------------------------------------------------------
// bcast_expand: a row / col / scalar broadcast operand, landed in DEST from its raw page (only row 0 / column 0 /
// element (0,0) valid), expanded over the whole tile in place, as raw words (MOD0 = the select's load / store mode).
//
// SFPU layout (tt-llk ckernel_sfpu_binary_bcast.h): one SFPLOAD / SFPSTORE moves 4 DEST rows x 8 columns (32 lanes =
// 4 sub-rows x 8 lanes); within a tile, face f starts at 16 f, a row band (4 rows) at +4, the face's second column
// group at +2. Lane moves: SFPTRANSP transposes {LREG0..3} (and {LREG4..7}) as LREG index <-> sub-row (lanes within a
// sub-row untouched); SFPSHFT2 SUBVEC_SHFLROR1 rotates every sub-row by one lane (the only horizontal move).
//   row:    row 0's four column groups -> LREG0..3, transpose (LREG0 sub-row g = row 0 of group g), LREG0 -> LREG1..3,
//           transpose again (LREGg = row 0 of group g in every sub-row): 32 stores. LREG4..7 are transposed twice
//           (restored).
//   col:    per row band of faces 0 / 2: load the column group holding column 0, keep lane 0 of each sub-row (AND with
//   a
//           lane mask), OR in its rotations by 1, 2 and 4 (7 rotations): every lane of sub-row i = element (row i, 0);
//           4 stores (both column groups of the face and of its right neighbour).
//   scalar: the col spread of row band 0 (sub-row 0 = element (0,0) everywhere), LREG0 -> LREG1..3, transpose
//           (LREG0 = element (0,0) in every lane): 32 stores.
// Integer AND / OR / lane moves only: every bit pattern (NaN payloads, -0.0, subnormals, garbage high halves) moves as
// is. Rows / columns past the valid one are only ever overwritten, never read into a stored lane.
// Cost (math thread, compute-only ablation, per output tile): row ~30 ns, col ~130 ns (56 rotations, each stalls a
// cycle), scalar ~50 ns.
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t AW_BX_MASK = p_sfpu::LREG7;
constexpr uint32_t AW_BX_TMP = p_sfpu::LREG6;

template <InstrModLoadStore MOD0, uint32_t LREG, uint32_t BASE, uint32_t... I>
ALWI void aw_bx_store_bands(std::integer_sequence<uint32_t, I...>) {
    // the 8 row bands of a face column: faces BASE / BASE + 32, bands 0..3
    (TTI_SFPSTORE(LREG, static_cast<uint32_t>(MOD0), ADDR_MOD_7, BASE + (I % 4) * 4 + (I / 4) * 32), ...);
}

template <InstrModLoadStore MOD0, uint32_t LREG, uint32_t... I>
ALWI void aw_bx_store_all(std::integer_sequence<uint32_t, I...>) {
    // all 32 vectors of the tile
    (TTI_SFPSTORE(LREG, static_cast<uint32_t>(MOD0), ADDR_MOD_7, I * 2), ...);
}

// AW_BX_MASK = all ones in lane 0 of every sub-row, 0 elsewhere (LTILEID = 2 * lane id: << 28 leaves 0 only there).
ALWI void aw_bx_lane0_mask() {
    TTI_SFPMOV(0, p_sfpu::LTILEID, AW_BX_TMP, 0);
    TTI_SFPSHFT(28, 0, AW_BX_TMP, 1);
    TTI_SFPLOADI(AW_BX_MASK, sfpi::SFPLOADI_MOD0_USHORT, 0);
    TTI_SFPSETCC(0, AW_BX_TMP, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
    TTI_SFPLOADI(AW_BX_MASK, sfpi::SFPLOADI_MOD0_LOWER, 0xFFFF);
    TTI_SFPLOADI(AW_BX_MASK, sfpi::SFPLOADI_MOD0_UPPER, 0xFFFF);
    TTI_SFPENCC(0, 0, 0, sfpi::SFPENCC_MOD1_EU_R1);
}

// LREG0: lane 0 of every sub-row copied to all 8 lanes of that sub-row (LREG1 scratch).
ALWI void aw_bx_spread() {
    TTI_SFPAND(0, AW_BX_MASK, p_sfpu::LREG0, 0);
    TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
}

// LREG1..3 = LREG0, then transpose: LREG_k sub-row i = old LREG_i sub-row k = LREG0 sub-row k.
ALWI void aw_bx_dup_transpose() {
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG2, 0);
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);
    TTI_SFPNOP;
    TTI_SFPTRANSP(0, 0, 0, 0);
}

template <InstrModLoadStore MOD0>
ALWI void aw_bx_row() {
    constexpr uint32_t M = static_cast<uint32_t>(MOD0);
    TTI_SFPLOAD(p_sfpu::LREG0, M, ADDR_MOD_7, 0);   // face 0, columns group 0
    TTI_SFPLOAD(p_sfpu::LREG1, M, ADDR_MOD_7, 2);   // face 0, group 1
    TTI_SFPLOAD(p_sfpu::LREG2, M, ADDR_MOD_7, 16);  // face 1, group 0
    TTI_SFPLOAD(p_sfpu::LREG3, M, ADDR_MOD_7, 18);  // face 1, group 1
    TTI_SFPNOP;
    TTI_SFPTRANSP(0, 0, 0, 0);  // LREG0 sub-row g = row 0 of group g
    aw_bx_dup_transpose();      // LREGg = row 0 of group g, every sub-row
    TTI_SFPNOP;
    constexpr auto bands = std::make_integer_sequence<uint32_t, 8>{};
    aw_bx_store_bands<MOD0, p_sfpu::LREG0, 0>(bands);
    aw_bx_store_bands<MOD0, p_sfpu::LREG1, 2>(bands);
    aw_bx_store_bands<MOD0, p_sfpu::LREG2, 16>(bands);
    aw_bx_store_bands<MOD0, p_sfpu::LREG3, 18>(bands);
}

template <InstrModLoadStore MOD0, uint32_t BAND>
ALWI void aw_bx_col_band() {
    constexpr uint32_t M = static_cast<uint32_t>(MOD0);
    constexpr uint32_t A = (BAND / 4) * 32 + (BAND % 4) * 4;  // faces 0 / 2, the column group holding column 0
    TTI_SFPLOAD(p_sfpu::LREG0, M, ADDR_MOD_7, A);
    aw_bx_spread();
    TTI_SFPSTORE(p_sfpu::LREG0, M, ADDR_MOD_7, A);
    TTI_SFPSTORE(p_sfpu::LREG0, M, ADDR_MOD_7, A + 2);
    TTI_SFPSTORE(p_sfpu::LREG0, M, ADDR_MOD_7, A + 16);
    TTI_SFPSTORE(p_sfpu::LREG0, M, ADDR_MOD_7, A + 18);
}

template <InstrModLoadStore MOD0, uint32_t... B>
ALWI void aw_bx_col_bands(std::integer_sequence<uint32_t, B...>) {
    (aw_bx_col_band<MOD0, B>(), ...);
}

template <InstrModLoadStore MOD0>
ALWI void aw_bx_col() {
    aw_bx_lane0_mask();
    aw_bx_col_bands<MOD0>(std::make_integer_sequence<uint32_t, 8>{});
}

template <InstrModLoadStore MOD0>
ALWI void aw_bx_scalar() {
    aw_bx_lane0_mask();
    TTI_SFPLOAD(p_sfpu::LREG0, static_cast<uint32_t>(MOD0), ADDR_MOD_7, 0);
    aw_bx_spread();         // sub-row i = element (i, 0) in every lane
    aw_bx_dup_transpose();  // LREG0 = element (0, 0) in every lane
    TTI_SFPNOP;
    aw_bx_store_all<MOD0, p_sfpu::LREG0>(std::make_integer_sequence<uint32_t, 32>{});
}

// KIND: 0 row, 1 col, 2 scalar. Expands DEST tile `idx` in place.
template <InstrModLoadStore MOD0, uint32_t KIND>
inline void aw_llk_bcast_expand(uint32_t idx) {
    _llk_math_eltwise_sfpu_start_(idx);
    if constexpr (KIND == 0) {
        aw_bx_row<MOD0>();
    } else if constexpr (KIND == 1) {
        aw_bx_col<MOD0>();
    } else {
        aw_bx_scalar<MOD0>();
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
    _llk_math_eltwise_sfpu_done_();
}

}  // namespace ckernel::sfpu
#endif

namespace aten_where_sfpu {

// The DEST word's load / store mode: where_tile's (INT32 in a 32-bit DEST, LO16 in a 16-bit DEST).
template <bool Dest32>
constexpr ckernel::InstrModLoadStore dest_mod() {
    return Dest32 ? ckernel::InstrModLoadStore::INT32 : ckernel::InstrModLoadStore::LO16;
}

// fused_select: out (the a slot) = (cond << SHIFT) != 0 ? a : b. SHIFT = 32 - (mask bits), 0 for an int32 cond.
template <int SHIFT>
ALWI void fused_select_tile_init() {
    MATH((SFPU_TERNARY_INIT_FN(where, ::ckernel::sfpu::aw_fused_select_init, (APPROX, SHIFT))));
}

template <bool Dest32>
ALWI void fused_select_tile(uint32_t cond_idx, uint32_t a_idx, uint32_t b_idx) {
    MATH((SFPU_TERNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        aw_fused_select,
        (APPROX, dest_mod<Dest32>(), 32),
        cond_idx,
        a_idx,
        b_idx,
        a_idx,
        VectorMode::None)));
}

// number_select: ADDR_MOD_7 (no increment) and ADDR_MOD_6 (DEST +2) as where_tile's init sets them; no load macros.
ALWI void number_select_tile_init() { MATH((ckernel::llk_math_eltwise_ternary_sfpu_init<SfpuType::where>())); }

template <bool Dest32, NumPos POS, bool MASK>
ALWI void number_select_tile(uint32_t cond_idx, uint32_t val_idx, uint32_t word_a, uint32_t word_b, uint32_t mask) {
    MATH((
        ::ckernel::sfpu::aw_llk_number_select<dest_mod<Dest32>(), POS, MASK>(cond_idx, val_idx, word_a, word_b, mask)));
}

// bcast_expand: DEST tile idx (a row / col / scalar operand's raw page) expanded in place. KIND: 0 row, 1 col, 2
// scalar. Uses ADDR_MOD_7 (no increment) only, as set by either select init (or number_select_tile_init alone).
template <bool Dest32, uint32_t KIND>
ALWI void bcast_expand_tile(uint32_t idx) {
    MATH((::ckernel::sfpu::aw_llk_bcast_expand<dest_mod<Dest32>(), KIND>(idx)));
}

}  // namespace aten_where_sfpu
