// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/numeric/bfloat16.h"
#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// ============================================================================
// Constants for 32x32 Tile Layout
// ============================================================================
// Each face is 16 rows, tile has 4 faces arranged as:
// Face 0 (rows 0-15)  | Face 1 (rows 0-15)
// Face 2 (rows 16-31) | Face 3 (rows 16-31)

constexpr std::uint32_t NUM_FACES = 4;
constexpr std::uint32_t UPPER_FACE_ADDRS[NUM_FACES] = {0, 0, 16, 16};    // Face 0, 0, 1, 1
constexpr std::uint32_t LOWER_FACE_ADDRS[NUM_FACES] = {32, 32, 48, 48};  // Face 2, 2, 3, 3
constexpr std::uint32_t COLUMN_OFFSETS[NUM_FACES] = {0, 2, 0, 2};        // even, odd, even, odd
constexpr std::uint32_t ODD_COLUMNS = 2;                                 // Dest column offset of a face's odd columns

constexpr std::uint32_t ROWS_PER_LOAD = 4;

// Constants for averaging (division by 32)
constexpr std::uint32_t AVG_SHIFT_AMOUNT = 5;    // 2^5 = 32
constexpr std::uint32_t AVG_SHIFT_MASK = 0xfff;  // Mask for shift instruction encoding

// Constants for MAX/MIN reduction
constexpr std::uint32_t ROWS_PER_TILE = 64;
constexpr std::uint32_t ROWS_PER_FACE = 16;

// Register holding the 0x0000FFFF mask used to clear garbage high bits when loading UInt16 data
// from a 32-bit (fp32 dest accumulation) dest word. Maps to sfpi::vConstIntPrgm0 on Wormhole B0.
constexpr std::uint32_t CLEAR_REG = p_sfpu::LREG12;

// SFPLOAD wrapper that optionally clears the high 16 bits of the loaded value. Needed for UInt16
// reduce with fp32 dest accumulation: the datum lives in the low 16 bits of a 32-bit dest word and
// the high 16 bits are garbage, which would otherwise corrupt integer compare/add operations.
template <bool clear_high_bits>
inline void load_and_clear_high_bits(
    const std::uint32_t lreg_ind,
    const InstrModLoadStore instr_mod0,
    const std::uint32_t sfpu_addr_mode,
    const std::uint32_t dest_reg_addr) {
    TT_SFPLOAD(lreg_ind, instr_mod0, sfpu_addr_mode, dest_reg_addr);
    if constexpr (clear_high_bits) {
        TT_SFPAND(0, CLEAR_REG, lreg_ind, 0);
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

// Programmable constant register holding 0x7FFFFFFF, the XOR operand of both int32_to_swap_order and
// uint32_to_swap_order. Written by init_reduce_max_min_int32_uint32; LREG12 holds the UInt16 mask or the float AVG
// 1/32 only in other inits.
constexpr std::uint32_t INT32_SWAP_ORDER_REG = p_sfpu::LREG12;
constexpr std::uint32_t INT32_SWAP_ORDER_MASK = 0x7FFFFFFF;

/**
 * @brief Map a two's-complement Int32 in @p reg, in place, to the sign-magnitude word that SFPSWAP(VEC_MIN_MAX)
 *        orders the same way: negative lanes XOR 0x7FFFFFFF (-1 -> -0, INT32_MIN -> -(2^31 - 1)), the rest are
 *        unchanged. SFPSWAP ranks -0 below +0 (tt-isa SFPSWAP.md SignMagIsSmaller, which applies the same map), so
 *        the order is exact over the whole range. The map is its own inverse. 3 instructions, no SFPSWAP stall,
 *        and every compare of a mapped operand is then one plain SFPSWAP (port of the Blackhole kernel).
 */
template <std::uint32_t reg>
inline void int32_to_swap_order() {
    TTI_SFPSETCC(0 /*imm12_math*/, reg, 0 /*lreg_dest*/, sfpi::SFPSETCC_MOD1_LREG_LT0);
    TTI_SFPXOR(0 /*imm12_math*/, INT32_SWAP_ORDER_REG, reg, 0 /*instr_mod1*/);
    TTI_SFPENCC(0 /*imm12_math*/, 0 /*lreg_c*/, 0 /*lreg_dest*/, 0 /*instr_mod1*/);
}

// Instructions emitted by int32_to_swap_order; the Int32 / UInt32 column window is sized from it.
constexpr std::uint32_t INT32_SWAP_ORDER_LEN = 3;

// Which order map the 32-bit integer MAX/MIN reduces apply to every loaded operand (see to_swap_order).
enum class SwapOrder : std::uint8_t {
    NONE,    // float / UInt16: SFPSWAP already orders the loaded word correctly
    INT32,   // two's-complement Int32: int32_to_swap_order
    UINT32,  // UInt32: uint32_to_swap_order
};

// Programmable constant register holding 0x80000000 for uint32_to_swap_order. Written by
// init_reduce_max_min_int32_uint32 for UInt32 only; nothing else in this file reads LREG13.
constexpr std::uint32_t UINT32_SWAP_ORDER_REG = p_sfpu::LREG13;
constexpr std::uint32_t UINT32_SWAP_ORDER_BIT31 = 0x80000000;

/**
 * @brief Map a UInt32 in @p reg, in place, onto SFPSWAP(VEC_MIN_MAX)'s sign-magnitude order: bit 31 clear -> ~u,
 *        bit 31 set -> u & 0x7FFFFFFF, so 0 -> -(2^31 - 1), 2^31 - 1 -> -0, 2^31 -> +0 and UINT32_MAX -> 2^31 - 1.
 *        That is a strictly increasing bijection from unsigned order onto SFPSWAP's order (which ranks -0 just below
 *        +0), so the unsigned MAX/MIN needs no separate bit-31 pass over Dest. 3 instructions, like the Int32 map:
 *        adding 0x80000000 flips bit 31 and enables the lanes whose bit 31 was clear (result negative), which the
 *        XOR with 0x7FFFFFFF then turns into ~u. The inverse (@p inverse) enables the lanes whose result is
 *        non-negative instead, i.e. those whose mapped bit 31 was set.
 */
template <std::uint32_t reg, bool inverse>
inline void uint32_to_swap_order() {
    TTI_SFPIADD(
        0 /*imm12_math*/,
        UINT32_SWAP_ORDER_REG,
        reg,
        sfpi::SFPIADD_MOD1_ARG_LREG_DST | (inverse ? sfpi::SFPIADD_MOD1_CC_GTE0 : sfpi::SFPIADD_MOD1_CC_LT0));
    TTI_SFPXOR(0 /*imm12_math*/, INT32_SWAP_ORDER_REG, reg, 0 /*instr_mod1*/);
    TTI_SFPENCC(0 /*imm12_math*/, 0 /*lreg_c*/, 0 /*lreg_dest*/, 0 /*instr_mod1*/);
}

// Instructions emitted by uint32_to_swap_order.
constexpr std::uint32_t UINT32_SWAP_ORDER_LEN = 3;
static_assert(
    UINT32_SWAP_ORDER_LEN == INT32_SWAP_ORDER_LEN, "the Int32 and UInt32 column windows share one replay layout");

/**
 * @brief Map the word in @p reg, in place, onto SFPSWAP(VEC_MIN_MAX)'s sign-magnitude order (int32_to_swap_order or
 *        uint32_to_swap_order; NONE does nothing). from_swap_order undoes it.
 */
template <SwapOrder order, std::uint32_t reg>
inline void to_swap_order() {
    if constexpr (order == SwapOrder::INT32) {
        int32_to_swap_order<reg>();
    } else if constexpr (order == SwapOrder::UINT32) {
        uint32_to_swap_order<reg, false /*inverse*/>();
    }
}

/**
 * @brief Inverse of to_swap_order: restores the stored Int32 / UInt32 bits of a mapped result.
 */
template <SwapOrder order, std::uint32_t reg>
inline void from_swap_order() {
    if constexpr (order == SwapOrder::INT32) {
        int32_to_swap_order<reg>();  // its own inverse
    } else if constexpr (order == SwapOrder::UINT32) {
        uint32_to_swap_order<reg, true /*inverse*/>();
    }
}

/**
 * @brief Load one row operand into @p reg: masked for UInt16 in a 32-bit Dest, mapped by to_swap_order
 *        for the Int32 / UInt32 MAX/MIN rows.
 */
template <std::uint32_t reg, InstrModLoadStore INSTRUCTION_MODE, bool clear_high_bits, SwapOrder swap_order>
inline void load_row_operand(std::uint32_t addr) {
    load_and_clear_high_bits<clear_high_bits>(reg, INSTRUCTION_MODE, ADDR_MOD_3, addr);
    to_swap_order<swap_order, reg>();
}

/**
 * @brief Load data from upper and lower faces into LREG0-7
 * @tparam INSTRUCTION_MODE The instruction mode for load operations
 * @param upper_face_addr Base address of upper face (Face 0 or Face 1)
 * @param lower_face_addr Base address of lower face (Face 2 or Face 3)
 * @param column_offset Column offset for the current iteration
 */
template <InstrModLoadStore INSTRUCTION_MODE, bool clear_high_bits>
inline void load_face_data(std::uint32_t upper_face_addr, std::uint32_t lower_face_addr, std::uint32_t column_offset) {
    // Load upper face data (Face 0 or Face 1) into LREG0-3
    load_and_clear_high_bits<clear_high_bits>(
        p_sfpu::LREG0, INSTRUCTION_MODE, ADDR_MOD_3, upper_face_addr + column_offset);  // rows 0-3
    load_and_clear_high_bits<clear_high_bits>(
        p_sfpu::LREG1, INSTRUCTION_MODE, ADDR_MOD_3, upper_face_addr + column_offset + ROWS_PER_LOAD);  // rows 4-7
    load_and_clear_high_bits<clear_high_bits>(
        p_sfpu::LREG2, INSTRUCTION_MODE, ADDR_MOD_3, upper_face_addr + column_offset + 2 * ROWS_PER_LOAD);  // rows 8-11
    load_and_clear_high_bits<clear_high_bits>(
        p_sfpu::LREG3,
        INSTRUCTION_MODE,
        ADDR_MOD_3,
        upper_face_addr + column_offset + 3 * ROWS_PER_LOAD);  // rows 12-15

    // Load lower face data (Face 2 or Face 3) into LREG4-7
    load_and_clear_high_bits<clear_high_bits>(
        p_sfpu::LREG4, INSTRUCTION_MODE, ADDR_MOD_3, lower_face_addr + column_offset);  // rows 0-3
    load_and_clear_high_bits<clear_high_bits>(
        p_sfpu::LREG5, INSTRUCTION_MODE, ADDR_MOD_3, lower_face_addr + column_offset + ROWS_PER_LOAD);  // rows 4-7
    load_and_clear_high_bits<clear_high_bits>(
        p_sfpu::LREG6, INSTRUCTION_MODE, ADDR_MOD_3, lower_face_addr + column_offset + 2 * ROWS_PER_LOAD);  // rows 8-11
    load_and_clear_high_bits<clear_high_bits>(
        p_sfpu::LREG7,
        INSTRUCTION_MODE,
        ADDR_MOD_3,
        lower_face_addr + column_offset + 3 * ROWS_PER_LOAD);  // rows 12-15
}

/**
 * @brief Load all 16 rows of a single face into LREG0-3 (4 rows per LREG)
 * @tparam INSTRUCTION_MODE The instruction mode for load operations
 * @tparam clear_high_bits Whether to mask the garbage high bits on load (true for UInt16 in 32-bit dest)
 * @param face_addr Base address of face
 * @param column_offset Column offset for the current iteration: even columns (0) or odd columns (2) of the face
 * @tparam DST_LREG_BASE First of the four consecutive LREGs to load into (defaults to LREG0).
 */
template <InstrModLoadStore INSTRUCTION_MODE, bool clear_high_bits, std::uint32_t DST_LREG_BASE = p_sfpu::LREG0>
inline void load_face_data(std::uint32_t face_addr, std::uint32_t column_offset) {
    // Load the 4 row-groups into DST_LREG_BASE..DST_LREG_BASE+3. DST_LREG_BASE defaults to LREG0, but
    // callers can target LREG4 to feed a recorded swap buffer that operates on LREG4-7 directly, avoiding
    // a redundant LREG0-3 -> LREG4-7 shuffle.
    load_and_clear_high_bits<clear_high_bits>(
        DST_LREG_BASE + 0, INSTRUCTION_MODE, ADDR_MOD_3, face_addr + column_offset);  // rows 0-3
    load_and_clear_high_bits<clear_high_bits>(
        DST_LREG_BASE + 1, INSTRUCTION_MODE, ADDR_MOD_3, face_addr + column_offset + ROWS_PER_LOAD);  // rows 4-7
    load_and_clear_high_bits<clear_high_bits>(
        DST_LREG_BASE + 2, INSTRUCTION_MODE, ADDR_MOD_3, face_addr + column_offset + 2 * ROWS_PER_LOAD);  // rows 8-11
    load_and_clear_high_bits<clear_high_bits>(
        DST_LREG_BASE + 3, INSTRUCTION_MODE, ADDR_MOD_3, face_addr + column_offset + 3 * ROWS_PER_LOAD);  // rows 12-15
}

/**
 * @brief Integer divide-by-32 for column AVG, rounding toward zero
 * @tparam INSTRUCTION_MODE The load/store mode the column path runs under.
 * @tparam is_signed_int True for signed Int32, whose LREG0 holds a two's-complement sum; false for the
 *         unsigned formats (UInt32, UInt16), whose sum is an unsigned 32-bit value.
 *
 * Wormhole B0 only has a logical right shift, so the signed path takes the magnitude, shifts it and
 * restores the sign, while the unsigned path shifts directly. The average is left in
 * int_average_result_lreg<is_signed_int>(): LREG1 for the signed path, which keeps the original sum in
 * LREG0 for its sign check, and LREG0 otherwise. The arm must follow the data's
 * signedness, not the load mode: Int32 and UInt32 both load with INT32, and treating an unsigned
 * column sum with bit 31 set as negative returns a wrong, negated average (tt-metal#57509).
 */
template <bool is_signed_int>
constexpr std::uint32_t int_average_result_lreg() {
    return is_signed_int ? p_sfpu::LREG1 : p_sfpu::LREG0;
}

template <InstrModLoadStore INSTRUCTION_MODE, bool is_signed_int>
inline void perform_int_average() {
    // Both arms operate on the raw DEST word. INT32_2S_COMP would reinterpret a two's-complement
    // operand as sign-magnitude on load and store, turning every negative average into its magnitude.
    static_assert(
        INSTRUCTION_MODE != InstrModLoadStore::INT32_2S_COMP,
        "Integer AVG operates on raw two's-complement or unsigned words; do not load it with INT32_2S_COMP");

    if constexpr (is_signed_int) {
        // Two's-complement signed divide-by-32 (round toward zero): shift the magnitude, then negate
        // the lanes whose sum was negative. Integer SFPABS is a two's-complement abs (tt-isa SFPABS.md)
        // and leaves INT32_MIN as 0x80000000, which the logical shift still maps to 2^26 and the
        // negate to INT32_MIN / 32. The magnitude is built in LREG1 so LREG0 keeps the signed sum.
        TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPABS_MOD1_INT);                   // LREG1 = |x|
        TTI_SFPSHFT(-AVG_SHIFT_AMOUNT & AVG_SHIFT_MASK, p_sfpu::LREG1, p_sfpu::LREG1, 0b01);  // |x| >> 5 (divide by 32)
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);  // cc if the sum was negative
        TTI_SFPIADD(0, p_sfpu::LCONST_0, p_sfpu::LREG1, 6);               // Restore sign (2's-complement negate)
        TTI_SFPENCC(0, 0, 0, 0);
    } else {
        // Unsigned formats (UInt32, UInt16): a logical shift is already the exact divide.
        TTI_SFPSHFT(-AVG_SHIFT_AMOUNT & AVG_SHIFT_MASK, p_sfpu::LREG0, p_sfpu::LREG0, 0b01);
    }
}

// Programmable float constant register holding 1/32 (0.03125) for float AVG. Preloaded once by
// init_reduce_sum_avg (only when pool_type == AVG and the format is float), so the column AVG multiply
// in perform_reduce_col_sum_avg avoids rebuilding the constant via two SFPLOADI on every column group. Maps to LREG12
// on Wormhole B0 (sfpi::vConstFloatPrgm0); the float reduce path does not use the UInt16 high-bit mask, so this
// register is free to hold the constant across the whole reduce.
constexpr std::uint32_t AVG_RECIP_REG = p_sfpu::LREG12;

/**
 * @brief Row-average reciprocal (1 / num_cols) split into the two 16-bit halves an SFPLOADI accepts.
 *
 * A row reduction collapses every column of a row of tiles, so the average divides the row sum by
 * num_cols = 32 * block_ct_dim columns. The column path always divides by the fixed 32 rows of a
 * tile and can use the compile-time 1/32 constant the init preloads into the programmable float
 * const register; the row divisor instead depends on the runtime block_ct_dim. A runtime value
 * cannot be written into that programmable const register with a plain SFPLOADI (it requires a
 * config write), so the row path keeps the reciprocal in an ordinary working LREG and multiplies
 * with it directly (same idiom as the Welford's reciprocal load). This struct carries the precomputed
 * 16-bit halves so each divide site can reload the reciprocal into a scratch register.
 */
struct RowAvgReciprocal {
    std::uint16_t high16 = 0;
    std::uint16_t low16 = 0;
};

inline RowAvgReciprocal make_row_avg_reciprocal(std::uint32_t num_cols) {
    const FloatBits bits(1.0f / static_cast<float>(num_cols));
    return RowAvgReciprocal{bits.high16, bits.low16};
}

/**
 * @brief Load the row-average reciprocal into @p scratch_lreg (an SFPLOADI pair).
 */
inline void load_row_avg_reciprocal_into(std::uint32_t scratch_lreg, RowAvgReciprocal recip) {
    TT_SFPLOADI(scratch_lreg, sfpi::SFPLOADI_MOD0_UPPER, recip.high16);
    TT_SFPLOADI(scratch_lreg, sfpi::SFPLOADI_MOD0_LOWER, recip.low16);
}

// Float column SUM/AVG window, recorded by init_reduce_sum_avg: the 6-SFPADD full reduce at [0, 6), then the half
// reduce A1 A3 | A2 at [6, 9). The column body replays the half reduce in two pieces, [6, 8) and the A2 slot, and
// fills the latency slot between them with a load (static_assert next to the slot map).
constexpr std::uint32_t COL_SUM_FLOAT_HALF_START = 6;
constexpr std::uint32_t COL_SUM_FLOAT_A2_SLOT = 8;

/**
 * @brief Fills a float column SUM/AVG latency slot: the next face pair's lower-face load into @p lreg, or an SFPNOP
 *        on the last face pair (@p has_next false).
 */
template <InstrModLoadStore INSTRUCTION_MODE, bool clear_high_bits>
inline void load_next_lower_or_nop(const bool has_next, const std::uint32_t lreg, const std::uint32_t addr) {
    if (has_next) {
        load_and_clear_high_bits<clear_high_bits>(lreg, INSTRUCTION_MODE, ADDR_MOD_3, addr);
    } else {
        TTI_SFPNOP;
    }
}

template <
    PoolType pool_type,
    InstrModLoadStore INSTRUCTION_MODE,
    bool clear_high_bits,
    bool pack_low16,
    bool is_signed_int>
inline void perform_reduce_col_sum_avg() {
    // Determine if integer or float mode at compile time
    constexpr bool is_integer_mode =
        (INSTRUCTION_MODE == InstrModLoadStore::INT32 || INSTRUCTION_MODE == InstrModLoadStore::INT32_2S_COMP ||
         INSTRUCTION_MODE == InstrModLoadStore::UINT16);

    // Optimized column reduction: Reduce → Add → Transpose → HalfReduce
    // Instead of the naive Transpose → Reduce → Transpose → Reduce → Add approach, we first reduce
    // across registers, then add upper+lower faces (all 4 positions carry meaningful partial sums),
    // then transpose, then do a final half-reduce on LREG0-3 only. This eliminates one transpose
    // and halves the second reduction pass.
    // Float arm only: SFPADD / SFPMUL need a cycle before their result is read, which the original body paid
    // as SFPNOPs. SFPTRANSP consumes LREG4-7 too, so loads of the NEXT face pair's lower face cannot precede
    // it, but the latency slots after it (inside the half reduce after A3, after its final A2, and after the
    // AVG multiply) can each take one such load: the next iteration then issues 2 (SUM) or 3 (AVG) fewer
    // loads. The lower face of face pair 0 is loaded here in a prologue; the integer arm has no NOPs to fill
    // and keeps the plain order.
    if constexpr (!is_integer_mode) {
        load_face_data<INSTRUCTION_MODE, clear_high_bits, p_sfpu::LREG4>(LOWER_FACE_ADDRS[0], COLUMN_OFFSETS[0]);
    }

#pragma GCC unroll 4
    for (std::uint32_t i = 0; i < NUM_FACES; i++) {
        const std::uint32_t upper_face_addr = UPPER_FACE_ADDRS[i];
        const std::uint32_t lower_face_addr = LOWER_FACE_ADDRS[i];
        const std::uint32_t column_offset = COLUMN_OFFSETS[i];
        const bool has_next = (i + 1 < NUM_FACES);
        const std::uint32_t next_lower_base = has_next ? LOWER_FACE_ADDRS[i + 1] + COLUMN_OFFSETS[i + 1] : 0;
        if constexpr (is_integer_mode) {
            load_face_data<INSTRUCTION_MODE, clear_high_bits>(upper_face_addr, lower_face_addr, column_offset);
        } else {
            load_face_data<INSTRUCTION_MODE, clear_high_bits, p_sfpu::LREG0>(upper_face_addr, column_offset);
            if (i > 0) {
                // LREG4-5 (LREG4-6 for AVG) of this lower face were loaded in the previous iteration's latency slots.
                if constexpr (pool_type != PoolType::AVG) {
                    load_and_clear_high_bits<clear_high_bits>(
                        p_sfpu::LREG6,
                        INSTRUCTION_MODE,
                        ADDR_MOD_3,
                        lower_face_addr + column_offset + 2 * ROWS_PER_LOAD);
                }
                load_and_clear_high_bits<clear_high_bits>(
                    p_sfpu::LREG7, INSTRUCTION_MODE, ADDR_MOD_3, lower_face_addr + column_offset + 3 * ROWS_PER_LOAD);
            }
        }

        // Step 1: Tree-reduce across registers (LREG0-3→LREG0, LREG4-7→LREG4) without transpose.
        TTI_REPLAY(0, 6, 0, 0);

        // Step 2: Cross-face addition — all 4 positions carry meaningful partial sums.
        if constexpr (is_integer_mode) {
            TTI_SFPIADD(0, p_sfpu::LREG4, p_sfpu::LREG0, 4);  // LREG0 = upper + lower (int)
        } else {
            TTI_SFPNOP;  // Wait for LREG4 (2-cycle SFPADD latency)
            TTI_SFPADD(
                p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG0, 0);  // LREG0 = upper + lower (float)
            TTI_SFPNOP;                                                             // Wait for LREG0 before SFPTRANSP
        }

        // Step 3: Transpose to rearrange the 4 partial sums for final reduction
        TTI_SFPTRANSP(0 /*imm12_math*/, 0 /*lreg_c*/, 0 /*lreg_dest*/, 0 /*instr_mod1*/);

        // Step 4: Final tree-reduce across LREG0-3 only (LREG4-7 no longer needed).
        if constexpr (is_integer_mode) {
            TTI_REPLAY(0, 3, 0, 0);  // Reuse first 3 positions of sequential integer buffer (A1,A2,A3)
        } else {
            // Half reduce A1, A3 | A2: A2 reads A3's LREG0, and the SFPSTORE (SUM) or
            // SFPMUL (AVG) reads A2's, so each needs one slot in between. LREG4-7 are dead after the transpose,
            // so both slots take the next face pair's first lower loads instead of NOPs (NOPs on the last pair).
            TTI_REPLAY(COL_SUM_FLOAT_HALF_START, COL_SUM_FLOAT_A2_SLOT - COL_SUM_FLOAT_HALF_START, 0, 0);  // A1, A3
            load_next_lower_or_nop<INSTRUCTION_MODE, clear_high_bits>(has_next, p_sfpu::LREG4, next_lower_base);
            TTI_REPLAY(COL_SUM_FLOAT_A2_SLOT, 1, 0, 0);  // A2 -> LREG0
            load_next_lower_or_nop<INSTRUCTION_MODE, clear_high_bits>(
                has_next, p_sfpu::LREG5, next_lower_base + ROWS_PER_LOAD);
        }

        // Perform averaging if requested (different for int vs float)
        if constexpr (pool_type == PoolType::AVG) {
            if constexpr (is_integer_mode) {
                perform_int_average<INSTRUCTION_MODE, is_signed_int>();
            } else {
                // Multiply by the preloaded 1/32 (AVG_RECIP_REG); the store needs one cycle after it, which takes
                // the next face pair's third lower load (a NOP on the last face pair).
                TTI_SFPMUL(p_sfpu::LREG0, AVG_RECIP_REG, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
                load_next_lower_or_nop<INSTRUCTION_MODE, clear_high_bits>(
                    has_next, p_sfpu::LREG6, next_lower_base + 2 * ROWS_PER_LOAD);
            }
        }
        // Store the final column sum/average to the first row.
        // Mode 9 (SFPSTORE_MOD0_FMT_LO16) is only needed when the packer-visible OUTPUT is UInt16 in a
        // 32-bit dest: there the reduced value sits in the low 16 bits but the packer reads the high 16,
        // so we move low->high. When the output is a full 32-bit format (e.g. UInt32) the packer reads
        // the whole dest word, so we use the plain INSTRUCTION_MODE store even for UInt16 input.
        constexpr std::uint32_t STORE_MODE =
            pack_low16 ? 9u /* SFPSTORE_MOD0_FMT_LO16 */ : static_cast<std::uint32_t>(INSTRUCTION_MODE);
        constexpr std::uint32_t RESULT_LREG =
            (pool_type == PoolType::AVG && is_integer_mode) ? int_average_result_lreg<is_signed_int>() : p_sfpu::LREG0;
        TTI_SFPSTORE(RESULT_LREG, STORE_MODE, ADDR_MOD_3, upper_face_addr + column_offset);
    }
}

/**
 * @brief Rotate LREG1 and LREG5 right by one column, in place (one butterfly step for both pairs).
 */
inline void horizontal_reduce_rotate_step() {
    TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG5, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
}

/**
 * @brief LREG1 = ror1(LREG0), LREG5 = ror1(LREG4): the first rotate of every butterfly stage. SFPSHFT2
 *        SUBVEC_SHFLROR1 writes VD from VC and VD may differ from VC (tt-isa SFPSHFT2.md), so the stage reads
 *        the accumulator directly instead of copying it with SFPMOV first.
 */
inline void horizontal_reduce_rotate_first() {
    TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG4, p_sfpu::LREG5, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
}

// ============================================================================
// Replay buffer slot map
// ============================================================================
// cmath_common.h splits the per-thread 32-slot replay buffer: [0, ckernel::math::replay_buf_offset) = [0, 16) is the
// SFPU half and [16, 32) belongs to the FPU (matmul, the FPU reduce and transpose_dest record their bodies there at
// init and replay them per tile), so every window below ends at or below replay_buf_offset. All of them are recorded
// by init_reduce; no calculate records. One init serves REDUCE_COL and REDUCE_ROW, so each row window sits above the
// column window of the same init:
//
//   init                                       column window          row window
//   SUM / AVG, float                           tree-add [0, 9)        butterfly stage [10, 16)
//   SUM / AVG, integer                         tree-add [0, 6)        butterfly stage [9, 16)
//   MAX / MIN, float or 16-bit UInt16          LOADMACRO [0, 9)       butterfly stage [9, 16)
//   MAX / MIN, DISABLE_SFPLOADMACRO            manual swaps [0, 3)    butterfly stage [9, 16)
//   MAX / MIN, UInt16 in a 32-bit Dest         manual swaps [0, 3)    none (column only)
//   MAX / MIN, Int32 / UInt32                  2 maps + swaps [0, 9)  butterfly stage [9, 16)
//
// The manual column paths emit their once-per-tile cross-row reduce (emit_manual_col_reduce) inline.
//
// A row reduce replays what its init recorded, so it needs a fresh init_reduce after anything else records into the
// SFPU half. The float / 16-bit row MAX/MIN also runs the init's LOADMACRO sequences 0-2, so the same holds after
// anything that reprograms SFPLOADMACRO state (where, exp, unary / binary max_min, typecast, ...).
constexpr std::uint32_t COL_SUM_INT_REPLAY_LEN = 6;     // 6 SFPIADD; [0, 3) doubles as the half reduce
constexpr std::uint32_t COL_SUM_FLOAT_REPLAY_LEN = 9;   // 6 SFPADD full reduce + 3 SFPADD half reduce (A1 A3 | A2)
constexpr std::uint32_t COL_MAX_MANUAL_REPLAY_LEN = 3;  // 3 SFPSWAP: LREG4-7 -> LREG4
// Int32 / UInt32: map LREG6 and LREG7 into SFPSWAP's order, then the same 3-SFPSWAP chain at the window's tail.
constexpr std::uint32_t COL_MAX_INT32_REPLAY_LEN = 2 * INT32_SWAP_ORDER_LEN + COL_MAX_MANUAL_REPLAY_LEN;

// The LOADMACRO column MAX/MIN window: two more SFPAND when masking UInt16 high bits.
template <bool clear_high_bits>
constexpr std::uint32_t col_max_loadmacro_replay_len() {
    return clear_high_bits ? 11 : 9;
}

/**
 * @brief How a butterfly stage folds the rotated copies into the accumulators (LREG0 += LREG1, LREG4 += LREG5, or the
 *        compare-and-swap equivalent).
 */
enum class HorizontalFold { ADD_FLOAT, ADD_INT, MIN_MAX };

/**
 * @brief Fold the rotated copies into the accumulators. Wormhole forbids SFPIADD on the cycle after an SFPSHFT2
 *        SHFLROR1 (tt-isa SFPSHFT2.md scheduling list); SFPADD and SFPSWAP are not on that list, so only the integer
 *        add pays one SFPNOP. MIN_MAX keeps the extreme in LREG0 / LREG4 (direction = SFPCONFIG bit 8 at issue time).
 */
template <HorizontalFold fold>
inline void horizontal_reduce_fold() {
    if constexpr (fold == HorizontalFold::ADD_INT) {
        TTI_SFPNOP;
        TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 4);
        TTI_SFPIADD(0, p_sfpu::LREG5, p_sfpu::LREG4, 4);
    } else if constexpr (fold == HorizontalFold::ADD_FLOAT) {
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);
    } else {
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, 1);
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, 1);
    }
}

// One SFPSHFT2 per accumulator pair.
constexpr std::uint32_t HORIZONTAL_ROTATE_LEN = 2;

/**
 * @brief The MIN_MAX stage leads with one SFPNOP. Its first SFPSHFT2 always follows an SFPSWAP (the previous stage's
 *        fold, or the vertical swaps before the first stage), and on Wormhole an SFPSHFT2 right after an SFPSWAP can
 *        collide with the swap's second write and corrupt LRegs (tt-isa SFPSWAP.md, instruction scheduling). The
 *        hardware stalls one cycle after every SFPSWAP anyway, so the SFPNOP fills that slot and costs no cycle.
 */
template <HorizontalFold fold>
constexpr std::uint32_t horizontal_stage_lead_len() {
    return fold == HorizontalFold::MIN_MAX ? 1 : 0;
}

template <HorizontalFold fold>
constexpr std::uint32_t horizontal_fold_len() {
    return fold == HorizontalFold::ADD_INT ? 3 : 2;
}

/**
 * @brief The row butterfly-stage window, [A, s, F] = first rotate, one in-place rotate, fold: 6 slots, 7 for the
 *        integer add, and [N, A, s, F] (7 slots) for MIN_MAX. It ends at replay_buf_offset, directly above the column
 *        window of the same init.
 */
template <HorizontalFold fold>
constexpr std::uint32_t horizontal_stage_replay_len() {
    return horizontal_stage_lead_len<fold>() + 2 * HORIZONTAL_ROTATE_LEN + horizontal_fold_len<fold>();
}
template <HorizontalFold fold>
constexpr std::uint32_t horizontal_stage_replay_start() {
    return ckernel::math::replay_buf_offset - horizontal_stage_replay_len<fold>();
}

static_assert(
    COL_SUM_FLOAT_REPLAY_LEN <= horizontal_stage_replay_start<HorizontalFold::ADD_FLOAT>(),
    "float row SUM/AVG window overlaps the column tree-add window");
static_assert(
    COL_SUM_FLOAT_A2_SLOT + 1 == COL_SUM_FLOAT_REPLAY_LEN,
    "the float column half reduce must end with A2, which the column body replays on its own");
static_assert(
    COL_SUM_INT_REPLAY_LEN <= horizontal_stage_replay_start<HorizontalFold::ADD_INT>(),
    "integer row SUM window overlaps the column tree-add window");
// init_reduce_max_min is only instantiated without the UInt16 mask (that format takes the manual column path).
static_assert(
    col_max_loadmacro_replay_len<false>() <= horizontal_stage_replay_start<HorizontalFold::MIN_MAX>(),
    "row MAX/MIN window overlaps the column LOADMACRO window");
static_assert(
    COL_MAX_MANUAL_REPLAY_LEN <= horizontal_stage_replay_start<HorizontalFold::MIN_MAX>(),
    "row MAX/MIN window overlaps the manual column MAX/MIN window");
static_assert(
    col_max_loadmacro_replay_len<true>() <= ckernel::math::replay_buf_offset,
    "column windows must stay in the SFPU half of the replay buffer");

static_assert(
    COL_MAX_INT32_REPLAY_LEN <= horizontal_stage_replay_start<HorizontalFold::MIN_MAX>(),
    "Int32 / UInt32 row MAX/MIN window overlaps the Int32 / UInt32 column MAX/MIN window");

/**
 * @brief Records the butterfly-stage window. Called once from the init; never from a calculate.
 */
template <HorizontalFold fold>
inline void record_horizontal_reduce_stage() {
    TTI_REPLAY(horizontal_stage_replay_start<fold>(), horizontal_stage_replay_len<fold>(), 0, 1);
    if constexpr (horizontal_stage_lead_len<fold>() != 0) {
        TTI_SFPNOP;
    }
    horizontal_reduce_rotate_first();
    horizontal_reduce_rotate_step();
    horizontal_reduce_fold<fold>();
}

/**
 * @brief Butterfly stages replayed from pieces of the [A, s, F] window: ror1 = A F (2 REPLAY), ror2 = A s F (1),
 *        ror4 = A s, s, s F (3). Each folds the accumulator with a copy of itself rotated by 1, 2 or 4 columns.
 *        The MIN_MAX lead SFPNOP is replayed with every A.
 */
template <HorizontalFold fold>
inline void horizontal_stage_ror1() {
    constexpr std::uint32_t start = horizontal_stage_replay_start<fold>();
    constexpr std::uint32_t lead = horizontal_stage_lead_len<fold>();
    TTI_REPLAY(start, lead + HORIZONTAL_ROTATE_LEN, 0, 0);
    TTI_REPLAY(start + lead + 2 * HORIZONTAL_ROTATE_LEN, horizontal_fold_len<fold>(), 0, 0);
}

template <HorizontalFold fold>
inline void horizontal_stage_ror2() {
    TTI_REPLAY(horizontal_stage_replay_start<fold>(), horizontal_stage_replay_len<fold>(), 0, 0);
}

template <HorizontalFold fold>
inline void horizontal_stage_ror4() {
    constexpr std::uint32_t start = horizontal_stage_replay_start<fold>();
    constexpr std::uint32_t lead = horizontal_stage_lead_len<fold>();
    TTI_REPLAY(start, lead + 2 * HORIZONTAL_ROTATE_LEN, 0, 0);
    TTI_REPLAY(start + lead + HORIZONTAL_ROTATE_LEN, HORIZONTAL_ROTATE_LEN, 0, 0);
    TTI_REPLAY(start + lead + HORIZONTAL_ROTATE_LEN, HORIZONTAL_ROTATE_LEN + horizontal_fold_len<fold>(), 0, 0);
}

/**
 * @brief The ror4, ror2, ror1 butterfly over the two accumulators, once per 8-row group: 6 REPLAY, 20 instructions
 *        (23 for the integer add and for MIN_MAX). In: LREG0 / LREG4 = per-column partials of the two 4-row
 *        groups. Out: LREG0 / LREG4 = the 8-column result in every column, so no trailing "move to column 0"
 *        rotate. Clobbers LREG1 / LREG5 only.
 */
template <HorizontalFold fold>
inline void horizontal_reduce_butterfly() {
    horizontal_stage_ror4<fold>();
    horizontal_stage_ror2<fold>();
    horizontal_stage_ror1<fold>();
}

/**
 * @brief Horizontal SUM of the two accumulators (see horizontal_reduce_butterfly).
 */
template <bool is_integer_mode>
inline void horizontal_reduce() {
    horizontal_reduce_butterfly<is_integer_mode ? HorizontalFold::ADD_INT : HorizontalFold::ADD_FLOAT>();
}

/**
 * @brief Horizontal MAX/MIN of the two accumulators (see horizontal_reduce_butterfly). Direction = SFPCONFIG bit 8 at
 *        replay time.
 */
inline void horizontal_reduce_max() { horizontal_reduce_butterfly<HorizontalFold::MIN_MAX>(); }

/**
 * @brief Sets the SFPSWAP(VEC_MIN_MAX) direction in one instruction. SFPCONFIG with instr_mod1 = 1 writes
 *        LaneConfig from the immediate (the form _init_sfpu_config_reg() uses), so it also resets the rest
 *        of the register and clobbers no LREG. Bit 8 clear = MAX on the row paths, bit 8 set = MIN.
 */
template <bool invert>
inline void set_sfpswap_direction() {
    TTI_SFPCONFIG((invert ? 0x0100 : 0x0000) /*imm16_math*/, 0xF /*config_dest*/, 1 /*instr_mod1*/);
}

/**
 * @brief SFPSWAP direction for the manual column MAX/MIN paths, which read the LOW (VD) operand of each
 *        compare-and-swap: MAX inverts (bit 8 set), MIN is the default, the opposite of the row paths.
 *
 * Called on entry by calculate_reduce_max_min_uint16 (UInt16 in a 32-bit Dest, and every non-Int32 format
 * under DISABLE_SFPLOADMACRO) and calculate_reduce_max_min_int32_uint32_col, instead of trusting the init: under one
 * shared init a preceding row MAX/MIN leaves the row convention in place (tt-metal#58551).
 */
template <PoolType pool_type>
inline void set_manual_col_swap_direction() {
    set_sfpswap_direction<pool_type == PoolType::MAX>();
}

// The three SFPLOADMACRO sequences of the float / 16-bit MAX/MIN init (init_reduce_max_min). Sequence n runs
// InstructionTemplate[n], SFPSWAP(LREG_C, [VD]) with [VD] the register its load just wrote, on the Simple sub-unit.
// The column window uses the first two; the row path (load_and_reduce_row_group_loadmacro) uses LREG5 and LREG1.
constexpr std::uint32_t MAX_MIN_MACRO_SWAP_LREG4 = 0;  // SFPSWAP(LREG4, [VD])
constexpr std::uint32_t MAX_MIN_MACRO_SWAP_LREG5 = 1;  // SFPSWAP(LREG5, [VD])
constexpr std::uint32_t MAX_MIN_MACRO_SWAP_LREG1 = 2;  // SFPSWAP(LREG1, [VD])

/**
 * @brief SFPLOADMACRO form of load_and_reduce_row_group_vertical (float and 16-bit rows): the same result,
 *        LREG0 = extreme(rows r..r+3) and LREG4 = extreme(rows r+4..r+7) per SFPU column, with the previous
 *        group's two result stores folded into the issue slots the scheduled swaps leave free.
 *
 * Each 4-row half accumulates in LREG1 / LREG5: three of its four values are loaded by SFPLOADMACRO, whose
 * scheduled SFPSWAP(LREG1 / LREG5, [VD]) (macros 2 / 1) folds them in, and the fourth is plain-loaded into
 * LREG0 / LREG4 last and folded by the one issued SFPSWAP per half. A macro's SFPSWAP runs on the Simple sub-unit
 * the cycle after its SFPLOADMACRO, and the Simple and Round sub-units must be idle the cycle after that (tt-isa
 * SFPLOADMACRO.md), so every SFPLOADMACRO is followed by a load, a store or an SFPNOP. MAX/MIN over SFPSWAP's total
 * order does not depend on the pairing, so the result is bit-identical to the issued path.
 *
 * @tparam INSTRUCTION_MODE Load / store instruction mode (FP32, FP16B or LO16).
 * @tparam store_previous Store the previous group's LREG0 / LREG4 (at @p previous_first_row and 4 rows further)
 *         from inside this group. Without it, the slots take the last two loads and two SFPNOP pad the schedule.
 * @param first_row Dest row of the first 4-row half (left face; the right face is ROWS_PER_FACE further). The
 *        second half is 4 rows further.
 */
template <InstrModLoadStore INSTRUCTION_MODE, bool store_previous>
inline void load_and_reduce_row_group_loadmacro(
    std::uint32_t first_row, std::uint32_t previous_first_row, std::uint32_t result_store_mode) {
    // SFPLOADMACRO takes VD[1:0] in its first operand and VD[2] in the (unused) low bit of the address. Every row
    // address here is even, so adding the bit sets it; unlike an OR, the add folds into the constant row offset,
    // which keeps the multi-tile loop (runtime tile offset, RISC-issue-bound) from paying an extra op per macro.
    constexpr auto loadmacro_vd = [](std::uint32_t macro, std::uint32_t lreg) { return (macro << 2) | (lreg & 3); };
    constexpr auto loadmacro_addr_bit = [](std::uint32_t lreg) { return lreg >> 2; };
    const std::uint32_t second_row = first_row + 4;

    TT_SFPLOAD(p_sfpu::LREG1, INSTRUCTION_MODE, ADDR_MOD_3, first_row);
    TT_SFPLOADMACRO(
        loadmacro_vd(MAX_MIN_MACRO_SWAP_LREG1, p_sfpu::LREG2),
        INSTRUCTION_MODE,
        ADDR_MOD_3,
        (first_row + ROWS_PER_FACE) + loadmacro_addr_bit(p_sfpu::LREG2));
    TT_SFPLOAD(p_sfpu::LREG5, INSTRUCTION_MODE, ADDR_MOD_3, second_row);
    TT_SFPLOADMACRO(
        loadmacro_vd(MAX_MIN_MACRO_SWAP_LREG5, p_sfpu::LREG6),
        INSTRUCTION_MODE,
        ADDR_MOD_3,
        (second_row + ROWS_PER_FACE) + loadmacro_addr_bit(p_sfpu::LREG6));
    if constexpr (store_previous) {
        TT_SFPSTORE(p_sfpu::LREG0, result_store_mode, ADDR_MOD_3, previous_first_row);
    } else {
        TT_SFPLOAD(p_sfpu::LREG0, INSTRUCTION_MODE, ADDR_MOD_3, first_row + ROWS_PER_FACE + ODD_COLUMNS);
    }
    TT_SFPLOADMACRO(
        loadmacro_vd(MAX_MIN_MACRO_SWAP_LREG1, p_sfpu::LREG3),
        INSTRUCTION_MODE,
        ADDR_MOD_3,
        (first_row + ODD_COLUMNS) + loadmacro_addr_bit(p_sfpu::LREG3));
    if constexpr (store_previous) {
        TT_SFPSTORE(p_sfpu::LREG4, result_store_mode, ADDR_MOD_3, previous_first_row + 4);
    } else {
        TT_SFPLOAD(p_sfpu::LREG4, INSTRUCTION_MODE, ADDR_MOD_3, second_row + ROWS_PER_FACE + ODD_COLUMNS);
    }
    TT_SFPLOADMACRO(
        loadmacro_vd(MAX_MIN_MACRO_SWAP_LREG5, p_sfpu::LREG7),
        INSTRUCTION_MODE,
        ADDR_MOD_3,
        (second_row + ODD_COLUMNS) + loadmacro_addr_bit(p_sfpu::LREG7));
    if constexpr (store_previous) {
        TT_SFPLOAD(p_sfpu::LREG0, INSTRUCTION_MODE, ADDR_MOD_3, first_row + ROWS_PER_FACE + ODD_COLUMNS);
        TT_SFPLOAD(p_sfpu::LREG4, INSTRUCTION_MODE, ADDR_MOD_3, second_row + ROWS_PER_FACE + ODD_COLUMNS);
    } else {
        TTI_SFPNOP;  // the last macro's SFPSWAP (LREG5, LREG7) executes here
        TTI_SFPNOP;  // Simple/Round must be idle the cycle after a scheduled SFPSWAP
    }

    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG4, p_sfpu::LREG5, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
}

/**
 * @brief Loads one 8-row group of a tile into LREG0-7 and folds the left/right face columns of each 4-row half:
 *        LREG0 = extreme(rows r..r+3) and LREG4 = extreme(rows r+4..r+7), per SFPU column (8 columns each).
 *
 * The six compare-and-swaps are (0,2) (4,6) (1,3) (5,7) (0,1) (4,5), in that order. Float and 16-bit rows use
 * load_and_reduce_row_group_loadmacro instead, unless DISABLE_SFPLOADMACRO.
 * The Int32 / UInt32 rows (swap_order INT32 / UINT32) keep issued swaps: every operand must be mapped into SFPSWAP's
 * order (to_swap_order) after its load and before any swap reads it, which a load-scheduled swap cannot wait for.
 * Their init (init_reduce_max_min_int32_uint32) programs no LOADMACRO sequence. So does DISABLE_SFPLOADMACRO.
 *
 * @tparam INSTRUCTION_MODE Load instruction mode (FP32, FP16B or LO16; INT32 with a swap_order).
 * @tparam clear_high_bits Mask the garbage high bits of UInt16 in a 32-bit Dest on load.
 * @tparam swap_order INT32 / UINT32 map every load with to_swap_order.
 * @param first_row  Dest row of the first 4-row half (left face; the right face is ROWS_PER_FACE further).
 * @param second_row Dest row of the second 4-row half.
 */
template <InstrModLoadStore INSTRUCTION_MODE, bool clear_high_bits, SwapOrder swap_order>
inline void load_and_reduce_row_group_vertical(std::uint32_t first_row, std::uint32_t second_row) {
    load_row_operand<p_sfpu::LREG0, INSTRUCTION_MODE, clear_high_bits, swap_order>(first_row);
    load_row_operand<p_sfpu::LREG1, INSTRUCTION_MODE, clear_high_bits, swap_order>(first_row + ODD_COLUMNS);
    load_row_operand<p_sfpu::LREG2, INSTRUCTION_MODE, clear_high_bits, swap_order>(first_row + ROWS_PER_FACE);
    load_row_operand<p_sfpu::LREG3, INSTRUCTION_MODE, clear_high_bits, swap_order>(
        first_row + ROWS_PER_FACE + ODD_COLUMNS);
    load_row_operand<p_sfpu::LREG4, INSTRUCTION_MODE, clear_high_bits, swap_order>(second_row);
    load_row_operand<p_sfpu::LREG5, INSTRUCTION_MODE, clear_high_bits, swap_order>(second_row + ODD_COLUMNS);
    load_row_operand<p_sfpu::LREG6, INSTRUCTION_MODE, clear_high_bits, swap_order>(second_row + ROWS_PER_FACE);
    load_row_operand<p_sfpu::LREG7, INSTRUCTION_MODE, clear_high_bits, swap_order>(
        second_row + ROWS_PER_FACE + ODD_COLUMNS);

    // Vertical max: reduce left/right face pairs via compare-and-swap.
    // Two groups (LREG0-3 and LREG4-7) are interleaved so that each SFPSWAP
    // on independent registers hides the 2-cycle latency of the previous one.
    constexpr std::uint32_t MIN_MAX = sfpi::SFPSWAP_MOD1_VEC_MIN_MAX;
    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG0, p_sfpu::LREG2, MIN_MAX);
    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG4, p_sfpu::LREG6, MIN_MAX);  // hides LREG0/2 latency
    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG1, p_sfpu::LREG3, MIN_MAX);  // hides LREG4/6 latency
    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG5, p_sfpu::LREG7, MIN_MAX);  // hides LREG1/3 latency
    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG0, p_sfpu::LREG1, MIN_MAX);  // hides LREG5/7 latency; LREG1 ready
    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG4, p_sfpu::LREG5, MIN_MAX);  // hides LREG0/1 latency; LREG5 ready
}

/**
 * @brief Row-wise maximum reduction for a single 32x32 tile.
 *
 * Processes the tile in 2 face-pairs: (f0+f1) for tile rows 0-15, (f2+f3) for tile rows 16-31.
 * Each face-pair iteration processes 8 rows (two groups of 4 rows each).
 *
 * For each 8-row group:
 * 1. Load 4 rows from left face (even cols) and 4 rows from right face (odd cols) into LREG0-3
 * 2. Load the next 4 rows into LREG4-7 (with a swap_order, each loaded register is mapped into SFPSWAP's order)
 * 3. Use vertical SFPSWAP to reduce LREG pairs down (steps 1-3: load_and_reduce_row_group_vertical)
 * 4. Use horizontal_reduce_max to consolidate 8 SFPU columns into column 0
 * 5. Store the per-row max into column 0 (with map_back, mapped back to the stored bits first)
 * Float and 16-bit rows use load_and_reduce_row_group_loadmacro instead, which stores each group's results during the
 * next group and the last group's after the loop.
 *
 * @tparam INSTRUCTION_MODE Load/store instruction mode (FP32, FP16B or UINT16; INT32 with a swap_order).
 * @tparam clear_high_bits Whether to mask the garbage high bits on load (true for UInt16 in a 32-bit dest).
 * @tparam swap_order Int32 / UInt32 MAX/MIN: map every loaded operand into SFPSWAP's order with to_swap_order, so
 *         the same plain SFPSWAPs and the recorded butterfly stage reduce it correctly over the full range (INT32_MIN
 *         and bit-31-set UInt32 included). Requires INSTRUCTION_MODE == INT32 (raw words).
 * @tparam map_back With a swap_order, map the two results back (from_swap_order) before they are stored. False
 *         leaves the stored partials in SFPSWAP's order, for a cross-tile combine that compares them with plain
 *         SFPSWAPs.
 * @param tile_row_offset Base row offset for this tile in the dest register
 * @param result_store_mode SFPSTORE mode for the per-row result (plain instruction mode, or mode 9 for UInt16 output)
 */
template <
    InstrModLoadStore INSTRUCTION_MODE,
    bool clear_high_bits,
    SwapOrder swap_order = SwapOrder::NONE,
    bool map_back = (swap_order != SwapOrder::NONE)>
inline void perform_reduce_row_max_tile(std::uint32_t tile_row_offset, std::uint32_t result_store_mode) {
    static_assert(swap_order == SwapOrder::NONE || !clear_high_bits, "swap_order is for the 32-bit Int32/UInt32 rows");
    static_assert(swap_order != SwapOrder::NONE || !map_back, "map_back undoes a swap_order");
    static_assert(
        swap_order == SwapOrder::NONE || INSTRUCTION_MODE == InstrModLoadStore::INT32,
        "swap_order maps raw words; INT32_2S_COMP would convert them on load");
#ifndef DISABLE_SFPLOADMACRO
    if constexpr (!clear_high_bits && swap_order == SwapOrder::NONE) {
        // Dest rows of the four 8-row groups: two per face pair. Each group stores the previous group's results.
        constexpr std::uint32_t GROUP_FIRST_ROW[4] = {0, 8, 2 * ROWS_PER_FACE, 2 * ROWS_PER_FACE + 8};
        load_and_reduce_row_group_loadmacro<INSTRUCTION_MODE, false>(tile_row_offset, 0, result_store_mode);
        horizontal_reduce_max();
#pragma GCC unroll 3
        for (std::uint32_t group = 1; group < 4; group++) {
            load_and_reduce_row_group_loadmacro<INSTRUCTION_MODE, true>(
                tile_row_offset + GROUP_FIRST_ROW[group],
                tile_row_offset + GROUP_FIRST_ROW[group - 1],
                result_store_mode);
            horizontal_reduce_max();
        }
        TT_SFPSTORE(p_sfpu::LREG0, result_store_mode, ADDR_MOD_3, tile_row_offset + GROUP_FIRST_ROW[3]);
        TT_SFPSTORE(p_sfpu::LREG4, result_store_mode, ADDR_MOD_3, tile_row_offset + GROUP_FIRST_ROW[3] + 4);
        return;
    }
#endif
#pragma GCC unroll 2
    for (std::uint32_t face_pair = 0; face_pair < 2; face_pair++) {
        std::uint32_t face_pair_base = face_pair * 2 * ROWS_PER_FACE;

#pragma GCC unroll 2
        for (std::uint32_t row_group = 0; row_group < 2; row_group++) {
            std::uint32_t row_offset_first = row_group * 8;
            std::uint32_t row_offset_second = row_offset_first + 4;

            load_and_reduce_row_group_vertical<INSTRUCTION_MODE, clear_high_bits, swap_order>(
                tile_row_offset + face_pair_base + row_offset_first,
                tile_row_offset + face_pair_base + row_offset_second);

            // Horizontal max: consolidate 8 SFPU columns into column 0
            horizontal_reduce_max();

            // Map the two results back to the stored Int32 / UInt32 bits. Without map_back they stay mapped for the
            // cross-tile combine.
            if constexpr (map_back) {
                from_swap_order<swap_order, p_sfpu::LREG0>();
                from_swap_order<swap_order, p_sfpu::LREG4>();
            }

            // result_store_mode is mode 9 only when this per-tile store is the final packer-visible
            // result (single column tile); otherwise it is intermediate and stays in the low 16 bits.
            TT_SFPSTORE(
                p_sfpu::LREG0, result_store_mode, ADDR_MOD_3, tile_row_offset + face_pair_base + row_offset_first);
            TT_SFPSTORE(
                p_sfpu::LREG4, result_store_mode, ADDR_MOD_3, tile_row_offset + face_pair_base + row_offset_second);
        }
    }
}

template <InstrModLoadStore INSTRUCTION_MODE, bool clear_high_bits, bool is_avg = false>
inline void perform_reduce_row_sum_tile(
    std::uint32_t tile_row_offset,
    std::uint32_t result_store_mode,
    bool divide_now = false,
    RowAvgReciprocal recip = {}) {
    // Determine if integer or float mode at compile time
    constexpr bool is_integer_mode =
        (INSTRUCTION_MODE == InstrModLoadStore::INT32 || INSTRUCTION_MODE == InstrModLoadStore::INT32_2S_COMP ||
         INSTRUCTION_MODE == InstrModLoadStore::UINT16);

    // Process tile in 2 face-pairs: (f0+f1) for tile rows 0-15, (f2+f3) for tile rows 16-31
    // Each face-pair iteration processes 8 rows (two groups of 4 rows each)
    for (std::uint32_t face_pair = 0; face_pair < 2; face_pair++) {
        // Base offset for this face pair:
        // face_pair 0: faces 0+1 (dest rows 0-31)
        // face_pair 1: faces 2+3 (dest rows 32-63)
        std::uint32_t face_pair_base = face_pair * 2 * ROWS_PER_FACE;

        for (std::uint32_t row_group = 0; row_group < 2; row_group++) {
            // Within each face, process rows in groups of 8 (two sub-groups of 4)
            std::uint32_t row_offset_first = row_group * 8;          // 0 or 8
            std::uint32_t row_offset_second = row_offset_first + 4;  // 4 or 12

            // Load 4 rows from face 0 (or 2) and face 1 (or 3)
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG0, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_offset + face_pair_base + row_offset_first);
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG1, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_offset + face_pair_base + row_offset_first + 2);
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG2,
                INSTRUCTION_MODE,
                ADDR_MOD_3,
                tile_row_offset + face_pair_base + ROWS_PER_FACE + row_offset_first);
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG3,
                INSTRUCTION_MODE,
                ADDR_MOD_3,
                tile_row_offset + face_pair_base + ROWS_PER_FACE + row_offset_first + 2);

            // Load next 4 rows from face 0 (or 2) and face 1 (or 3)
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG4, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_offset + face_pair_base + row_offset_second);
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG5, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_offset + face_pair_base + row_offset_second + 2);
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG6,
                INSTRUCTION_MODE,
                ADDR_MOD_3,
                tile_row_offset + face_pair_base + ROWS_PER_FACE + row_offset_second);
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG7,
                INSTRUCTION_MODE,
                ADDR_MOD_3,
                tile_row_offset + face_pair_base + ROWS_PER_FACE + row_offset_second + 2);

            // Replay the full tree-reduce buffer (both int and float use 6 instructions)
            TTI_REPLAY(0, 6, 0, 0);

            // Horizontal reduction: consolidate all 8 SFPU columns into column 0 (interleaved for latency hiding)
            horizontal_reduce<is_integer_mode>();

            // For a single-column-tile AVG the per-tile sum is already the full row sum, so divide it
            // here (float-only path). When block_ct_dim > 1 the per-tile store is an intermediate
            // partial sum and the division is deferred to sum_first_columns_across_tiles instead.
            // The two results (first/second 4-row group) live in LREG0/LREG4; LREG2 is free after the
            // horizontal reduce and holds the reciprocal for the multiply.
            if constexpr (is_avg) {
                if (divide_now) {
                    load_row_avg_reciprocal_into(p_sfpu::LREG2, recip);
                    // The two SFPMULs cover each other's 2-cycle latency: the LREG4 multiply sits
                    // between the LREG0 multiply and the LREG0 store, and the first store sits
                    // between the LREG4 multiply and the LREG4 store, so no extra NOP is needed.
                    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
                    TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
                }
            }

            // result_store_mode is mode 9 (SFPSTORE_MOD0_FMT_LO16) only when this per-tile store is the
            // final, packer-visible result (single column tile); otherwise it is an intermediate store
            // re-loaded by the cross-tile accumulation and must stay in the low 16 bits.
            TT_SFPSTORE(
                p_sfpu::LREG0, result_store_mode, ADDR_MOD_3, tile_row_offset + face_pair_base + row_offset_first);
            TT_SFPSTORE(
                p_sfpu::LREG4, result_store_mode, ADDR_MOD_3, tile_row_offset + face_pair_base + row_offset_second);
        }
    }
}

/**
 * @brief Accumulates partial row sums from all tiles in a row of tiles in tensor into tile 0 of that row.
 *
 * After per-tile row reduction, each tile has partial row sums in its column 0.
 * This function accumulates those row sums across all tiles into tile_row_base (first tile in this row of tiles in
 * tensor). Each tile already has 8 partial row-sum results in column 0 (written by perform_reduce_row_sum_tile): 2
 * face-pairs × 2 row-groups × 2 sums per group (first 4 rows and next 4 rows of each 8-row group) = 8. They are stored
 * at row offsets 0, 4, 8, 12, 32, 36, 40, 44. Each result occupies 4 rows (one LREG).
 *
 * We process these 8 results in two batches of 4. For each batch:
 * - Load tile 0's four LREGs into LREG0-3 from the first batch's offsets.
 * - For each other tile, load its four LREGs at the same offsets into LREG4-7 and add into LREG0-3.
 * - Store LREG0-3 back to tile 0.
 * LREG4-7 hold the other tiles' data so loads and adds can be pipelined without NOPs.
 *
 * @tparam INSTRUCTION_MODE The load/store instruction mode
 * @param tile_row_base Base address of the first tile in this row of tiles
 * @param block_ct_dim Number of tiles along x axis of tensor (column tiles)
 */
template <InstrModLoadStore INSTRUCTION_MODE, bool clear_high_bits, bool pack_low16, bool is_avg = false>
inline void sum_first_columns_across_tiles(
    std::uint32_t tile_row_base, std::uint32_t block_ct_dim, RowAvgReciprocal recip = {}) {
    constexpr bool is_integer_mode =
        (INSTRUCTION_MODE == InstrModLoadStore::INT32 || INSTRUCTION_MODE == InstrModLoadStore::INT32_2S_COMP ||
         INSTRUCTION_MODE == InstrModLoadStore::UINT16);

    // Row offset for each of the 8 partial row-sum results (face 0: 0,4,8,12; face 2: 32,36,40,44)
    constexpr std::uint32_t RESULT_ROWS[8] = {0, 4, 8, 12, 32, 36, 40, 44};

    for (std::uint32_t batch = 0; batch < 2; batch++) {
        std::uint32_t base_idx = batch * 4;

        // Load tile 0's four LREGs at this batch's offsets (0,4,8,12 or 32,36,40,44) into LREG0-3
        load_and_clear_high_bits<clear_high_bits>(
            p_sfpu::LREG0, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 0]);
        load_and_clear_high_bits<clear_high_bits>(
            p_sfpu::LREG1, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 1]);
        load_and_clear_high_bits<clear_high_bits>(
            p_sfpu::LREG2, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 2]);
        load_and_clear_high_bits<clear_high_bits>(
            p_sfpu::LREG3, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 3]);

        // Accumulate from remaining tiles
        for (std::uint32_t t = 1; t < block_ct_dim; t++) {
            std::uint32_t tile_offset = tile_row_base + t * ROWS_PER_TILE;

            // Load tile t's four LREGs at the same offsets into LREG4-7
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG4, INSTRUCTION_MODE, ADDR_MOD_3, tile_offset + RESULT_ROWS[base_idx + 0]);
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG5, INSTRUCTION_MODE, ADDR_MOD_3, tile_offset + RESULT_ROWS[base_idx + 1]);
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG6, INSTRUCTION_MODE, ADDR_MOD_3, tile_offset + RESULT_ROWS[base_idx + 2]);
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG7, INSTRUCTION_MODE, ADDR_MOD_3, tile_offset + RESULT_ROWS[base_idx + 3]);

            // Add LREG4-7 into LREG0-3
            if constexpr (is_integer_mode) {
                TTI_SFPIADD(0, p_sfpu::LREG4, p_sfpu::LREG0, 4);
                TTI_SFPIADD(0, p_sfpu::LREG5, p_sfpu::LREG1, 4);
                TTI_SFPIADD(0, p_sfpu::LREG6, p_sfpu::LREG2, 4);
                TTI_SFPIADD(0, p_sfpu::LREG7, p_sfpu::LREG3, 4);
            } else {
                TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
                TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG1, 0);
                TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG2, 0);
                TTI_SFPADD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG3, 0);
            }
        }

        // LREG0-3 now hold the full per-row sum across all column tiles. For AVG (float-only path)
        // this is the point to divide by num_cols, before the final packer-visible store. LREG4 is
        // free after the accumulation loop and holds the reciprocal for the four multiplies.
        if constexpr (is_avg) {
            load_row_avg_reciprocal_into(p_sfpu::LREG4, recip);
            // The four SFPMULs cover each other's 2-cycle latency: at least two multiplies (and the
            // earlier stores) separate every multiply from the store that reads its result, so no
            // extra NOP is needed before the stores below.
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
            TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
            TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
            TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
        }

        // Store LREG0-3 back to tile 0. This is the final, packer-visible result, so it uses mode 9
        // (SFPSTORE_MOD0_FMT_LO16) only when the OUTPUT is UInt16 in a 32-bit dest (packer reads the
        // high 16 bits); a 32-bit output (e.g. UInt32) is stored with the plain INSTRUCTION_MODE.
        constexpr std::uint32_t STORE_MODE =
            pack_low16 ? 9u /* SFPSTORE_MOD0_FMT_LO16 */ : static_cast<std::uint32_t>(INSTRUCTION_MODE);
        TT_SFPSTORE(p_sfpu::LREG0, STORE_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 0]);
        TT_SFPSTORE(p_sfpu::LREG1, STORE_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 1]);
        TT_SFPSTORE(p_sfpu::LREG2, STORE_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 2]);
        TT_SFPSTORE(p_sfpu::LREG3, STORE_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 3]);
    }
}

/**
 * @brief Accumulates partial row maxima from all tiles in a row of tiles into tile 0.
 *
 * Mirrors sum_first_columns_across_tiles but uses SFPSWAP instead of SFPADD
 * to keep maximum values rather than sums.
 *
 * @tparam INSTRUCTION_MODE Load/store instruction mode (FP32, FP16B or UINT16).
 *         Int32 and UInt32 MAX/MIN do not use this helper; they take max_first_columns_across_tiles_int32_uint32.
 * @tparam clear_high_bits Whether to mask the garbage high bits on load (true for UInt16 in a 32-bit dest).
 * @tparam pack_low16 Whether the final store uses mode 9 (low->high 16-bit) for a UInt16 output.
 * @param tile_row_base Base address of the first tile in this row of tiles
 * @param block_ct_dim Number of tiles along x axis of tensor (column tiles)
 */
template <InstrModLoadStore INSTRUCTION_MODE, bool clear_high_bits, bool pack_low16>
inline void max_first_columns_across_tiles(std::uint32_t tile_row_base, std::uint32_t block_ct_dim) {
    constexpr std::uint32_t RESULT_ROWS[8] = {0, 4, 8, 12, 32, 36, 40, 44};

    for (std::uint32_t batch = 0; batch < 2; batch++) {
        std::uint32_t base_idx = batch * 4;

        load_and_clear_high_bits<clear_high_bits>(
            p_sfpu::LREG0, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 0]);
        load_and_clear_high_bits<clear_high_bits>(
            p_sfpu::LREG1, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 1]);
        load_and_clear_high_bits<clear_high_bits>(
            p_sfpu::LREG2, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 2]);
        load_and_clear_high_bits<clear_high_bits>(
            p_sfpu::LREG3, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 3]);

        for (std::uint32_t t = 1; t < block_ct_dim; t++) {
            std::uint32_t tile_offset = tile_row_base + t * ROWS_PER_TILE;

            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG4, INSTRUCTION_MODE, ADDR_MOD_3, tile_offset + RESULT_ROWS[base_idx + 0]);
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG5, INSTRUCTION_MODE, ADDR_MOD_3, tile_offset + RESULT_ROWS[base_idx + 1]);
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG6, INSTRUCTION_MODE, ADDR_MOD_3, tile_offset + RESULT_ROWS[base_idx + 2]);
            load_and_clear_high_bits<clear_high_bits>(
                p_sfpu::LREG7, INSTRUCTION_MODE, ADDR_MOD_3, tile_offset + RESULT_ROWS[base_idx + 3]);

            TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG4, 1);
            TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG5, 1);
            TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG6, 1);
            TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG7, 1);
        }

        // Final, packer-visible store: use mode 9 (SFPSTORE_MOD0_FMT_LO16) only when the OUTPUT is
        // UInt16 in a 32-bit dest (pack_low16); a 32-bit output keeps the plain INSTRUCTION_MODE store.
        constexpr std::uint32_t STORE_MODE =
            pack_low16 ? 9u /* SFPSTORE_MOD0_FMT_LO16 */ : static_cast<std::uint32_t>(INSTRUCTION_MODE);
        TT_SFPSTORE(p_sfpu::LREG0, STORE_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 0]);
        TT_SFPSTORE(p_sfpu::LREG1, STORE_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 1]);
        TT_SFPSTORE(p_sfpu::LREG2, STORE_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 2]);
        TT_SFPSTORE(p_sfpu::LREG3, STORE_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 3]);
    }
}

template <PoolType pool_type, InstrModLoadStore INSTRUCTION_MODE, bool clear_high_bits, bool pack_low16>
inline void perform_reduce_row_sum_avg(std::uint32_t block_ct_dim, std::uint32_t block_rt_dim) {
    static_assert(
        pool_type == PoolType::SUM || pool_type == PoolType::AVG,
        "perform_reduce_row_sum_avg only supports SUM and AVG pool types");

    // AVG divides each row sum by the number of reduced columns (32 per tile * block_ct_dim tiles).
    // The reciprocal is computed once and passed down to whichever step performs the final store.
    constexpr bool is_avg = (pool_type == PoolType::AVG);
    const RowAvgReciprocal recip = is_avg ? make_row_avg_reciprocal(32u * block_ct_dim) : RowAvgReciprocal{};

    // When there is a single column tile, the per-tile store is the final packer-visible result and must
    // use mode 9 only when the OUTPUT is UInt16 in a 32-bit dest (pack_low16). With multiple column tiles
    // the per-tile store is intermediate (re-loaded by sum_first_columns_across_tiles) and must stay in the
    // low 16 bits via INSTRUCTION_MODE; the final mode-9 (if any) is applied by the cross-tile store.
    const std::uint32_t tile_store_mode = (pack_low16 && block_ct_dim == 1)
                                              ? 9u /* SFPSTORE_MOD0_FMT_LO16 */
                                              : static_cast<std::uint32_t>(INSTRUCTION_MODE);

    // For AVG, the divide happens at the point the full row sum is known: in the per-tile reducer for a
    // single column tile, or in the cross-tile accumulation step for multiple column tiles.
    const bool divide_in_tile = is_avg && (block_ct_dim == 1);

    for (std::uint32_t i = 0; i < block_rt_dim; i++) {
        std::uint32_t tile_row_offset = ROWS_PER_TILE * block_ct_dim * i;

        // Step 1: Reduce each tile individually (horizontal reduction within each tile)
        for (std::uint32_t j = 0; j < block_ct_dim; j++) {
            std::uint32_t tile_offset = tile_row_offset + (ROWS_PER_TILE * j);
            perform_reduce_row_sum_tile<INSTRUCTION_MODE, clear_high_bits, is_avg>(
                tile_offset, tile_store_mode, divide_in_tile, recip);
        }

        // Step 2: Sum column 0 from all tiles in this row into tile 0's column 0 of this row
        if (block_ct_dim > 1) {
            sum_first_columns_across_tiles<INSTRUCTION_MODE, clear_high_bits, pack_low16, is_avg>(
                tile_row_offset, block_ct_dim, recip);
        }
    }
}

/**
 * @brief Row-wise maximum/minimum reduction across a block of tiles.
 *
 * For each row of tiles, reduces every tile individually via perform_reduce_row_max_tile,
 * then (if block_ct_dim > 1) accumulates the per-tile column-0 extrema across tiles using
 * compare-and-swap into tile 0's column 0.
 *
 * MAX and MIN share the entire compare-and-swap machinery (perform_reduce_row_max_tile,
 * horizontal_reduce_max, max_first_columns_across_tiles); the only difference is the SFPSWAP
 * comparator direction, set once here via SFPCONFIG bit 8 (0 = MAX, 1 = MIN). The data
 * representation seen by SFPSWAP (float, or the non-negative sign-magnitude range for UInt16)
 * is identical for MAX and MIN, so flipping bit 8 cleanly inverts the result for every format that
 * reaches here. Int32 and UInt32 MAX/MIN do not use this function; they take the dedicated
 * order-map path (perform_reduce_row_max_min_int32_uint32 / calculate_reduce_max_min_int32_uint32_col).
 *
 * @tparam pool_type MAX or MIN.
 * @tparam INSTRUCTION_MODE Load/store instruction mode (FP32, FP16B or UINT16)
 * @param block_ct_dim Number of tiles along x axis of tensor (column tiles)
 * @param block_rt_dim Number of tiles along y axis of tensor (row tiles)
 */
template <PoolType pool_type, InstrModLoadStore INSTRUCTION_MODE, bool clear_high_bits, bool pack_low16>
inline void perform_reduce_row_max_min(std::uint32_t block_ct_dim, std::uint32_t block_rt_dim) {
    static_assert(
        pool_type == PoolType::MAX || pool_type == PoolType::MIN,
        "perform_reduce_row_max_min only supports MAX and MIN pool types");

    // Set the SFPSWAP direction on entry instead of trusting the init: in a multi-axis reduce (e.g. ttir.max
    // dim=[1,2]) one shared init serves both passes, and a manual column path run before this one leaves the
    // opposite direction in the config register. One SFPCONFIG resets the register and sets bit 8 for MIN.
    set_sfpswap_direction<pool_type == PoolType::MIN>();

    // Nothing is recorded here: the horizontal reduce replays the stage window init_reduce recorded above the
    // column window (see the slot map), so a column reduce after a row reduce under one shared init still works.

    // Single column tile => per-tile store is the final packer-visible result, which uses mode 9 only
    // when the OUTPUT is UInt16 in a 32-bit dest (pack_low16); otherwise it is intermediate and stays
    // in the low 16 bits via INSTRUCTION_MODE.
    const std::uint32_t tile_store_mode = (pack_low16 && block_ct_dim == 1)
                                              ? 9u /* SFPSTORE_MOD0_FMT_LO16 */
                                              : static_cast<std::uint32_t>(INSTRUCTION_MODE);

    for (std::uint32_t i = 0; i < block_rt_dim; i++) {
        std::uint32_t tile_row_offset = ROWS_PER_TILE * block_ct_dim * i;

        for (std::uint32_t j = 0; j < block_ct_dim; j++) {
            std::uint32_t tile_offset = tile_row_offset + (ROWS_PER_TILE * j);
            perform_reduce_row_max_tile<INSTRUCTION_MODE, clear_high_bits>(tile_offset, tile_store_mode);
        }

        if (block_ct_dim > 1) {
            max_first_columns_across_tiles<INSTRUCTION_MODE, clear_high_bits, pack_low16>(
                tile_row_offset, block_ct_dim);
        }
    }
}

/**
 * @brief Int32 / UInt32 cross-tile row MAX/MIN combine. Mirrors max_first_columns_across_tiles, but the per-tile
 *        partials were stored still mapped into SFPSWAP's order (perform_reduce_row_max_tile without map_back), so
 *        plain SFPSWAPs combine them and only the four results are mapped back, once per batch.
 *
 * @tparam swap_order INT32 or UINT32.
 * @param tile_row_base Base address of the first tile in this row of tiles
 * @param block_ct_dim Number of tiles along x axis of tensor (column tiles)
 */
template <SwapOrder swap_order>
inline void max_first_columns_across_tiles_int32_uint32(std::uint32_t tile_row_base, std::uint32_t block_ct_dim) {
    static_assert(swap_order != SwapOrder::NONE, "the Int32 / UInt32 combine needs a swap order");
    constexpr InstrModLoadStore INSTRUCTION_MODE = InstrModLoadStore::INT32;
    constexpr std::uint32_t RESULT_ROWS[8] = {0, 4, 8, 12, 32, 36, 40, 44};

    for (std::uint32_t batch = 0; batch < 2; batch++) {
        std::uint32_t base_idx = batch * 4;

        TT_SFPLOAD(p_sfpu::LREG0, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 0]);
        TT_SFPLOAD(p_sfpu::LREG1, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 1]);
        TT_SFPLOAD(p_sfpu::LREG2, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 2]);
        TT_SFPLOAD(p_sfpu::LREG3, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 3]);

        for (std::uint32_t t = 1; t < block_ct_dim; t++) {
            std::uint32_t tile_offset = tile_row_base + t * ROWS_PER_TILE;

            TT_SFPLOAD(p_sfpu::LREG4, INSTRUCTION_MODE, ADDR_MOD_3, tile_offset + RESULT_ROWS[base_idx + 0]);
            TT_SFPLOAD(p_sfpu::LREG5, INSTRUCTION_MODE, ADDR_MOD_3, tile_offset + RESULT_ROWS[base_idx + 1]);
            TT_SFPLOAD(p_sfpu::LREG6, INSTRUCTION_MODE, ADDR_MOD_3, tile_offset + RESULT_ROWS[base_idx + 2]);
            TT_SFPLOAD(p_sfpu::LREG7, INSTRUCTION_MODE, ADDR_MOD_3, tile_offset + RESULT_ROWS[base_idx + 3]);

            TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG0, p_sfpu::LREG4, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
            TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG1, p_sfpu::LREG5, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
            TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG2, p_sfpu::LREG6, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
            TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG3, p_sfpu::LREG7, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        }

        // Map the four results back to the stored Int32 / UInt32 bits.
        from_swap_order<swap_order, p_sfpu::LREG0>();
        from_swap_order<swap_order, p_sfpu::LREG1>();
        from_swap_order<swap_order, p_sfpu::LREG2>();
        from_swap_order<swap_order, p_sfpu::LREG3>();

        TT_SFPSTORE(p_sfpu::LREG0, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 0]);
        TT_SFPSTORE(p_sfpu::LREG1, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 1]);
        TT_SFPSTORE(p_sfpu::LREG2, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 2]);
        TT_SFPSTORE(p_sfpu::LREG3, INSTRUCTION_MODE, ADDR_MOD_3, tile_row_base + RESULT_ROWS[base_idx + 3]);
    }
}

/**
 * @brief Int32 / UInt32 row MAX/MIN reduction across a block of tiles. Mirrors perform_reduce_row_max_min:
 *        the per-tile reduce is perform_reduce_row_max_tile with a swap_order (every load mapped into SFPSWAP's
 *        order, plain swaps, the butterfly stage init_reduce_max_min_int32_uint32 recorded), the cross-tile
 *        combine max_first_columns_across_tiles_int32_uint32. Correct over the full Int32 / UInt32 range.
 *
 * @tparam pool_type MAX or MIN.
 * @tparam swap_order INT32 or UINT32.
 * @param block_ct_dim Number of tiles along x axis of tensor (column tiles)
 * @param block_rt_dim Number of tiles along y axis of tensor (row tiles)
 */
template <PoolType pool_type, SwapOrder swap_order>
inline void perform_reduce_row_max_min_int32_uint32(std::uint32_t block_ct_dim, std::uint32_t block_rt_dim) {
    static_assert(
        pool_type == PoolType::MAX || pool_type == PoolType::MIN,
        "perform_reduce_row_max_min_int32_uint32 only supports MAX and MIN pool types");

    constexpr InstrModLoadStore INSTRUCTION_MODE = InstrModLoadStore::INT32;

    // Re-establish the SFPSWAP direction (see perform_reduce_row_max_min): MAX is the default (bit 8 = 0),
    // MIN sets bit 8. The mapped per-tile swaps and the cross-tile combine's swaps all obey this bit.
    set_sfpswap_direction<pool_type == PoolType::MIN>();

    // Int32/UInt32 MAX/MIN never widens to a UInt16 output, so the per-tile store always uses the plain mode.
    const std::uint32_t tile_store_mode = static_cast<std::uint32_t>(INSTRUCTION_MODE);

    for (std::uint32_t i = 0; i < block_rt_dim; i++) {
        std::uint32_t tile_row_offset = ROWS_PER_TILE * block_ct_dim * i;

        if (block_ct_dim > 1) {
            // The partials stay mapped; the combine compares them with plain SFPSWAPs and maps the results back.
            // Tiles advance through the Dest RWC counter, so the per-tile address does not depend on j.
            for (std::uint32_t j = 0; j < block_ct_dim; j++) {
                perform_reduce_row_max_tile<
                    INSTRUCTION_MODE,
                    false /*clear_high_bits*/,
                    swap_order,
                    false /*map_back*/>(tile_row_offset, tile_store_mode);
                // The INCRWC Dest field is 4 bits, so one tile step takes 4 x 15 + 4 rows.
                static_assert(4 * 15 + 4 == ROWS_PER_TILE, "INCRWC sequence must advance Dest by one tile");
                TTI_INCRWC(0, 15, 0, 0);
                TTI_INCRWC(0, 15, 0, 0);
                TTI_INCRWC(0, 15, 0, 0);
                TTI_INCRWC(0, 15, 0, 0);
                TTI_INCRWC(0, 4, 0, 0);
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
            max_first_columns_across_tiles_int32_uint32<swap_order>(tile_row_offset, block_ct_dim);
        } else {
            perform_reduce_row_max_tile<INSTRUCTION_MODE, false /*clear_high_bits*/, swap_order, true /*map_back*/>(
                tile_row_offset, tile_store_mode);
        }
    }
}

/**
 * @brief Runtime validation helper for supported data formats for reduce sfpu kernel
 */
constexpr bool is_supported_reduce_format(DataFormat format) {
    return format == DataFormat::Int32 || format == DataFormat::UInt32 || format == DataFormat::Float32 ||
           format == DataFormat::Float16_b || format == DataFormat::UInt16;
}

/**
 * @brief Configure address mode for SFPU reduce Max/Min kernel.
 * @param num_cols The number of columns in the tensor block of multiple tiles
 * @note One tile is 64 rows in dest
 */
inline void configure_addrmod_max_min(std::uint32_t num_cols) {
    // Reduction done on first tile before looping through the rest, so we look at num_cols - 1 tile
    std::uint32_t skip_rows = (num_cols - 1) * ROWS_PER_TILE;

    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = static_cast<std::int16_t>(skip_rows)},
    }
        .set(ADDR_MOD_5);

    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 16},
    }
        .set(ADDR_MOD_4);
}

// ============================================================================
// Init Reduce Kernels
// ============================================================================

/**
 * @brief Initialization for the manual (non-LOADMACRO) SFPU reduce MAX/MIN compare-and-swap path.
 *        Records a 3-instruction replay buffer that reduces LREG4-7 down to LREG4 via vertical
 *        compare-and-swaps. Used by the UInt16-in-32-bit-dest path (calculate_reduce_max_min_uint16) and by
 *        every non-Int32 format under DISABLE_SFPLOADMACRO, where the load and the swap are not fused into a
 *        LOADMACRO (for UInt16 the garbage high bits must be masked in between).
 *
 * @tparam INSTRUCTION_MODE The instruction mode (INT32 for UInt16 in 32-bit dest)
 * @tparam pool_type MAX or MIN; unused here. The direction is set on entry by the calculates
 *         (set_manual_col_swap_direction, set_sfpswap_direction) and read by the recorded swaps at replay time.
 */
template <InstrModLoadStore INSTRUCTION_MODE, PoolType pool_type>
inline void init_reduce_max_min_int32() {
    _init_sfpu_config_reg();

    TTI_REPLAY(0, COL_MAX_MANUAL_REPLAY_LEN, 0, 1);
    TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, 1);
    TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG5, 1);
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG4, 1);
}

/**
 * @brief Init for the Int32 and UInt32 MAX/MIN reduces, column and row.
 *        Writes the swap-order constants (LREG12 = 0x7FFFFFFF; LREG13 = 0x80000000 for UInt32) and records the
 *        column window at [0, 9) (map LREG6 and LREG7 with to_swap_order, then the LREG4-7 -> LREG4 plain SFPSWAP
 *        chain; the column path maps LREG4/5 itself) and, above it, the row butterfly-stage window (see the slot
 *        map). Used instead of the sign-magnitude (INT32_2S_COMP) path so INT32_MIN is handled correctly.
 *
 * No direction is set here: both Int32 / UInt32 MAX/MIN calculates set their own on entry
 * (calculate_reduce_max_min_int32_uint32_col, perform_reduce_row_max_min_int32_uint32), and the recorded swaps read it
 * at replay time.
 *
 * @tparam pool_type MAX or MIN; unused here.
 * @tparam swap_order INT32 or UINT32: the map recorded for LREG6/7.
 */
template <PoolType pool_type, SwapOrder swap_order>
inline void init_reduce_max_min_int32_uint32() {
    static_assert(swap_order != SwapOrder::NONE, "the Int32 / UInt32 init needs a swap order");
    _init_sfpu_config_reg();

    // Row loads and column faces are mapped with to_swap_order, which XORs with this constant (and, for UInt32,
    // first adds the second one).
    sfpi::vConstIntPrgm0 = INT32_SWAP_ORDER_MASK;
    if constexpr (swap_order == SwapOrder::UINT32) {
        sfpi::vConstIntPrgm1 = UINT32_SWAP_ORDER_BIT31;
    }

    // Two of the four per-face maps live in the window, so the column path issues 6 fewer instructions per face.
    // The transposed pass (emit_manual_col_reduce) is emitted inline.
    TTI_REPLAY(0, COL_MAX_INT32_REPLAY_LEN, 0, 1);
    to_swap_order<swap_order, p_sfpu::LREG6>();
    to_swap_order<swap_order, p_sfpu::LREG7>();
    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG7, p_sfpu::LREG6, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG6, p_sfpu::LREG5, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG5, p_sfpu::LREG4, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);

    record_horizontal_reduce_stage<HorizontalFold::MIN_MAX>();
}

/**
 * @brief Programs LOADMACRO sequence @p macro of the float / 16-bit MAX/MIN init: InstructionTemplate[macro] =
 *        SFPSWAP(@p lreg_c, [VD]) (written through the SFPSWAP VD = 12 + macro backdoor), run on the Simple sub-unit
 *        with no delay right after the load; no MAD, Round or Store stage.
 */
template <std::uint32_t macro, std::uint32_t lreg_c>
inline void program_max_min_swap_macro() {
    static_assert(macro < 4, "SFPLOADMACRO has four sequences");
    TTI_SFPSWAP(0 /*imm12_math*/, lreg_c, 12 + macro /*InstructionTemplate[macro]*/, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    constexpr std::uint32_t simple_bits = 0x80 /*enable*/ | (0 << 3) /*delay*/ | (4 + macro) /*template*/;
    constexpr std::uint32_t mad_bits = 0;
    // Round and Store bits (the upper half) are 0, so one zero-extending SFPLOADI writes the whole word. A half-word
    // SFPLOADI (Mod0 8 / 10) must not follow an SFPSWAP (upstream SFPSWAP.md), and the template write is one.
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_USHORT, (mad_bits << 8) | simple_bits);
    TTI_SFPCONFIG(0, 4 + macro, 0);
}

/**
 * @brief Initialization for SFPU reduce MAX/MIN kernel.
 *        Sets up the three LOADMACRO sequences (two for the column window, two for the row path, one shared),
 *        configures address modifiers, and records the column replay window.
 *        For MIN operations, inverts the swap direction by configuring the SFPU control register.
 *
 * @tparam INSTRUCTION_MODE The instruction mode for the float/unsigned formats that reach here: DEFAULT (FP32,
 * FP16B) or UINT16. Int32 and UInt32 MAX/MIN use init_reduce_max_min_int32_uint32, and UInt16 in a 32-bit Dest the
 * manual column path, instead, so it does not go through this init.
 * @tparam pool_type The PoolType enum value (MAX or MIN). MIN inverts the swap direction for minimum reduction.
 * @param num_cols The number of columns to process (typically 32 for a single tile, or multiple of 32 for block
 * operations)
 */
template <InstrModLoadStore INSTRUCTION_MODE, PoolType pool_type, bool clear_high_bits>
inline void init_reduce_max_min([[maybe_unused]] std::uint32_t num_cols) {
#ifdef DISABLE_SFPLOADMACRO
    init_reduce_max_min_int32<INSTRUCTION_MODE, pool_type>();
    return;
#endif

    // Reset the SFPU config and set the swap direction (MIN inverts) before defining the LOADMACRO sequences.
    // The LOADMACRO column path is the one path that trusts this init's direction.
    set_sfpswap_direction<pool_type == PoolType::MIN>();

    // LOADMACRO sequences 0 and 1 serve the column window, 1 and 2 the float / 16-bit row path
    // (load_and_reduce_row_group_loadmacro). The Int32 / UInt32 init (init_reduce_max_min_int32_uint32) programs
    // none of them.
    program_max_min_swap_macro<MAX_MIN_MACRO_SWAP_LREG4, p_sfpu::LREG4>();
    program_max_min_swap_macro<MAX_MIN_MACRO_SWAP_LREG5, p_sfpu::LREG5>();
    program_max_min_swap_macro<MAX_MIN_MACRO_SWAP_LREG1, p_sfpu::LREG1>();

    configure_addrmod_max_min(num_cols);

    // Record replay buffer for compare-and-swap operations
    // MAX uses LOADMACRO mechanism.
    // When clearing high bits (UInt16 in 32-bit dest), two extra SFPAND ops mask the garbage high bits
    // of the manually loaded face-1 columns (LREG0/LREG1) before the compare-and-swap, so the buffer
    // grows from 9 to 11 instructions.
    TTI_REPLAY(0, col_max_loadmacro_replay_len<clear_high_bits>(), 0, 1);
    TTI_INCRWC(0, 4, 0, 0);
    TTI_SFPLOADMACRO(5, INSTRUCTION_MODE, ADDR_MOD_3, 2);
    TTI_SFPLOAD(p_sfpu::LREG0, INSTRUCTION_MODE, ADDR_MOD_3, 16);
    TTI_SFPLOAD(p_sfpu::LREG1, INSTRUCTION_MODE, ADDR_MOD_3, 18);
    if constexpr (clear_high_bits) {
        TTI_SFPAND(0, CLEAR_REG, p_sfpu::LREG1, 0);
        TTI_SFPAND(0, CLEAR_REG, p_sfpu::LREG0, 0);
    }
    TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG1, 1);
    TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG0, 1);
    TTI_SFPLOADMACRO(0, INSTRUCTION_MODE, ADDR_MOD_3, 0);

    // Dummy loads to increment dest counters
    TTI_SFPLOAD(8, INSTRUCTION_MODE, ADDR_MOD_0, 0);
    TTI_SFPLOAD(8, INSTRUCTION_MODE, ADDR_MOD_1, 0);
}

/**
 * @brief Initialization for SFPU reduce SUM and AVG kernels, column and row.
 *        Records the column tree-add window and, above it, the row butterfly-stage window (see the slot map):
 *        Integer: 6 sequential instructions at [0, 6), first 3 reusable as half-reduce; row window [9, 16).
 *        Float: 6 interleaved instructions at [0, 6) + 3-slot half reduce (A1 A3 | A2) at [6, 9); row window
 *        [10, 16).
 *        Interleaving eliminates NOPs in the full reduce by using B operations to hide A's 2-cycle latency.
 *
 * @note The row SUM/AVG calculate replays the row window instead of recording it, so call this init again after
 *       anything else records into the SFPU half of the replay buffer.
 *
 * @tparam INSTRUCTION_MODE The instruction mode for integer and float formats: INT32, INT32_2S_COMP, UINT16, DEFAULT
 * (FP32, FP16B)
 * @tparam pool_type The PoolType enum value (SUM or AVG). AVG with a float format preloads the 1/32 constant.
 */
template <InstrModLoadStore INSTRUCTION_MODE, PoolType pool_type>
inline void init_reduce_sum_avg() {
    _init_sfpu_config_reg();

    // Determine if integer or float mode based on INSTRUCTION_MODE
    constexpr bool is_integer_mode =
        (INSTRUCTION_MODE == InstrModLoadStore::INT32 || INSTRUCTION_MODE == InstrModLoadStore::INT32_2S_COMP ||
         INSTRUCTION_MODE == InstrModLoadStore::UINT16);

    // Float AVG divides by 32 by multiplying by 1/32. Preload that constant once here (only when it is
    // actually needed: float AVG) into the programmable float const register AVG_RECIP_REG so
    // the column AVG multiply collapses to a single SFPMUL instead of rebuilding the constant with two
    // SFPLOADI on every column group. Integer AVG uses perform_int_average (shift) and pays nothing; SUM
    // never averages, so it pays nothing either.
    if constexpr (pool_type == PoolType::AVG && !is_integer_mode) {
        sfpi::vConstFloatPrgm0 = 0.03125f;
    }

    if constexpr (is_integer_mode) {
        // Integer replay buffer: 6 sequential instructions (1-cycle SFPIADD latency, no NOPs needed)
        // Positions 0-2 form a natural half-reduce for LREG0-3 (reusable via replay(0, 3))
        TTI_REPLAY(0, COL_SUM_INT_REPLAY_LEN, 0, 1);

        // Upper face column summation (LREG0-3)
        TTI_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG2, 4);  // LREG2 = LREG2 + LREG3
        TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG1, 4);  // LREG1 = LREG1 + LREG2
        TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 4);  // LREG0 = LREG0 + LREG1

        // Lower face column summation (LREG4-7)
        TTI_SFPIADD(0, p_sfpu::LREG7, p_sfpu::LREG6, 4);  // LREG6 = LREG6 + LREG7
        TTI_SFPIADD(0, p_sfpu::LREG6, p_sfpu::LREG5, 4);  // LREG5 = LREG5 + LREG6
        TTI_SFPIADD(0, p_sfpu::LREG5, p_sfpu::LREG4, 4);  // LREG4 = LREG4 + LREG5
    } else {
        // Float replay buffer: 9 instructions total
        // Positions 0-5: Full reduce, interleaved to eliminate NOPs (B hides A's 2-cycle latency)
        // Positions 6-8: Half reduce for LREG0-3 only (A1 A3 | A2), replayed in two pieces by the column body
        TTI_REPLAY(0, COL_SUM_FLOAT_REPLAY_LEN, 0, 1);

        // Full reduce (positions 0-5): interleaved upper/lower face summation
        TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, 0);  // A1
        TTI_SFPADD(p_sfpu::LREG6, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG6, 0);  // B1 (hides A1 latency)
        TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG1, 0);  // A2
        TTI_SFPADD(p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG5, 0);  // B2 (hides A2 latency)
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);  // A3
        TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);  // B3 (hides A3 latency)

        // Half reduce (positions 6-8): upper face only. Reorders A1/A3/A2 so A1 and A3 (disjoint outputs) issue
        // back-to-back; only A3's latency before A2 needs a slot, which is not recorded here: the column body
        // replays [6, 8) and [8, 9) separately and fills that slot with a load of the next face pair.
        TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, 0);  // A1
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);  // A3
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG0, 0);  // A2
    }

    // Row SUM/AVG butterfly-stage window, recorded once here (hoisted out of the per-tile row body).
    record_horizontal_reduce_stage<is_integer_mode ? HorizontalFold::ADD_INT : HorizontalFold::ADD_FLOAT>();
}

// ============================================================================
// Calculate Functions
// ============================================================================

/**
 * @brief The column register of the manual column MAX/MIN paths for face pair @p j (faces 0/2 or 1/3) and its even
 *        or @p odd columns. It collects that pair's partial (reduce_upper_face_in_place, fold_lower_face_partial),
 *        and row 0 of the same register holds the stored result after emit_manual_col_reduce.
 */
constexpr std::uint32_t manual_col_lreg(std::uint32_t j, std::uint32_t odd) { return p_sfpu::LREG0 + 2 * j + odd; }

/**
 * @brief Reduce the upper face of a face pair's columns straight into its column register @p lreg: load the 4 row
 *        groups into LREG lreg..lreg+3, map them, and run the 3-swap chain inline down to @p lreg (no LREG4-7 pass,
 *        no SFPMOV). The column registers are filled in order, LREG0 first, so lreg+1..lreg+3 are still free.
 */
template <std::uint32_t lreg, InstrModLoadStore INSTRUCTION_MODE, bool clear_high_bits, SwapOrder swap_order>
inline void reduce_upper_face_in_place(std::uint32_t face_addr, std::uint32_t column_offset) {
    static_assert(lreg + 3 <= p_sfpu::LREG7, "the upper face needs 4 consecutive LREGs");
    load_face_data<INSTRUCTION_MODE, clear_high_bits, lreg>(face_addr, column_offset);
    to_swap_order<swap_order, lreg>();
    to_swap_order<swap_order, lreg + 1>();
    to_swap_order<swap_order, lreg + 2>();
    to_swap_order<swap_order, lreg + 3>();
    TTI_SFPSWAP(0 /*imm12_math*/, lreg + 3, lreg + 2, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPSWAP(0 /*imm12_math*/, lreg + 2, lreg + 1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPSWAP(0 /*imm12_math*/, lreg + 1, lreg, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
}

/**
 * @brief Fold the lower-face partial that the recorded chain left in LREG4 into its column register @p lreg (the
 *        upper face of the same columns) with one SFPSWAP, which keeps the result in its VD like the chain.
 */
inline void fold_lower_face_partial(std::uint32_t lreg) {
    TT_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG4, lreg, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
}

/**
 * @brief The cross-row reduce of the manual column MAX/MIN paths, once per tile, in place on LREG0-3.
 *        In: the four column partials (4 row groups each) in LREG0-3. SFPTRANSP transposes LREG0-3 on their own (and
 *        LREG4-7, dead here), so row group r of every partial lands in LREG r; the 3-swap chain reduces them into
 *        LREG0, and the second SFPTRANSP returns partial k's result to row 0 of LREG k. The swaps read the direction at
 *        issue time.
 * @tparam swap_order The map of mapped partials (Int32 / UInt32), undone once on LREG0 while it holds all four
 *         results; NONE for the formats SFPSWAP orders directly.
 */
template <SwapOrder swap_order>
inline void emit_manual_col_reduce() {
    TTI_SFPTRANSP(0 /*imm12_math*/, 0 /*lreg_c*/, 0 /*lreg_dest*/, 0 /*instr_mod1*/);
    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG2, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPSWAP(0 /*imm12_math*/, p_sfpu::LREG1, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    if constexpr (swap_order != SwapOrder::NONE) {
        from_swap_order<swap_order, p_sfpu::LREG0>();
        // LREG1-3 become rows 1-3 of the stored rows, which a following reduce of the same tile reads (e.g. multidim
        // ColRowCol), so they must not stay mapped: fill them with the results.
        TTI_SFPMOV(0 /*imm12_math*/, p_sfpu::LREG0, p_sfpu::LREG1, 0 /*instr_mod1*/);
        TTI_SFPMOV(0 /*imm12_math*/, p_sfpu::LREG0, p_sfpu::LREG2, 0 /*instr_mod1*/);
        TTI_SFPMOV(0 /*imm12_math*/, p_sfpu::LREG0, p_sfpu::LREG3, 0 /*instr_mod1*/);
    }
    TTI_SFPTRANSP(0 /*imm12_math*/, 0 /*lreg_c*/, 0 /*lreg_dest*/, 0 /*instr_mod1*/);
}

/**
 * @brief Column-wise MAX/MIN reduction for UInt16 data in a 32-bit (fp32) dest, single 32x32 tile.
 *
 * The UInt16 datum lives in the low 16 bits of a 32-bit dest word with arbitrary garbage in the high
 * 16 bits, so every value must be masked (AND 0x0000FFFF) before it participates in a compare-and-swap.
 * The LOADMACRO pipeline used by calculate_reduce_max_min() fuses the load and the swap into a single
 * macro, leaving no place to clear the high bits in between; the garbage then dominates the integer
 * comparison and produces wrong minima/maxima for any non-constant input.
 *
 * Instead we use the same manual load/mask/swap structure as the Int32 path. Masked UInt16 values are
 * always non-negative, so a plain integer SFPSWAP orders them correctly (no sign-magnitude cast needed).
 * Each face is reduced to 4 rows and collected in LREG0-3, one register per column group: the upper face straight
 * into it, the lower face by the recorded LREG4-7 swap buffer and one fold swap. One cross-row reduce then runs in
 * place on LREG0-3 for the whole tile. Final, packer-visible results are written with SFPSTORE mode 9
 * (SFPSTORE_MOD0_FMT_LO16) so the packer reads the low bits.
 *
 * Reuses init_reduce_max_min_int32()'s 3-swap replay buffer; the swap direction is set on entry. Only a single
 * 32x32 tile is processed per call, matching the column-reduce driver which invokes the kernel per tile.
 *
 * @tparam INSTRUCTION_MODE The instruction mode (INT32 for UInt16 in 32-bit dest)
 * @tparam pool_type The pool type (MAX or MIN) to determine swap direction
 * @tparam reduce_dim The reduction dimension (currently only REDUCE_COL is supported)
 * @tparam clear_high_bits Whether to mask the garbage high bits on load (true for UInt16 in 32-bit dest)
 * @tparam pack_low16 Whether the final packer-visible store uses mode 9 (true for UInt16 OUTPUT in 32-bit dest)
 */
template <
    PoolType pool_type,
    ReduceDim reduce_dim,
    InstrModLoadStore INSTRUCTION_MODE,
    bool clear_high_bits,
    bool pack_low16>
inline void calculate_reduce_max_min_uint16() {
    static_assert(reduce_dim == ReduceDim::REDUCE_COL, "Only column reduction (REDUCE_COL) is currently supported");
    static_assert(
        pool_type == PoolType::MAX || pool_type == PoolType::MIN,
        "Only MAX and MIN pool types are supported for this function");

    // This path reads the low operand of every compare-and-swap, so MAX needs the inverted direction. Set it
    // here rather than trusting the init: a row MAX/MIN under the same init leaves the opposite convention.
    set_manual_col_swap_direction<pool_type>();

    constexpr std::uint32_t COLUMN_OFFSETS[4] = {0, 2, 0, 2};  // even, odd, even, odd
    constexpr std::uint32_t FACE_ADDRS[2][4] = {
        {0, 0, 32, 32},   // j=0: Face 0 and Face 2
        {16, 16, 48, 48}  // j=1: Face 1 and Face 3
    };

    // The row-0 result stores are packer-visible: mode 9 (SFPSTORE_MOD0_FMT_LO16) when the OUTPUT is UInt16 in a
    // 32-bit dest (pack_low16), so the packer reads the low 16 bits of the dest word, else the plain mode.
    constexpr std::uint32_t STORE_MODE =
        pack_low16 ? 9u /* SFPSTORE_MOD0_FMT_LO16 */ : static_cast<std::uint32_t>(INSTRUCTION_MODE);

    // Reduce each face within itself; the max/min of its 16 rows is left in the top 4 rows, collected in its column
    // register in LREG0-3 without a dest round-trip (a masked value stays masked through the swaps). The four upper
    // faces (f0, f1) go straight into their column registers, in register order.
    reduce_upper_face_in_place<manual_col_lreg(0, 0), INSTRUCTION_MODE, clear_high_bits, SwapOrder::NONE>(
        FACE_ADDRS[0][0], COLUMN_OFFSETS[0]);
    reduce_upper_face_in_place<manual_col_lreg(0, 1), INSTRUCTION_MODE, clear_high_bits, SwapOrder::NONE>(
        FACE_ADDRS[0][1], COLUMN_OFFSETS[1]);
    reduce_upper_face_in_place<manual_col_lreg(1, 0), INSTRUCTION_MODE, clear_high_bits, SwapOrder::NONE>(
        FACE_ADDRS[1][0], COLUMN_OFFSETS[0]);
    reduce_upper_face_in_place<manual_col_lreg(1, 1), INSTRUCTION_MODE, clear_high_bits, SwapOrder::NONE>(
        FACE_ADDRS[1][1], COLUMN_OFFSETS[1]);

    // The lower faces (f2, f3): masked load into LREG4-7, the recorded swap buffer, then fold into the column register.
    for (std::uint32_t j = 0; j < 2; j++) {
        for (std::uint32_t i = 2; i < NUM_FACES; i++) {
            load_face_data<INSTRUCTION_MODE, clear_high_bits, p_sfpu::LREG4>(FACE_ADDRS[j][i], COLUMN_OFFSETS[i]);

            TTI_REPLAY(0, 3, 0, 0);  // compare-and-swap reduce LREG4-7 -> LREG4

            fold_lower_face_partial(manual_col_lreg(j, i & 1));
        }
    }

    // Reduce the 4 row groups of all four column partials at once, in place on LREG0-3.
    emit_manual_col_reduce<SwapOrder::NONE>();

    for (std::uint32_t j = 0; j < 2; j++) {
        std::uint32_t top_face_addr = FACE_ADDRS[j][0];  // face 0 & 1 row-0 dst index
        TT_SFPSTORE(manual_col_lreg(j, 0), STORE_MODE, ADDR_MOD_3, top_face_addr);
        TT_SFPSTORE(manual_col_lreg(j, 1), STORE_MODE, ADDR_MOD_3, top_face_addr + ODD_COLUMNS);
    }
}

/**
 * @brief Column-wise MAX/MIN reduction for Int32 / UInt32, single 32x32 tile, correct over the full
 *        range (including INT32_MIN and bit-31-set UInt32).
 *
 * Same manual load/reduce/transpose structure as calculate_reduce_max_min_uint16, but the operands are
 * loaded with plain INT32 (bits preserved) and each loaded face is mapped with to_swap_order (lower faces: LREG4/5
 * inline, LREG6/7 in the replayed window), so the recorded 3-swap chain (init_reduce_max_min_int32_uint32), the face
 * folds (fold_lower_face_partial) and the cross-row reduce (emit_manual_col_reduce) are plain SFPSWAPs; the stored
 * results are mapped back with from_swap_order.
 *
 * Int32 / UInt32 MAX/MIN only supports a single tile (block_rt_dim == 1), which matches this single-tile kernel.
 *
 * @tparam pool_type MAX or MIN. MAX is the inverted swap direction here; it is set on entry, not taken from
 *         the init.
 * @tparam reduce_dim The reduction dimension; must be REDUCE_COL (column-wise) for this helper.
 * @tparam swap_order INT32 or UINT32: the map applied to every loaded face and undone before the store.
 */
template <PoolType pool_type, ReduceDim reduce_dim, SwapOrder swap_order>
inline void calculate_reduce_max_min_int32_uint32_col() {
    static_assert(reduce_dim == ReduceDim::REDUCE_COL, "Only column reduction (REDUCE_COL) is supported here");
    static_assert(swap_order != SwapOrder::NONE, "the Int32 / UInt32 column reduce needs a swap order");
    static_assert(
        pool_type == PoolType::MAX || pool_type == PoolType::MIN,
        "Only MAX and MIN pool types are supported for this function");

    constexpr InstrModLoadStore INSTRUCTION_MODE = InstrModLoadStore::INT32;

    // See calculate_reduce_max_min_uint16: the manual column path reads the low operand, so MAX inverts.
    set_manual_col_swap_direction<pool_type>();

    constexpr std::uint32_t COLUMN_OFFSETS[4] = {0, 2, 0, 2};  // even, odd, even, odd
    constexpr std::uint32_t FACE_ADDRS[2][4] = {
        {0, 0, 32, 32},   // j=0: Face 0 and Face 2
        {16, 16, 48, 48}  // j=1: Face 1 and Face 3
    };

    // Reduce each face within itself; the max/min of its 16 rows is left in the top 4 rows, collected in its column
    // register in LREG0-3 without a dest round-trip. Every loaded row group is mapped once; the collected partials
    // stay mapped through emit_manual_col_reduce. The four upper faces (f0, f1) go straight into their column
    // registers, in register order.
    reduce_upper_face_in_place<manual_col_lreg(0, 0), INSTRUCTION_MODE, false, swap_order>(
        FACE_ADDRS[0][0], COLUMN_OFFSETS[0]);
    reduce_upper_face_in_place<manual_col_lreg(0, 1), INSTRUCTION_MODE, false, swap_order>(
        FACE_ADDRS[0][1], COLUMN_OFFSETS[1]);
    reduce_upper_face_in_place<manual_col_lreg(1, 0), INSTRUCTION_MODE, false, swap_order>(
        FACE_ADDRS[1][0], COLUMN_OFFSETS[0]);
    reduce_upper_face_in_place<manual_col_lreg(1, 1), INSTRUCTION_MODE, false, swap_order>(
        FACE_ADDRS[1][1], COLUMN_OFFSETS[1]);

    // The lower faces (f2, f3): load into LREG4-7 (LREG6/7 mapped inside the window), the recorded window, then fold
    // into the column register.
    for (std::uint32_t j = 0; j < 2; j++) {
        for (std::uint32_t i = 2; i < NUM_FACES; i++) {
            load_face_data<INSTRUCTION_MODE, false, p_sfpu::LREG4>(FACE_ADDRS[j][i], COLUMN_OFFSETS[i]);
            to_swap_order<swap_order, p_sfpu::LREG4>();
            to_swap_order<swap_order, p_sfpu::LREG5>();

            TTI_REPLAY(0, COL_MAX_INT32_REPLAY_LEN, 0, 0);  // map LREG6/7, plain SFPSWAP reduce LREG4-7 -> LREG4

            fold_lower_face_partial(manual_col_lreg(j, i & 1));
        }
    }

    // Reduce the 4 row groups of all four (mapped) column partials at once, in place on LREG0-3, and map the results
    // back to the stored Int32 / UInt32 bits; inline: this init's window maps instead.
    emit_manual_col_reduce<swap_order>();

    for (std::uint32_t j = 0; j < 2; j++) {
        std::uint32_t top_face_addr = FACE_ADDRS[j][0];  // face 0 & 1 row-0 dst index
        TT_SFPSTORE(manual_col_lreg(j, 0), INSTRUCTION_MODE, ADDR_MOD_3, top_face_addr);
        TT_SFPSTORE(manual_col_lreg(j, 1), INSTRUCTION_MODE, ADDR_MOD_3, top_face_addr + ODD_COLUMNS);
    }
}

/**
 * @brief Column-wise maximum/minimum reduction kernel for SFPU reduce MAX/MIN operation.
 *        Processes a block of tiles vertically (block_height tiles stacked) and computes the maximum or minimum value
 *        for each of the columns across all rows in the block. The maximum/minimum values are placed into
 *        the first row of the output tile (row 0 of faces 0 and 1) in tilized format for each tile in the top row of
 * tiles in the block.
 *
 *        Algorithm:
 *        - Initializes LREG4-7 with the first face pair's data (even/odd columns from faces 0 and 1)
 *        - For each tile in the block, performs compare-and-swap operations using replay buffers to find maxima/minima
 *        - Uses SFPSWAP instruction for comparisons to determine maximum/minimum between two lregs storing column data
 *        - For MIN operations, swap direction is inverted (configured during init via SFPU control register)
 *        - Transposes and sorts results to align maxima/minima correctly across LREG4-7
 *        - Stores final maximum/minimum values to row 0 (32 datums across faces 0 and 1)
 *
 * @tparam pool_type The PoolType enum value (MAX or MIN). MIN uses inverted swap direction for minimum reduction.
 * @tparam reduce_dim The reduction dimension: REDUCE_COL for column-wise, REDUCE_ROW for row-wise (MAX and MIN).
 * @tparam INSTRUCTION_MODE The instruction mode for the float/unsigned formats that reach here: DEFAULT (FP32,
 * FP16B) or UINT16. Int32 and UInt32 MAX/MIN use the dedicated order-map path
 * (calculate_reduce_max_min_int32_uint32_col / perform_reduce_row_max_min_int32_uint32), and UInt16 in a 32-bit Dest
 * the manual column path (calculate_reduce_max_min_uint16), instead.
 * @param block_ct_dim Number of tiles along x axis (column tiles, default 1).
 * @param block_rt_dim Number of tiles along y axis (row tiles, default 1).
 */
template <
    PoolType pool_type,
    ReduceDim reduce_dim,
    InstrModLoadStore INSTRUCTION_MODE,
    bool clear_high_bits,
    bool pack_low16>
inline void calculate_reduce_max_min(
    [[maybe_unused]] const std::uint32_t block_ct_dim = 1, [[maybe_unused]] const std::uint32_t block_rt_dim = 1) {
    static_assert(
        reduce_dim == ReduceDim::REDUCE_COL ||
            ((pool_type == PoolType::MAX || pool_type == PoolType::MIN) && reduce_dim == ReduceDim::REDUCE_ROW),
        "Only column reduction (REDUCE_COL) and row MAX/MIN reduction (REDUCE_ROW with MAX/MIN) are supported");

#ifdef DISABLE_SFPLOADMACRO
    if constexpr (reduce_dim == ReduceDim::REDUCE_COL) {
        // LOADMACRO-disabled builds use the manual load/swap column reducer instead of recording
        // SFPLOADMACRO instructions in the generic column MAX/MIN path.
        calculate_reduce_max_min_uint16<pool_type, reduce_dim, INSTRUCTION_MODE, clear_high_bits, pack_low16>();
        return;
    }
#endif

    if constexpr (reduce_dim == ReduceDim::REDUCE_ROW) {
        static_assert(
            pool_type == PoolType::MAX || pool_type == PoolType::MIN,
            "Row MAX/MIN reduction (REDUCE_ROW) only supports MAX and MIN pool types here");
        perform_reduce_row_max_min<pool_type, INSTRUCTION_MODE, clear_high_bits, pack_low16>(
            block_ct_dim, block_rt_dim);
    } else {
        // The recorded replay buffer in init_reduce_max_min has two extra SFPAND ops when clearing
        // high bits, so the per-face-pair replay window grows accordingly.
        constexpr std::uint32_t replay_buffer_offset = clear_high_bits ? 9 : 7;
        constexpr std::uint32_t replay_buffer_next_face = clear_high_bits ? 10 : 8;

        // Initial loads: LREG4-7 will hold maximum values across F0 and F1
        TTI_SFPLOAD(p_sfpu::LREG4, INSTRUCTION_MODE, ADDR_MOD_3, 0);
        TTI_SFPLOAD(p_sfpu::LREG5, INSTRUCTION_MODE, ADDR_MOD_3, 2);
        TTI_SFPLOAD(p_sfpu::LREG6, INSTRUCTION_MODE, ADDR_MOD_3, 16);
        TTI_SFPLOAD(p_sfpu::LREG7, INSTRUCTION_MODE, ADDR_MOD_3, 18);

        // First tile processing (F0, F1, F2, F3)
        TTI_REPLAY(0, replay_buffer_offset, 0, 0);
        TTI_REPLAY(0, replay_buffer_offset, 0, 0);
        TTI_REPLAY(0, replay_buffer_next_face, 0, 0);

        TTI_REPLAY(0, replay_buffer_offset, 0, 0);
        TTI_REPLAY(0, replay_buffer_offset, 0, 0);
        TTI_REPLAY(0, replay_buffer_offset, 0, 0);
        TTI_REPLAY(0, replay_buffer_next_face + 1, 0, 0);

        // Remaining tiles
        for (std::uint32_t i = 0; i < block_rt_dim - 1; i++) {
            TTI_REPLAY(0, replay_buffer_offset, 0, 0);
            TTI_REPLAY(0, replay_buffer_offset, 0, 0);
            TTI_REPLAY(0, replay_buffer_offset, 0, 0);
            TTI_REPLAY(0, replay_buffer_next_face, 0, 0);

            TTI_REPLAY(0, replay_buffer_offset, 0, 0);
            TTI_REPLAY(0, replay_buffer_offset, 0, 0);
            TTI_REPLAY(0, replay_buffer_offset, 0, 0);
            TTI_REPLAY(0, replay_buffer_next_face + 1, 0, 0);
        }

        // Reset dest RWC counter
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

        // Finalize: Sort and store maximum/minimum values to row 0
        TTI_SFPTRANSP(0 /*imm12_math*/, 0 /*lreg_c*/, 0 /*lreg_dest*/, 0 /*instr_mod1*/);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG7, 1);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG6, 1);
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, 1);
        TTI_SFPTRANSP(0 /*imm12_math*/, 0 /*lreg_c*/, 0 /*lreg_dest*/, 0 /*instr_mod1*/);

        // Store results to first row.
        // For UInt16 OUTPUT in a 32-bit dest the reduced value lives in the low 16 bits of the LREG, but
        // the packer reads the high 16 bits of the dest word. SFPSTORE mode 9 (SFPSTORE_MOD0_FMT_LO16)
        // writes the low 16 bits into the half the packer consumes; a 32-bit output keeps the plain store.
        constexpr std::uint32_t STORE_MODE =
            pack_low16 ? 9u /* SFPSTORE_MOD0_FMT_LO16 */ : static_cast<std::uint32_t>(INSTRUCTION_MODE);
        TTI_SFPSTORE(p_sfpu::LREG4, STORE_MODE, ADDR_MOD_3, 0);
        TTI_SFPSTORE(p_sfpu::LREG5, STORE_MODE, ADDR_MOD_3, 2);
        TTI_SFPSTORE(p_sfpu::LREG6, STORE_MODE, ADDR_MOD_3, 16);
        TTI_SFPSTORE(p_sfpu::LREG7, STORE_MODE, ADDR_MOD_3, 18);
    }
}

/**
 * @brief Column-wise sum/average reduction kernel for SFPU reduce SUM and AVG operations.
 *        Computes the sum or average of each column, placing the 32 output values into the first row
 *        of the output tile (row 0 of faces 0 and 1).
 *
 *        Uses a 4-iteration approach that processes vertically aligned face pairs (0+2, 1+3) to optimize
 *        column operations and minimize load/store operations. Each iteration handles 8 columns using
 *        transpose operations and replay buffers for tree reduction.
 *
 *        For AVG mode: signed Int32 divides by 32 with a magnitude, logical shift and sign restore; the
 *        unsigned formats (UInt32, UInt16) use a plain logical shift; float formats multiply by 1/32.
 *
 * @tparam pool_type The reduction operation, currently supported: (SUM, AVG)
 * @tparam reduce_dim REDUCE_COL (all formats) or REDUCE_ROW (SUM all formats; AVG float formats only)
 * @tparam INSTRUCTION_MODE The instruction mode for integer and float formats: INT32, INT32_2S_COMP, UINT16, DEFAULT
 * (FP32, FP16B)
 * @tparam is_signed_int True when the reduce format is signed (Int32). Passed separately from INSTRUCTION_MODE
 * because UInt32 shares the INT32 mode; see perform_int_average().
 */
template <
    PoolType pool_type,
    ReduceDim reduce_dim,
    InstrModLoadStore INSTRUCTION_MODE,
    bool clear_high_bits,
    bool pack_low16,
    bool is_signed_int>
inline void calculate_reduce_sum_avg(std::uint32_t block_ct_dim, std::uint32_t block_rt_dim) {
    static_assert(
        pool_type == PoolType::SUM || pool_type == PoolType::AVG,
        "Only SUM and AVG pool types are currently supported on SFPU");

    // Integer vs float is determined by the load/store mode. Row AVG divides the row sum by the
    // (runtime) column count, which is only exact via a reciprocal multiply for float formats; an
    // integer row AVG by an arbitrary column count would need a general integer divide and is not
    // supported (integer AVG stays column-only, where the divisor is the fixed 32 rows of a tile).
    constexpr bool is_integer_mode =
        (INSTRUCTION_MODE == InstrModLoadStore::INT32 || INSTRUCTION_MODE == InstrModLoadStore::INT32_2S_COMP ||
         INSTRUCTION_MODE == InstrModLoadStore::UINT16);

    // Compile-time assertions to restrict to currently supported operations
    static_assert(
        reduce_dim == ReduceDim::REDUCE_COL ||
            (reduce_dim == ReduceDim::REDUCE_ROW &&
             (pool_type == PoolType::SUM || (pool_type == PoolType::AVG && !is_integer_mode))),
        "Row reduction (REDUCE_ROW) supports SUM (all formats) and AVG (float formats only)");

    // Supported instruction modes for SFPU reduce sum/avg (integer and float)
    constexpr bool is_supported_reduce_instr_mode =
        (is_integer_mode || INSTRUCTION_MODE == InstrModLoadStore::DEFAULT ||
         INSTRUCTION_MODE == InstrModLoadStore::FP32 || INSTRUCTION_MODE == InstrModLoadStore::FP16B);
    static_assert(
        is_supported_reduce_instr_mode,
        "INSTRUCTION_MODE must be one of: INT32, INT32_2S_COMP, UINT16, DEFAULT, FP32, FP16B");

    if constexpr (reduce_dim == ReduceDim::REDUCE_COL) {
        perform_reduce_col_sum_avg<pool_type, INSTRUCTION_MODE, clear_high_bits, pack_low16, is_signed_int>();
    } else {
        perform_reduce_row_sum_avg<pool_type, INSTRUCTION_MODE, clear_high_bits, pack_low16>(
            block_ct_dim, block_rt_dim);
    }
    // For column reductions: sums are stored horizontally in the first row of tensor in dest reg
    // For row reductions: sums are stored vertically in the first column of tensor in dest reg
}

// ============================================================================
// Public API
// ============================================================================

/**
 * @brief Unified reduction init kernel wrapper for SFPU reduce kernel.
 *        Determines the instruction mode from format, then dispatches to the appropriate init kernel. One init serves
 *        REDUCE_COL and REDUCE_ROW: it records the column window and, for the row paths that replay one, the row
 *        butterfly-stage window above it, all in the SFPU half [0, 16) of the replay buffer (see the slot map).
 * @note Writes reduce state that calculate_reduce reads: the SFPU half of the replay buffer, the SFPU config register
 *       (LOADMACRO sequences and the swap direction) and, depending on format and pool type, LREG12 (the UInt16 mask,
 *       the float column AVG 1/32, or the Int32 / UInt32 swap-order constant) and, for UInt32 MAX/MIN only, LREG13
 *       (0x80000000 for uint32_to_swap_order). Another SFPU op's init between this and calculate_reduce breaks it,
 *       so call it again after anything else records into the SFPU half or writes those registers (a Prgm0/Prgm1
 *       write at calculate time included). The float / 16-bit MAX/MIN, row as well as column, run the init's
 *       LOADMACRO sequences 0-2 and templates, so an init that reprograms SFPLOADMACRO state in between breaks it too.
 * @tparam pool_type The reduction operation, currently supported: (SUM, AVG, MAX)
 * @tparam format The data format, currently supported: (Int32, UInt32, UInt16, Float32, Float16_b)
 * @param block_ct_dim Block dimension (used for MAX reduction to specify number of columns, default is 1 for single
 * tile)
 */
template <PoolType pool_type, DataFormat format, bool is_fp32_dest_accum_en>
inline void init_reduce(std::uint32_t block_ct_dim = 1) {
    math::reset_counters(p_setrwc::SET_ABD_F);
    static_assert(
        is_supported_reduce_format(format),
        "Unsupported data format. Supported formats: Int32, UInt32, UInt16, Float32, Float16_b");

    // Int32 DEST holds two's-complement for every reduction.
    // SUM and AVG load with plain INT32 so the word reaches SFPIADD (a two's-complement adder) unchanged;
    // INT32_2S_COMP applies SignMagToTwosComp on load and would corrupt two's-complement negatives.
    // Int32 MAX/MIN dispatch to init_reduce_max_min_int32_uint32 below (plain INT32 load, swap-order map,
    // plain SFPSWAP, correct over the full range including INT32_MIN), so they do not use INSTRUCTION_MODE here.
    constexpr InstrModLoadStore INSTRUCTION_MODE = (format == DataFormat::Float16_b)
                                                       ? InstrModLoadStore::DEFAULT
                                                       : GetSfpLoadStoreInstrMod<format, is_fp32_dest_accum_en>();

    // Garbage high bits need to be cleared when loading UInt16 data from a 32-bit (fp32) dest word.
    constexpr bool clear_high_bits = (is_fp32_dest_accum_en && format == DataFormat::UInt16);

    // Int32 / UInt32 MAX/MIN use a dedicated order-map path (correct over the full range, including INT32_MIN and
    // bit-31-set UInt32) instead of the sign-magnitude INT32_2S_COMP path: every loaded operand is mapped into
    // SFPSWAP's order (to_swap_order) and the swaps are plain. The column reduce consumes the maps + chain window
    // and the row reduce the butterfly-stage window, both recorded by init_reduce_max_min_int32_uint32 below.
    constexpr bool int32_max_min =
        ((format == DataFormat::Int32 || format == DataFormat::UInt32) &&
         (pool_type == PoolType::MAX || pool_type == PoolType::MIN));

    if constexpr (clear_high_bits) {
        // CLEAR_REG (sfpi::vConstIntPrgm0 / LREG12) holds the mask used by SFPLOAD_EXT to clear high bits.
        sfpi::vConstIntPrgm0 = 0x0000FFFF;
    }

    // Dispatch to appropriate PoolType init
    if constexpr (pool_type == PoolType::MAX || pool_type == PoolType::MIN) {
        if constexpr (int32_max_min) {
            init_reduce_max_min_int32_uint32<
                pool_type,
                format == DataFormat::UInt32 ? SwapOrder::UINT32 : SwapOrder::INT32>();
        } else if constexpr (clear_high_bits) {
            // UInt16 in 32-bit dest uses the manual (non-LOADMACRO) compare-and-swap path so the
            // garbage high bits can be masked before each swap. It records the manual 3-swap replay
            // buffer; the calculate sets the swap direction on entry. That format is column-only
            // (calculate_reduce_max_min_uint16), so no row window is recorded.
            init_reduce_max_min_int32<INSTRUCTION_MODE, pool_type>();
        } else {
            init_reduce_max_min<INSTRUCTION_MODE, pool_type, false>(block_ct_dim);
            // Hoisted out of perform_reduce_row_max_min: the row butterfly-stage window is recorded once here.
            record_horizontal_reduce_stage<HorizontalFold::MIN_MAX>();
        }
    } else if constexpr (pool_type == PoolType::SUM || pool_type == PoolType::AVG) {
        init_reduce_sum_avg<INSTRUCTION_MODE, pool_type>();
    } else {
        static_assert(
            pool_type == PoolType::SUM || pool_type == PoolType::AVG || pool_type == PoolType::MAX,
            "Unsupported pool_type. Currently supported: SUM, AVG, MAX");
    }
}

/**
 * @brief Unified reduction kernel wrapper for a 32x32 tile.
 *        Determines the instruction mode from format, then dispatches to the appropriate reduction kernel.
 * @tparam pool_type The reduction operation, currently supported: (SUM, AVG, MAX, MIN)
 * @tparam reduce_dim REDUCE_COL (all pools/formats) or REDUCE_ROW (SUM/MAX/MIN all formats; AVG float formats only)
 * @tparam format The INPUT data format, currently supported: (Int32, UInt32, UInt16, Float32, Float16_b). Drives the
 *         instruction mode and load-time high-bit masking.
 * @tparam output_format The packer-visible OUTPUT data format (defaults to @p format). Drives the final store mode:
 *         UInt16 output in a 32-bit dest is stored via mode 9 (low->high 16-bit swap), while a 32-bit output (e.g.
 *         UInt32) is stored with the plain instruction mode. This lets UInt16 input be summed into a UInt32 output
 *         without overflow.
 * @param block_ct_dim Block dimension (used for SUM/AVG column reduction to specify number of columns, default is 1 for
 * single tile)
 * @param block_rt_dim Block dimension (used for MAX/MIN reduction to specify block height, or SUM row reduction;
 * default is 1 for single tile)
 *
 * @note Constraints (unable to static assert for block_rt_dim runtime parameter)
 *       - Column MAX/MIN with Int32 or UInt32 format only supports block_ct_dim == block_rt_dim == 1 (single tile)
 */
template <
    PoolType pool_type,
    ReduceDim reduce_dim,
    DataFormat format,
    bool is_fp32_dest_accum_en,
    DataFormat output_format = format>
inline void calculate_reduce(std::uint32_t block_ct_dim = 1, std::uint32_t block_rt_dim = 1) {
    // Row reduction supports SUM/MAX/MIN for every supported format; AVG is row-supported only for
    // float formats, because the row divisor is the runtime column count and only the float
    // reciprocal-multiply divides exactly (integer AVG stays column-only with its fixed /32 divisor).
    constexpr bool is_float_format = (format == DataFormat::Float32 || format == DataFormat::Float16_b);
    static_assert(
        reduce_dim == ReduceDim::REDUCE_COL ||
            (reduce_dim == ReduceDim::REDUCE_ROW &&
             (pool_type == PoolType::SUM || pool_type == PoolType::MAX || pool_type == PoolType::MIN ||
              (pool_type == PoolType::AVG && is_float_format))),
        "Row reduction (REDUCE_ROW) supports SUM/MAX/MIN (all formats) and AVG (float formats only)");
    static_assert(
        is_supported_reduce_format(format),
        "Unsupported data format. Supported formats: Int32, UInt32, UInt16, Float32, Float16_b");

    // Int32 load/store mode per reduction. DEST holds two's-complement Int32 for every reduction.
    //   SUM (two's-complement): plain INT32 so SFPIADD (a two's-complement adder) gets the word unchanged;
    //        INT32_2S_COMP applies SignMagToTwosComp on load and would corrupt negatives.
    //   MAX/MIN (two's-complement): plain INT32 (bits preserved), feeding the swap-order path (see
    //        int32_max_min below: each operand is mapped into SFPSWAP's order, then plain SFPSWAPs), which is
    //        correct over the full Int32 range including INT32_MIN. This applies to BOTH the column reduce and the row
    //        reduce, so a multi-axis reduce (e.g. ttir.max dim=[1,2]) that chains column-then-row over the same DEST
    //        stays consistent (both axes leave/consume plain two's-complement).
    //   AVG (two's-complement): plain INT32, like SUM, so the column sum and perform_int_average's
    //        divide-by-32 see the word unchanged.
    //   UInt32 MAX/MIN: the same path with the UInt32 order map (to_swap_order<SwapOrder::UINT32>) on every
    //        load, which maps unsigned order onto SFPSWAP's sign-magnitude order (that order alone would rank
    //        words with bit 31 set below the rest).
    constexpr bool uint32_max_min =
        (format == DataFormat::UInt32 && (pool_type == PoolType::MAX || pool_type == PoolType::MIN));
    constexpr bool int32_max_min =
        uint32_max_min || (format == DataFormat::Int32 && (pool_type == PoolType::MAX || pool_type == PoolType::MIN));
    // Int32 and UInt32 MAX/MIN (both column and row) use the dedicated swap-order path, which loads with plain
    // INT32 (see the per-reduction note above).
    constexpr InstrModLoadStore INSTRUCTION_MODE = int32_max_min ? InstrModLoadStore::INT32
                                                   : (format == DataFormat::Float16_b)
                                                       ? InstrModLoadStore::DEFAULT
                                                       : GetSfpLoadStoreInstrMod<format, is_fp32_dest_accum_en>();

    // Signedness of the data, which INSTRUCTION_MODE does not carry: Int32, UInt32 and UInt16 in a 32-bit
    // dest all load with INT32. Only the integer column AVG divide consumes it.
    constexpr bool is_signed_int = (format == DataFormat::Int32);

    // Garbage high bits need to be cleared when loading UInt16 data from a 32-bit (fp32) dest word
    // (driven by INPUT format).
    constexpr bool clear_high_bits = (is_fp32_dest_accum_en && format == DataFormat::UInt16);

    // The packer-visible result must go through mode-9 (low->high 16-bit) store only when the OUTPUT is UInt16
    // in a 32-bit dest. A 32-bit output (e.g. UInt32) keeps the full word, so it uses the plain store. This is
    // driven by the OUTPUT format and is independent of the load-time masking above.
    constexpr bool pack_low16 = (is_fp32_dest_accum_en && output_format == DataFormat::UInt16);
    static_assert(
        !(int32_max_min && pack_low16),
        "Int32/UInt32 MAX/MIN stores the full 32-bit word; a UInt16 output (low-16 store) is not supported");

    // Dispatch to appropriate reduction kernel based on PoolType
    if constexpr (pool_type == PoolType::MAX || pool_type == PoolType::MIN) {
        if constexpr (int32_max_min) {
            // Int32 / UInt32 MAX/MIN: every load mapped into SFPSWAP's order (handles INT32_MIN and bit 31).
            constexpr SwapOrder swap_order = uint32_max_min ? SwapOrder::UINT32 : SwapOrder::INT32;
            if constexpr (reduce_dim == ReduceDim::REDUCE_COL) {
                // The column kernel is single-tile (32x32) and ignores block_ct_dim/block_rt_dim, so guard the
                // single-tile contract loudly rather than silently dropping tiles if a caller passes >1.
                LLK_ASSERT(
                    block_ct_dim == 1 && block_rt_dim == 1,
                    "Int32/UInt32 column MAX/MIN reduce is single-tile (block_ct_dim == block_rt_dim == 1)");
                calculate_reduce_max_min_int32_uint32_col<pool_type, reduce_dim, swap_order>();
            } else {
                static_assert(
                    reduce_dim == ReduceDim::REDUCE_ROW,
                    "Int32/UInt32 MAX/MIN reduce supports REDUCE_COL and REDUCE_ROW");
                perform_reduce_row_max_min_int32_uint32<pool_type, swap_order>(block_ct_dim, block_rt_dim);
            }
        } else if constexpr (clear_high_bits) {
            // UInt16 in 32-bit dest: manual load/mask/swap path (LOADMACRO cannot mask between load and swap).
            calculate_reduce_max_min_uint16<pool_type, reduce_dim, INSTRUCTION_MODE, clear_high_bits, pack_low16>();
        } else {
            calculate_reduce_max_min<pool_type, reduce_dim, INSTRUCTION_MODE, false, pack_low16>(
                block_ct_dim, block_rt_dim);
        }
    } else if constexpr (pool_type == PoolType::SUM || pool_type == PoolType::AVG) {
        calculate_reduce_sum_avg<pool_type, reduce_dim, INSTRUCTION_MODE, clear_high_bits, pack_low16, is_signed_int>(
            block_ct_dim, block_rt_dim);
    } else {
        static_assert(
            pool_type == PoolType::SUM || pool_type == PoolType::AVG || pool_type == PoolType::MAX ||
                pool_type == PoolType::MIN,
            "Unsupported pool_type. Currently supported: SUM, AVG, MAX, MIN");
    }
}

}  // namespace sfpu
}  // namespace ckernel
