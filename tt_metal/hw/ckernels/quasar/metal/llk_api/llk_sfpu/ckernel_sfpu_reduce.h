// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_defs.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// ============================================================================
// Dest geometry
// ============================================================================
// Dest addresses one 16-datum face row per unit, so a 32x32 tile's four faces sit at 0, 16, 32
// and 48. One SFPLOAD covers four face rows x 8 columns, with address bit 1 selecting the even or
// odd columns. A column reduce loads one face and one column parity at a time; a row reduce loads
// four whole tile rows, both parities of two side-by-side faces.

constexpr std::uint32_t REDUCE_FACE_STRIDE = FACE_R_DIM;                   // 16 addr units per face
constexpr std::uint32_t REDUCE_FACE_PAIR_STRIDE = 2 * REDUCE_FACE_STRIDE;  // faces 0/1 then faces 2/3
constexpr std::uint32_t REDUCE_TILE_STRIDE = 1U << trisc::get_dest_tile_size_log2(trisc::DstTileShape::Tile32x32);
constexpr std::uint32_t REDUCE_ROWS_PER_LOAD = 4;  // face rows one SFPLOAD covers
constexpr std::uint32_t REDUCE_QUADS_PER_FACE_PAIR = FACE_R_DIM / REDUCE_ROWS_PER_LOAD;
constexpr std::uint32_t REDUCE_FACE_PAIRS = TILE_NUM_FACES / 2;
constexpr std::uint32_t REDUCE_SFPU_COLUMNS = 8;         // SFPU column instances a row spans
constexpr std::uint32_t REDUCE_COLUMN_PARITIES = 2;      // even and odd columns, one SFPLOAD each
constexpr std::uint32_t REDUCE_COL_EXTENT = TILE_R_DIM;  // rows a column reduce collapses
constexpr std::uint32_t REDUCE_COLS_PER_TILE = TILE_C_DIM;

// Working registers. Only LREG0-7 are usable as destinations here: writing 12-15 captures the
// instruction into a Load Macro register instead of executing it, while 9/10/11 hold the constants
// 0.0, 1.0 and -1.0, which no ordinary SFPU instruction writes.
constexpr std::uint32_t REDUCE_ACC_REG = p_sfpu::LREG4;    // row reduce: running per-row total; scalar PROD: product
constexpr std::uint32_t REDUCE_ROT_REG = p_sfpu::LREG5;    // row reduce and scalar PROD: rotated accumulator copy
constexpr std::uint32_t REDUCE_RECIP_REG = p_sfpu::LREG6;  // row AVG: 1/num_cols, live for the whole block

// bfloat16 encoding of 1/REDUCE_COL_EXTENT, the column-AVG divisor. A power of two, so the
// SFPMULI that applies it is exact.
constexpr std::uint32_t REDUCE_RECIP_COL_EXTENT_FP16B = 0x3D00;
static_assert(REDUCE_COL_EXTENT == 32, "REDUCE_RECIP_COL_EXTENT_FP16B is the bfloat16 encoding of 1/32");

// Integer column AVG divides by that same 32 with a shift instead of a multiply. Encodings below
// are from instructions/assembly.yaml; note SFPSHFT reads its immediate as a two's-complement shift
// amount, so shifting right means passing a negative one.
constexpr std::uint32_t REDUCE_AVG_SHIFT_LOG2 = 5;
constexpr std::uint32_t REDUCE_AVG_SHIFT_IMM12 = static_cast<std::uint32_t>(-REDUCE_AVG_SHIFT_LOG2) & 0xFFF;
constexpr std::uint32_t REDUCE_AVG_SHFT_MOD_LOGICAL_IMM = 0x1;  // amount from imm12, logical shift
constexpr std::uint32_t REDUCE_SETCC_IMM12_INT32 = 0x0;         // read src_c as two's-complement int32
constexpr std::uint32_t REDUCE_SETCC_MOD_NEGATIVE = 0x0;        // set CC where src_c is negative
constexpr std::uint32_t REDUCE_IADD_MOD_NEGATE_KEEP_CC = 0x6;   // dest = lreg_c - dest, leaving CC alone
static_assert(REDUCE_COL_EXTENT == (1U << REDUCE_AVG_SHIFT_LOG2), "the integer column AVG shift must divide by 32");

// SFPSWAP imm12 bit 0 picks how the comparison reads its operands (instructions/assembly.yaml):
// 0 = two's-complement int32, 1 = fp32. Int32 Dest words are already two's-complement; floats take
// the fp32 compare, which orders them - both-negative pairs included - without a correction swap.
constexpr std::uint32_t REDUCE_SWAP_IMM12_INT32 = 0x0;
constexpr std::uint32_t REDUCE_SWAP_IMM12_FP32 = 0x1;

// SFPSHFT2 instr_mod1 3: rotate an LREG sideways across the 8 SFPU column instances, column X
// feeding column X+1 and wrapping around. This is the only instruction that moves data between
// columns at all, so it is the only way a row reduce can bring its 8 columns together.
constexpr std::uint32_t REDUCE_SFPSHFT2_ROTATE = 3;

/** @brief Whether @p FORMAT reduces on the integer instruction path (SFPIADD, no float scaling). */
template <DataFormat FORMAT>
inline constexpr bool reduce_is_int_format() {
    return FORMAT == DataFormat::Int32;
}

/** @brief Whether @p FORMAT occupies a full 32-bit Dest word. */
template <DataFormat FORMAT>
inline constexpr bool reduce_is_32_bit_format() {
    return FORMAT == DataFormat::Float32 || FORMAT == DataFormat::Int32;
}

/** @brief Formats this kernel implements. */
constexpr bool is_supported_reduce_format(DataFormat format) {
    return format == DataFormat::Float32 || format == DataFormat::Float16_b || format == DataFormat::Float16 ||
           format == DataFormat::Int32;
}

// ============================================================================
// Pairwise combine
// ============================================================================

/**
 * @brief Fold @p SRC into @p DST with the reduction's operator (AVG adds; its caller scales).
 *
 * @tparam POOL_TYPE: Reduction operator, values = <SUM/AVG/MAX/MIN/PROD>
 * @tparam IS_INT: Integer operands: selects the adder and the SFPSWAP compare domain
 * @tparam DST: LREG holding the running result; overwritten
 * @tparam SRC: LREG holding the incoming value; clobbered
 * @note MAX/MIN end in an SFPNOP: SFPSWAP takes 2 cycles and the next instruction must not read
 *       its result (SFPSWAP -> SFPSTORE auto-stall bug).
 * @note Floating-point MAX/MIN uses SFPSWAP's fp32 compare, which never swaps when either operand
 *       is NaN (see ckernel_sfpu_topk.h), so DST keeps its value: a NaN already in DST wins, and a
 *       NaN arriving in SRC is dropped. A reduce therefore returns NaN only when the NaN is the
 *       fold's first operand (row 0 for REDUCE_COL, column 0 for REDUCE_ROW). A NaN elsewhere still
 *       discards the values folded into it while it was DST, so MAX/MIN can miss the true extreme.
 *       This is neither IEEE propagation nor the Wormhole/Blackhole total order. Observed on the
 *       Quasar simulator and on ZeBu; silicon confirmation is pending (#69552).
 */
template <PoolType POOL_TYPE, bool IS_INT, std::uint32_t DST, std::uint32_t SRC>
inline void reduce_combine() {
    static_assert(DST <= p_sfpu::LREG7 && SRC <= p_sfpu::LREG7, "reduce may only write LREG0-7");
    static_assert(DST != SRC, "reduce_combine needs two distinct registers");

    if constexpr (POOL_TYPE == PoolType::MAX || POOL_TYPE == PoolType::MIN) {
        constexpr std::uint32_t SWAP_IMM12 = IS_INT ? REDUCE_SWAP_IMM12_INT32 : REDUCE_SWAP_IMM12_FP32;

        if constexpr (POOL_TYPE == PoolType::MAX) {
            // DST as lreg_c: DST <- larger.
            TTI_SFPSWAP(SWAP_IMM12, DST, SRC, p_sfpswap::ALL_ROWS_MAX);
        } else {
            // DST as lreg_dest: DST <- smaller. Same mode, operands reversed.
            TTI_SFPSWAP(SWAP_IMM12, SRC, DST, p_sfpswap::ALL_ROWS_MAX);
        }
        TTI_SFPNOP(0 /* srcs_wr_done */, 0 /* srcs_rd_done */, 0 /* dest_done */);
    } else if constexpr (POOL_TYPE == PoolType::PROD) {
        static_assert(!IS_INT, "PROD reduces float operands only");
        // SFPMUL is dest = a * b + c, so c = 0.0 makes it dest = DST * SRC.
        TTI_SFPMUL(DST, SRC, p_sfpu::LCONST_0, DST, 0 /* instr_mod1: no negation */);
    } else if constexpr (IS_INT) {
        // SFPIADD raises CC off the result sign by default; the reduce never predicates on it.
        TTI_SFPIADD(0 /* imm12 */, SRC, DST, p_sfpu::sfp_binary_mod::SFPIADD_DISABLE_CC);
    } else {
        // SFPADD is dest = a * b + c, so a = DST and b = 1.0 makes it dest = DST + SRC.
        TTI_SFPADD(DST, p_sfpu::LCONST_1, SRC, DST, 0 /* instr_mod1: no negation */);
    }
}

/**
 * @brief Divide LREG0 by the 32-row column extent for an integer AVG, in place.
 *
 * A right shift by 5 divides by 32, but not for a negative two's-complement value: a logical shift
 * pulls zeros into the sign bit and yields a large positive value, and an arithmetic shift rounds
 * toward negative infinity, while the golden and Blackhole truncate toward zero (-33/32 is -1, not
 * -2). So shift the magnitude and put the sign back afterwards.
 *
 * @note Clobbers LREG1 and reads LREG0. Call only once the column tree has collapsed into LREG0,
 *       where LREG1-7 are dead.
 */
inline void reduce_int_average_col() {
    // Keep the original - its sign decides whether to negate again after the shift.
    TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG1, 0 /* instr_mod1: plain copy */);

    // Negate the negative lanes, so every lane holds |x|.
    TTI_SFPSETCC(REDUCE_SETCC_IMM12_INT32, p_sfpu::LREG0, REDUCE_SETCC_MOD_NEGATIVE);
    TTI_SFPIADD(0 /* imm12 */, p_sfpu::LCONST_0, p_sfpu::LREG0, REDUCE_IADD_MOD_NEGATE_KEEP_CC);
    TTI_SFPENCC(0 /* imm12 */, 0 /* mod1: result <- all lanes, enable kept */);

    // |x| / 32.
    TTI_SFPSHFT(REDUCE_AVG_SHIFT_IMM12, p_sfpu::LREG0, p_sfpu::LREG0, REDUCE_AVG_SHFT_MOD_LOGICAL_IMM);

    // Put the sign back where the original had one.
    TTI_SFPSETCC(REDUCE_SETCC_IMM12_INT32, p_sfpu::LREG1, REDUCE_SETCC_MOD_NEGATIVE);
    TTI_SFPIADD(0 /* imm12 */, p_sfpu::LCONST_0, p_sfpu::LREG0, REDUCE_IADD_MOD_NEGATE_KEEP_CC);
    TTI_SFPENCC(0 /* imm12 */, 0 /* mod1: result <- all lanes, enable kept */);
}

// ============================================================================
// Column reduce (REDUCE_COL): collapse a tile's 32 rows onto row 0
// ============================================================================

/**
 * @brief Load one row group of a face into @p REG.
 *
 * @tparam MODE: SFPLOAD/SFPSTORE format-select code, @ref trisc::sfpu_dest_sfpmem_mode
 * @tparam REG: Destination LREG
 * @tparam ADDR: Dest address of the row group
 */
template <std::uint32_t MODE, std::uint32_t REG, std::uint32_t ADDR>
inline void reduce_col_load_row_group() {
    static_assert(REG <= p_sfpu::LREG7, "the reduce works out of LREG0-7");
    TTI_SFPLOAD(REG, MODE, ADDR_MOD_7, 0 /* done */, ADDR);
}

/**
 * @brief Fold a face's four row groups down to @p BASE, issuing the next face's loads into the
 *        registers the folds free.
 *
 * The three folds are strictly dependent: each reads what the previous wrote. For float SUM and
 * AVG that is a stall per fold, because SFPADD's result is not ready for the next instruction
 * (the same MAD interlock ckernel_sfpu_cumsum.h relies on), and those are the stalls the next
 * face's loads fill: fold (BASE+2, BASE+3) frees BASE+3, fold (BASE+1, BASE+2) frees BASE+2, and
 * fold (BASE, BASE+1) frees BASE+1, so each load lands in a register the chain has finished with.
 *
 * MAX/MIN gain nothing here: reduce_combine already emits the mandatory SFPNOP after each
 * SFPSWAP, and the load is issued after it, so no slot is reclaimed. Their cost is unchanged.
 *
 * The loads neither read nor write the chain's registers before it is done with them, so every
 * fold sees the same operands in the same order and results are bit-identical.
 *
 * @tparam POOL_TYPE: Reduction operator, values = <SUM/AVG/MAX/MIN>
 * @tparam MODE: SFPLOAD/SFPSTORE format-select code, @ref trisc::sfpu_dest_sfpmem_mode
 * @tparam IS_INT: Whether operands are integers
 * @tparam BASE: First of the four registers holding this face, values = <LREG0..LREG3>
 * @tparam NEXT: First register of the next face, which must be BASE + 1: only then does each load
 *         land in the register the preceding fold has just read for the last time. Loaded as
 *         NEXT..NEXT+2 here; NEXT+3 has no free slot and is issued by the caller before the chain.
 * @tparam NEXT_ADDR: Dest address of the next face's first row group
 * @tparam HAS_NEXT: False on the last face, which has nothing to prefetch
 */
template <
    PoolType POOL_TYPE,
    std::uint32_t MODE,
    bool IS_INT,
    std::uint32_t BASE,
    std::uint32_t NEXT,
    std::uint32_t NEXT_ADDR,
    bool HAS_NEXT>
inline void reduce_col_fold_face_prefetching() {
    static_assert(BASE <= p_sfpu::LREG3, "a face folds into a column register, which is LREG0-3");
    static_assert(
        !HAS_NEXT || NEXT == BASE + 1,
        "the prefetch is only safe for the next face: its loads must land in the registers this "
        "chain frees, in the order it frees them");

    reduce_combine<POOL_TYPE, IS_INT, BASE + 2, BASE + 3>();
    if constexpr (HAS_NEXT) {
        reduce_col_load_row_group<MODE, NEXT + 2, NEXT_ADDR + 2 * REDUCE_ROWS_PER_LOAD>();
    }
    reduce_combine<POOL_TYPE, IS_INT, BASE + 1, BASE + 2>();
    if constexpr (HAS_NEXT) {
        reduce_col_load_row_group<MODE, NEXT + 1, NEXT_ADDR + 1 * REDUCE_ROWS_PER_LOAD>();
    }
    reduce_combine<POOL_TYPE, IS_INT, BASE + 0, BASE + 1>();
    if constexpr (HAS_NEXT) {
        reduce_col_load_row_group<MODE, NEXT + 0, NEXT_ADDR + 0 * REDUCE_ROWS_PER_LOAD>();
    }
}

/**
 * @brief Reduce all four top faces into their column registers, LREG0-3, overlapping each face's
 *        fold chain with the next face's loads, and hand the first bottom face off the same way.
 *
 * Face g lands in LREG g and occupies LREG g..g+3 while it folds, so face g+1's registers are
 * LREG g+1..g+4. Its highest register, LREG g+4, is outside face g's set and free before the
 * chain starts, so it is loaded there; the other three go in the slots the chain frees.
 *
 * Face 3 is no exception. It sits in LREG3-6, so LREG7 is free for its whole chain, and its folds
 * free LREG6, LREG5 and LREG4 in that order -- exactly the order bottom face 0 wants its row
 * groups 2, 1 and 0. The bottom bank therefore starts loading here instead of paying four
 * unoverlapped loads of its own.
 *
 * @tparam POOL_TYPE: Reduction operator, values = <SUM/AVG/MAX/MIN>
 * @tparam MODE: SFPLOAD/SFPSTORE format-select code, @ref trisc::sfpu_dest_sfpmem_mode
 * @tparam IS_INT: Whether operands are integers
 * @tparam TOP_0: Dest address of top face 0's first row group; TOP_1, TOP_2, TOP_3 likewise
 * @tparam BOT_0: Dest address of bottom face 0's first row group, prefetched by face 3's chain
 */
template <
    PoolType POOL_TYPE,
    std::uint32_t MODE,
    bool IS_INT,
    std::uint32_t TOP_0,
    std::uint32_t TOP_1,
    std::uint32_t TOP_2,
    std::uint32_t TOP_3,
    std::uint32_t BOT_0>
inline void reduce_col_top_faces_in_place() {
    // Face 0 is the only one nothing prefetches for.
    reduce_col_load_row_group<MODE, p_sfpu::LREG0, TOP_0 + 0 * REDUCE_ROWS_PER_LOAD>();
    reduce_col_load_row_group<MODE, p_sfpu::LREG1, TOP_0 + 1 * REDUCE_ROWS_PER_LOAD>();
    reduce_col_load_row_group<MODE, p_sfpu::LREG2, TOP_0 + 2 * REDUCE_ROWS_PER_LOAD>();
    reduce_col_load_row_group<MODE, p_sfpu::LREG3, TOP_0 + 3 * REDUCE_ROWS_PER_LOAD>();

    reduce_col_load_row_group<MODE, p_sfpu::LREG4, TOP_1 + 3 * REDUCE_ROWS_PER_LOAD>();
    reduce_col_fold_face_prefetching<POOL_TYPE, MODE, IS_INT, p_sfpu::LREG0, p_sfpu::LREG1, TOP_1, true /*HAS_NEXT*/>();

    reduce_col_load_row_group<MODE, p_sfpu::LREG5, TOP_2 + 3 * REDUCE_ROWS_PER_LOAD>();
    reduce_col_fold_face_prefetching<POOL_TYPE, MODE, IS_INT, p_sfpu::LREG1, p_sfpu::LREG2, TOP_2, true /*HAS_NEXT*/>();

    reduce_col_load_row_group<MODE, p_sfpu::LREG6, TOP_3 + 3 * REDUCE_ROWS_PER_LOAD>();
    reduce_col_fold_face_prefetching<POOL_TYPE, MODE, IS_INT, p_sfpu::LREG2, p_sfpu::LREG3, TOP_3, true /*HAS_NEXT*/>();

    // Face 3 prefetches bottom face 0 through the free LREG7 and the three registers it frees.
    reduce_col_load_row_group<MODE, p_sfpu::LREG7, BOT_0 + 3 * REDUCE_ROWS_PER_LOAD>();
    reduce_col_fold_face_prefetching<POOL_TYPE, MODE, IS_INT, p_sfpu::LREG3, p_sfpu::LREG4, BOT_0, true /*HAS_NEXT*/>();
}

/**
 * @brief Reduce one bottom face through LREG4-7, fold it into @p COL, and issue the next bottom
 *        face's four loads in the slots this chain frees.
 *
 * Every bottom face uses the same four registers, so each chain frees them in turn for the next:
 * fold (6,7) frees LREG7, fold (5,6) frees LREG6, fold (4,5) frees LREG5, and the fold into the
 * column register frees LREG4.
 *
 * @tparam COL: The group's column register, values = <LREG0..LREG3>
 * @tparam NEXT_BOT: Dest address of the next bottom face's first row group
 * @tparam HAS_NEXT: False on the last face
 */
template <PoolType POOL_TYPE, std::uint32_t MODE, bool IS_INT, std::uint32_t COL, std::uint32_t NEXT_BOT, bool HAS_NEXT>
inline void reduce_col_bottom_face_prefetching() {
    static_assert(COL <= p_sfpu::LREG3, "a column register is LREG0-3; LREG4-7 are this helper's scratch");

    reduce_combine<POOL_TYPE, IS_INT, p_sfpu::LREG6, p_sfpu::LREG7>();
    if constexpr (HAS_NEXT) {
        reduce_col_load_row_group<MODE, p_sfpu::LREG7, NEXT_BOT + 3 * REDUCE_ROWS_PER_LOAD>();
    }
    reduce_combine<POOL_TYPE, IS_INT, p_sfpu::LREG5, p_sfpu::LREG6>();
    if constexpr (HAS_NEXT) {
        reduce_col_load_row_group<MODE, p_sfpu::LREG6, NEXT_BOT + 2 * REDUCE_ROWS_PER_LOAD>();
    }
    reduce_combine<POOL_TYPE, IS_INT, p_sfpu::LREG4, p_sfpu::LREG5>();
    if constexpr (HAS_NEXT) {
        reduce_col_load_row_group<MODE, p_sfpu::LREG5, NEXT_BOT + 1 * REDUCE_ROWS_PER_LOAD>();
    }
    reduce_combine<POOL_TYPE, IS_INT, COL, p_sfpu::LREG4>();
    if constexpr (HAS_NEXT) {
        reduce_col_load_row_group<MODE, p_sfpu::LREG4, NEXT_BOT + 0 * REDUCE_ROWS_PER_LOAD>();
    }
}

/**
 * @brief Reduce all four bottom faces into the column registers LREG0-3, overlapping each face's
 *        fold chain with the next face's loads.
 *
 * @note Bottom face 0 is already in LREG4-7 on entry: reduce_col_top_faces_in_place loaded it in
 *       top face 3's chain, so this runs no unoverlapped loads at all.
 *
 * @tparam POOL_TYPE: Reduction operator, values = <SUM/AVG/MAX/MIN>
 * @tparam MODE: SFPLOAD/SFPSTORE format-select code, @ref trisc::sfpu_dest_sfpmem_mode
 * @tparam IS_INT: Whether operands are integers
 * @tparam BOT_1: Dest address of bottom face 1's first row group; BOT_2, BOT_3 likewise
 */
template <
    PoolType POOL_TYPE,
    std::uint32_t MODE,
    bool IS_INT,
    std::uint32_t BOT_1,
    std::uint32_t BOT_2,
    std::uint32_t BOT_3>
inline void reduce_col_bottom_faces_into() {
    reduce_col_bottom_face_prefetching<POOL_TYPE, MODE, IS_INT, p_sfpu::LREG0, BOT_1, true /*HAS_NEXT*/>();
    reduce_col_bottom_face_prefetching<POOL_TYPE, MODE, IS_INT, p_sfpu::LREG1, BOT_2, true /*HAS_NEXT*/>();
    reduce_col_bottom_face_prefetching<POOL_TYPE, MODE, IS_INT, p_sfpu::LREG2, BOT_3, true /*HAS_NEXT*/>();
    reduce_col_bottom_face_prefetching<POOL_TYPE, MODE, IS_INT, p_sfpu::LREG3, 0 /*NEXT_BOT*/, false /*HAS_NEXT*/>();
}

/**
 * @brief Column-reduce one whole 32x32 Dest tile in place.
 *
 * Walks the tile's four column groups - both parities of the two top faces - which between them
 * cover all 32 columns of row 0.
 *
 * @tparam POOL_TYPE: Reduction operator, values = <SUM/AVG/MAX/MIN>
 * @tparam FORMAT: Math-side data format of the operand
 */
template <PoolType POOL_TYPE, DataFormat FORMAT>
inline void reduce_col_tile() {
    constexpr std::uint32_t MODE = trisc::sfpu_dest_sfpmem_mode<FORMAT>();
    constexpr bool IS_INT = reduce_is_int_format<FORMAT>();
    constexpr std::uint32_t FACE_0 = 0;
    constexpr std::uint32_t FACE_1 = REDUCE_FACE_STRIDE;

    // Dest address of each group's top face; its bottom face sits one face pair below.
    constexpr std::uint32_t TOP_0 = FACE_0 + p_sfpu::col_offset::EVEN_COL;
    constexpr std::uint32_t TOP_1 = FACE_0 + p_sfpu::col_offset::ODD_COL;
    constexpr std::uint32_t TOP_2 = FACE_1 + p_sfpu::col_offset::EVEN_COL;
    constexpr std::uint32_t TOP_3 = FACE_1 + p_sfpu::col_offset::ODD_COL;

    // Each group collects its partial in its own register, LREG0-3, so all four are live at once.
    // Top faces first, in register order: the group owning LREG needs LREG..LREG+3 free. Each
    // face's dependent fold chain carries the next face's loads in the slots it frees, and face 3
    // carries bottom face 0's.
    reduce_col_top_faces_in_place<
        POOL_TYPE,
        MODE,
        IS_INT,
        TOP_0,
        TOP_1,
        TOP_2,
        TOP_3,
        TOP_0 + REDUCE_FACE_PAIR_STRIDE>();

    // Bottom faces next, all four through LREG4-7, each folded into its group's register. Face 0
    // is already loaded.
    reduce_col_bottom_faces_into<
        POOL_TYPE,
        MODE,
        IS_INT,
        TOP_1 + REDUCE_FACE_PAIR_STRIDE,
        TOP_2 + REDUCE_FACE_PAIR_STRIDE,
        TOP_3 + REDUCE_FACE_PAIR_STRIDE>();

    // One cross-row reduce for the whole tile, not one per group. Each LREG now stacks its
    // group's four quarters in its four rows. SFPTRANSP maps LREG a row b -> LREG b row a, so
    // LREG b ends up holding every group's quarter b; the fold then leaves group a's total in
    // LREG0 row a, all four in one register.
    TTI_SFPTRANSP;
    reduce_combine<POOL_TYPE, IS_INT, p_sfpu::LREG2, p_sfpu::LREG3>();
    reduce_combine<POOL_TYPE, IS_INT, p_sfpu::LREG1, p_sfpu::LREG2>();
    reduce_combine<POOL_TYPE, IS_INT, p_sfpu::LREG0, p_sfpu::LREG1>();

    if constexpr (POOL_TYPE == PoolType::AVG) {
        // All four totals are in LREG0, so one scaling covers the tile.
        if constexpr (IS_INT) {
            reduce_int_average_col();
        } else {
            TTI_SFPMULI(REDUCE_RECIP_COL_EXTENT_FP16B, p_sfpu::LREG0, 0 /* instr_mod1 */);
        }
    }

    // The mirror transpose puts group a's total back in LREG a row 0, where its own store reaches
    // it. LREG1-3 carry fold leftovers in rows 1-3, which consumers of a column reduce never read
    // (and which reduce_int_average_col is free to have clobbered).
    TTI_SFPTRANSP;

    TTI_SFPSTORE(p_sfpu::LREG0, MODE, ADDR_MOD_7, 0 /* done */, TOP_0);
    TTI_SFPSTORE(p_sfpu::LREG1, MODE, ADDR_MOD_7, 0 /* done */, TOP_1);
    TTI_SFPSTORE(p_sfpu::LREG2, MODE, ADDR_MOD_7, 0 /* done */, TOP_2);
    TTI_SFPSTORE(p_sfpu::LREG3, MODE, ADDR_MOD_7, 0 /* done */, TOP_3);
}

// ============================================================================
// Row reduce (REDUCE_ROW): collapse a tile row's columns onto column 0
// ============================================================================

/**
 * @brief Fold the accumulator's 8 SFPU column instances together, in place.
 *
 * Each of the 8 columns holds a partial total, but the columns are independent lanes and
 * SFPSHFT2's rotate is the only way to move a value between them. So: rotate a copy by 4 and fold,
 * then by 2, then by 1. After three stages every column has folded in all eight partials, and
 * column 0 (lane 0) is the one the row result is read from. The lanes need not agree: a
 * floating-point MAX/MIN keeps a NaN that is already in DST (see reduce_combine), so a lane whose
 * partial is NaN keeps it while lane 0 can end finite. Only lane 0 carries the result.
 *
 * @tparam POOL_TYPE: Reduction operator, values = <SUM/AVG/MAX/MIN/PROD>
 * @tparam IS_INT: Whether operands are integers
 * @note An SFPNOP separates each rotate from its reader: SFPSHFT2 takes 2 cycles and this kernel
 *       does not assume the pipeline interlocks a dependent read.
 */
template <PoolType POOL_TYPE, bool IS_INT>
inline void reduce_row_fold_columns() {
    for (std::uint32_t distance = REDUCE_SFPU_COLUMNS / 2; distance > 0; distance >>= 1) {
        TTI_SFPMOV(REDUCE_ACC_REG, REDUCE_ROT_REG, 0 /* instr_mod1: plain copy */);
        for (std::uint32_t step = 0; step < distance; step++) {
            TTI_SFPSHFT2(0 /* imm12 */, REDUCE_ROT_REG, REDUCE_ROT_REG, REDUCE_SFPSHFT2_ROTATE);
            TTI_SFPNOP(0 /* srcs_wr_done */, 0 /* srcs_rd_done */, 0 /* dest_done */);
        }
        reduce_combine<POOL_TYPE, IS_INT, REDUCE_ACC_REG, REDUCE_ROT_REG>();
    }
}

/**
 * @brief Row-reduce a block of tiles held in Dest, writing each row's total to its column 0.
 *
 * Works through Dest four tile rows at a time (a "row quad"). Per quad, the accumulator sweeps
 * left to right over the tile row's @p block_ct_dim tiles, then the quad's 8 SFPU columns fold
 * together and the total is stored to column 0 of the tile row's first tile.
 *
 * @tparam POOL_TYPE: Reduction operator, values = <SUM/AVG/MAX/MIN>
 * @tparam FORMAT: Math-side data format of the operand
 * @param block_ct_dim: Tiles per tile row, i.e. the width being reduced
 * @param block_rt_dim: Tile rows in the block
 * @note The whole block must already be in Dest. A row's total spans every tile of its tile row,
 *       so unlike a column reduce this cannot run one Dest-sized batch at a time - there would be
 *       nowhere to keep the partial totals across the handoff to PACK.
 * @note AVG expects @ref reduce_row_load_reciprocal to have put 1/num_cols in REDUCE_RECIP_REG,
 *       which this leaves untouched.
 */
template <PoolType POOL_TYPE, DataFormat FORMAT>
inline void reduce_row_block(const std::uint32_t block_ct_dim, const std::uint32_t block_rt_dim) {
    constexpr std::uint32_t MODE = trisc::sfpu_dest_sfpmem_mode<FORMAT>();
    constexpr bool IS_INT = reduce_is_int_format<FORMAT>();

    for (std::uint32_t rt = 0; rt < block_rt_dim; rt++) {
        const std::uint32_t row_base = rt * block_ct_dim * REDUCE_TILE_STRIDE;

        for (std::uint32_t face_pair = 0; face_pair < REDUCE_FACE_PAIRS; face_pair++) {
            for (std::uint32_t quad = 0; quad < REDUCE_QUADS_PER_FACE_PAIR; quad++) {
                // Four tile rows: both parities of the left face and of the face beside it.
                const std::uint32_t quad_offset = (face_pair * REDUCE_FACE_PAIR_STRIDE) + (quad * REDUCE_ROWS_PER_LOAD);

                for (std::uint32_t ct = 0; ct < block_ct_dim; ct++) {
                    const std::uint32_t tile_base = row_base + (ct * REDUCE_TILE_STRIDE) + quad_offset;

                    TT_SFPLOAD(p_sfpu::LREG0, MODE, ADDR_MOD_7, 0 /* done */, tile_base + p_sfpu::col_offset::EVEN_COL);
                    TT_SFPLOAD(p_sfpu::LREG1, MODE, ADDR_MOD_7, 0 /* done */, tile_base + p_sfpu::col_offset::ODD_COL);
                    TT_SFPLOAD(
                        p_sfpu::LREG2,
                        MODE,
                        ADDR_MOD_7,
                        0 /* done */,
                        tile_base + REDUCE_FACE_STRIDE + p_sfpu::col_offset::EVEN_COL);
                    TT_SFPLOAD(
                        p_sfpu::LREG3,
                        MODE,
                        ADDR_MOD_7,
                        0 /* done */,
                        tile_base + REDUCE_FACE_STRIDE + p_sfpu::col_offset::ODD_COL);

                    reduce_combine<POOL_TYPE, IS_INT, p_sfpu::LREG0, p_sfpu::LREG1>();
                    reduce_combine<POOL_TYPE, IS_INT, p_sfpu::LREG2, p_sfpu::LREG3>();
                    reduce_combine<POOL_TYPE, IS_INT, p_sfpu::LREG0, p_sfpu::LREG2>();

                    if (ct == 0) {
                        // Seed from the first tile rather than an identity value: MAX/MIN would
                        // otherwise each need a per-format infinity to start from.
                        TTI_SFPMOV(p_sfpu::LREG0, REDUCE_ACC_REG, 0 /* instr_mod1: plain copy */);
                    } else {
                        reduce_combine<POOL_TYPE, IS_INT, REDUCE_ACC_REG, p_sfpu::LREG0>();
                    }
                }

                reduce_row_fold_columns<POOL_TYPE, IS_INT>();

                if constexpr (POOL_TYPE == PoolType::AVG) {
                    // dest = a * b + c with c = 0.0: scale by the preloaded 1/num_cols.
                    TTI_SFPMUL(
                        REDUCE_ACC_REG,
                        REDUCE_RECIP_REG,
                        p_sfpu::LCONST_0,
                        REDUCE_ACC_REG,
                        0 /* instr_mod1: no negation */);
                }

                // Column 0 of these four tile rows lives in the first tile's left face, even parity.
                TT_SFPSTORE(
                    REDUCE_ACC_REG,
                    MODE,
                    ADDR_MOD_7,
                    0 /* done */,
                    row_base + quad_offset + p_sfpu::col_offset::EVEN_COL);
            }
        }
    }
}

/**
 * @brief Put 1/num_cols into REDUCE_RECIP_REG for the row AVG scaling.
 *
 * A row's divisor is the runtime column count and need not be a power of two, so unlike the column
 * AVG it will not fit an SFPMULI immediate and needs a register. Computed on the RISC-V side and
 * loaded 16 bits at a time, which is all SFPLOADI writes per instruction.
 *
 * @param num_cols: Columns each row total spans
 * @note Call once per @ref calculate_reduce, before @ref reduce_row_block, which keeps the register
 *       intact for the whole block.
 */
inline void reduce_row_load_reciprocal(const std::uint32_t num_cols) {
    const float reciprocal = 1.0f / static_cast<float>(num_cols);
    const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, reciprocal);

    TT_SFPLOADI(REDUCE_RECIP_REG, sfpi::SFPLOADI_MOD0_LOWER, bits & 0xFFFF);
    TT_SFPLOADI(REDUCE_RECIP_REG, sfpi::SFPLOADI_MOD0_UPPER, bits >> 16);
}

// ============================================================================
// Scalar reduce (REDUCE_SCALAR, PROD only): collapse a whole tile onto element [0][0]
// ============================================================================

/**
 * @brief Multiply one slice - one face at one column parity, 16 rows x 8 columns - into the lane
 *        accumulators: LREG0 takes the slice's row groups 0 and 2, LREG4 its row groups 1 and 3.
 *
 * @tparam MODE: SFPLOAD format-select code, @ref trisc::sfpu_dest_sfpmem_mode
 * @tparam SEED: First slice: write the accumulators instead of multiplying into them
 * @param slice_addr: Dest address of the slice's first row group (face base + column parity)
 */
template <std::uint32_t MODE, bool SEED>
inline void reduce_scalar_prod_slice(const std::uint32_t slice_addr) {
    TT_SFPLOAD(p_sfpu::LREG1, MODE, ADDR_MOD_7, 0 /* done */, slice_addr + 0 * REDUCE_ROWS_PER_LOAD);
    TT_SFPLOAD(p_sfpu::LREG5, MODE, ADDR_MOD_7, 0 /* done */, slice_addr + 1 * REDUCE_ROWS_PER_LOAD);
    TT_SFPLOAD(p_sfpu::LREG2, MODE, ADDR_MOD_7, 0 /* done */, slice_addr + 2 * REDUCE_ROWS_PER_LOAD);
    TT_SFPLOAD(p_sfpu::LREG6, MODE, ADDR_MOD_7, 0 /* done */, slice_addr + 3 * REDUCE_ROWS_PER_LOAD);

    if constexpr (SEED) {
        // SFPMUL is dest = a * b + c, so c = 0.0 makes it dest = a * b.
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG0, 0 /* instr_mod1: no negation */);
        TTI_SFPMUL(p_sfpu::LREG5, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG4, 0 /* instr_mod1: no negation */);
    } else {
        reduce_combine<PoolType::PROD, false /* IS_INT */, p_sfpu::LREG1, p_sfpu::LREG2>();
        reduce_combine<PoolType::PROD, false /* IS_INT */, p_sfpu::LREG5, p_sfpu::LREG6>();
        reduce_combine<PoolType::PROD, false /* IS_INT */, p_sfpu::LREG0, p_sfpu::LREG1>();
        reduce_combine<PoolType::PROD, false /* IS_INT */, p_sfpu::LREG4, p_sfpu::LREG5>();
    }
}

/**
 * @brief Multiply all 1024 values of one 32x32 Dest tile and store the product to its element [0][0].
 *
 * Every lane multiplies its share of the tile's 8 slices (4 faces x 2 column parities) into
 * LREG0 / LREG4. The two accumulators then fold into LREG0, SFPTRANSP spreads its 4 rows across
 * row 0 of LREG0-3 for the row fold, and @ref reduce_row_fold_columns folds the 8 columns. Every
 * multiply stays in the fp32 lanes, so only the final store narrows; into a 16-bit Dest SFPSTORE
 * truncates toward zero rather than rounding.
 *
 * @tparam FORMAT: Math-side data format of the operand
 * @note Only element [0][0] is defined afterwards; rows 0-3 of face 0's even columns keep fold
 *       leftovers.
 */
template <DataFormat FORMAT>
inline void reduce_scalar_prod_tile() {
    constexpr std::uint32_t MODE = trisc::sfpu_dest_sfpmem_mode<FORMAT>();
    constexpr std::uint32_t SLICES = REDUCE_COLUMN_PARITIES * TILE_NUM_FACES;

    reduce_scalar_prod_slice<MODE, true /* SEED */>(p_sfpu::col_offset::EVEN_COL);
    for (std::uint32_t slice = 1; slice < SLICES; slice++) {
        const std::uint32_t face = slice / REDUCE_COLUMN_PARITIES;
        const std::uint32_t parity =
            (slice % REDUCE_COLUMN_PARITIES == 0) ? p_sfpu::col_offset::EVEN_COL : p_sfpu::col_offset::ODD_COL;
        reduce_scalar_prod_slice<MODE, false /* SEED */>(face * REDUCE_FACE_STRIDE + parity);
    }

    reduce_combine<PoolType::PROD, false /* IS_INT */, p_sfpu::LREG0, p_sfpu::LREG4>();

    TTI_SFPTRANSP;
    reduce_combine<PoolType::PROD, false /* IS_INT */, p_sfpu::LREG0, p_sfpu::LREG1>();
    reduce_combine<PoolType::PROD, false /* IS_INT */, p_sfpu::LREG2, p_sfpu::LREG3>();
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LCONST_0, REDUCE_ACC_REG, 0 /* instr_mod1: no negation */);

    reduce_row_fold_columns<PoolType::PROD, false /* IS_INT */>();

    TTI_SFPSTORE(REDUCE_ACC_REG, MODE, ADDR_MOD_7, 0 /* done */, p_sfpu::col_offset::EVEN_COL);
}

// ============================================================================
// Public API
// ============================================================================

/**
 * @brief Check a reduce configuration at compile time.
 *
 * Nothing is programmed here. The SFPU config register, ADDR_MOD_7 and the RWC counters are all
 * set up by @ref _llk_math_eltwise_sfpu_init_, and the reduce addresses Dest with immediates
 * measured from the section base @ref _llk_math_eltwise_sfpu_start_ writes. No reduce path claims
 * a programmable constant register or a replay slot, so this cannot disturb a neighbouring op's
 * setup.
 *
 * @tparam POOL_TYPE: Reduction operator, values = <SUM/AVG/MAX/MIN/PROD>; PROD takes float formats only
 * @tparam FORMAT: Math-side data format of the operand
 * @tparam IS_FP32_DEST_ACC_EN: Whether Dest holds 32-bit words
 * @param block_ct_dim: Unused. Present so the signature matches Blackhole/Wormhole, which the
 *        shared Compute API @c sfpu_reduce_init forwards a runtime argument to.
 * @note Call after @ref _llk_math_eltwise_sfpu_init_ and before @ref calculate_reduce.
 */
template <PoolType POOL_TYPE, DataFormat FORMAT, bool IS_FP32_DEST_ACC_EN>
inline void init_reduce([[maybe_unused]] const std::uint32_t block_ct_dim = 1) {
    static_assert(
        is_supported_reduce_format(FORMAT), "Unsupported reduce format: expected Float32, Float16_b, Float16 or Int32");
    static_assert(
        POOL_TYPE == PoolType::SUM || POOL_TYPE == PoolType::AVG || POOL_TYPE == PoolType::MAX ||
            POOL_TYPE == PoolType::MIN || POOL_TYPE == PoolType::PROD,
        "Unsupported pool_type: expected SUM, AVG, MAX, MIN or PROD");
    static_assert(
        POOL_TYPE != PoolType::PROD || !reduce_is_int_format<FORMAT>(), "PROD reduce supports float formats only");

    // One-directional: a 32-bit datum cannot fit a 16-bit Dest word. The converse is legal - a
    // narrow format in a 32-bit Dest is what an FPU datacopy produces - so the reverse implication
    // is deliberately not required.
    static_assert(
        !reduce_is_32_bit_format<FORMAT>() || IS_FP32_DEST_ACC_EN,
        "a 32-bit reduce format requires a 32-bit Dest (IS_FP32_DEST_ACC_EN)");
}

/**
 * @brief Reduce Dest along one axis with the given pooling operator.
 *
 * REDUCE_COL folds a tile's 32 rows onto row 0. A column sits inside one tile, so tiles are
 * independent: call once per tile, and a large reduce can be fed to Dest one batch at a time.
 *
 * REDUCE_ROW folds a tile row's columns onto column 0. A row spans every tile in its tile row, so
 * call once for the whole block - which must be resident in Dest.
 *
 * REDUCE_SCALAR (PROD only) multiplies all 1024 values of a tile onto element [0][0]; call once
 * per tile.
 *
 * @tparam POOL_TYPE: Reduction operator, values = <SUM/AVG/MAX/MIN/PROD>
 * @tparam reduce_dim: Axis to collapse, values = <REDUCE_COL/REDUCE_ROW/REDUCE_SCALAR>
 * @tparam FORMAT: Math-side data format of the operand
 * @tparam IS_FP32_DEST_ACC_EN: Whether Dest holds 32-bit words
 * @tparam DST_SYNC: Dest sync mode; with @p IS_FP32_DEST_ACC_EN it gives the Dest tile capacity
 * @param block_ct_dim: Tiles per tile row; the width a row reduce spans (REDUCE_ROW only)
 * @param block_rt_dim: Tile rows in the block (REDUCE_ROW only)
 * @note Run under VectorMode::RC_custom. This kernel walks Dest itself instead of being invoked
 *       once per face, and REDUCE_ROW deliberately reaches past the tile the caller based it on.
 * @note Int32 SUM and AVG accumulate modulo 2^32: SFPIADD keeps the low 32 bits, so a sum that
 *       leaves the Int32 range wraps silently.
 * @note Call @ref init_reduce before this.
 */
// reduce_dim is lower case on purpose: kernels that reduce are built with -DREDUCE_DIM=..., so a
// template parameter spelled REDUCE_DIM is macro-expanded away before the compiler sees it.
template <
    PoolType POOL_TYPE,
    ReduceDim reduce_dim,
    DataFormat FORMAT,
    bool IS_FP32_DEST_ACC_EN,
    DstSync DST_SYNC = DstSync::SyncHalf>
inline void calculate_reduce(
    [[maybe_unused]] const std::uint32_t block_ct_dim = 1,
    [[maybe_unused]] const std::uint32_t block_rt_dim = 1,
    trisc::Tile32x32Only = {}) {
    static_assert(
        is_supported_reduce_format(FORMAT), "Unsupported reduce format: expected Float32, Float16_b, Float16 or Int32");
    static_assert(
        (POOL_TYPE == PoolType::PROD) == (reduce_dim == ReduceDim::REDUCE_SCALAR),
        "PROD reduces the whole tile (REDUCE_SCALAR only), and REDUCE_SCALAR is supported for PROD only");
    static_assert(
        POOL_TYPE != PoolType::PROD || !reduce_is_int_format<FORMAT>(), "PROD reduce supports float formats only");
    static_assert(
        !reduce_is_32_bit_format<FORMAT>() || IS_FP32_DEST_ACC_EN,
        "a 32-bit reduce format requires a 32-bit Dest (IS_FP32_DEST_ACC_EN)");
    // A column AVG always divides by 32, which an integer can do with a shift
    // (@ref reduce_int_average_col). A row AVG divides by the runtime column count - rarely a power
    // of two, which only the float reciprocal-multiply handles, to within fp32 rounding of 1/num_cols.
    // So integer AVG is column-only.
    static_assert(
        !(reduce_dim == ReduceDim::REDUCE_ROW && POOL_TYPE == PoolType::AVG && reduce_is_int_format<FORMAT>()),
        "Integer row AVG is not supported: the row divisor is a runtime column count. Integer AVG is "
        "column-only; reduce as a float format if you need the row axis.");

    if constexpr (reduce_dim == ReduceDim::REDUCE_SCALAR) {
        LLK_ASSERT(
            block_ct_dim == 1 && block_rt_dim == 1,
            "scalar reduce works a single tile (block_ct_dim == block_rt_dim == 1); call it once per tile");
        reduce_scalar_prod_tile<FORMAT>();
    } else if constexpr (reduce_dim == ReduceDim::REDUCE_COL) {
        LLK_ASSERT(
            block_ct_dim == 1 && block_rt_dim == 1,
            "column reduce works a single tile (block_ct_dim == block_rt_dim == 1); call it once per tile");
        reduce_col_tile<POOL_TYPE, FORMAT>();
    } else {
        constexpr std::uint32_t MAX_DEST_TILES =
            trisc::get_dest_max_tiles<DST_SYNC, IS_FP32_DEST_ACC_EN, trisc::DstTileShape::Tile32x32>();
        LLK_ASSERT(block_ct_dim * block_rt_dim <= MAX_DEST_TILES, "row reduce block does not fit in Dest");

        if constexpr (POOL_TYPE == PoolType::AVG) {
            reduce_row_load_reciprocal(block_ct_dim * REDUCE_COLS_PER_TILE /* num_cols */);
        }
        reduce_row_block<POOL_TYPE, FORMAT>(block_ct_dim, block_rt_dim);
    }
}

}  // namespace sfpu
}  // namespace ckernel
