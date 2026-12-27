// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_math_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"
using namespace ckernel;
using namespace ckernel::trisc;
using namespace ckernel::math;

/**
 * @brief Sets up mop config for eltwise unary datacopy operations.
 *
 * @tparam DATA_COPY_TYPE: Which src register to datacopy from, values = <A2D/B2D>
 * @tparam IS_32b_DEST_EN: Set if math destination register is set to Float32/Int32 mode
 * @tparam HOLD_UNUSED_SRC: With IS_32b_DEST_EN, clear only the used source dvalid per tile (the unused one is held by the unpack init)
 * @param num_rows_inner_loop: Number of rows that will be output by FPU per inner loop. Inner loop runs continuously without setting datavalids, or resetting
 * counters. If unpacker is unpacking 1 32x32 tile, with 1 dvalid -> set this value to 64 rows. If unpacker is unpacking 4 faces (16x16 each), with 4 dvalids ->
 * set this value to 16 rows
 * @param num_dvalids_outer_loop: Number of times required to reset datavalids for the unpacker & counters for math srca/srcb. If unpacker is unpacking 1 32x32
 * tile, with 1 dvalid -> set this value to 1. If unpacker is unpacking 4 faces (16x16 each), with 4 dvalids -> set this value to 4
 */
template <DataCopyType DATA_COPY_TYPE, bool IS_32b_DEST_EN, bool HOLD_UNUSED_SRC = false>
inline void _llk_math_eltwise_unary_datacopy_mop_config_(const std::uint32_t num_rows_inner_loop, const std::uint32_t num_dvalids_outer_loop)
{
    // Divide number of rows by how many rows are output per fpu instruction.
    // The FPU moves ELTWISE_MATH_ROWS rows per MOV (8 on Quasar, 4 on 4row_arch's 4-row FPU); the MOV
    // width MUST match ELTWISE_MATH_ROWS (the dest addr_mod stride + inner-loop divisor), or each MOV
    // writes fewer rows than the stride advances and leaves periodic gaps.
    const std::uint32_t MOP_INNER_LOOP = num_rows_inner_loop >> rows_log2(ELTWISE_MATH_ROWS);
    const std::uint32_t mov_rows_instn = FPU_MOV_ROWS;

    const std::uint32_t MOP_OUTER_LOOP = num_dvalids_outer_loop;

    const auto datacopy_func = [mov_rows_instn](std::uint8_t addr_mod)
    {
        if constexpr (IS_32b_DEST_EN)
        {
            return TT_OP_ELWADD(0 /*clear_dvalid*/, 0 /*dest_accum_en*/, p_elwise::SRCB_NO_BCAST, addr_mod, 0 /*dst*/);
        }
        else if constexpr (DATA_COPY_TYPE == DataCopyType::A2D)
        {
            return TT_OP_MOVA2D(0 /*dest_32b_lo*/, 0 /*src*/, addr_mod, mov_rows_instn, 0 /*dst*/);
        }
        else
        {
            return TT_OP_MOVB2D(0 /*dest_32b_lo*/, 0 /*src*/, addr_mod, mov_rows_instn, 0 /*bcast_datum0*/, 0 /*dst*/);
        }
    };

    ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, datacopy_func(ADDR_MOD_0));

    constexpr std::uint32_t CLR_SRC_VLD = (IS_32b_DEST_EN && !HOLD_UNUSED_SRC)      ? p_cleardvalid::CLR_SRCAB_VLD
                                          : DATA_COPY_TYPE == DataCopyType::A2D ? p_cleardvalid::CLR_SRCA_VLD
                                                                                : p_cleardvalid::CLR_SRCB_VLD;

    // clear srcA and srcB dvalid
    temp.set_end_op(
        TT_OP_CLEARDVALID(CLR_SRC_VLD, 0 /*cleardvalid_S*/, 0 /*dest_dvalid_reset*/, 0 /*dest_dvalid_client_bank_reset*/, 0 /*dest_pulse_last*/, 0 /*reset*/));

    temp.set_last_inner_loop_instr(datacopy_func(ADDR_MOD_1));

    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Sets up addrmods for eltwise unary datacopy operations.
 *
 * @tparam DATA_COPY_TYPE: Which src register to datacopy from, values = <A2D/B2D>
 */
template <DataCopyType DATA_COPY_TYPE>
inline void _llk_math_eltwise_unary_datacopy_addrmod_()
{
    constexpr std::uint8_t use_srca      = (DATA_COPY_TYPE == DataCopyType::A2D);
    constexpr std::uint8_t use_srcb      = (DATA_COPY_TYPE == DataCopyType::B2D);
    constexpr std::uint8_t num_rows_srca = use_srca ? ELTWISE_MATH_ROWS : 0;
    constexpr std::uint8_t num_rows_srcb = use_srcb ? ELTWISE_MATH_ROWS : 0;
    constexpr std::uint8_t num_rows_dest = ELTWISE_MATH_ROWS;

    // Increment rows for src register that is used, inc dest rows
    constexpr addr_mod_t mod0 {
        .srca = {.incr = num_rows_srca},
        .srcb = {.incr = num_rows_srcb},
        .dest = {.incr = num_rows_dest},
    };
    mod0.set(ADDR_MOD_0);

    // Reset src counter that has been used, inc dest
    constexpr addr_mod_t mod1 {
        .srca = {.clr = use_srca},
        .srcb = {.clr = use_srcb},
        .dest = {.incr = ELTWISE_MATH_ROWS},
    };
    mod1.set(ADDR_MOD_1);
}

/**
 * @brief Sets up initialization for eltwise unary datacopy operations.
 *
 * @tparam DATA_COPY_TYPE: Which src register to datacopy from, values = <A2D/B2D>
 * @tparam IS_32b_DEST_EN: Set if math destination register is set to Float32/Int32 mode
 * @tparam HOLD_UNUSED_SRC: Requires IS_32b_DEST_EN. Set when the unpack init holds the unused source (zeroed, dvalid set) across tiles; the MOP then clears only
 * the used source dvalid. Call @ref _llk_math_eltwise_unary_datacopy_release_held_src_ exactly once after the last copy, and do not re-init with HOLD_UNUSED_SRC
 * before that release.
 * @param tensor_shape: Tile shape. The unpacker delivers the whole tile with one dvalid; the FPU copies
 * padded_tile_rows(tensor_shape) rows per tile, and that is also the per-tile Dest stride pack reads back.
 * @param num_tiles: Number of tiles one @ref _llk_math_eltwise_unary_datacopy_ call copies; each tile advances
 * Dest by padded_tile_rows(tensor_shape) rows. Default 1.
 * @note On the unpack thread, pair with @ref _llk_unpack_unary_operand_init_ (T0; or @ref _llk_unpack_tilize_init_ for the tilize datacopy variant); on the
 * pack thread, pair with @ref _llk_pack_init_ (T2).
 * @note @ref _llk_math_eltwise_unary_datacopy_ runs the configured op with matching template args.
 * @note HOLD_UNUSED_SRC pairs only with @ref _llk_unpack_unary_operand_init_ with HOLD_UNUSED_SRC=true (T0); other unpack inits (e.g. tilize) set the unused
 * source dvalid every tile.
 */
template <DataCopyType DATA_COPY_TYPE, bool IS_32b_DEST_EN, bool HOLD_UNUSED_SRC = false>
inline void _llk_math_eltwise_unary_datacopy_init_(const TensorShape& tensor_shape, const std::uint32_t num_tiles = 1)
{
    static_assert(!HOLD_UNUSED_SRC || IS_32b_DEST_EN, "HOLD_UNUSED_SRC requires IS_32b_DEST_EN");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_unary_datacopy_init_", tensor_shape);
    _llk_math_eltwise_unary_datacopy_addrmod_<DATA_COPY_TYPE>();
    _llk_math_eltwise_unary_datacopy_mop_config_<DATA_COPY_TYPE, IS_32b_DEST_EN, HOLD_UNUSED_SRC>(padded_tile_rows(tensor_shape), num_tiles);

    _set_tile_shape_idx_gpr_(padded_tile_rows(tensor_shape));

    // Reset all counters
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Perform an eltwise unary datacopy operation.
 * @param tile_idx: Tile index into the destination register. If dest reg in 16-bit mode -> values = [0 - 8] in double buffering mode, values = [0 - 16] in
 * full mode. If dest reg in 32-bit mode -> values = [0 - 4] in double buffering mode, values = [0 - 8] in full mode
 * @note Call @ref _llk_math_eltwise_unary_datacopy_init_ with matching template args before this function.
 * @note Per-tile Dest stride was recorded by the init (_set_tile_shape_idx_gpr_).
 */
inline void _llk_math_eltwise_unary_datacopy_(const std::uint32_t tile_idx)
{
    // For face_r_dim => 8, dest is dense with tiles. For face_r_dim < 8, dest is sparse with tiles and tiles are placed every 8 rows.
    _set_dst_write_addr_by_rows_(tile_idx);
    // Run MOP
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);

    // Reset all counters
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Releases the unused source register the unpack init held for a 32-bit Dest datacopy (HOLD_UNUSED_SRC).
 *
 * @tparam DATA_COPY_TYPE: Which src register the datacopy reads, values = <A2D/B2D>
 * @note Pairs with @ref _llk_math_eltwise_unary_datacopy_init_ and @ref _llk_unpack_unary_operand_init_ both with HOLD_UNUSED_SRC=true (32-bit Dest only). Call
 * exactly once per hold init, after the last @ref _llk_math_eltwise_unary_datacopy_ and before any re-init with HOLD_UNUSED_SRC. Never call it without a hold init.
 */
template <DataCopyType DATA_COPY_TYPE>
inline void _llk_math_eltwise_unary_datacopy_release_held_src_()
{
    constexpr std::uint32_t HELD = (DATA_COPY_TYPE == DataCopyType::A2D) ? p_cleardvalid::CLR_SRCB_VLD : p_cleardvalid::CLR_SRCA_VLD;
    TTI_CLEARDVALID(HELD, 0 /*cleardvalid_S*/, 0 /*dest_dvalid_reset*/, 0 /*dest_dvalid_client_bank_reset*/, 0 /*dest_pulse_last*/, 0 /*reset*/);
}
