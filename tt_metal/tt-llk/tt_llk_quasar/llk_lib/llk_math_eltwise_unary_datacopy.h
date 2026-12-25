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
 * @param num_rows_inner_loop: Number of rows that will be output by FPU per inner loop. Inner loop runs continuously without setting datavalids, or resetting
 * counters. If unpacker is unpacking 1 32x32 tile, with 1 dvalid -> set this value to 64 rows. If unpacker is unpacking 4 faces (16x16 each), with 4 dvalids ->
 * set this value to 16 rows
 * @param num_dvalids_outer_loop: Number of times required to reset datavalids for the unpacker & counters for math srca/srcb. If unpacker is unpacking 1 32x32
 * tile, with 1 dvalid -> set this value to 1. If unpacker is unpacking 4 faces (16x16 each), with 4 dvalids -> set this value to 4
 */
template <DataCopyType DATA_COPY_TYPE, bool IS_32b_DEST_EN, bool HOLD_ZERO_SRC = false>
inline void _llk_math_eltwise_unary_datacopy_mop_config_(const std::uint32_t num_rows_inner_loop, const std::uint32_t num_dvalids_outer_loop)
{
    // Divide number of rows by how many rows are output per fpu instruction.
    // The FPU moves ELTWISE_MATH_ROWS rows per MOV (8 on Quasar, 4 on 4row_arch's 4-row FPU); the MOV
    // width MUST match ELTWISE_MATH_ROWS (the dest addr_mod stride + inner-loop divisor), or each MOV
    // writes fewer rows than the stride advances and leaves periodic gaps.
    const std::uint32_t MOP_INNER_LOOP = num_rows_inner_loop >> rows_log2(ELTWISE_MATH_ROWS);
    const std::uint32_t mov_rows_instn = FPU_MOV_ROWS;

    const std::uint32_t MOP_OUTER_LOOP = num_dvalids_outer_loop;

    const auto datacopy_func = [mov_rows_instn](std::uint8_t addr_mod, std::uint8_t clear_dvalid = 0)
    {
        if constexpr (IS_32b_DEST_EN)
        {
            return TT_OP_ELWADD(clear_dvalid, 0 /*dest_accum_en*/, p_elwise::SRCB_NO_BCAST, addr_mod, 0 /*dst*/);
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

    if constexpr (IS_32b_DEST_EN)
    {
        // ELWADD clears SrcA/SrcB dvalid directly on the last row of each tile; ADDR_MOD_3 also resets Dest on the final tile.
        constexpr std::uint8_t CLR_ACTIVE_VLD = (DATA_COPY_TYPE == DataCopyType::A2D) ? p_elwise::CLR_SRCA_VLD : p_elwise::CLR_SRCB_VLD;
        constexpr std::uint8_t CLR_TILE_VLD   = HOLD_ZERO_SRC ? CLR_ACTIVE_VLD : p_elwise::CLR_SRCAB_VLD;
        temp.set_last_inner_loop_instr(datacopy_func(ADDR_MOD_1, CLR_TILE_VLD));
        temp.set_last_outer_loop_instr(datacopy_func(ADDR_MOD_3, CLR_TILE_VLD));
    }
    else
    {
        constexpr std::uint32_t CLR_SRC_VLD = (DATA_COPY_TYPE == DataCopyType::A2D) ? p_cleardvalid::CLR_SRCA_VLD : p_cleardvalid::CLR_SRCB_VLD;
        temp.set_end_op(TT_OP_CLEARDVALID(
            CLR_SRC_VLD, 0 /*cleardvalid_S*/, 0 /*dest_dvalid_reset*/, 0 /*dest_dvalid_client_bank_reset*/, 0 /*dest_pulse_last*/, 0 /*reset*/));
        temp.set_last_inner_loop_instr(datacopy_func(ADDR_MOD_1));
        temp.set_last_outer_loop_instr(datacopy_func(ADDR_MOD_3));
    }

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
    addr_mod_t {
        .srca = {.incr = num_rows_srca},
        .srcb = {.incr = num_rows_srcb},
        .dest = {.incr = num_rows_dest},
    }
        .set(ADDR_MOD_0);

    // Reset src counter that has been used, inc dest (between tiles of a multi-tile block)
    addr_mod_t {
        .srca = {.clr = use_srca},
        .srcb = {.clr = use_srcb},
        .dest = {.incr = ELTWISE_MATH_ROWS},
    }
        .set(ADDR_MOD_1);

    // Reset src and dest counters on the final instruction of the MOP (leaves ADDR_MOD_2 free for transpose_dest)
    addr_mod_t {
        .srca = {.clr = use_srca},
        .srcb = {.clr = use_srcb},
        .dest = {.clr = 1},
    }
        .set(ADDR_MOD_3);
}

/**
 * @brief Sets up initialization for eltwise unary datacopy operations.
 *
 * @tparam DATA_COPY_TYPE: Which src register to datacopy from, values = <A2D/B2D>
 * @tparam IS_32b_DEST_EN: Set if math destination register is set to Float32/Int32 mode
 * @param tensor_shape: Tile shape. The unpacker delivers the whole tile with one dvalid; the FPU copies
 * padded_tile_rows(tensor_shape) rows per tile, and that is also the per-tile Dest stride pack reads back.
 * @param num_tiles: Number of tiles one @ref _llk_math_eltwise_unary_datacopy_ call copies; each tile advances
 * Dest by padded_tile_rows(tensor_shape) rows. Default 1.
 * @note On the unpack thread, pair with @ref _llk_unpack_unary_operand_init_ (T0; or @ref _llk_unpack_tilize_init_ for the tilize datacopy variant); on the
 * pack thread, pair with @ref _llk_pack_init_ (T2).
 * @note @ref _llk_math_eltwise_unary_datacopy_ runs the configured op with matching template args.
 */
template <DataCopyType DATA_COPY_TYPE, bool IS_32b_DEST_EN, bool HOLD_ZERO_SRC = false>
inline void _llk_math_eltwise_unary_datacopy_init_(const TensorShape& tensor_shape, const std::uint32_t num_tiles = 1)
{
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_unary_datacopy_init_", tensor_shape);
    _llk_math_eltwise_unary_datacopy_addrmod_<DATA_COPY_TYPE>();
    _llk_math_eltwise_unary_datacopy_mop_config_<DATA_COPY_TYPE, IS_32b_DEST_EN, HOLD_ZERO_SRC>(padded_tile_rows(tensor_shape), num_tiles);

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
template <bool USE_SETRWC = false>
inline void _llk_math_eltwise_unary_datacopy_(const std::uint32_t tile_idx)
{
    // For face_r_dim => 8, dest is dense with tiles. For face_r_dim < 8, dest is sparse with tiles and tiles are placed every 8 rows.
    if constexpr (USE_SETRWC)
    {
        const std::uint32_t dst_row = (tile_idx << ckernel::trisc::dest_tile_shape_idx) + ckernel::trisc::_get_dest_buffer_base_();
        TT_SETRWC(p_setrwc::CLR_NONE, 0, dst_row, p_setrwc::SET_D);
    }
    else
    {
        _set_dst_write_addr_by_rows_(tile_idx);
    }
    // Run MOP (ADDR_MOD_3 resets src and dest counters on the final instruction)
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
}
