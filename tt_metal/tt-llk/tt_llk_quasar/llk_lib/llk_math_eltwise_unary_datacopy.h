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
template <DataCopyType DATA_COPY_TYPE, bool IS_32b_DEST_EN, std::uint32_t MOP_BANK = 0u>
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

    constexpr std::uint8_t AM_STEP = (MOP_BANK == 1u) ? ADDR_MOD_4 : ADDR_MOD_0;
    constexpr std::uint8_t AM_END  = (MOP_BANK == 1u) ? ADDR_MOD_5 : ADDR_MOD_1;

    ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, datacopy_func(AM_STEP));

    constexpr std::uint32_t CLR_SRC_VLD = IS_32b_DEST_EN                        ? p_cleardvalid::CLR_SRCAB_VLD
                                          : DATA_COPY_TYPE == DataCopyType::A2D ? p_cleardvalid::CLR_SRCA_VLD
                                                                                : p_cleardvalid::CLR_SRCB_VLD;

    // clear srcA and srcB dvalid
    temp.set_end_op(
        TT_OP_CLEARDVALID(CLR_SRC_VLD, 0 /*cleardvalid_S*/, 0 /*dest_dvalid_reset*/, 0 /*dest_dvalid_client_bank_reset*/, 0 /*dest_pulse_last*/, 0 /*reset*/));

    temp.set_last_inner_loop_instr(datacopy_func(AM_END));
    temp.set_last_outer_loop_instr(datacopy_func(AM_END));

    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Sets up addrmods for eltwise unary datacopy operations.
 *
 * @tparam DATA_COPY_TYPE: Which src register to datacopy from, values = <A2D/B2D>
 */
template <DataCopyType DATA_COPY_TYPE, std::uint32_t MOP_BANK = 0u>
inline void _llk_math_eltwise_unary_datacopy_addrmod_()
{
    constexpr std::uint8_t use_srca      = (DATA_COPY_TYPE == DataCopyType::A2D);
    constexpr std::uint8_t use_srcb      = (DATA_COPY_TYPE == DataCopyType::B2D);
    constexpr std::uint8_t num_rows_srca = use_srca ? ELTWISE_MATH_ROWS : 0;
    constexpr std::uint8_t num_rows_srcb = use_srcb ? ELTWISE_MATH_ROWS : 0;
    constexpr std::uint8_t num_rows_dest = ELTWISE_MATH_ROWS;
    constexpr std::uint8_t AM_STEP       = (MOP_BANK == 1u) ? ADDR_MOD_4 : ADDR_MOD_0;
    constexpr std::uint8_t AM_END        = (MOP_BANK == 1u) ? ADDR_MOD_5 : ADDR_MOD_1;

    // Increment rows for src register that is used, inc dest rows
    addr_mod_t {
        .srca = {.incr = num_rows_srca},
        .srcb = {.incr = num_rows_srcb},
        .dest = {.incr = num_rows_dest},
    }
        .set(AM_STEP);

    // Reset src counter that has been used, inc dest
    addr_mod_t {
        .srca = {.clr = use_srca},
        .srcb = {.clr = use_srcb},
        .dest = {.incr = ELTWISE_MATH_ROWS},
    }
        .set(AM_END);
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
namespace llk_math_datacopy_detail
{
inline std::uint32_t replay_num_tiles = 1u;
inline std::uint32_t replay_len       = 0u;
} // namespace llk_math_datacopy_detail

template <DataCopyType DATA_COPY_TYPE, bool IS_32b_DEST_EN, std::uint32_t MOP_BANK = 0u>
inline void _llk_math_eltwise_unary_datacopy_init_(const TensorShape& tensor_shape, const std::uint32_t num_tiles = 1)
{
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_unary_datacopy_init_", tensor_shape);
    _llk_math_eltwise_unary_datacopy_addrmod_<DATA_COPY_TYPE, MOP_BANK>();
    if constexpr (MOP_BANK == 1u)
    {
        ckernel::trisc::_set_dest_section_base_<TRISC_ID>(ckernel::trisc::_get_dest_buffer_base_());
        const std::uint32_t groups         = padded_tile_rows(tensor_shape) >> rows_log2(ELTWISE_MATH_ROWS);
        const std::uint32_t mov_rows_instn = FPU_MOV_ROWS;
        const auto datacopy_op = [mov_rows_instn](const std::uint8_t am, const std::uint8_t clr) -> std::uint32_t
        {
            if constexpr (IS_32b_DEST_EN)
            {
                return TT_OP_ELWADD(clr, 0, p_elwise::SRCB_NO_BCAST, am, 0);
            }
            else if constexpr (DATA_COPY_TYPE == DataCopyType::A2D)
            {
                return TT_OP_MOVA2D(0 /*dest_32b_lo*/, 0 /*src*/, am, mov_rows_instn, 0 /*dst*/);
            }
            else
            {
                return TT_OP_MOVB2D(0 /*dest_32b_lo*/, 0 /*src*/, am, mov_rows_instn, 0 /*bcast_datum0*/, 0 /*dst*/);
            }
        };
        constexpr std::uint8_t CLR_END =
            IS_32b_DEST_EN ? p_elwise::CLR_SRCAB_VLD : (DATA_COPY_TYPE == DataCopyType::A2D ? p_setrwc::CLR_A : p_setrwc::CLR_B);
        const std::uint32_t step_op = datacopy_op(ADDR_MOD_4, 0);
        const std::uint32_t end_op  = IS_32b_DEST_EN ? datacopy_op(ADDR_MOD_5, CLR_END) : datacopy_op(ADDR_MOD_5, 0);
        const std::uint32_t len     = IS_32b_DEST_EN ? groups : (groups + 1u);
        load_replay_buf(0, len, false, 0, 0, [&] {
            for (std::uint32_t g = 0; g + 1u < groups; ++g)
            {
                TT_INSN(step_op);
            }
            TT_INSN(end_op);
            if constexpr (!IS_32b_DEST_EN)
            {
                TT_INSN(TT_OP_SETRWC(CLR_END, 0, 0, 0));
            }
        });
        llk_math_datacopy_detail::replay_num_tiles = num_tiles;
        llk_math_datacopy_detail::replay_len       = len;
    }
    else
    {
        _llk_math_eltwise_unary_datacopy_mop_config_<DATA_COPY_TYPE, IS_32b_DEST_EN, 0u>(padded_tile_rows(tensor_shape), num_tiles);
    }

    _set_tile_shape_idx_gpr_(padded_tile_rows(tensor_shape));

    // Reset all counters
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Perform an eltwise unary datacopy operation.
 * @tparam MOP_BANK: MOP bank programmed by init (0 = default bank0; 1 = bank1 using in-order SETRWC(SET_D)).
 * @param tile_idx: Tile index into the destination register.
 */
template <std::uint32_t MOP_BANK = 0u>
inline void _llk_math_eltwise_unary_datacopy_(const std::uint32_t tile_idx)
{
    if constexpr (MOP_BANK == 1u)
    {
        if (tile_idx == 0u)
        {
            TTI_SETRWC(0, 0, 0, p_setrwc::SET_D);
        }
        const std::uint32_t n   = llk_math_datacopy_detail::replay_num_tiles;
        const std::uint32_t len = llk_math_datacopy_detail::replay_len;
        for (std::uint32_t t = 0; t < n; ++t)
        {
            TT_REPLAY(0, len, 0, 0, 0, 0);
        }
    }
    else
    {
        // For face_r_dim => 8, dest is dense with tiles. For face_r_dim < 8, dest is sparse with tiles and tiles are placed every 8 rows.
        _set_dst_write_addr_by_rows_(tile_idx);
        // Run MOP
        ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);

        // Reset all counters
        _reset_counters_<p_setrwc::SET_ABD_F>();
    }
}
