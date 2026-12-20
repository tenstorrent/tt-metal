// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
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
 * @file llk_math_unary_broadcast.h
 * @brief Math addrmods, MOP, and per-tile run for eltwise unary broadcast from SrcB (scalar, row, or column).
 * Broadcast in place on Dest, after an unpack to dest, is in llk_math_broadcast_dest.h.
 */

/**
 * @brief Programs address modifiers for eltwise unary broadcast from SrcB (MOVB2D / ELWADD paths).
 *
 * @tparam BROADCAST_TYPE: Scalar, row, or column broadcast (must not be NONE), values = <COL/ROW/SCALAR>
 */
template <BroadcastType BROADCAST_TYPE>
inline void _llk_math_eltwise_unary_broadcast_addrmod_()
{
    static_assert(BROADCAST_TYPE != BroadcastType::NONE, "Broadcast type cannot be NONE");

    constexpr std::uint16_t row_step    = static_cast<std::uint16_t>(ELTWISE_MATH_ROWS);
    constexpr std::uint8_t srcb_col_inc = (BROADCAST_TYPE == BroadcastType::COL) ? static_cast<std::uint8_t>(ELTWISE_MATH_ROWS) : static_cast<std::uint8_t>(0);

    addr_mod_t {.srcb = {.incr = srcb_col_inc}, .dest = {.incr = row_step}}.set(ADDR_MOD_0);
    addr_mod_t {.srcb = {.clr = 1}, .dest = {.incr = row_step}}.set(ADDR_MOD_1);
}

/**
 * @brief MOP / replay configuration for unary math broadcast from SrcB.
 *
 * @tparam BROADCAST_TYPE: Scalar, row, or column broadcast, values = <COL/ROW/SCALAR>
 * @tparam EN_32BIT_DEST: True if the Dest register is in 32-bit mode, values = <true/false>
 * @tparam acc_to_dest: Accumulate the broadcast into dest (ELWADD with dest accumulate against a zeroed SrcA)
 * @param tensor_shape: Tile shape for loop counts and row dimensions
 */
template <BroadcastType BROADCAST_TYPE, bool EN_32BIT_DEST, bool acc_to_dest = false>
inline void _llk_math_eltwise_unary_broadcast_mop_config_(const TensorShape& tensor_shape)
{
    static_assert(BROADCAST_TYPE != BroadcastType::NONE, "Broadcast type cannot be NONE");

    constexpr bool use_elwadd     = EN_32BIT_DEST || acc_to_dest;
    const std::uint32_t num_faces = static_cast<std::uint32_t>(tensor_shape.total_num_faces());
    // Faces shorter than 8 rows still fill an 8-row Dest slot (sparse layout), so they take one 8-row instruction.
    const std::uint32_t rows_per_face = padded_face_rows(tensor_shape) >> rows_log2(ELTWISE_MATH_ROWS);
    const std::uint32_t outer         = (use_elwadd || BROADCAST_TYPE != BroadcastType::SCALAR) ? num_faces : 1U;
    const std::uint32_t inner         = (use_elwadd || BROADCAST_TYPE != BroadcastType::SCALAR) ? rows_per_face : num_faces * rows_per_face;
    const bool wait_srcb_per_face     = BROADCAST_TYPE != BroadcastType::SCALAR && tensor_shape.face_r_dim < FACE_R_DIM;

    if constexpr (use_elwadd)
    {
        constexpr auto srcb_bcast                   = (BROADCAST_TYPE == BroadcastType::COL)   ? p_elwise::SRCB_BCAST_COL
                                                      : (BROADCAST_TYPE == BroadcastType::ROW) ? p_elwise::SRCB_BCAST_ROW
                                                                                               : p_elwise::SRCB_BCAST_ALL;
        constexpr std::uint32_t last_inner_addr_mod = (BROADCAST_TYPE == BroadcastType::COL) ? ADDR_MOD_1 : ADDR_MOD_0;
        constexpr std::uint32_t dest_accum          = acc_to_dest ? p_elwise::ENABLE_ACCUM : p_elwise::DISABLE_ACCUM;
        const auto elwadd_bcast_instr               = [srcb_bcast](std::uint32_t clr, std::uint32_t addr_mod)
        { return TT_OP_ELWADD(clr, dest_accum, srcb_bcast, addr_mod, 0 /*dst*/); };

        ckernel_template temp(outer, inner, elwadd_bcast_instr(p_elwise::CLR_NONE, ADDR_MOD_0));
        if constexpr (BROADCAST_TYPE != BroadcastType::SCALAR)
        {
            temp.set_last_inner_loop_instr(elwadd_bcast_instr(p_elwise::CLR_SRCB_VLD, last_inner_addr_mod));
        }
        temp.set_last_outer_loop_instr(elwadd_bcast_instr(p_elwise::CLR_SRCAB_VLD, ADDR_MOD_0));
        if (wait_srcb_per_face)
        {
            temp.set_start_op(TT_OP_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::MATH, p_stall::SRCB_VLD));
        }
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else
    {
        constexpr std::uint32_t bcast_row = (BROADCAST_TYPE != BroadcastType::COL) ? 1U : 0U;
        constexpr std::uint32_t bcast_col = (BROADCAST_TYPE != BroadcastType::ROW) ? 1U : 0U;
        const auto movb2d                 = [bcast_col, bcast_row](std::uint8_t addr_mod)
        { return TT_OP_MOVB2D(0, 0, addr_mod, FPU_MOV_ROWS, bcast_col, bcast_row); }; // dst_addr += 1 enables row broadcast

        ckernel_template temp(outer, inner, movb2d(ADDR_MOD_0));
        temp.set_end_op(TT_OP_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0));
        if constexpr (BROADCAST_TYPE == BroadcastType::SCALAR)
        {
            temp.set_last_outer_loop_instr(movb2d(ADDR_MOD_1));
        }
        else if constexpr (BROADCAST_TYPE == BroadcastType::COL)
        {
            temp.set_last_inner_loop_instr(movb2d(ADDR_MOD_1));
        }
        if (wait_srcb_per_face)
        {
            temp.set_start_op(TT_OP_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::MATH, p_stall::SRCB_VLD));
        }
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
}

/**
 * @brief Init unary-broadcast math: addrmods, mop configuration, reset counters.
 *
 * @tparam BROADCAST_TYPE: Scalar, row, or column broadcast, values = <COL/ROW/SCALAR>
 * @tparam EN_32BIT_DEST: True if the Dest register is in 32-bit mode, values = <true/false>
 * @tparam acc_to_dest: Accumulate the broadcast into dest instead of overwriting it.
 * @param tensor_shape: Passed to addrmod / MOP setup
 * @param src_format: Register format of the broadcast operand; with acc_to_dest it must not be Float32, Int32 or Int16,
 *        nor Int8/UInt8 with a 16-bit dest.
 * @note On the unpack thread, pair with @ref _llk_unpack_unary_broadcast_operands_init_ (T0, SrcB) with matching
 *       BROADCAST_TYPE and acc_to_dest. For broadcast of a tile already in Dest, see @ref _llk_math_broadcast_dest_init_.
 * @note @ref _llk_math_eltwise_unary_broadcast_ runs the configured op with matching template args.
 */
template <BroadcastType BROADCAST_TYPE, bool EN_32BIT_DEST, bool acc_to_dest = false>
inline void _llk_math_eltwise_unary_broadcast_init_(const TensorShape tensor_shape, [[maybe_unused]] const DataFormat src_format)
{
    const bool full_tile =
        tensor_shape.face_r_dim == MAX_FACE_R_DIM && tensor_shape.num_faces_r_dim == MAX_NUM_FACES_R_DIM && tensor_shape.num_faces_c_dim == MAX_NUM_FACES_C_DIM;
    LLK_ASSERT(BROADCAST_TYPE != BroadcastType::COL || full_tile, "Unary column broadcast requires 32x32 tiles");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_unary_broadcast_init_", tensor_shape);
    if constexpr (acc_to_dest)
    {
        // ELWADD reads the operand from SrcB: 32-bit formats need unpack-to-dest broadcast (llk_math_broadcast_dest.h), Int16 is MOV-only, INT8 math needs a
        // 32-bit dest.
        LLK_ASSERT(
            src_format != DataFormat::Float32 && src_format != DataFormat::Int32 && src_format != DataFormat::Int16 &&
                (EN_32BIT_DEST || (src_format != DataFormat::Int8 && src_format != DataFormat::UInt8)),
            "acc_to_dest broadcast does not support Float32, Int32, Int16, or Int8/UInt8 with a 16-bit dest");
    }

    _llk_math_eltwise_unary_broadcast_addrmod_<BROADCAST_TYPE>();
    _llk_math_eltwise_unary_broadcast_mop_config_<BROADCAST_TYPE, EN_32BIT_DEST, acc_to_dest>(tensor_shape);

    // Dest rows per tile, including the 8-row padding of short faces; execute uses it to place tile_idx in Dest.
    _set_tile_shape_idx_gpr_(padded_tile_rows(tensor_shape));

    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Init unary-broadcast math without accumulation; src_format is only needed to validate acc_to_dest.
 */
template <BroadcastType BROADCAST_TYPE, bool EN_32BIT_DEST, bool acc_to_dest = false>
inline void _llk_math_eltwise_unary_broadcast_init_(const TensorShape tensor_shape)
{
    static_assert(!acc_to_dest, "acc_to_dest requires the src_format overload of _llk_math_eltwise_unary_broadcast_init_");
    _llk_math_eltwise_unary_broadcast_init_<BROADCAST_TYPE, EN_32BIT_DEST, acc_to_dest>(tensor_shape, DataFormat::Invalid);
}

/**
 * @brief Run one tile of unary broadcast math: set dest write addr
 *
 * @param tile_idx: Destination tile index within current dest bank (SyncHalf)
 * @note Call @ref _llk_math_eltwise_unary_broadcast_init_ with matching template args before this function.
 */
inline void _llk_math_eltwise_unary_broadcast_(const std::uint32_t tile_idx)
{
    _set_dst_write_addr_by_rows_(tile_idx);

    // Wait condition SRCB_VLD is required as MOVD2B doesn't automatically wait
    // for SrcB[MatrixUnit.SrcBBank].AllowedClient == SrcClient::MatrixUnit. MATH drains the
    // preceding math instructions so their source-bank release has landed before SRCB_VLD tests it.
    // Separately, when unpacking to SrcB the first FPU read of SrcB can see stale data from the unpacker's last write.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH, p_stall::WAIT_SFPU, p_stall::SRCB_VLD);

    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);

    _reset_counters_<p_setrwc::SET_ABD_F>();
}
