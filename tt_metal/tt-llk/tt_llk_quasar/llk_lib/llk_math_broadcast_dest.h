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
 * @brief Programs address modifiers for broadcast in place on Dest (MOVD2B / MOVB2D paths).
 *
 * @tparam BROADCAST_TYPE: Scalar, row, or column broadcast (must not be NONE), values = <COL/ROW/SCALAR>
 * @param tensor_shape: Face geometry (face_r_dim, num_faces) for the dest<->srcB addrmods
 */
template <BroadcastType BROADCAST_TYPE>
inline void _llk_math_broadcast_dest_addrmod_(const TensorShape& tensor_shape)
{
    static_assert(BROADCAST_TYPE != BroadcastType::NONE, "Broadcast type cannot be NONE");

    constexpr std::uint16_t row_step    = static_cast<std::uint16_t>(ELTWISE_MATH_ROWS);
    constexpr std::uint8_t srcb_col_inc = (BROADCAST_TYPE == BroadcastType::COL) ? static_cast<std::uint8_t>(ELTWISE_MATH_ROWS) : static_cast<std::uint8_t>(0);

    addr_mod_t {.srcb = {.incr = srcb_col_inc}, .dest = {.incr = row_step}}.set(ADDR_MOD_0);
    addr_mod_t {.srcb = {.clr = 1}, .dest = {.incr = row_step}}.set(ADDR_MOD_1);

    if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
    {
        addr_mod_t {
            .srcb = {.incr = 0},
            .dest = {.incr = static_cast<std::uint16_t>(padded_face_rows(tensor_shape))},
        }
            .set(ADDR_MOD_3);
    }
    else if constexpr (BROADCAST_TYPE == BroadcastType::COL)
    {
        addr_mod_t {
            .srcb = {.incr = 0},
            .dest = {.incr = static_cast<std::uint16_t>(tensor_shape.face_r_dim * tensor_shape.num_faces_c_dim)},
        }
            .set(ADDR_MOD_3);
    }
    else
    {
        addr_mod_t {
            .srcb = {.incr = 0},
            .dest = {.incr = row_step},
        }
            .set(ADDR_MOD_3);
    }

    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 0},
    }
        .set(ADDR_MOD_4);
}

/**
 * @brief MOP / replay configuration for broadcast in place on Dest.
 *
 * Records MOVD2B reads from dest followed by MOVB2D broadcast writes in the replay buffer, on both DEST planes of a
 * 32-bit DEST or on DEST_NORM of a 16-bit DEST.
 *
 * @tparam BROADCAST_TYPE: Scalar, row, or column broadcast, values = <COL/ROW/SCALAR>
 * @tparam EN_32BIT_DEST: True if the Dest register is in 32-bit mode, values = <true/false>
 * @param tensor_shape: Tile shape for loop counts and row dimensions
 */
template <BroadcastType BROADCAST_TYPE, bool EN_32BIT_DEST>
inline void _llk_math_broadcast_dest_mop_config_(const TensorShape& tensor_shape)
{
    static_assert(BROADCAST_TYPE != BroadcastType::NONE, "Broadcast type cannot be NONE");

    // A 32-bit DEST is read and written on both planes (hi16 via DEST_NORM, lo16 via DEST_32B_LOW), a 16-bit DEST on DEST_NORM only.
    constexpr std::uint32_t PLANES        = EN_32BIT_DEST ? 2 : 1;
    constexpr std::uint32_t MOVS_PER_FACE = FACE_R_DIM / ELTWISE_MATH_ROWS;
    // Row/scalar broadcast caches eight source rows, independently of the FPU width.
    constexpr std::uint32_t SOURCE_ROWS = 8;
    constexpr std::uint32_t READ_MOVS   = PLANES * SOURCE_ROWS / ELTWISE_MATH_ROWS;

    if constexpr (BROADCAST_TYPE == BroadcastType::COL)
    {
        constexpr std::uint32_t replay_buf_len = 3 * PLANES * MOVS_PER_FACE;
        load_replay_buf<0, replay_buf_len>(
            []
            {
        // Cache F0/F2 hi16 in SrcB[0:15] and, on a 32-bit DEST, lo16 in SrcB[16:31].
#pragma GCC unroll 4
                for (const auto row : fpu_row_offsets<FACE_R_DIM>())
                {
                    TTI_MOVD2B(p_mov::DEST_NORM, row, ADDR_MOD_4, FPU_MOV_ROWS, p_movd2b::TRANSPOSE_OFF, row);
                    if constexpr (EN_32BIT_DEST)
                    {
                        TTI_MOVD2B(p_mov::DEST_32B_LOW, FACE_R_DIM + row, ADDR_MOD_4, FPU_MOV_ROWS, p_movd2b::TRANSPOSE_OFF, row);
                    }
                }

            // Broadcast the cached planes to F0,F1/F2,F3 after all source rows are cached.
#pragma GCC unroll 4
                for (const auto row : fpu_row_offsets<FACE_R_DIM>())
                {
                    // Advance from F0 to F2 after the final MOV.
                    const std::uint8_t last_addr_mod = row + ELTWISE_MATH_ROWS == FACE_R_DIM ? ADDR_MOD_3 : ADDR_MOD_4;
                    TTI_MOVB2D(p_mov::DEST_NORM, row, ADDR_MOD_4, FPU_MOV_ROWS, p_movb2d::BCAST_ON, row);
                    TTI_MOVB2D(p_mov::DEST_NORM, row, EN_32BIT_DEST ? ADDR_MOD_4 : last_addr_mod, FPU_MOV_ROWS, p_movb2d::BCAST_ON, FACE_R_DIM + row);
                    if constexpr (EN_32BIT_DEST)
                    {
                        TTI_MOVB2D(p_mov::DEST_32B_LOW, FACE_R_DIM + row, ADDR_MOD_4, FPU_MOV_ROWS, p_movb2d::BCAST_ON, row);
                        TTI_MOVB2D(p_mov::DEST_32B_LOW, FACE_R_DIM + row, last_addr_mod, FPU_MOV_ROWS, p_movb2d::BCAST_ON, FACE_R_DIM + row);
                    }
                }
            });

        ckernel_template temp(1 /* mop_outer_loop */, 2 /* mop_inner_loop */, TT_OP_REPLAY(0, replay_buf_len, 0, 0, 0, 0));
        temp.set_end_op(TT_OP_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
    {
        // Face slot rows (8 or 16) and the Dest distance from a top face to the face below it.
        const std::uint32_t face_rows       = padded_face_rows(tensor_shape);
        const std::uint32_t face_below_step = tensor_shape.num_faces_c_dim * face_rows;
        const std::uint32_t num_faces_r     = tensor_shape.num_faces_r_dim;
        const std::uint32_t replay_buf_len  = READ_MOVS + PLANES * num_faces_r * (face_rows / ELTWISE_MATH_ROWS);
        // One run per face column: cache the column's top-face source rows, then broadcast row 0 down the column.
        load_replay_buf(
            0u,
            replay_buf_len,
            false /*exec_while_loading*/,
            0 /*set_mutex*/,
            0 /*last*/,
            [face_rows, face_below_step, num_faces_r]
            {
        // Read the top face's rows[0:7] hi16 and, on a 32-bit DEST, lo16 from DEST → SrcB[0:15].
#pragma GCC unroll 4
                for (const auto row : fpu_row_offsets<SOURCE_ROWS>())
                {
                    TTI_MOVD2B(p_mov::DEST_NORM, row, ADDR_MOD_4, FPU_MOV_ROWS, p_movd2b::TRANSPOSE_OFF, row);
                    if constexpr (EN_32BIT_DEST)
                    {
                        TTI_MOVD2B(p_mov::DEST_32B_LOW, SOURCE_ROWS + row, ADDR_MOD_4, FPU_MOV_ROWS, p_movd2b::TRANSPOSE_OFF, row);
                    }
                }

                // Broadcast row 0 to every face of the column; +1 on dst enables row broadcast.
                // The last write moves Dest to the next face column.
                for (std::uint32_t row = 0; row < face_rows; row += ELTWISE_MATH_ROWS)
                {
                    const bool last_row = row + ELTWISE_MATH_ROWS == face_rows;
                    for (std::uint32_t face_r = 0; face_r < num_faces_r; ++face_r)
                    {
                        const bool last = !EN_32BIT_DEST && last_row && face_r == num_faces_r - 1;
                        TT_MOVB2D(p_mov::DEST_NORM, 0, last ? ADDR_MOD_3 : ADDR_MOD_4, FPU_MOV_ROWS, p_movb2d::BCAST_OFF, face_r * face_below_step + row + 1);
                    }
                    if constexpr (EN_32BIT_DEST)
                    {
                        for (std::uint32_t face_r = 0; face_r < num_faces_r; ++face_r)
                        {
                            const bool last = last_row && face_r == num_faces_r - 1;
                            TT_MOVB2D(
                                p_mov::DEST_32B_LOW,
                                SOURCE_ROWS,
                                last ? ADDR_MOD_3 : ADDR_MOD_4,
                                FPU_MOV_ROWS,
                                p_movb2d::BCAST_OFF,
                                face_r * face_below_step + row + 1);
                        }
                    }
                }
            });

        ckernel_template temp(1 /* mop_outer_loop */, tensor_shape.num_faces_c_dim /* one run per face column */, TT_OP_REPLAY(0, replay_buf_len, 0, 0, 0, 0));
        temp.set_end_op(TT_OP_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else // BroadcastType::SCALAR
    {
        constexpr std::uint32_t replay_buf_len = READ_MOVS + PLANES;
        load_replay_buf<0, replay_buf_len>(
            []
            {
        // Read F0 rows[0:7] hi16 and, on a 32-bit DEST, lo16 from DEST → SrcB[0:15].
#pragma GCC unroll 4
                for (const auto row : fpu_row_offsets<SOURCE_ROWS>())
                {
                    TTI_MOVD2B(p_mov::DEST_NORM, row, ADDR_MOD_4, FPU_MOV_ROWS, p_movd2b::TRANSPOSE_OFF, row);
                    if constexpr (EN_32BIT_DEST)
                    {
                        TTI_MOVD2B(p_mov::DEST_32B_LOW, SOURCE_ROWS + row, ADDR_MOD_4, FPU_MOV_ROWS, p_movd2b::TRANSPOSE_OFF, row);
                    }
                }

                // The MOP replays only these writes after caching the source once.
                TTI_MOVB2D(p_mov::DEST_NORM, 0, EN_32BIT_DEST ? ADDR_MOD_4 : ADDR_MOD_3, FPU_MOV_ROWS, p_movb2d::BCAST_ON, 0 + 1);
                if constexpr (EN_32BIT_DEST)
                {
                    TTI_MOVB2D(p_mov::DEST_32B_LOW, SOURCE_ROWS, ADDR_MOD_3, FPU_MOV_ROWS, p_movb2d::BCAST_ON, 0 + 1);
                }
            });

        ckernel_template temp(
            1 /* mop_outer_loop */,
            padded_tile_rows(tensor_shape) / ELTWISE_MATH_ROWS /* one 8-row write per run */,
            TT_OP_REPLAY(READ_MOVS, PLANES, 0, 0, 0, 0));
        temp.set_start_op(TT_OP_REPLAY(0, READ_MOVS, 0, 0, 0, 0));
        temp.set_end_op(TT_OP_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
}

/**
 * @brief Init broadcast in place on Dest: addrmods, mop configuration, reset counters.
 *
 * @tparam BROADCAST_TYPE: Scalar, row, or column broadcast, values = <COL/ROW/SCALAR>
 * @tparam EN_32BIT_DEST: True if the Dest register is in 32-bit mode, values = <true/false>
 * @param tensor_shape: Passed to addrmod / MOP setup
 * @note Call @ref _configure_alu_cfg_ <AluCfgType::MOV_OPS_EXPLICIT_FORMAT, EN_32BIT_DEST> before this function.
 * @note On the unpack thread (T0), unpack the whole tile to Dest first with @ref _llk_unpack_unary_operand_to_dest_init_ /
 *       @ref _llk_unpack_unary_operand_to_dest_tile_ (or the block call), under the Dest borrow or dest dvalid handshake.
 *       The broadcast reads only the source rows it needs from the tile: SCALAR = face 0 row 0, ROW = row 0 of each top
 *       face, COL = faces 0 and 2.
 * @note @ref _llk_math_broadcast_dest_ runs the configured op with matching template args.
 */
template <BroadcastType BROADCAST_TYPE, bool EN_32BIT_DEST>
inline void _llk_math_broadcast_dest_init_(const TensorShape tensor_shape)
{
    const bool full_tile =
        tensor_shape.face_r_dim == MAX_FACE_R_DIM && tensor_shape.num_faces_r_dim == MAX_NUM_FACES_R_DIM && tensor_shape.num_faces_c_dim == MAX_NUM_FACES_C_DIM;
    LLK_ASSERT(BROADCAST_TYPE != BroadcastType::COL || full_tile, "Column broadcast requires 32x32 tiles");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_broadcast_dest_init_", tensor_shape);

    _llk_math_broadcast_dest_addrmod_<BROADCAST_TYPE>(tensor_shape);
    _llk_math_broadcast_dest_mop_config_<BROADCAST_TYPE, EN_32BIT_DEST>(tensor_shape);

    // Dest rows per tile, including the 8-row padding of short faces; execute uses it to place tile_idx in Dest.
    _set_tile_shape_idx_gpr_(padded_tile_rows(tensor_shape));

    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Run one tile of broadcast in place on Dest: set dest write addr, run the MOP.
 *
 * @param tile_idx: Dest tile index within the current dest bank (SyncHalf)
 * @note Call @ref _llk_math_broadcast_dest_init_ with matching template args before this function.
 * @note The unpack thread sets one dummy SrcB dvalid per tile (@ref _llk_unpack_set_srcB_dummy_valid_), since the
 *       MOVD2B reads here stall on SrcB validity.
 */
inline void _llk_math_broadcast_dest_(const std::uint32_t tile_idx)
{
    _set_dst_write_addr_by_rows_(tile_idx);

    // Wait condition SRCB_VLD is required as MOVD2B doesn't automatically wait
    // for SrcB[MatrixUnit.SrcBBank].AllowedClient == SrcClient::MatrixUnit. MATH drains the
    // preceding math instructions so their source-bank release has landed before SRCB_VLD tests it.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH, p_stall::WAIT_SFPU, p_stall::SRCB_VLD);

    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);

    _reset_counters_<p_setrwc::SET_ABD_F>();
}
