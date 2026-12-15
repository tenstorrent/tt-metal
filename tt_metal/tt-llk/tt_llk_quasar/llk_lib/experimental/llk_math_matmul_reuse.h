// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_assert.h"
#include "llk_math_common.h"
#include "llk_math_matmul.h"

/*************************************************************************
 * LLK MATH MATMUL, ONE SOURCE REGISTER RELEASED A PRODUCT
 *************************************************************************/

// The single-tile matmul of _llk_math_matmul_init_ with ct_dim = rt_dim = 1, whose closing MVMUL keeps both SrcA and
// SrcB. Each product then releases whichever registers the next product reloads: in a walk over a block of
// accumulators in which consecutive products share one operand, each unpacker loads one tile every two products
// instead of one tile every product.
//
// A row broadcast into Dest runs beside it (_llk_math_matmul_reuse_bcast_row_): the first row of a tile, e.g. a bias,
// copied down every row of the Dest tiles the products then add onto. It uses neither the MOP nor the matmul's address
// modifiers and replay slots, so the matmul needs no init after it.

namespace llk_math_matmul_reuse_detail
{
// The row broadcast's address modifiers and replay slots. The matmul owns ADDR_MOD_0 to ADDR_MOD_5 and the replay
// slots of its image, from slot 0.
constexpr std::uint8_t bcast_row_addr_mod           = ckernel::ADDR_MOD_6; // no increment
constexpr std::uint8_t bcast_row_next_face_addr_mod = ckernel::ADDR_MOD_7; // SrcB on to the tile's second top face
constexpr std::uint32_t replay_slots                = 32;                  // the replay buffer's depth
constexpr std::uint32_t bcast_row_replay_start      = _llk_math_matmul_replay_buf_len_<false /*ENABLE_2X_FORMAT*/>();
constexpr std::uint32_t bcast_row_fpu_issues        = ckernel::trisc::NUM_FACES * (ckernel::trisc::FACE_R_DIM / ckernel::math::ELTWISE_MATH_ROWS);
// MOVB2D's dst bit 0 copies the source row to every row it moves.
constexpr std::uint32_t movb2d_bcast_row = 1;

// Replay slots of one Dest tile's broadcast: an FPU instruction for every row group of its four faces, and with a
// 32-bit Dest the counter reset that takes SrcB back to the first face.
template <bool EN_32BIT_DEST>
constexpr std::uint32_t bcast_row_replay_len = bcast_row_fpu_issues + (EN_32BIT_DEST ? 1 : 0);
} // namespace llk_math_matmul_reuse_detail

/**
 * @brief Initializes a single-tile matmul of Input 0 * Input 1 -> SrcB * SrcA that keeps both source registers.
 *
 * Programs the matmul address modifiers and replay image for one tile pair, as @ref _llk_math_matmul_init_ does with
 * ct_dim = rt_dim = 1, and a MOP whose closing MVMUL clears neither source register.
 *
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @param src_a_format: Effective SrcA register format (input 1).
 * @param src_b_format: Effective SrcB register format (input 0).
 * @param src_b_shape: Input 0/SrcB tile shape.
 * @param src_a_shape: Input 1/SrcA tile shape.
 * @note Neither 2x (MxFp4_2x) source formats nor direct indexing are supported: the replay image is the plain one.
 * @note @ref _llk_math_matmul_reuse_tile_ runs one product. On the unpack thread, pair with
 *       @ref _llk_unpack_matmul_tilize_in0_init_ (T0).
 */
template <ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline void _llk_math_matmul_reuse_init_(
    const DataFormat src_a_format,
    const DataFormat src_b_format,
    const ckernel::TensorShape src_b_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape src_a_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    LLK_ASSERT(ckernel::validate_matmul_tensor_shapes_(src_b_shape, src_a_shape), "unsupported SrcB/input0 and SrcA/input1 TensorShape pair for matmul");

    constexpr std::uint8_t ct_dim                        = 1; // one tile pair a product
    constexpr std::uint8_t rt_dim                        = 1;
    const auto fidelity                                  = ckernel::math::math_fidelity_schedule<MATH_FIDELITY_TYPE>(src_a_format, src_b_format);
    const _llk_math_matmul_execution_geometry_t geometry = _llk_math_matmul_execution_geometry_(ct_dim, rt_dim, src_b_shape, src_a_shape);
    _llk_math_matmul_addrmod_<false /*ENABLE_2X_FORMAT*/>(fidelity, ct_dim, rt_dim, geometry);
    _llk_math_matmul_load_replay_<false /*ENABLE_2X_FORMAT*/>(geometry.use_half_face_replay);

    // The MOP of _llk_math_matmul_mop_config_, but the tile's closing MVMUL clears no source register.
    constexpr std::uint32_t phase_done_mvmul = TT_OP_MVMUL(ckernel::p_setrwc::CLR_NONE, 0 /*Inst_Mod19*/, ckernel::ADDR_MOD_4, 0 /*Dst*/);
    constexpr std::uint32_t tile_done_mvmul  = TT_OP_MVMUL(ckernel::p_setrwc::CLR_NONE, 0 /*Inst_Mod19*/, ckernel::ADDR_MOD_5, 0 /*Dst*/);
    ckernel::ckernel_template temp(
        1 /*outer*/,
        fidelity.phase_count,
        TT_OP_REPLAY(geometry.replay_start_idx, geometry.replay_len, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/),
        phase_done_mvmul);
    temp.set_last_outer_loop_instr(tile_done_mvmul);
    temp.program_bank0_sw_cntl(ckernel::instrn_buffer);

    ckernel::math::_set_tile_shape_idx_gpr_(geometry.dst_rows_per_tile);
    ckernel::math::_reset_counters_<ckernel::p_setrwc::SET_ABD_F>();
}

/**
 * @brief Multiplies the tiles in SrcB and SrcA into DEST tile dst_index, then releases the source registers in
 * clear_src.
 *
 * @param dst_index: Tile index in the destination register.
 * @param clear_src: Source registers to release, values = <p_setrwc::CLR_A/CLR_B/CLR_AB>. Release the register(s) the
 *        next product reloads; the other one is reused as it is.
 * @note Call @ref _llk_math_matmul_reuse_init_ first. A constant clear_src issues one SETRWC immediate; a runtime one
 *       writes the encoded SETRWC.
 */
inline void _llk_math_matmul_reuse_tile_(const std::uint32_t dst_index, const std::uint32_t clear_src)
{
    LLK_ASSERT(
        clear_src == ckernel::p_setrwc::CLR_A || clear_src == ckernel::p_setrwc::CLR_B || clear_src == ckernel::p_setrwc::CLR_AB,
        "clear_src must release SrcA, SrcB or both");
    ckernel::math::_set_dst_write_addr_by_rows_(dst_index);
    ckernel::ckernel_template::run_bank0_sw_cntl(ckernel::instrn_buffer);
    TT_SETRWC(clear_src, 0 /*Cr*/, 0 /*D*/, ckernel::p_setrwc::SET_ABD_F);
}

/**
 * @brief Programs the row broadcast of @ref _llk_math_matmul_reuse_bcast_row_ beside the matmul.
 *
 * Sets the broadcast's address modifiers and records the copies of one Dest tile in the replay slots after the
 * matmul's image. SrcB holds the source tile's two top faces, whose first rows are the tile's first row: face 0's goes
 * to Dest faces 0 and 2, face 1's to Dest faces 1 and 3. A 16-bit Dest takes the row with MOVB2D, an exact copy; a
 * 32-bit Dest with ELWADD onto a zeroed SrcA, the instructions @ref _llk_math_eltwise_unary_broadcast_ runs for a row
 * broadcast from SrcB.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode
 * @note Call it once, with @ref _llk_math_matmul_reuse_init_ in either order: neither writes the other's address
 *       modifiers or replay slots. The source tile's register format must be the matmul's SrcB format.
 * @note ADDR_MOD_6 and ADDR_MOD_7 stay as programmed here (with a 32-bit Dest ADDR_MOD_7 advances SrcB by a face): an
 *       operation that relies on them, e.g. an SFPU one, must program them again.
 * @note 32x32 tiles only. On the unpack thread, @ref _llk_unpack_matmul_tilize_in0_load_bcast_row_ loads the row.
 */
template <bool EN_32BIT_DEST>
inline void _llk_math_matmul_reuse_bcast_row_init_()
{
    namespace detail                   = llk_math_matmul_reuse_detail;
    constexpr std::uint32_t replay_len = detail::bcast_row_replay_len<EN_32BIT_DEST>;
    static_assert(detail::bcast_row_replay_start + replay_len <= detail::replay_slots, "the row broadcast does not fit the replay buffer beside the matmul");

    ckernel::addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(detail::bcast_row_addr_mod);
    if constexpr (EN_32BIT_DEST)
    {
        ckernel::addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = ckernel::trisc::FACE_R_DIM}, .dest = {.incr = 0}}.set(detail::bcast_row_next_face_addr_mod);
        // Dest faces 0 and 2 from SrcB's face 0, then SrcB one face on for Dest faces 1 and 3, then the counters reset.
        ckernel::load_replay_buf<detail::bcast_row_replay_start, replay_len>(
            []
            {
#pragma GCC unroll 4
                for (const std::uint32_t face : {0u, 2u, 1u, 3u})
                {
#pragma GCC unroll 4
                    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::trisc::FACE_R_DIM>())
                    {
                        const bool last_of_src_face = face == 2u && row + ckernel::math::ELTWISE_MATH_ROWS == ckernel::trisc::FACE_R_DIM;
                        TTI_ELWADD(
                            ckernel::p_elwise::CLR_NONE,
                            ckernel::p_elwise::DISABLE_ACCUM,
                            ckernel::p_elwise::SRCB_BCAST_ROW,
                            last_of_src_face ? detail::bcast_row_next_face_addr_mod : detail::bcast_row_addr_mod,
                            face * ckernel::trisc::FACE_R_DIM + row);
                    }
                }
                TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0 /*Cr*/, 0 /*D*/, ckernel::p_setrwc::SET_ABD_F);
            });
    }
    else
    {
        // Dest faces 0 and 2 read SrcB's face 0, Dest faces 1 and 3 its face 1.
        ckernel::load_replay_buf<detail::bcast_row_replay_start, replay_len>(
            []
            {
#pragma GCC unroll 4
                for (std::uint32_t face = 0; face < ckernel::trisc::NUM_FACES; ++face)
                {
                    const std::uint32_t src_row = (face % ckernel::MAX_NUM_FACES_C_DIM) * ckernel::trisc::FACE_R_DIM;
#pragma GCC unroll 4
                    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::trisc::FACE_R_DIM>())
                    {
                        TTI_MOVB2D(
                            ckernel::p_mov::DEST_NORM,
                            src_row,
                            detail::bcast_row_addr_mod,
                            ckernel::math::FPU_MOV_ROWS,
                            ckernel::p_movb2d::BCAST_OFF,
                            face * ckernel::trisc::FACE_R_DIM + row + detail::movb2d_bcast_row);
                    }
                }
            });
    }
}

/**
 * @brief Copies the first row of the tile in SrcB down every row of num_tiles Dest tiles, then releases SrcB (and,
 * with a 32-bit Dest, the zeroed SrcA).
 *
 * The Dest tiles are dst_index, dst_index + dst_step, ...: e.g. the accumulators of one output column of a block.
 *
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit (Float32/Int32) mode
 * @param dst_index: Index of the first tile in the destination register.
 * @param dst_step: Distance between consecutive tiles in the destination register.
 * @param num_tiles: Number of Dest tiles the row is copied into.
 * @note Call @ref _llk_math_matmul_reuse_init_ and @ref _llk_math_matmul_reuse_bcast_row_init_ first; products of
 *       @ref _llk_math_matmul_reuse_tile_ can follow without another init.
 */
template <bool EN_32BIT_DEST>
inline void _llk_math_matmul_reuse_bcast_row_(const std::uint32_t dst_index, const std::uint32_t dst_step, const std::uint32_t num_tiles)
{
    namespace detail = llk_math_matmul_reuse_detail;
    // MOVB2D does not wait for SrcB by itself. MATH drains the products issued before, so that their release of the
    // source registers has landed before SRCB_VLD tests SrcB.
    TTI_STALLWAIT(ckernel::p_stall::STALL_MATH, ckernel::p_stall::MATH, ckernel::p_stall::WAIT_SFPU, ckernel::p_stall::SRCB_VLD);
    for (std::uint32_t tile = 0; tile < num_tiles; ++tile)
    {
        ckernel::math::_set_dst_write_addr_by_rows_(dst_index + tile * dst_step);
        TTI_REPLAY(
            detail::bcast_row_replay_start,
            detail::bcast_row_replay_len<EN_32BIT_DEST>,
            0 /*last*/,
            0 /*set_mutex*/,
            0 /*execute_while_loading*/,
            0 /*load_mode*/);
    }
    TTI_CLEARDVALID(EN_32BIT_DEST ? ckernel::p_cleardvalid::CLR_SRCAB_VLD : ckernel::p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
}
