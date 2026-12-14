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
