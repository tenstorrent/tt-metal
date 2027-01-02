// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_trisc_common.h"
#include "llk_unpack_common.h"
using namespace ckernel;

/**
 * @brief Builds the MOP that unpacks operand 0 into SrcB and operand 1 into SrcA for matrix multiply.
 *
 * The matrix multiply FPU operation computes SrcB * SrcA. To obtain the row-major result
 * Input0 * Input1, SrcA and SrcB are loaded from Input1 and Input0 respectively. This unpacker only
 * sets up Input0 [rt_dim, 1] x Input1 [1, ct_dim]; kt_dim is assumed to be iterated over outside this
 * call. Constraints: ct_dim * rt_dim <= 8 tiles in a 16-bit format, ct_dim * rt_dim <= 4 tiles in a 32-bit format.
 *
 * @tparam TRANSPOSE_EN: Unpacks a transposed version of fully-tiled SrcA
 * @param buf_desc_id_0/1: The buffer descriptor ID where the buffer information is
 *        stored in the buffer descriptor table, values = 0 - 32
 * @param ct_dim: Number of tiles in the column dimension for input1 of the matrix multiply.
 * @param rt_dim: Number of tiles in the row dimension for input0 of the matrix multiply.
 * @param kt_dim: Number of tiles in the common dimension between input0 and input1 of the matrix multiply.
 */
template <bool TRANSPOSE_EN = false>
inline void _llk_unpack_matmul_mop_config_(
    std::uint32_t buf_desc_id_0, std::uint32_t buf_desc_id_1, std::uint8_t ct_dim, std::uint8_t rt_dim, std::uint32_t kt_dim)
{
    const bool reuse_a                     = ct_dim >= rt_dim;
    constexpr std::uint32_t MOP_OUTER_LOOP = 1;
    const std::uint32_t MOP_INNER_LOOP     = reuse_a ? ct_dim : rt_dim;

    if constexpr (TRANSPOSE_EN)
    {
        load_replay_buf<0, NUM_FACES>(
            [buf_desc_id_1]
            {
                TT_UNPACR0_FACE(
                    0 /*Dst Face Idx*/, 0 /*Src Face Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id_1, 0 /*SetDatValid*/);
                TT_UNPACR0_FACE(
                    1 /*Dst Face Idx*/, 2 /*Src Face Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id_1, 0 /*SetDatValid*/);
                TT_UNPACR0_FACE(
                    2 /*Dst Face Idx*/, 1 /*Src Face Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id_1, 0 /*SetDatValid*/);
                TT_UNPACR0_FACE(
                    3 /*Dst Face Idx*/, 3 /*Src Face Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id_1, 1 /*SetDatValid*/);
            });

        const std::uint32_t src_a_replay = TT_OP_REPLAY(0, NUM_FACES, 0, 0, 0, 0);

        if (reuse_a)
        {
            // SrcA is iterated over. It needs the tile increment.
            ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, src_a_replay, TT_OP_INC_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 1));
            temp.set_start_op(TT_OP_UNPACR1_TILE_INC(0, 0, buf_desc_id_0, 1 /*Set Dvalid*/));
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
        else
        {
            // SrcA is loaded once per MOP run, so no tile step is needed.
            ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, TT_OP_UNPACR1_TILE_INC(0, kt_dim, buf_desc_id_0, 1 /*Set Dvalid*/));
            temp.set_start_op(src_a_replay);
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
    }
    else
    {
        std::uint32_t unpack_instrn;
        std::uint32_t unpack_reuse_instrn;

        if (reuse_a)
        {
            unpack_instrn       = TT_OP_UNPACR0_TILE_INC(0, 1, buf_desc_id_1, 1 /*Set Dvalid*/);
            unpack_reuse_instrn = TT_OP_UNPACR1_TILE_INC(0, 0, buf_desc_id_0, 1 /*Set Dvalid*/);
        }
        else
        {
            unpack_instrn       = TT_OP_UNPACR1_TILE_INC(0, kt_dim, buf_desc_id_0, 1 /*Set Dvalid*/);
            unpack_reuse_instrn = TT_OP_UNPACR0_TILE_INC(0, 0, buf_desc_id_1, 1 /*Set Dvalid*/);
        }
        ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, unpack_instrn);
        temp.set_start_op(unpack_reuse_instrn);
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
}

/**
 * @brief Returns the number of unpacker source-counter units for each software tile.
 *
 * Full four-face tiles use one hardware tile. Other supported shapes use one hardware tile per face.
 *
 * @param tensor_shape: Shape of the operand tile.
 */
inline std::uint32_t _llk_unpack_matmul_src_tile_scale_(const TensorShape tensor_shape)
{
    return tensor_shape.total_num_faces() == NUM_FACES ? 1 : tensor_shape.total_num_faces();
}

/**
 * @brief Records one operand's tile-unpack sequence.
 *
 * A tiny-tile buffer descriptor has z_dim = 1, so each logical face is one hardware tile. A full-tile
 * buffer descriptor has z_dim = 4 and unpacks in one instruction when !TRANSPOSE_EN.
 * Otherwise, the TRANSPOSE + full-tile unpacks in four instructions. Short faces clear the current Src bank.
 *
 * @tparam UNP_SEL: Destination Src register, values = <p_unpacr::UNP_A/UNP_B>.
 * @tparam TRANSPOSE_EN: Unpacks a transposed version of fully-tiled SrcA
 * @param replay_start: Replay-buffer index at which to start recording.
 * @param buf_desc_id: Buffer descriptor ID in the unpacker BFD table.
 * @param tensor_shape: Shape of the operand tile.
 * @param advance_to_next_tile: Advances the source counter past the final hardware tile.
 * @param tiles_per_group: Number of streamed tiles packed into one Src bank (1, 2, or 4).
 * @param src_tile_stride: L1 tile stride between consecutive grouped tiles.
 * @return Number of instructions recorded.
 */
template <std::uint32_t UNP_SEL, bool TRANSPOSE_EN = false>
inline std::uint32_t _llk_unpack_matmul_load_tile_replay_(
    const std::uint32_t replay_start,
    const std::uint32_t buf_desc_id,
    const TensorShape tensor_shape,
    const bool advance_to_next_tile,
    const std::uint32_t tiles_per_group = 1,
    const std::uint32_t src_tile_stride = 1)
{
    static_assert(UNP_SEL == p_unpacr::UNP_A || UNP_SEL == p_unpacr::UNP_B, "Matmul operands must unpack to SrcA or SrcB");
    static_assert(!TRANSPOSE_EN || UNP_SEL == p_unpacr::UNP_A, "Only SrcA can be transposed");

    const std::uint32_t hw_per_tile     = _llk_unpack_matmul_src_tile_scale_(tensor_shape);
    const std::uint32_t num_hw_tiles    = hw_per_tile * tiles_per_group;
    const bool needs_src_clear          = tensor_shape.face_r_dim < MAX_FPU_ROWS;
    const std::uint32_t dst_face_stride = tensor_shape.face_r_dim <= MAX_FPU_ROWS ? (MAX_FPU_ROWS / tensor_shape.face_r_dim) : 1;
    const bool emit_stride_inc          = (!TRANSPOSE_EN && src_tile_stride > 1 && hw_per_tile == 1);

    const std::uint32_t replay_len = TRANSPOSE_EN
                                         ? 1 + NUM_FACES + advance_to_next_tile
                                         : 1 + needs_src_clear + num_hw_tiles + (emit_stride_inc ? tiles_per_group : 0u);

    load_replay_buf(
        replay_start,
        replay_len,
        false /*exec_while_loading*/,
        0 /*set_mutex*/,
        0 /*last*/,
        [buf_desc_id, num_hw_tiles, needs_src_clear, dst_face_stride, advance_to_next_tile, emit_stride_inc, src_tile_stride]
        {
            TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, UNP_SEL, 0);

            if constexpr (TRANSPOSE_EN) // full-tile + transpose
            {
                TT_UNPACR0_FACE(
                    0 /*Dst Face Idx*/, 0 /*Src Face Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id, 0 /*SetDatValid*/);
                TT_UNPACR0_FACE(
                    1 /*Dst Face Idx*/, 2 /*Src Face Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id, 0 /*SetDatValid*/);
                TT_UNPACR0_FACE(
                    2 /*Dst Face Idx*/, 1 /*Src Face Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id, 0 /*SetDatValid*/);
                TT_UNPACR0_FACE(
                    3 /*Dst Face Idx*/, 3 /*Src Face Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id, 1 /*SetDatValid*/);

                if (advance_to_next_tile)
                {
                    TTI_INC_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 1);
                }
            }
            else // tiny-tile or (full-tile + no transpose)
            {
                if (needs_src_clear)
                {
                    TTI_UNPACR_NOP(UNP_SEL, 0, p_unpacr::UNP_STALL_UNP_WR, 0 /*clear current bank*/, p_unpacr::UNP_CLRSRC_ZERO, p_unpacr::UNP_CLRSRC);
                }

                for (std::uint32_t tile = 0; tile < num_hw_tiles; tile++)
                {
                    const bool last_tile             = tile + 1 == num_hw_tiles;
                    const std::uint32_t dst_tile_inc = last_tile ? 0 : dst_face_stride;
                    const std::uint32_t src_tile_inc = last_tile && !advance_to_next_tile ? 0 : 1;
                    const std::uint32_t set_dvalid   = last_tile ? 1 : 0;
                    if constexpr (UNP_SEL == p_unpacr::UNP_A)
                    {
                        TT_UNPACR0_TILE_INC(dst_tile_inc, src_tile_inc, buf_desc_id, set_dvalid);
                    }
                    else
                    {
                        TT_UNPACR1_TILE_INC(dst_tile_inc, src_tile_inc, buf_desc_id, set_dvalid);
                    }
                    if (emit_stride_inc)
                    {
                        TT_INC_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, UNP_SEL, src_tile_stride - 1);
                    }
                }
            }
        });
    return replay_len;
}

/**
 * @brief Builds the MOP used when either matmul operand is not a full four-face tile.
 *
 * Operand mapping and reuse selection match @ref _llk_unpack_matmul_mop_config_.
 *
 * @tparam TRANSPOSE_EN: Unpacks a transposed version of fully-tiled SrcA
 * @param buf_desc_id_0: Buffer descriptor ID for Input 0/SrcB.
 * @param buf_desc_id_1: Buffer descriptor ID for Input 1/SrcA.
 * @param ct_dim: Number of Input 1 tiles along the output-column dimension.
 * @param rt_dim: Number of Input 0 tiles along the output-row dimension.
 * @param kt_dim: Number of tiles along the contraction dimension.
 * @param src_b_shape: Input 0/SrcB tile shape.
 * @param src_a_shape: Input 1/SrcA tile shape.
 * @param tile_group: Streamed tiles packed per Src bank (1, 2, or 4).
 */
template <bool TRANSPOSE_EN = false>
inline void _llk_unpack_matmul_variable_tile_mop_config_(
    const std::uint32_t buf_desc_id_0,
    const std::uint32_t buf_desc_id_1,
    const std::uint8_t ct_dim,
    const std::uint8_t rt_dim,
    const std::uint32_t kt_dim,
    const TensorShape src_b_shape,
    const TensorShape src_a_shape,
    const std::uint32_t tile_group = 1)
{
    const bool reuse_a = ct_dim >= rt_dim;
    LLK_ASSERT(
        tile_group == 1 || (reuse_a ? (ct_dim % tile_group == 0) : (rt_dim % tile_group == 0)),
        "matmul tile grouping requires the streamed dimension to be divisible by tile_group");
    const std::uint32_t reuse_replay_len =
        reuse_a ? _llk_unpack_matmul_load_tile_replay_<p_unpacr::UNP_B, false /* TRANSPOSE_EN */>(0, buf_desc_id_0, src_b_shape, false)
                : _llk_unpack_matmul_load_tile_replay_<p_unpacr::UNP_A, TRANSPOSE_EN>(0, buf_desc_id_1, src_a_shape, false);
    const std::uint32_t stream_replay_len =
        reuse_a ? _llk_unpack_matmul_load_tile_replay_<p_unpacr::UNP_A, TRANSPOSE_EN>(reuse_replay_len, buf_desc_id_1, src_a_shape, true, tile_group)
                : _llk_unpack_matmul_load_tile_replay_<p_unpacr::UNP_B, false /* TRANSPOSE_EN */>(
                      reuse_replay_len, buf_desc_id_0, src_b_shape, true, tile_group, tile_group > 1 ? kt_dim : 1u);
    const std::uint32_t stream_replay = TT_OP_REPLAY(reuse_replay_len, stream_replay_len, 0, 0, 0, 0);

    if (!reuse_a && tile_group == 1 && kt_dim > 1)
    {
        const std::uint32_t stream_tile_inc   = _llk_unpack_matmul_src_tile_scale_(src_b_shape) * (kt_dim - 1);
        const std::uint32_t stream_inc_instrn = TT_OP_INC_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, stream_tile_inc);
        ckernel_template temp(1, rt_dim, stream_replay, stream_inc_instrn);
        temp.set_start_op(TT_OP_REPLAY(0, reuse_replay_len, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else
    {
        ckernel_template temp(1, reuse_a ? ct_dim / tile_group : rt_dim / tile_group, stream_replay);
        temp.set_start_op(TT_OP_REPLAY(0, reuse_replay_len, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
}

/**
 * @brief Initializes the unpacker to unpack operand 0 into SrcB and operand 1 into SrcA for matrix multiply.
 *
 * The matrix multiply FPU operation computes SrcB * SrcA. To obtain the row-major result
 * Output [rt_dim, ct_dim] = Input0 [rt_dim, kt_dim] x Input1 [kt_dim, ct_dim], SrcA and SrcB are loaded
 * from Input1 and Input0 respectively. This unpacker only sets up Input0 [rt_dim, 1] x Input1 [1, ct_dim];
 * kt_dim is assumed to be iterated over outside this call. Constraints: ct_dim * rt_dim <= 8 tiles in
 * a 16-bit format, ct_dim * rt_dim <= 4 tiles in a 32-bit format.
 * When both operands are full four-face tiles, the unpacker uses the standard TILE_INC MOP. Otherwise,
 * it uses one TILE_INC per hardware tile.
 *
 * @tparam TRANSPOSE_EN: Unpacks a transposed version of fully-tiled SrcA. values = true or false.
 * @param buf_desc_id_0: Buffer descriptor ID for Input 0/SrcB, values = 0 - 16.
 * @param buf_desc_id_1: Buffer descriptor ID for Input 1/SrcA, values = 0 - 16.
 * @param ct_dim: Number of tiles in the column dimension for input1 of the matrix multiply.
 * @param rt_dim: Number of tiles in the row dimension for input0 of the matrix multiply.
 * @param kt_dim: Number of tiles in the common dimension between input0 and input1 of the matrix multiply.
 * @param src_b_shape: Input 0/SrcB tile shape. Default is a full 32x32 tile.
 * @param src_a_shape: Input 1/SrcA tile shape. Default is a full 32x32 tile.
 * @param tile_group: Streamed tiles (SrcA when reuse_a, else SrcB) unpacked into one source bank per MOP launch (see @ref matmul_tile_group_size_). Must match the math init.
 * @note On the math thread, pair with @ref _llk_math_matmul_init_ (T1); on the pack thread, pair with @ref _llk_pack_init_ (T2).
 * @note @ref _llk_unpack_matmul_ is the matching execute call on this thread.
 */
template <bool TRANSPOSE_EN>
inline void _llk_unpack_matmul_init_(
    const std::uint32_t buf_desc_id_0,
    const std::uint32_t buf_desc_id_1,
    const std::uint8_t ct_dim,
    const std::uint8_t rt_dim,
    const std::uint32_t kt_dim,
    const TensorShape src_b_shape = DEFAULT_TENSOR_SHAPE,
    const TensorShape src_a_shape = DEFAULT_TENSOR_SHAPE,
    const std::uint32_t tile_group = 1)
{
    // The tiny tile strided reduce init leaves these set, clear them so this unpack writes every row.
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_NO_WRITE_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0);
    LLK_ASSERT(!TRANSPOSE_EN || src_a_shape.total_num_faces() == NUM_FACES, "matmul SrcA transpose requires a full four-face SrcA operand");
    LLK_ASSERT(validate_matmul_tensor_shapes_(src_b_shape, src_a_shape), "unsupported SrcB/SrcA TensorShape pair for matmul");
    LLK_ASSERT(
        tile_group == 1 || (!TRANSPOSE_EN && tile_group == ckernel::trisc::matmul_tile_group_size_(ct_dim, rt_dim, src_b_shape, src_a_shape)),
        "unsupported matmul unpack tile_group");

    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, TRANSPOSE_EN);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);

    // Zero the unpacker Dest tile counters once. No matmul MOP advances them across launches
    // (full-tile MOPs use a zero Dest increment; tiny-tile replays re-zero them).
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, 0);

    if (src_b_shape.total_num_faces() == NUM_FACES && src_a_shape.total_num_faces() == NUM_FACES)
    {
        _llk_unpack_matmul_mop_config_<TRANSPOSE_EN>(buf_desc_id_0, buf_desc_id_1, ct_dim, rt_dim, kt_dim);
    }
    else
    {
        _llk_unpack_matmul_variable_tile_mop_config_<TRANSPOSE_EN>(buf_desc_id_0, buf_desc_id_1, ct_dim, rt_dim, kt_dim, src_b_shape, src_a_shape, tile_group);
    }
}

/**
 * @brief Unpacks operands for matrix multiply: Input0 -> SrcB, Input1 -> SrcA.
 *
 * Unpacks for the rt and ct dims of input0 and input1 respectively, producing
 * Output [rt_dim, ct_dim] = Input0 [rt_dim, kt_dim] x Input1 [kt_dim, ct_dim]. This unpacker only sets
 * up Input0 [rt_dim, 1] x Input1 [1, ct_dim]; kt_dim is assumed to be iterated over outside this call.
 * Constraints: ct_dim * rt_dim <= 8 tiles in a 16-bit format, ct_dim * rt_dim <= 4 tiles in a 32-bit format.
 *
 * @param ct_dim: Number of tiles in the column dimension for input1 of the matrix multiply.
 * @param rt_dim: Number of tiles in the row dimension for input0 of the matrix multiply.
 * @param kt_dim: Number of tiles in the common dimension between input0 and input1 of the matrix multiply.
 * @param start_l1_tile_idx_0: Start software-tile index into the Input 0/SrcB L1 buffer.
 * @param start_l1_tile_idx_1: Start software-tile index into the Input 1/SrcA L1 buffer.
 * @param src_b_shape: Input 0/SrcB tile shape. Default is a full 32x32 tile.
 * @param src_a_shape: Input 1/SrcA tile shape. Default is a full 32x32 tile.
 * @note Call @ref _llk_unpack_matmul_init_ with matching template args before this function.
 * @note This function does not reset the UNP_A/UNP_B Dest counters. Re-run @ref _llk_unpack_matmul_init_ after any
 * other unpack op that moves them.
 */
inline void _llk_unpack_matmul_(
    const std::uint8_t ct_dim,
    const std::uint8_t rt_dim,
    const std::uint32_t kt_dim,
    const std::uint32_t start_l1_tile_idx_0,
    const std::uint32_t start_l1_tile_idx_1,
    const TensorShape src_b_shape = DEFAULT_TENSOR_SHAPE,
    const TensorShape src_a_shape = DEFAULT_TENSOR_SHAPE)
{
    // No Dest tile counter reset here. Full-tile MOPs record no SET_DST_TILE_FACE_ROW_IDX and use zero Dest
    // increments, so they rely on the one-time zeroing in _llk_unpack_matmul_init_. Only the tiny-tile replays
    // (_llk_unpack_matmul_load_tile_replay_) reset the counters on every launch.

    const bool reuse_a                  = ct_dim >= rt_dim;
    const std::uint32_t t_dim            = reuse_a ? rt_dim : ct_dim;
    const std::uint32_t src_b_tile_scale = _llk_unpack_matmul_src_tile_scale_(src_b_shape);
    const std::uint32_t src_a_tile_scale = _llk_unpack_matmul_src_tile_scale_(src_a_shape);

    for (std::uint32_t t = 0; t < t_dim; t++)
    {
        std::uint32_t tile_idx_0 = start_l1_tile_idx_0 + (reuse_a ? (t * kt_dim) : 0);
        std::uint32_t tile_idx_1 = start_l1_tile_idx_1 + (reuse_a ? (0) : (t));

        TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, tile_idx_0 * src_b_tile_scale);
        TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, tile_idx_1 * src_a_tile_scale);

        // Runs MOP
        ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    }
}
