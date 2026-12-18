// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_trisc_common.h"
#include "llk_matmul_sweep.h"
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
 * @return Number of instructions recorded.
 */
template <std::uint32_t UNP_SEL, bool TRANSPOSE_EN = false>
inline std::uint32_t _llk_unpack_matmul_load_tile_replay_(
    const std::uint32_t replay_start, const std::uint32_t buf_desc_id, const TensorShape tensor_shape, const bool advance_to_next_tile)
{
    static_assert(UNP_SEL == p_unpacr::UNP_A || UNP_SEL == p_unpacr::UNP_B, "Matmul operands must unpack to SrcA or SrcB");
    static_assert(!TRANSPOSE_EN || UNP_SEL == p_unpacr::UNP_A, "Only SrcA can be transposed");

    const std::uint32_t num_hw_tiles    = _llk_unpack_matmul_src_tile_scale_(tensor_shape);
    const bool needs_src_clear          = tensor_shape.face_r_dim < MAX_FPU_ROWS;
    const std::uint32_t dst_face_stride = tensor_shape.face_r_dim <= MAX_FPU_ROWS ? (MAX_FPU_ROWS / tensor_shape.face_r_dim) : 1;

    const std::uint32_t replay_len = TRANSPOSE_EN ? 1 + NUM_FACES + advance_to_next_tile : 1 + needs_src_clear + num_hw_tiles;

    load_replay_buf(
        replay_start,
        replay_len,
        false /*exec_while_loading*/,
        0 /*set_mutex*/,
        0 /*last*/,
        [buf_desc_id, num_hw_tiles, needs_src_clear, dst_face_stride, advance_to_next_tile]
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
 */
template <bool TRANSPOSE_EN = false>
inline void _llk_unpack_matmul_variable_tile_mop_config_(
    const std::uint32_t buf_desc_id_0,
    const std::uint32_t buf_desc_id_1,
    const std::uint8_t ct_dim,
    const std::uint8_t rt_dim,
    const std::uint32_t kt_dim,
    const TensorShape src_b_shape,
    const TensorShape src_a_shape)
{
    const bool reuse_a = ct_dim >= rt_dim;
    const std::uint32_t reuse_replay_len =
        reuse_a ? _llk_unpack_matmul_load_tile_replay_<p_unpacr::UNP_B, false /* TRANSPOSE_EN */>(0, buf_desc_id_0, src_b_shape, false)
                : _llk_unpack_matmul_load_tile_replay_<p_unpacr::UNP_A, TRANSPOSE_EN>(0, buf_desc_id_1, src_a_shape, false);
    const std::uint32_t stream_replay_len =
        reuse_a ? _llk_unpack_matmul_load_tile_replay_<p_unpacr::UNP_A, TRANSPOSE_EN>(reuse_replay_len, buf_desc_id_1, src_a_shape, true)
                : _llk_unpack_matmul_load_tile_replay_<p_unpacr::UNP_B, false /* TRANSPOSE_EN */>(reuse_replay_len, buf_desc_id_0, src_b_shape, true);
    const std::uint32_t stream_replay = TT_OP_REPLAY(reuse_replay_len, stream_replay_len, 0, 0, 0, 0);

    if (!reuse_a && kt_dim > 1)
    {
        const std::uint32_t stream_tile_inc   = _llk_unpack_matmul_src_tile_scale_(src_b_shape) * (kt_dim - 1);
        const std::uint32_t stream_inc_instrn = TT_OP_INC_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, stream_tile_inc);
        ckernel_template temp(1, rt_dim, stream_replay, stream_inc_instrn);
        temp.set_start_op(TT_OP_REPLAY(0, reuse_replay_len, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else
    {
        ckernel_template temp(1, reuse_a ? ct_dim : rt_dim, stream_replay);
        temp.set_start_op(TT_OP_REPLAY(0, reuse_replay_len, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
}

// Slots one REPLAY can address (one bank).
constexpr std::uint32_t MATMUL_SWEEP_REPLAY_DEPTH = 32;
// Largest source tile step a TILE_INC instruction encodes (Src_Tile_Idx_Inc).
constexpr std::uint32_t MATMUL_SWEEP_MAX_TILE_INC_STEP = 255;

/**
 * @brief Records one operand's tile-unpack sequence and a step of its source counter to a tile further on.
 *
 * @tparam UNP_SEL: Destination Src register, values = <p_unpacr::UNP_A/UNP_B>.
 * @tparam TRANSPOSE_EN: Unpacks a transposed version of fully-tiled SrcA
 * @param replay_start: Replay-buffer index at which to start recording.
 * @param buf_desc_id: Buffer descriptor ID in the unpacker BFD table.
 * @param tensor_shape: Shape of the operand tile.
 * @param src_tile_step: Software tiles from the tile unpacked to the one the source counter is left at.
 *        0 leaves the counter at the tile unpacked.
 * @return Number of instructions recorded.
 * @note Kept noinline: a sweep records each operand's sequence twice, and inlined every one would carry its own copy.
 */
template <std::uint32_t UNP_SEL, bool TRANSPOSE_EN = false>
__attribute__((noinline)) std::uint32_t _llk_unpack_matmul_load_tile_step_replay_(
    const std::uint32_t replay_start, const std::uint32_t buf_desc_id, const TensorShape tensor_shape, const std::uint32_t src_tile_step)
{
    const std::uint32_t load_len =
        _llk_unpack_matmul_load_tile_replay_<UNP_SEL, TRANSPOSE_EN>(replay_start, buf_desc_id, tensor_shape, src_tile_step != 0 /*advance_to_next_tile*/);
    if (src_tile_step <= 1)
    {
        return load_len;
    }

    // The sequence left the counter one software tile on.
    const std::uint32_t src_tile_inc = _llk_unpack_matmul_src_tile_scale_(tensor_shape) * (src_tile_step - 1);
    load_replay_buf(
        replay_start + load_len,
        1 /*len*/,
        false /*exec_while_loading*/,
        0 /*set_mutex*/,
        0 /*last*/,
        [src_tile_inc] { TT_INC_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, UNP_SEL, src_tile_inc); });
    return load_len + 1;
}

/**
 * @brief Returns the hand-back instruction of a matmul sweep (llk_matmul_sweep.h).
 *
 * It waits for the resident Src bank the unpacker writes next, the one the math thread released longest ago, and sets
 * it valid again with the tile it holds: nothing is unpacked.
 *
 * @param stream_a: Whether the stream operand is SrcA (@ref matmul_block_streams_src_a); the resident one is the other.
 */
inline std::uint32_t _llk_unpack_matmul_sweep_hand_back_(const bool stream_a)
{
    return TT_OP_UNPACR_NOP(
        stream_a ? p_unpacr::UNP_B : p_unpacr::UNP_A,
        1 /*Set_Dvalid*/,
        p_unpacr::UNP_STALL_UNP_WR,
        0 /*Bank_Clr_Ctrl*/,
        0 /*Src_ClrVal_Ctrl*/,
        p_unpacr::UNP_SET_DVALID);
}

/**
 * @brief Builds the MOP that unpacks one pair of resident tiles of a matmul sweep and its stream tiles.
 *
 * See llk_matmul_sweep.h for the order. The replay image holds the pair's head and, behind it, one stream tile:
 *
 *   [stream tile, step] [resident tile, step to the pair's second] [resident tile]
 *   [stream tile, step]
 *
 * The MOP runs the head, then the stream tile and a hand-back (@ref _llk_unpack_matmul_sweep_hand_back_) for every
 * stream tile after the first.
 *
 * @tparam TRANSPOSE_EN: Unpacks a transposed version of fully-tiled SrcA
 * @param buf_desc_id_0: Buffer descriptor ID for Input 0/SrcB.
 * @param buf_desc_id_1: Buffer descriptor ID for Input 1/SrcA.
 * @param ct_dim: Number of Input 1 tiles along the output-column dimension.
 * @param rt_dim: Number of Input 0 tiles along the output-row dimension.
 * @param kt_dim: Number of tiles along the contraction dimension.
 * @param src_b_shape: Input 0/SrcB tile shape.
 * @param src_a_shape: Input 1/SrcA tile shape.
 * @note Call it for a block that @ref matmul_block_is_sweep accepts.
 */
template <bool TRANSPOSE_EN = false>
inline void _llk_unpack_matmul_sweep_mop_config_(
    const std::uint32_t buf_desc_id_0,
    const std::uint32_t buf_desc_id_1,
    const std::uint8_t ct_dim,
    const std::uint8_t rt_dim,
    const std::uint32_t kt_dim,
    const TensorShape src_b_shape,
    const TensorShape src_a_shape)
{
    // Input 0 lies in L1 as [rt_dim, kt_dim] and Input 1 as [kt_dim, ct_dim]: the block's next tile is kt_dim tiles
    // on in Input 0 and one tile on in Input 1.
    constexpr std::uint32_t src_a_step = 1;
    const std::uint32_t src_b_step     = kt_dim;
    const bool stream_a                = matmul_block_streams_src_a(ct_dim, rt_dim);

    // The head, in the order of the releases its unpacks wait for (those of the pair before): the first stream tile
    // and the two resident tiles. Then the stream tile the MOP repeats.
    std::uint32_t head_len;
    std::uint32_t stream_len;
    if (stream_a)
    {
        head_len = _llk_unpack_matmul_load_tile_step_replay_<p_unpacr::UNP_A, TRANSPOSE_EN>(0 /*replay_start*/, buf_desc_id_1, src_a_shape, src_a_step);
        head_len += _llk_unpack_matmul_load_tile_step_replay_<p_unpacr::UNP_B>(head_len, buf_desc_id_0, src_b_shape, src_b_step);
        head_len += _llk_unpack_matmul_load_tile_step_replay_<p_unpacr::UNP_B>(head_len, buf_desc_id_0, src_b_shape, 0 /*src_tile_step*/);
        stream_len = _llk_unpack_matmul_load_tile_step_replay_<p_unpacr::UNP_A, TRANSPOSE_EN>(head_len, buf_desc_id_1, src_a_shape, src_a_step);
    }
    else
    {
        head_len = _llk_unpack_matmul_load_tile_step_replay_<p_unpacr::UNP_B>(0 /*replay_start*/, buf_desc_id_0, src_b_shape, src_b_step);
        head_len += _llk_unpack_matmul_load_tile_step_replay_<p_unpacr::UNP_A, TRANSPOSE_EN>(head_len, buf_desc_id_1, src_a_shape, src_a_step);
        head_len += _llk_unpack_matmul_load_tile_step_replay_<p_unpacr::UNP_A, TRANSPOSE_EN>(head_len, buf_desc_id_1, src_a_shape, 0 /*src_tile_step*/);
        stream_len = _llk_unpack_matmul_load_tile_step_replay_<p_unpacr::UNP_B>(head_len, buf_desc_id_0, src_b_shape, src_b_step);
    }
    LLK_ASSERT(head_len + stream_len <= MATMUL_SWEEP_REPLAY_DEPTH, "the matmul sweep's unpack sequences exceed the replay buffer");

    const std::uint32_t stream_dim = stream_a ? ct_dim : rt_dim;
    ckernel_template temp(1 /*outer loop*/, stream_dim - 1, TT_OP_REPLAY(head_len, stream_len, 0, 0, 0, 0), _llk_unpack_matmul_sweep_hand_back_(stream_a));
    temp.set_start_op(TT_OP_REPLAY(0, head_len, 0, 0, 0, 0));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Builds the sweep MOP of @ref _llk_unpack_matmul_sweep_mop_config_ for two full four-face operands.
 *
 * The order is the same. A full tile unpacks as in @ref _llk_unpack_matmul_mop_config_: in one TILE_INC instruction,
 * or for a transposed SrcA tile in one instruction a face. The replay image holds the pair's head, and the MOP loops
 * over the stream tile and the hand-back themselves; only a transposed stream tile is replayed from the head.
 *
 * @tparam TRANSPOSE_EN: Unpacks a transposed version of fully-tiled SrcA
 * @param buf_desc_id_0: Buffer descriptor ID for Input 0/SrcB.
 * @param buf_desc_id_1: Buffer descriptor ID for Input 1/SrcA.
 * @param ct_dim: Number of Input 1 tiles along the output-column dimension.
 * @param rt_dim: Number of Input 0 tiles along the output-row dimension.
 * @param kt_dim: Number of tiles along the contraction dimension.
 * @note Call it for a block that @ref matmul_block_is_sweep accepts, with kt_dim <= MATMUL_SWEEP_MAX_TILE_INC_STEP.
 */
template <bool TRANSPOSE_EN = false>
inline void _llk_unpack_matmul_sweep_full_tile_mop_config_(
    const std::uint32_t buf_desc_id_0, const std::uint32_t buf_desc_id_1, const std::uint8_t ct_dim, const std::uint8_t rt_dim, const std::uint32_t kt_dim)
{
    const bool stream_a            = matmul_block_streams_src_a(ct_dim, rt_dim);
    const std::uint32_t stream_dim = stream_a ? ct_dim : rt_dim;
    const std::uint32_t hand_back  = _llk_unpack_matmul_sweep_hand_back_(stream_a);

    // Input 0 lies in L1 as [rt_dim, kt_dim] and Input 1 as [kt_dim, ct_dim]: the block's next tile is kt_dim tiles
    // on in Input 0 and one tile on in Input 1. A tile's unpack steps its source counter there, but that of the
    // pair's second resident tile, the last one of its operand.
    const std::uint32_t src_b_instrn      = TT_OP_UNPACR1_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, kt_dim, buf_desc_id_0, 1 /*SetDatValid*/);
    const std::uint32_t src_b_last_instrn = TT_OP_UNPACR1_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 0 /*Src_Tile_Idx_Inc*/, buf_desc_id_0, 1 /*SetDatValid*/);

    // The head is in the order of the releases its unpacks wait for (those of the pair before): the first stream tile
    // and the two resident tiles.
    if constexpr (TRANSPOSE_EN)
    {
        // A transposed SrcA tile: its faces, then the step to the next tile.
        constexpr std::uint32_t SRC_A_LEN = NUM_FACES + 1;
        const auto src_a_faces            = [buf_desc_id_1]
        {
            TT_UNPACR0_FACE(
                0 /*Dst Face Idx*/, 0 /*Src Face Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id_1, 0 /*SetDatValid*/);
            TT_UNPACR0_FACE(
                1 /*Dst Face Idx*/, 2 /*Src Face Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id_1, 0 /*SetDatValid*/);
            TT_UNPACR0_FACE(
                2 /*Dst Face Idx*/, 1 /*Src Face Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id_1, 0 /*SetDatValid*/);
            TT_UNPACR0_FACE(
                3 /*Dst Face Idx*/, 3 /*Src Face Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id_1, 1 /*SetDatValid*/);
        };

        if (stream_a)
        {
            constexpr std::uint32_t HEAD_LEN = SRC_A_LEN + 2;
            load_replay_buf<0, HEAD_LEN>(
                [src_a_faces, src_b_instrn, src_b_last_instrn]
                {
                    src_a_faces();
                    TTI_INC_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 1);
                    TT_INSN(src_b_instrn);
                    TT_INSN(src_b_last_instrn);
                });

            // The stream tile is the head's first SRC_A_LEN instructions.
            ckernel_template temp(1 /*outer loop*/, stream_dim - 1, TT_OP_REPLAY(0, SRC_A_LEN, 0, 0, 0, 0), hand_back);
            temp.set_start_op(TT_OP_REPLAY(0, HEAD_LEN, 0, 0, 0, 0));
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
        else
        {
            constexpr std::uint32_t HEAD_LEN = 1 + SRC_A_LEN + NUM_FACES;
            load_replay_buf<0, HEAD_LEN>(
                [src_a_faces, src_b_instrn]
                {
                    TT_INSN(src_b_instrn);
                    src_a_faces();
                    TTI_INC_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 1);
                    src_a_faces();
                });

            ckernel_template temp(1 /*outer loop*/, stream_dim - 1, src_b_instrn, hand_back);
            temp.set_start_op(TT_OP_REPLAY(0, HEAD_LEN, 0, 0, 0, 0));
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
    }
    else
    {
        constexpr std::uint32_t HEAD_LEN      = 3;
        const std::uint32_t src_a_instrn      = TT_OP_UNPACR0_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id_1, 1 /*SetDatValid*/);
        const std::uint32_t src_a_last_instrn = TT_OP_UNPACR0_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 0 /*Src_Tile_Idx_Inc*/, buf_desc_id_1, 1 /*SetDatValid*/);
        const std::uint32_t stream_instrn     = stream_a ? src_a_instrn : src_b_instrn;

        load_replay_buf<0, HEAD_LEN>(
            [stream_a, stream_instrn, src_a_instrn, src_b_instrn, src_a_last_instrn, src_b_last_instrn]
            {
                TT_INSN(stream_instrn);
                TT_INSN(stream_a ? src_b_instrn : src_a_instrn);
                TT_INSN(stream_a ? src_b_last_instrn : src_a_last_instrn);
            });

        ckernel_template temp(1 /*outer loop*/, stream_dim - 1, stream_instrn, hand_back);
        temp.set_start_op(TT_OP_REPLAY(0, HEAD_LEN, 0, 0, 0, 0));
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
 * it uses one TILE_INC per hardware tile. A block that @ref matmul_block_is_sweep accepts is unpacked as a sweep
 * (llk_matmul_sweep.h), by the MOP of @ref _llk_unpack_matmul_sweep_full_tile_mop_config_ or
 * @ref _llk_unpack_matmul_sweep_mop_config_.
 *
 * @tparam TRANSPOSE_EN: Unpacks a transposed version of fully-tiled SrcA. values = true or false.
 * @param buf_desc_id_0: Buffer descriptor ID for Input 0/SrcB, values = 0 - 16.
 * @param buf_desc_id_1: Buffer descriptor ID for Input 1/SrcA, values = 0 - 16.
 * @param ct_dim: Number of tiles in the column dimension for input1 of the matrix multiply.
 * @param rt_dim: Number of tiles in the row dimension for input0 of the matrix multiply.
 * @param kt_dim: Number of tiles in the common dimension between input0 and input1 of the matrix multiply.
 * @param src_b_shape: Input 0/SrcB tile shape. Default is a full 32x32 tile.
 * @param src_a_shape: Input 1/SrcA tile shape. Default is a full 32x32 tile.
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
    const TensorShape src_a_shape = DEFAULT_TENSOR_SHAPE)
{
    // The tiny tile strided reduce init leaves these set, clear them so this unpack writes every row.
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_NO_WRITE_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0);
    LLK_ASSERT(!TRANSPOSE_EN || src_a_shape.total_num_faces() == NUM_FACES, "matmul SrcA transpose requires a full four-face SrcA operand");
    LLK_ASSERT(validate_matmul_tensor_shapes_(src_b_shape, src_a_shape), "unsupported SrcB/SrcA TensorShape pair for matmul");

    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, TRANSPOSE_EN);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);

    const bool full_tiles = src_b_shape.total_num_faces() == NUM_FACES && src_a_shape.total_num_faces() == NUM_FACES;

    if (matmul_block_is_sweep(ct_dim, rt_dim))
    {
        if (full_tiles && kt_dim <= MATMUL_SWEEP_MAX_TILE_INC_STEP)
        {
            _llk_unpack_matmul_sweep_full_tile_mop_config_<TRANSPOSE_EN>(buf_desc_id_0, buf_desc_id_1, ct_dim, rt_dim, kt_dim);
        }
        else
        {
            _llk_unpack_matmul_sweep_mop_config_<TRANSPOSE_EN>(buf_desc_id_0, buf_desc_id_1, ct_dim, rt_dim, kt_dim, src_b_shape, src_a_shape);
        }
    }
    else if (full_tiles)
    {
        _llk_unpack_matmul_mop_config_<TRANSPOSE_EN>(buf_desc_id_0, buf_desc_id_1, ct_dim, rt_dim, kt_dim);
    }
    else
    {
        _llk_unpack_matmul_variable_tile_mop_config_<TRANSPOSE_EN>(buf_desc_id_0, buf_desc_id_1, ct_dim, rt_dim, kt_dim, src_b_shape, src_a_shape);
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
 * @note Call @ref _llk_unpack_matmul_init_ with matching template args and the same ct_dim, rt_dim and kt_dim before
 *       this function: init builds the MOP for them.
 * @note On the math thread, pair with @ref _llk_math_matmul_block_ (T1), which releases the Src registers in the order
 *       this function fills them: tile after tile, or for a sweep as llk_matmul_sweep.h describes.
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
    // Reset Dest counters for Unpacker to 0
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, 0);

    const bool reuse_a                   = ct_dim >= rt_dim;
    const std::uint32_t t_dim            = reuse_a ? rt_dim : ct_dim;
    const std::uint32_t src_b_tile_scale = _llk_unpack_matmul_src_tile_scale_(src_b_shape);
    const std::uint32_t src_a_tile_scale = _llk_unpack_matmul_src_tile_scale_(src_a_shape);
    // A MOP run unpacks for one tile of the t dimension, or in a sweep for a pair of them (llk_matmul_sweep.h).
    const std::uint32_t t_step = matmul_block_is_sweep(ct_dim, rt_dim) ? 2 : 1;

    for (std::uint32_t t = 0; t < t_dim; t += t_step)
    {
        std::uint32_t tile_idx_0 = start_l1_tile_idx_0 + (reuse_a ? (t * kt_dim) : 0);
        std::uint32_t tile_idx_1 = start_l1_tile_idx_1 + (reuse_a ? (0) : (t));

        TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, tile_idx_0 * src_b_tile_scale);
        TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, tile_idx_1 * src_a_tile_scale);

        // Runs MOP
        ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    }
}
