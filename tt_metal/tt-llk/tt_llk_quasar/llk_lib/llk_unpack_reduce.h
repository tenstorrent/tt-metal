// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_trisc_common.h"
#include "llk_defs.h"
#include "llk_unpack_common.h"
#include "tensor_shape.h"
using namespace ckernel;

/**
 * @brief Builds the MOP for unpack reduce operations.
 *
 * Unpacks a full tile for SrcA and a single face for SrcB. buf_desc_id_0 feeds UNPACKER0 -> SRCA,
 * buf_desc_id_1 feeds UNPACKER1 -> SRCB.
 * For REDUCE_ROW SUM/AVG the operands are swapped (see @ref reduce_swaps_operands).
 *
 * @tparam POOL_TYPE: Type of reduce pool op, values = <MAX/SUM/AVG>
 * @tparam REDUCE_DIMENSION: Reduction dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @param buf_desc_id_0/1: The buffer descriptor ID where the buffer information is
 *        stored in the buffer descriptor table, values = 0 - 16
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc.
 * @param num_tiles: Number of tiles to unpack at a time for SrcA; SrcB will only have its first face unpacked.
 * @param clear_data_src: Clear the data source bank before every face, values = <true/false>; not supported for a REDUCE_ROW MAX tile that
 *        takes one SrcA bank (@ref reduce_row_max_tile_bank), whose single UNPACR has no per-face clear
 * @tparam TILE_BANK: REDUCE_ROW or REDUCE_COL SUM/AVG of a full 4-face tile: one UNPACR writes the whole data tile into one source bank (SrcB for
 *         Row, SrcA for Column) and sets one data valid (the math side must run @ref _llk_math_reduce_init_ with the same TILE_BANK, for any
 *         format: both LLK inits apply the same shape rule); take it from @ref reduce_row_tile_bank or @ref reduce_col_tile_bank, which are
 *         false on the 4-row FPU. Any other shape, or clear_data_src, keeps one bank per face (@ref reduce_row_tile_bank_tile).
 *         REDUCE_ROW MAX takes one SrcA bank per tile whenever @ref reduce_row_max_tile_bank holds, whatever TILE_BANK is; the math side
 *         keeps ROW_MAX_TILE_BANK of @ref _llk_math_reduce_init_ at its default, true.
 */
template <PoolType POOL_TYPE, ReduceDim REDUCE_DIMENSION, bool TILE_BANK = false>
inline void _llk_unpack_reduce_mop_config_(
    const std::uint32_t buf_desc_id_0,
    const std::uint32_t buf_desc_id_1,
    const TensorShape& tensor_shape,
    const std::uint32_t num_tiles,
    const bool clear_data_src)
{
    constexpr bool swap_operands          = reduce_swaps_operands<POOL_TYPE, REDUCE_DIMENSION>();
    constexpr std::uint32_t data_unpacker = swap_operands ? p_unpacr::UNP_B : p_unpacr::UNP_A;
    constexpr std::uint32_t clr_mode      = (POOL_TYPE == PoolType::MAX) ? p_unpacr::UNP_CLRSRC_NEGINF : p_unpacr::UNP_CLRSRC_ZERO;

    const std::uint32_t num_faces = tensor_shape.total_num_faces();

    constexpr bool col_sum_avg = REDUCE_DIMENSION == ReduceDim::REDUCE_COL && POOL_TYPE != PoolType::MAX;
    static_assert(
        !TILE_BANK || ((swap_operands || col_sum_avg) && FACE_R_DIM == 2 * MATH_ROWS),
        "TILE_BANK is for Row and Column SUM/AVG on the 8-row FPU, see reduce_row_tile_bank and reduce_col_tile_bank");
    if constexpr (TILE_BANK)
    {
        // The shape rule the math thread applies in _llk_math_reduce_init_; clear_data_src is set for exactly the MxFp4_2x data
        if (reduce_row_tile_bank_tile(tensor_shape, clear_data_src))
        {
            // One UNPACR writes all four faces of the data tile into one source bank (SrcB for Row, SrcA for Column) and sets its data valid once
            const std::uint32_t unpack_data_tile = swap_operands ? TT_OP_UNPACR1_TILE_INC(0, 1 /*Src Tile Idx*/, buf_desc_id_0, 1 /*Set Dvalid*/)
                                                                 : TT_OP_UNPACR0_TILE_INC(0, 1 /*Src Tile Idx*/, buf_desc_id_0, 1 /*Set Dvalid*/);
            const std::uint32_t unpack_scaler_face = swap_operands ? TT_OP_UNPACR0_FACE_INC(0, 0, 0, 0, buf_desc_id_1, 1 /*Set Dvalid*/)
                                                                   : TT_OP_UNPACR1_FACE_INC(0, 0, 0, 0, buf_desc_id_1, 1 /*Set Dvalid*/);
            ckernel_template temp(num_tiles, 1, unpack_data_tile);
            temp.set_start_op(unpack_scaler_face);
            temp.program_bank0_sw_cntl(instrn_buffer);
            return;
        }
    }
    if constexpr (REDUCE_DIMENSION == ReduceDim::REDUCE_ROW && POOL_TYPE == PoolType::MAX)
    {
        // Row Max has its own one-bank path, outside the TILE_BANK branch (SUM/AVG only); same shape rule as the math thread
        if (reduce_row_max_tile_bank(tensor_shape))
        {
            // The math init cannot see clear_data_src, so falling back to the per-face loop here would hang the bank hand-off
            LLK_ASSERT(!clear_data_src, "A Row Max tile in one SrcA bank has no per-face clear: clear_data_src is not supported");
            // One UNPACR writes all four faces into one SrcA bank and sets its data valid once
            const std::uint32_t unpack_data_tile = TT_OP_UNPACR0_TILE_INC(0, 1 /*Src Tile Idx*/, buf_desc_id_0, 1 /*Set Dvalid*/);
            ckernel_template temp(num_tiles, 1, unpack_data_tile);
            temp.set_start_op(TT_OP_UNPACR1_FACE_INC(0, 0, 0, 0, buf_desc_id_1, 1 /*Set Dvalid*/));
            temp.program_bank0_sw_cntl(instrn_buffer);
            return;
        }
    }

    std::uint32_t unpack_data_face;
    std::uint32_t unpack_data_face_last; // last face of a non-final tile: also advances the data tile index
    std::uint32_t unpack_scaler;
    if (num_faces == NUM_FACES)
    {
        unpack_data_face = swap_operands ? TT_OP_UNPACR1_FACE_INC(0, 1 /*Src Face Idx*/, 0, 0, buf_desc_id_0, 1 /*Set Dvalid*/)
                                         : TT_OP_UNPACR0_FACE_INC(0, 1 /*Src Face Idx*/, 0, 0, buf_desc_id_0, 1 /*Set Dvalid*/);
        // The data face counter wraps at the buffer descriptor's z_dim without carrying into the tile index
        unpack_data_face_last = swap_operands ? TT_OP_UNPACR1_FACE_INC(0, 1 /*Src Face Idx*/, 0, 1 /*Src Tile Offset Idx*/, buf_desc_id_0, 1 /*Set Dvalid*/)
                                              : TT_OP_UNPACR0_FACE_INC(0, 1 /*Src Face Idx*/, 0, 1 /*Src Tile Offset Idx*/, buf_desc_id_0, 1 /*Set Dvalid*/);
        unpack_scaler         = swap_operands ? TT_OP_UNPACR0_FACE_INC(0, 0, 0, 0, buf_desc_id_1, 1 /*Set Dvalid*/)
                                              : TT_OP_UNPACR1_FACE_INC(0, 0, 0, 0, buf_desc_id_1, 1 /*Set Dvalid*/);
    }
    else
    {
        unpack_data_face = swap_operands ? TT_OP_UNPACR1_TILE_INC(0, 1 /*Src Tile Idx*/, buf_desc_id_0, 1 /*Set Dvalid*/)
                                         : TT_OP_UNPACR0_TILE_INC(0, 1 /*Src Tile Idx*/, buf_desc_id_0, 1 /*Set Dvalid*/);
        // UNPACR_TILE_INC already advances the data tile index
        unpack_data_face_last = unpack_data_face;
        unpack_scaler =
            swap_operands ? TT_OP_UNPACR0_TILE_INC(0, 0, buf_desc_id_1, 1 /*Set Dvalid*/) : TT_OP_UNPACR1_TILE_INC(0, 0, buf_desc_id_1, 1 /*Set Dvalid*/);
    }

    ckernel_template temp(num_tiles, num_faces, unpack_data_face);
    // A full 16-row face unpack rewrites every data row the math reads (SrcA, or SrcB when the operands are swapped),
    // so the clear is only needed for partial faces and for clear_data_src (MxFp4_2x).
    if (tensor_shape.face_r_dim < MAX_FACE_R_DIM || clear_data_src)
    {
        const std::uint32_t clear_data_bank =
            TT_OP_UNPACR_NOP(data_unpacker, 0, p_unpacr::UNP_STALL_UNP_WR, 0 /* clear curr bank */, clr_mode, p_unpacr::UNP_CLRSRC);
        temp.set_loop_instr(clear_data_bank, unpack_data_face);
    }
    temp.set_start_op(unpack_scaler);
    temp.set_last_inner_loop_instr(unpack_data_face_last);
    temp.set_last_outer_loop_instr(unpack_data_face);
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Initializes the unpacker for reduce operations.
 *
 * Validates the tensor shape, programs the SrcA transpose for REDUCE_ROW, then programs the MOP for
 * unpacking a full tile for SrcA and a single face for SrcB. buf_desc_id_0 feeds UNPACKER0 -> SRCA,
 * buf_desc_id_1 feeds UNPACKER1 -> SRCB.
 * For REDUCE_ROW SUM/AVG the operands are swapped (see @ref reduce_swaps_operands).
 *
 * @tparam POOL_TYPE: Type of reduce pool op, values = <MAX/SUM/AVG>
 * @tparam REDUCE_DIMENSION: Reduction dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @tparam TILE_BANK: See @ref _llk_unpack_reduce_mop_config_; pass the same value to @ref _llk_math_reduce_init_.
 * @param buf_desc_id_0/1: The buffer descriptor ID where the buffer information is
 *        stored in the buffer descriptor table, values = 0 - 16
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc.
 * @param num_tiles: Number of tiles to unpack at a time for SrcA; SrcB will only have its first face unpacked.
 * @param clear_data_src: Clear the data source bank before every face. Set it when the data unpacks to MxFp4_2x_A or
 *        MxFp4_2x_B, which do not write every source register bit, so a previous op can leave values that read as NaN.
 *        Not supported for a REDUCE_ROW MAX tile that takes one SrcA bank (@ref reduce_row_max_tile_bank).
 * @note On the math thread, pair with @ref _llk_math_reduce_init_ (T1); on the pack thread, pair with @ref _llk_pack_reduce_mask_config_ (T2).
 * @note @ref _llk_unpack_reduce_ is the matching execute call on this thread.
 */
template <PoolType POOL_TYPE, ReduceDim REDUCE_DIMENSION, bool TILE_BANK = false>
inline void _llk_unpack_reduce_init_(
    const std::uint32_t buf_desc_id_0,
    const std::uint32_t buf_desc_id_1,
    const TensorShape tensor_shape,
    const std::uint32_t num_tiles = NUM_TILES,
    const bool clear_data_src     = false)
{
    // The tiny tile strided reduce init leaves these set, clear them so this unpack writes every row.
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_NO_WRITE_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0);
    static_assert(
        POOL_TYPE != PoolType::MIN,
        "The FPU reduce has no MIN: the unpacker's partial-face fill clears SrcA to zero for every "
        "pool but MAX, which a min reduce would lose to. Use the SFPU reduce instead "
        "(ckernel_sfpu_reduce.h::calculate_reduce).");
    static_assert(
        POOL_TYPE != PoolType::PROD,
        "The FPU reduce has no PROD: GAPOOL/GMPOOL have no product variant. "
        "Use the SFPU reduce instead (ckernel_sfpu_reduce.h::calculate_reduce with REDUCE_SCALAR).");

    LLK_ASSERT(validate_tensor_shape_tile_dependent_ops_(tensor_shape), "Invalid tensor shape for tile-dependent op");
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, (REDUCE_DIMENSION == ReduceDim::REDUCE_ROW));
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    _llk_unpack_reduce_mop_config_<POOL_TYPE, REDUCE_DIMENSION, TILE_BANK>(buf_desc_id_0, buf_desc_id_1, tensor_shape, num_tiles, clear_data_src);
}

/**
 * @brief Unpacks operands for reduce kernels into SrcA and SrcB.
 *
 * Unpacks the num_tiles data tiles programmed by @ref _llk_unpack_reduce_init_, starting at start_l1_tile_idx_0; the
 * first face of scaler tile start_l1_tile_idx_1 is unpacked once per data tile.
 *
 * @tparam POOL_TYPE: Type of reduce pool op, values = <MAX/SUM/AVG>
 * @tparam REDUCE_DIMENSION: Reduction dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @param start_l1_tile_idx_0/1: Start tile index into the L1 buffer;
 *        start_l1_tile_idx_0 -> UNPACKER0 -> SRCA, start_l1_tile_idx_1 -> UNPACKER1 -> SRCB.
 *        For REDUCE_ROW SUM/AVG the operands are swapped (see @ref reduce_swaps_operands):
 *        start_l1_tile_idx_0 (data) -> UNPACKER1 -> SRCB, start_l1_tile_idx_1 (scaler) -> UNPACKER0 -> SRCA.
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc.
 * @note Call @ref _llk_unpack_reduce_init_ with matching template args before this function.
 */
template <PoolType POOL_TYPE, ReduceDim REDUCE_DIMENSION>
inline void _llk_unpack_reduce_(const std::uint32_t start_l1_tile_idx_0, const std::uint32_t start_l1_tile_idx_1, const TensorShape& tensor_shape)
{
    // RT: for the best performance, setting counters should be placed in a REPLAY buffer
    // in the mop_config, but for back compatibility with APIs, the counter functions must
    // be programmable with users input offset idx

    constexpr bool swap_operands = reduce_swaps_operands<POOL_TYPE, REDUCE_DIMENSION>();

    // Reset Dest counters for Unpacker0/1 to 0
    // Set Source counter to L1 base + offset

    const std::uint32_t hw_tiles_per_sw_tile = (tensor_shape.total_num_faces() == NUM_FACES) ? 1 : tensor_shape.total_num_faces();
    const std::uint32_t l1_idx_data          = start_l1_tile_idx_0 * hw_tiles_per_sw_tile;
    const std::uint32_t l1_idx_scaler        = start_l1_tile_idx_1 * hw_tiles_per_sw_tile;

    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, swap_operands ? l1_idx_scaler : l1_idx_data);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, swap_operands ? l1_idx_data : l1_idx_scaler);

    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, 0);

    // Runs MOP
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
}
