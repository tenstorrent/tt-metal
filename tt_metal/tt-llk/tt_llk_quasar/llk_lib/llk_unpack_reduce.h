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
 * For full 4-face tiles (32x32), unpacks the entire tile into one data bank (1 SetDatValid per tile)
 * and one scaler (1 SetDatValid per tile), eliminating per-face bank handshakes. The scaler is one row
 * for non-swapped float scalers, one face otherwise, or a whole tile for MxFp4_2x COL SUM/AVG.
 * For partial tiles (< 4 faces) or partial-row faces, unpacks each face as one data valid with one scaler per tile.
 * buf_desc_id_0 feeds UNPACKER0 -> SRCA, buf_desc_id_1 feeds UNPACKER1 -> SRCB.
 * For REDUCE_ROW SUM/AVG the operands are swapped (see @ref reduce_swaps_operands).
 *
 * @tparam POOL_TYPE: Reduce pool type, values = <SUM/AVG/MAX>
 * @tparam REDUCE_DIMENSION: Reduce dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @param buf_desc_id_0: BFD index for the input data tensor
 * @param buf_desc_id_1: BFD index for the scaler tensor
 * @param tensor_shape: Input tile shape
 * @param num_tiles: Number of tiles unpacked per execute call
 * @param clear_data_src: Clear the data bank before unpacking; see @ref _llk_unpack_reduce_init_
 * @param scaler_format: L1 format of the scaler; float formats select the one-row scaler unpack
 */
template <PoolType POOL_TYPE, ReduceDim REDUCE_DIMENSION>
inline void _llk_unpack_reduce_mop_config_(
    const std::uint32_t buf_desc_id_0,
    const std::uint32_t buf_desc_id_1,
    const TensorShape& tensor_shape,
    const std::uint32_t num_tiles,
    const bool clear_data_src,
    const DataFormat scaler_format = DataFormat::Invalid)
{
    constexpr bool swap_operands          = reduce_swaps_operands<POOL_TYPE, REDUCE_DIMENSION>();
    constexpr std::uint32_t data_unpacker = swap_operands ? p_unpacr::UNP_B : p_unpacr::UNP_A;
    constexpr std::uint32_t clr_mode      = (POOL_TYPE == PoolType::MAX) ? p_unpacr::UNP_CLRSRC_NEGINF : p_unpacr::UNP_CLRSRC_ZERO;

    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    // Always clear the unpacker's write bank with UNP_STALL_UNP_WR when partial-face padding or 2x clearing is needed,
    // avoiding any mid-kernel ALL_BANKS clear that could race an in-flight consumer on the other bank.
    const bool needs_clear        = (tensor_shape.face_r_dim < MAX_FACE_R_DIM || clear_data_src);

    const bool scaler_is_float = (scaler_format == DataFormat::Float16_b || scaler_format == DataFormat::Float16 || scaler_format == DataFormat::Float32);
    const bool full_tile_2x    = (REDUCE_DIMENSION == ReduceDim::REDUCE_COL) && (POOL_TYPE != PoolType::MAX) && clear_data_src;
    if (num_faces == NUM_FACES && tensor_shape.face_r_dim == MAX_FACE_R_DIM && (!clear_data_src || full_tile_2x))
    {
        // Full 32x32 tile: single tile-bank unpack (1 data dvalid + 1 scaler dvalid per tile).
        // For MxFp4_2x REDUCE_COL, UNPACR0_TILE_INC folds f0+f2 into rows 0..15 (lo/hi) and f1+f3 into rows 16..31 (lo/hi),
        // and UNPACR1_TILE_INC populates both lo and hi halves of SrcB row 0 with the scaler (zero UNP_CLRSRC needed).
        // For non-swapped float ops (COL/SCALAR/ROW-MAX), GAPOOL/GMPOOL reads scaler row 0 only: UNPACR1_ROW cuts 16x scaler L1 traffic.
        const std::uint32_t unpack_data_tile = swap_operands ? TT_OP_UNPACR1_TILE_INC(0, 1 /*Src Tile Idx*/, buf_desc_id_0, 1 /*Set Dvalid*/)
                                                             : TT_OP_UNPACR0_TILE_INC(0, 1 /*Src Tile Idx*/, buf_desc_id_0, 1 /*Set Dvalid*/);
        const std::uint32_t unpack_scaler    = swap_operands
                                                   ? TT_OP_UNPACR0_FACE_INC(0, 0, 0, 0, buf_desc_id_1, 1 /*Set Dvalid*/)
                                                   : (full_tile_2x ? TT_OP_UNPACR1_TILE_INC(0, 0 /*Src Tile Idx*/, buf_desc_id_1, 1 /*Set Dvalid*/)
                                                                   : (scaler_is_float ? TT_OP_UNPACR1_ROW(0, 0, 0, 0, 0, 0, buf_desc_id_1, 1 /*Set Dvalid*/)
                                                                                      : TT_OP_UNPACR1_FACE_INC(0, 0, 0, 0, buf_desc_id_1, 1 /*Set Dvalid*/)));
        ckernel_template temp(num_tiles, 1u, swap_operands ? unpack_data_tile : unpack_scaler, swap_operands ? unpack_scaler : unpack_data_tile);
        if (full_tile_2x)
        {
            // Clear the current SrcA bank before unpacking MxFp4_2x so stale non-2x tags from a prior op never remain.
            temp.set_start_op(
                TT_OP_UNPACR_NOP(data_unpacker, 0, p_unpacr::UNP_STALL_UNP_WR, 0 /* clear curr bank */, p_unpacr::UNP_CLRSRC_ZERO, p_unpacr::UNP_CLRSRC));
        }
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    // Partial tiles (< 4 faces) or 4-face partial-row tiles.
    std::uint32_t unpack_data_face;
    std::uint32_t unpack_data_face_last;
    std::uint32_t unpack_scaler;
    if (num_faces == NUM_FACES)
    {
        unpack_data_face = swap_operands ? TT_OP_UNPACR1_FACE_INC(0, 1 /*Src Face Idx*/, 0, 0, buf_desc_id_0, 1 /*Set Dvalid*/)
                                         : TT_OP_UNPACR0_FACE_INC(0, 1 /*Src Face Idx*/, 0, 0, buf_desc_id_0, 1 /*Set Dvalid*/);
        unpack_data_face_last = swap_operands ? TT_OP_UNPACR1_FACE_INC(0, 1 /*Src Face Idx*/, 0, 1 /*Src Tile Offset Idx*/, buf_desc_id_0, 1 /*Set Dvalid*/)
                                              : TT_OP_UNPACR0_FACE_INC(0, 1 /*Src Face Idx*/, 0, 1 /*Src Tile Offset Idx*/, buf_desc_id_0, 1 /*Set Dvalid*/);
        unpack_scaler         = swap_operands ? TT_OP_UNPACR0_FACE_INC(0, 0, 0, 0, buf_desc_id_1, 1 /*Set Dvalid*/)
                                              : TT_OP_UNPACR1_FACE_INC(0, 0, 0, 0, buf_desc_id_1, 1 /*Set Dvalid*/);
    }
    else
    {
        unpack_data_face      = swap_operands ? TT_OP_UNPACR1_TILE_INC(0, 1 /*Src Tile Idx*/, buf_desc_id_0, 1 /*Set Dvalid*/)
                                              : TT_OP_UNPACR0_TILE_INC(0, 1 /*Src Tile Idx*/, buf_desc_id_0, 1 /*Set Dvalid*/);
        unpack_data_face_last = unpack_data_face;
        unpack_scaler =
            swap_operands ? TT_OP_UNPACR0_TILE_INC(0, 0, buf_desc_id_1, 1 /*Set Dvalid*/) : TT_OP_UNPACR1_TILE_INC(0, 0, buf_desc_id_1, 1 /*Set Dvalid*/);
    }

    ckernel_template temp(num_tiles, num_faces, unpack_data_face);
    if (needs_clear)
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
 * @brief Initializes the unpacker for reduce operations (SrcA data + SrcB scaler, swapped for ROW SUM/AVG).
 *
 * Configures unpacker transpose for ROW reduce, resets unpacker Dest counters once at init, and programs the MOP.
 * Full 32x32 non-2x tiles use single-bank tile unpack (1 data + 1 scaler dvalid per tile); partial tiles use
 * per-face unpack with stalled per-bank padding clears.
 *
 * @tparam POOL_TYPE: Reduce pool type, values = <SUM/AVG/MAX>
 * @tparam REDUCE_DIMENSION: Reduce dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @param buf_desc_id_0: BFD index for the input data tensor
 * @param buf_desc_id_1: BFD index for the scaler tensor
 * @param tensor_shape: Input tile shape
 * @param num_tiles: Number of tiles unpacked per execute call (default NUM_TILES)
 * @param clear_data_src: Clear the data bank before each face. Must be true exactly when the data unpacks to MxFp4_2x_A/B
 *        and false otherwise: the math thread selects its single-bank vs per-face schedule from the data format, so a
 *        mismatch desyncs the SrcA/SrcB dvalid counts. Full column SUM/AVG tiles clear once per tile.
 * @param scaler_format: L1 format of the scaler; float formats unpack only scaler row 0 on full COL, SCALAR and ROW MAX tiles, except full column MxFp4_2x tiles, which unpack the whole scaler tile
 * @note On the math thread, pair with @ref _llk_math_reduce_init_ (T1); on the pack thread, pair with @ref _llk_pack_reduce_mask_config_ (T2).
 * @note @ref _llk_unpack_reduce_ is the matching execute call on this thread.
 */
template <PoolType POOL_TYPE, ReduceDim REDUCE_DIMENSION>
inline void _llk_unpack_reduce_init_(
    const std::uint32_t buf_desc_id_0,
    const std::uint32_t buf_desc_id_1,
    const TensorShape tensor_shape,
    const std::uint32_t num_tiles  = NUM_TILES,
    const bool clear_data_src      = false,
    const DataFormat scaler_format = DataFormat::Invalid)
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

    // Zero UNP_A and UNP_B destination counters once at init.
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_A, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0);




    _llk_unpack_reduce_mop_config_<POOL_TYPE, REDUCE_DIMENSION>(buf_desc_id_0, buf_desc_id_1, tensor_shape, num_tiles, clear_data_src, scaler_format);
}

/**
 * @brief Unpacks operands for reduce kernels into SrcA and SrcB.
 *
 * @tparam POOL_TYPE: Reduce pool type, must match @ref _llk_unpack_reduce_init_
 * @tparam REDUCE_DIMENSION: Reduce dimension, must match @ref _llk_unpack_reduce_init_
 * @param start_l1_tile_idx_0: Starting tile index for input data in L1 (UNPACKER0 -> SRCA, except swapped ROW SUM/AVG)
 * @param start_l1_tile_idx_1: Starting tile index for scaler in L1 (UNPACKER1 -> SRCB, except swapped ROW SUM/AVG)
 * @param tensor_shape: Input tile shape, must match @ref _llk_unpack_reduce_init_
 * @note For REDUCE_ROW SUM/AVG the operands are swapped (see @ref reduce_swaps_operands):
 *       start_l1_tile_idx_0 (data) -> UNPACKER1 -> SRCB, start_l1_tile_idx_1 (scaler) -> UNPACKER0 -> SRCA.
 * @note Call @ref _llk_unpack_reduce_init_ with matching template args before this function.
 */
template <PoolType POOL_TYPE, ReduceDim REDUCE_DIMENSION>
inline void _llk_unpack_reduce_(const std::uint32_t start_l1_tile_idx_0, const std::uint32_t start_l1_tile_idx_1, const TensorShape& tensor_shape)
{
    constexpr bool swap_operands            = reduce_swaps_operands<POOL_TYPE, REDUCE_DIMENSION>();
    constexpr std::uint32_t data_unpacker   = swap_operands ? p_unpacr::UNP_B : p_unpacr::UNP_A;
    constexpr std::uint32_t scaler_unpacker = swap_operands ? p_unpacr::UNP_A : p_unpacr::UNP_B;

    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    const std::uint32_t idx_0     = (num_faces == NUM_FACES) ? start_l1_tile_idx_0 : (start_l1_tile_idx_0 * num_faces);
    const std::uint32_t idx_1     = (num_faces == NUM_FACES) ? start_l1_tile_idx_1 : (start_l1_tile_idx_1 * num_faces);

    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, data_unpacker, idx_0);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, scaler_unpacker, idx_1);

    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
}
