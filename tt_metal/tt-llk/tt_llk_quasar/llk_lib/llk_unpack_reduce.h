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
 * @brief True when a partial-row reduce unpack can clear its data source banks once at init
 * instead of issuing per-face UNPACR_NOP clears inside the MOP loop.
 *
 * Only enabled for partial-row faces (face_r_dim < 16) on REDUCE_ROW/REDUCE_COL SUM/AVG,
 * where math never modifies the data source register. Full-row tiles (face_r_dim == 16)
 * overwrite all rows and never issue ZEROSRC at init, so fused pipelines are never clobbered.
 */
template <PoolType POOL_TYPE, ReduceDim REDUCE_DIMENSION>
constexpr bool _llk_unpack_reduce_can_init_clear_(const TensorShape& tensor_shape)
{
    if (tensor_shape.face_r_dim < MAX_FACE_R_DIM)
    {
        if constexpr (REDUCE_DIMENSION == ReduceDim::REDUCE_SCALAR)
        {
            return false;
        }
        return true;
    }
    return false;
}

/**
 * @brief Builds the MOP for unpack reduce operations.
 *
 * For full 4-face tiles (32x32), unpacks the entire tile into one data bank (1 SetDatValid per tile)
 * and one scaler face (1 SetDatValid per tile), eliminating per-face bank handshakes.
 * For partial tiles (< 4 faces), unpacks each face as one data valid with one scaler per tile.
 * buf_desc_id_0 feeds UNPACKER0 -> SRCA, buf_desc_id_1 feeds UNPACKER1 -> SRCB.
 * For REDUCE_ROW SUM/AVG the operands are swapped (see @ref reduce_swaps_operands).
 */
template <PoolType POOL_TYPE, ReduceDim REDUCE_DIMENSION>
inline void _llk_unpack_reduce_mop_config_(
    const std::uint32_t buf_desc_id_0,
    const std::uint32_t buf_desc_id_1,
    const TensorShape& tensor_shape,
    const std::uint32_t num_tiles,
    const bool clear_data_src,
    const bool init_clear_src = false)
{
    constexpr bool swap_operands          = reduce_swaps_operands<POOL_TYPE, REDUCE_DIMENSION>();
    constexpr std::uint32_t data_unpacker   = swap_operands ? p_unpacr::UNP_B : p_unpacr::UNP_A;
    constexpr std::uint32_t clr_mode      = (POOL_TYPE == PoolType::MAX) ? p_unpacr::UNP_CLRSRC_NEGINF : p_unpacr::UNP_CLRSRC_ZERO;

    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    const bool needs_clear        = (tensor_shape.face_r_dim < MAX_FACE_R_DIM || clear_data_src);
    const bool per_face_clear     = clear_data_src || (needs_clear && !(init_clear_src && _llk_unpack_reduce_can_init_clear_<POOL_TYPE, REDUCE_DIMENSION>(tensor_shape)));

    const auto scaler_fmt = static_cast<DataFormat>((ckernel::trisc::bd_table_word0_shadow[buf_desc_id_1] & BUFFER_DESCRIPTOR_TABLE_REG0_TILE_FORMAT_MASK) >> BUFFER_DESCRIPTOR_TABLE_REG0_TILE_FORMAT_SHAMT);
    const bool scaler_is_float = (scaler_fmt == DataFormat::Float16_b || scaler_fmt == DataFormat::Float16 || scaler_fmt == DataFormat::Float32);
    const bool full_tile_2x = (REDUCE_DIMENSION == ReduceDim::REDUCE_COL) && (POOL_TYPE != PoolType::MAX) && clear_data_src;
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
        unpack_scaler         = swap_operands
                                    ? (clear_data_src ? TT_OP_UNPACR0_TILE_INC(0, 0, buf_desc_id_1, 1 /*Set Dvalid*/)
                                                      : TT_OP_UNPACR0_FACE_INC(0, 0, 0, 0, buf_desc_id_1, 1 /*Set Dvalid*/))
                                    : (clear_data_src ? TT_OP_UNPACR1_TILE_INC(0, 0, buf_desc_id_1, 1 /*Set Dvalid*/)
                                                      : TT_OP_UNPACR1_FACE_INC(0, 0, 0, 0, buf_desc_id_1, 1 /*Set Dvalid*/));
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
    if (per_face_clear)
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
 * @param clear_data_src: Force per-face data bank clear (required for MxFp4_2x)
 * @param init_clear_src: Opt-in init-time ALL_BANKS ZEROSRC for partial-row non-2x tiles (default false; safe only when no previous op is still reading SrcA/SrcB)
 * @note Pair with @ref _llk_math_reduce_init_ on TRISC1 and @ref _llk_unpack_reduce_ for execution.
 */
template <PoolType POOL_TYPE, ReduceDim REDUCE_DIMENSION>
inline void _llk_unpack_reduce_init_(
    const std::uint32_t buf_desc_id_0,
    const std::uint32_t buf_desc_id_1,
    const TensorShape tensor_shape,
    const std::uint32_t num_tiles = NUM_TILES,
    const bool clear_data_src     = false,
    const bool init_clear_src     = false)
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

    // Zero UNP_A and UNP_B destination counters once at init (avoids 2 per-call SET_DST instructions).
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_A, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0);

    if (init_clear_src && _llk_unpack_reduce_can_init_clear_<POOL_TYPE, REDUCE_DIMENSION>(tensor_shape) && !clear_data_src)
    {
        // Partial-row non-2x tiles only overwrite rows 0..face_r_dim-1; clear both SrcA/SrcB banks once on TRISC0
        // at init so rows outside face_r_dim hold clean padding and no stale 2x-format tags remain before TILE_LOOP.
        if constexpr (POOL_TYPE == PoolType::MAX)
        {
            const auto data_fmt = static_cast<DataFormat>(
                (ckernel::trisc::bd_table_word0_shadow[buf_desc_id_0] & BUFFER_DESCRIPTOR_TABLE_REG0_TILE_FORMAT_MASK) >>
                BUFFER_DESCRIPTOR_TABLE_REG0_TILE_FORMAT_SHAMT);
            const std::uint32_t is_int   = (data_fmt == DataFormat::Int8 || data_fmt == DataFormat::UInt8 ||
                                            data_fmt == DataFormat::Int16 || data_fmt == DataFormat::UInt16 ||
                                            data_fmt == DataFormat::Int32) ? 1u : 0u;
            const std::uint32_t exp_8bit = (data_fmt == DataFormat::Float16) ? 0u : 1u;
            TTI_ZEROSRC(0, 0, 0, 0, 0, p_zerosrc::ALL_BANKS, p_zerosrc::CLR_B);
            TT_ZEROSRC(0 /*whole*/, is_int, exp_8bit, 1 /*-inf*/, 0, p_zerosrc::ALL_BANKS, p_zerosrc::CLR_A);
        }
        else
        {
            TTI_ZEROSRC(0, 0, 0, 0, 0, p_zerosrc::ALL_BANKS, p_zerosrc::CLR_AB);
        }
    }

    _llk_unpack_reduce_mop_config_<POOL_TYPE, REDUCE_DIMENSION>(buf_desc_id_0, buf_desc_id_1, tensor_shape, num_tiles, clear_data_src, init_clear_src);
}

/**
 * @brief Unpacks operands for reduce kernels into SrcA and SrcB.
 *
 * @tparam POOL_TYPE: Reduce pool type, must match @ref _llk_unpack_reduce_init_
 * @tparam REDUCE_DIMENSION: Reduce dimension, must match @ref _llk_unpack_reduce_init_
 * @param start_l1_tile_idx_0: Starting tile index for input data in L1
 * @param start_l1_tile_idx_1: Starting tile index for scaler in L1
 * @param tensor_shape: Input tile shape, must match @ref _llk_unpack_reduce_init_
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
