// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "llk_defs.h"
#include "api/tile_constants.h"
#include <type_traits>
#include "ttnn/cpp/ttnn/kernel_lib/id_only_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_types.hpp"

namespace dataflow_kernel_lib {

using ckernel::PoolType;
using ckernel::ReduceDim;

// Default reduce factor for SUM and MAX pool types (scaler is always 1.0).
// Named constant for SUM and MAX where reduce_factor is unused.
constexpr uint32_t SUM_AND_MAX_REDUCE_FACTOR = 1;

// =============================================================================
// Reduce scaler helpers API
//
// Both APIs below generate a scaler tile consumed by the reduce LLK.
// They must ONLY be used for that purpose — not for arbitrary constant tiles.
//
// calculate_and_prepare_reduce_scaler (DEFAULT / PREFERRED):
//   Computes the standard reduce scaler (1/N for AVG, 1.0 for SUM/MAX) from
//   pool type, reduce dimension, and reduce factor, then writes it to a CB tile.
//   Use this for all reduce operations that use a standard scaler.
//
// prepare_reduce_scaler:
//   Writes a caller-provided float value into a CB tile for reduce.
//   Use ONLY when the reduce scaler is non-standard — i.e., it is NOT the
//   usual 1/N for AVG or 1.0 for SUM/MAX. For example:
//     - Different cores reduce over different-sized partitions (sharded with
//       uneven splits), so each core needs a different 1/N value.
//     - The scaler combines reduction with another factor (e.g., 1/(N*M)).
// =============================================================================

/**
 * @brief Prepares a DFB entry for reduce using a caller-provided float scaler
 *
 * Converts the float scaler to the appropriate bit representation based on
 * the DataflowBuffer's data format, then fills the tile with the scaler in
 * the row-0 layout required by the reduce LLK.
 *
 * Data format and tile shape (half/full) are deduced from the DataflowBuffer.
 *
 * @tparam dfb_id DataflowBuffer ID to write the entry to (must be constexpr)
 * @tparam pool_type Type of pooling operation (SUM, AVG, MAX)
 * @tparam reduce_dim Reduction dimension (REDUCE_ROW, REDUCE_COL, REDUCE_SCALAR)
 * @param dfb The kernel's DataflowBuffer for dfb_id. Construct it once at kernel scope and pass it
 *        by reference: on Quasar a DataflowBuffer drains when it goes out of scope, so a helper-owned
 *        one would block here until the consumer pops the scaler.
 * @param scaler_f Float scaler value to fill the entry with
 * @param valid_reduce_dim_elements_in_tile Number of valid elements along the reduce dimension
 *        in the tile (1-32, default 32 = full tile). When the last tile along the reduce
 *        dimension is partially filled, this specifies how many row or column elements contain
 *        valid data; the remaining positions are zeroed out so they do not affect the result.
 */
template <
    uint32_t dfb_id,
    PoolType pool_type,
    ReduceDim reduce_dim,
    typename DFB,
    std::enable_if_t<is_dataflow_buffer_v<std::remove_cv_t<DFB>>, int> = 0>
FORCE_INLINE void prepare_reduce_scaler(
    DFB& dfb, float scaler_f, uint32_t valid_reduce_dim_elements_in_tile = tt::constants::TILE_WIDTH);

/**
 * @brief Generate a reduce scaler tile with format and tile shape deduced from dfb_id
 *
 * Computes the appropriate scaler value based on pool type, reduce dimension,
 * and reduce factor. Supports both bfloat16 and float32 formats.
 * Data format and tile shape (half/full) are deduced from the DataflowBuffer.
 *
 * For AVG pooling with REDUCE_SCALAR, uses 1/sqrt(N) since the LLK applies the
 * scaler twice (row then col). For AVG with REDUCE_ROW/REDUCE_COL, uses 1/N.
 * For SUM/MAX, the reduce_factor is ignored and the scaler is 1.0.
 *
 * @tparam dfb_id DataflowBuffer ID to write the entry to (must be constexpr)
 * @tparam pool_type Type of pooling operation (SUM, AVG, MAX)
 * @tparam reduce_dim Reduction dimension (REDUCE_ROW, REDUCE_COL, REDUCE_SCALAR)
 * @tparam reduce_factor Number of elements being reduced (N). Must be set for AVG;
 *         use SUM_AND_MAX_REDUCE_FACTOR (default) for SUM and MAX.
 * @param dfb The kernel's DataflowBuffer for dfb_id (see prepare_reduce_scaler).
 * @param valid_reduce_dim_elements_in_tile Number of valid elements along the reduce dimension
 *        in the tile (1-32, default 32 = full tile). When the last tile along the reduce
 *        dimension is partially filled, this specifies how many row or column elements contain
 *        valid data; the remaining positions are zeroed out so they do not affect the result.
 */
template <
    uint32_t dfb_id,
    PoolType pool_type,
    ReduceDim reduce_dim,
    uint32_t reduce_factor = SUM_AND_MAX_REDUCE_FACTOR,
    typename DFB,
    std::enable_if_t<is_dataflow_buffer_v<std::remove_cv_t<DFB>>, int> = 0>
FORCE_INLINE void calculate_and_prepare_reduce_scaler(
    DFB& dfb, uint32_t valid_reduce_dim_elements_in_tile = tt::constants::TILE_WIDTH);

// The id-only forms: build the DataflowBuffer from the id and run the forms above. See id_only_helpers.hpp.
template <uint32_t dfb_id, PoolType pool_type, ReduceDim reduce_dim>
KERNEL_LIB_ID_ONLY_HELPER FORCE_INLINE void prepare_reduce_scaler(
    float scaler_f, uint32_t valid_reduce_dim_elements_in_tile = tt::constants::TILE_WIDTH) {
    DataflowBuffer dfb(dfb_id);
    prepare_reduce_scaler<dfb_id, pool_type, reduce_dim>(dfb, scaler_f, valid_reduce_dim_elements_in_tile);
}

template <uint32_t dfb_id, PoolType pool_type, ReduceDim reduce_dim, uint32_t reduce_factor = SUM_AND_MAX_REDUCE_FACTOR>
KERNEL_LIB_ID_ONLY_HELPER FORCE_INLINE void calculate_and_prepare_reduce_scaler(
    uint32_t valid_reduce_dim_elements_in_tile = tt::constants::TILE_WIDTH) {
    DataflowBuffer dfb(dfb_id);
    calculate_and_prepare_reduce_scaler<dfb_id, pool_type, reduce_dim, reduce_factor>(
        dfb, valid_reduce_dim_elements_in_tile);
}

// =============================================================================
// Auxiliary tiles for compute_kernel_lib::reduce() with an explicit algorithm
// =============================================================================

/**
 * @brief Push the auxiliary tiles one compute_kernel_lib::reduce() call reads, for the algorithm it uses.
 *
 * Give the dataflow kernel the same algorithm, reduce_dim and partial_elements as the compute kernel, and pass
 * compute_kernel_lib::reduce_partial_mode(algorithm, partial_elements != 0) to that reduce() call. Pushes
 * compute_kernel_lib::reduce_auxiliary_tile_count(partial_elements != 0) tiles, in the order reduce() reads them:
 * - ReduceAlgorithm::Native: the full scaler, then the partial scaler when partial_elements != 0. Both hold scale;
 *   REDUCE_SCALAR applies its scaler twice, so there they hold sqrt(scale).
 * - ReduceAlgorithm::TileSum: the 0/1 mask when partial_elements != 0, then a zero tile. scale is unused: pass it
 *   to reduce() as scale_bits instead.
 *
 * @param scale Factor applied to the whole reduction: 1.0 for SUM/MAX, 1/N for AVG over N valid elements.
 * @tparam partial_elements Valid elements of the last reduce-dim tile (1 to tile dim - 1); 0 when the reduce dim
 *         is tile-aligned. REDUCE_ROW/REDUCE_COL only.
 *
 * Native reductions on the SFPU paths (Int32, UInt32, bf16 MIN, Accurate fp32) read no auxiliary tile; they can
 * skip this helper and pass compute_kernel_lib::REDUCE_NO_AUXILIARY_CB as the scaler CB. Float16_b and Float32
 * auxiliary CBs only.
 */
template <
    uint32_t dfb_id,
    compute_kernel_lib::ReduceAlgorithm algorithm,
    PoolType pool_type,
    ReduceDim reduce_dim,
    uint32_t partial_elements = 0,
    typename DFB,
    std::enable_if_t<is_dataflow_buffer_v<std::remove_cv_t<DFB>>, int> = 0>
FORCE_INLINE void prepare_reduce_auxiliary_tiles(DFB& dfb, float scale = 1.0f);

/**
 * @brief Fill and push one auxiliary tile of a physical pattern. prepare_reduce_auxiliary_tiles is built on it;
 * use this directly only to lay out an auxiliary CB that prepare_reduce_auxiliary_tiles does not cover.
 *
 * FirstRow fills row 0 and FirstColumn fills column 0 over valid_elements; FirstRowPerFaceRow fills row 0 of each
 * face over the valid elements in that face row. A full FirstRow scaler writes only the rows reduction reads;
 * every other pattern zeroes the rest of the tile. value_bits is the fill value as float32 bits. Float16_b and
 * Float32 only.
 */
template <
    uint32_t dfb_id,
    ttnn::kernel_lib::ReduceAuxiliaryTileType tile_type,
    uint32_t valid_elements = tt::constants::TILE_WIDTH,
    uint32_t value_bits = compute_kernel_lib::REDUCE_UNIT_SCALE_BITS,
    typename DFB,
    std::enable_if_t<is_dataflow_buffer_v<std::remove_cv_t<DFB>>, int> = 0>
FORCE_INLINE void prepare_reduce_auxiliary_tile(DFB& dfb);

// The id-only forms: build the DataflowBuffer from the id and run the forms above. See id_only_helpers.hpp.
template <
    uint32_t dfb_id,
    compute_kernel_lib::ReduceAlgorithm algorithm,
    PoolType pool_type,
    ReduceDim reduce_dim,
    uint32_t partial_elements = 0>
KERNEL_LIB_ID_ONLY_HELPER FORCE_INLINE void prepare_reduce_auxiliary_tiles(float scale = 1.0f) {
    DataflowBuffer dfb(dfb_id);
    prepare_reduce_auxiliary_tiles<dfb_id, algorithm, pool_type, reduce_dim, partial_elements>(dfb, scale);
}

template <
    uint32_t dfb_id,
    ttnn::kernel_lib::ReduceAuxiliaryTileType tile_type,
    uint32_t valid_elements = tt::constants::TILE_WIDTH,
    uint32_t value_bits = compute_kernel_lib::REDUCE_UNIT_SCALE_BITS>
KERNEL_LIB_ID_ONLY_HELPER FORCE_INLINE void prepare_reduce_auxiliary_tile() {
    DataflowBuffer dfb(dfb_id);
    prepare_reduce_auxiliary_tile<dfb_id, tile_type, valid_elements, value_bits>(dfb);
}

}  // namespace dataflow_kernel_lib

#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.inl"
