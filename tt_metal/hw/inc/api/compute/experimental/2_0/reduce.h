// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"
#include "api/compute/experimental/2_0/llk_operand.h"
#include "sanitizer/api.h"

#include "experimental/2_0/llk_formats.h"  // per-arch operand legality (llk_*_format)
#include "experimental/2_0/llk_reduce.h"   // id-free reduce LLK (unpack / math / pack)

namespace ckernel {
namespace experimental {

// Id-free (2.0) reduce (data + scaler -> reduced). Takes one LLKOperand per input (data, scaler) and one for
// the output. Format-free at the op level (formats set at compute_kernel_hw_startup); every LLK core here
// consumes only geometry (data, scaler and output tile shapes) + the two runtime input addresses. Geometry
// for MATH comes from the DATA operand; the unpack init also uses the SCALER's. Packing is separate
// (experimental::pack_tile); the packer edge mask is programmed here by reduce_init.
// Quasar: reduce_init programs the data (Unp0) / scaler (Unp1) / output (Pack0) buffer descriptors at the operands'
// bases, their formats and MOPs, and the one-tile pack to out; call it before every reduce (re-init after any other
// op). The next pack init clears the reduce edge mask. Data and scaler: Float16_b, Float32 or an MX format,
// each its own (unpacked to Float16_b, a Float32 at a 32-bit Dest to Tf32); output as pack_init. No MIN.

// clang-format off
/**
 * Reduce init: programs UNPACK (AB reduce), MATH, and the PACK edge-mask. compute_kernel_hw_startup(data,
 * scaler, out) must already have programmed the formats. Uses DATA, SCALER and OUT geometry. The scaler may be a
 * [1,32] tile, except for SUM/AVG REDUCE_ROW: that path reads the scaler through the unpacker
 * compute_kernel_hw_startup set up for the data, so the scaler must be shaped like the data.
 * dense_tiles (Quasar only, as legacy): the result is laid out in Dest as the small output tile, and the pack reads
 * Dest by out's tile shape, so out must have that shape: 1x32 for REDUCE_COL (16x16 for inputs of one face column),
 * 32x16 for REDUCE_ROW (16x16 under 32 rows), 16x16 for REDUCE_SCALAR. A REDUCE_ROW max on tiles shorter than 8 rows
 * then leaves -inf instead of zero in the unused rows.
 * The packer ReLU is off after this init: the ReLU of an earlier pack init does not carry into the reduce.
 *
 * | Template | reduce_type | SUM / AVG / MAX                                | PoolType  | | True |
 * | Template | reduce_dim  | REDUCE_ROW / REDUCE_COL / REDUCE_SCALAR       | ReduceDim | | True |
 * | Template | dense_tiles | Quasar only. Write the result in the compact Dest layout of the tiny output tile | bool | {false, true} | False (default false) |
 * | Function | data        | Input operand A (reduced); drives geometry    | LLKOperand | | True |
 * | Function | scaler      | Scaler operand B                              | LLKOperand | | True |
 * | Function | out         | Output operand (drives the packer edge mask)  | LLKOperand | | True |
 */
// clang-format on
template <
    PoolType reduce_type,
    ReduceDim reduce_dim,
    bool dense_tiles = false,
    DataFormat DF,
    TensorShape DS,
    DataFormat SF,
    TensorShape SS,
    DataFormat OF,
    TensorShape OS>
ALWI void reduce_init(LLKOperand<DF, DS> data, LLKOperand<SF, SS> scaler, LLKOperand<OF, OS> out) {
    SAN_HOOK(unsupported());
    static_assert(is_legal_tile_shape(DS), "reduce_init: illegal data tile shape.");
    static_assert(is_legal_tile_shape(SS), "reduce_init: illegal scaler tile shape.");
    static_assert(is_legal_tile_shape(OS), "reduce_init: illegal output tile shape.");
    static_assert(
        !(reduce_dim == ReduceDim::REDUCE_ROW && reduce_type != PoolType::MAX) || DS == SS,
        "reduce_init: REDUCE_ROW (non-MAX) unpacks the scaler with the data's face geometry, so they need the same "
        "tile shape.");
    constexpr LLKMemDescriptor D = LLKOperand<DF, DS>::descriptor;
    constexpr LLKMemDescriptor S = LLKOperand<SF, SS>::descriptor;
    UNPACK((llk_unpack_AB_reduce_init<D, S, reduce_type, reduce_dim>(data.l1_address, scaler.l1_address)));
    MATH((llk_math_reduce_init<D, S, reduce_type, reduce_dim, DST_ACCUM_MODE, MATH_FIDELITY, dense_tiles>()));
    PACK((llk_pack_reduce_mask_config<LLKOperand<OF, OS>::descriptor, reduce_dim>(out.l1_address)));
}

// clang-format off
/**
 * Reduce one tile of data (with the scaler tile) into DST[idst]. Pair with reduce_init. DST must be acquired.
 * itile / itile_scaler index within data / scaler. Per-tile input addresses are derived from each operand's
 * geometry via tile_stride_words (one-tile page; exp section included for block floats).
 *
 * | Function | data / scaler          | Input operands                    | LLKOperand | | True |
 * | Function | itile / itile_scaler   | Tile indices within data / scaler | uint32_t   | | True |
 * | Function | idst                   | DST register index for the result | uint32_t   | | True |
 */
// clang-format on
template <PoolType reduce_type, ReduceDim reduce_dim, DataFormat DF, TensorShape DS, DataFormat SF, TensorShape SS>
ALWI void reduce_tile(
    LLKOperand<DF, DS> data,
    LLKOperand<SF, SS> scaler,
    std::uint32_t itile,
    std::uint32_t itile_scaler,
    std::uint32_t idst) {
    SAN_HOOK(unsupported());
    static_assert(is_legal_tile_shape(DS), "reduce_tile: illegal data tile shape.");
    static_assert(is_legal_tile_shape(SS), "reduce_tile: illegal scaler tile shape.");
    // REDUCE_ROW for any pool other than MAX physically swaps the SrcA/SrcB byte streams in the LLK. Blackhole: the
    // src-register formats are programmed once at compute_kernel_hw_startup and not re-derived here, so the swap only
    // produces correct results when the data and scaler share one L1 format. Quasar: any pair (reduce_init programs
    // the swapped formats).
    static_assert(
        !(reduce_dim == ReduceDim::REDUCE_ROW && reduce_type != PoolType::MAX) || llk_reduce_swap_formats<DF, SF>(),
        "reduce_tile: REDUCE_ROW (non-MAX) swaps SrcA/SrcB, so data and scaler must have the same data format.");
    LLK_CHECK_INIT_BASE(UNPACK, UNP0, data);
    LLK_CHECK_INIT_BASE(UNPACK, UNP1, scaler);
    MATH((
        llk_math_reduce<LLKOperand<DF, DS>::descriptor, reduce_type, reduce_dim, DST_ACCUM_MODE, MATH_FIDELITY>(idst)));
    UNPACK((llk_unpack_AB_reduce<LLKOperand<DF, DS>::descriptor, reduce_type, reduce_dim>(
        detail::tile_address(data, itile), detail::tile_address(scaler, itile_scaler))));
}

// clang-format off
/**
 * Reduce `ntiles` consecutive data tiles (each combined with the scaler tile), writing each tile's reduction
 * to its OWN DST slot: data tile (start_itile + i) -> DST[start_idst + i]. Loop form of reduce_tile (NOT a
 * cross-block accumulation into one slot -- for that, loop reduce_tile at a fixed idst). Pair with
 * reduce_init. DST must be acquired.
 * Quasar: a block form needs adjacent tiles (stride_tiles == 1, asserted), also for one tile: on a STRIDED side shared
 * by several threads loop the tile form over the tiles of each wait, or bind the side BLOCKED.
 *
 * | Template | reduce_type   | SUM / AVG / MAX                                 | PoolType   | | True |
 * | Template | reduce_dim    | REDUCE_ROW / REDUCE_COL / REDUCE_SCALAR        | ReduceDim  | | True |
 * | Function | data / scaler | Input operands                                 | LLKOperand | | True |
 * | Function | start_itile   | Index of the first data tile within `data`     | uint32_t   | | True |
 * | Function | itile_scaler  | Tile index within `scaler`                      | uint32_t   | | True |
 * | Function | start_idst    | DST register index for the first tile's result | uint32_t   | start_idst + ntiles <= DST size | True |
 * | Template | ntiles        | Number of consecutive data tiles to reduce     | uint32_t   | | True |
 */
// clang-format on
template <
    PoolType reduce_type,
    ReduceDim reduce_dim,
    std::uint32_t ntiles,
    DataFormat DF,
    TensorShape DS,
    DataFormat SF,
    TensorShape SS>
ALWI void reduce_block(
    LLKOperand<DF, DS> data,
    LLKOperand<SF, SS> scaler,
    std::uint32_t start_itile,
    std::uint32_t itile_scaler,
    std::uint32_t start_idst) {
    SAN_HOOK(unsupported());
    static_assert(is_legal_tile_shape(DS), "reduce_block: illegal data tile shape.");
    static_assert(is_legal_tile_shape(SS), "reduce_block: illegal scaler tile shape.");
    static_assert(llk_block_fits_dest<DST_ACCUM_MODE, ntiles>(), "reduce_block: block exceeds one Dest section");
    LLK_ASSERT(detail::contiguous(data), "reduce_block: contiguous data only");
    for (std::uint32_t i = 0; i < ntiles; ++i) {
        reduce_tile<reduce_type, reduce_dim>(data, scaler, start_itile + i, itile_scaler, start_idst + i);
    }
}

// clang-format off
/**
 * Reduce uninit: reset the MATH reduce state and clear the packer edge mask back to default.
 * Quasar: the math reset is a no-op (every Quasar init programs the state it uses); the edge mask is cleared and the
 * pack thread's edge-mask state goes back to pass-through. Without this call the next pack / pack_untilize init clears
 * the mask instead.
 */
// clang-format on
ALWI void reduce_uninit() {
    SAN_HOOK(unsupported());
    MATH((llk_math_reduce_uninit()));
    PACK((llk_pack_reduce_uninit()));
}

}  // namespace experimental
}  // namespace ckernel
