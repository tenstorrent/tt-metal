// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel_sfpu_where.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_math_eltwise_ternary_sfpu_macros.h"

namespace ckernel {

/**
 * @brief Initializes the SFPU for ternary where operations.
 *
 * Programs ADDR_MOD_7 (dest.incr=0) via the common SFPU init, plus ADDR_MOD_6
 * (dest.incr=2) for the replayed where body's stores.
 *
 * @tparam APPROXIMATE  Unused for where; kept for API parity with other SFPU ops.
 */
template <bool APPROXIMATE>
inline void llk_math_eltwise_ternary_sfpu_where_init() {
    _llk_math_eltwise_ternary_sfpu_init_<SfpuType::where>();
}

/**
 * @brief Executes a ternary per-lane where select over DEST tiles.
 *
 * Calls @c calculate_where once through the ternary params wrapper; it takes a @c VectorMode argument,
 * so it walks the faces itself.
 * Per-lane result: @c out = (cond != 0) ? true_val : false_val.
 *
 * @tparam APPROXIMATE   Unused for where; kept for API parity with other SFPU ops.
 * @tparam DATA_FORMAT   Math-side data format. @c DataFormat::Int32 makes the SFPU load/store Dest as INT32; the
 *                       float and MX formats use the default load/store mode; other formats fail a static_assert in
 *                       @c calculate_where.
 *
 * @param dst_index0  DEST tile index for the condition operand.
 * @param dst_index1  DEST tile index for the true-branch operand.
 * @param dst_index2  DEST tile index for the false-branch operand.
 * @param odst        DEST tile index that receives the result.
 * @param vector_mode Must be @c VectorMode::RC; Quasar only supports full-tile mode.
 */
template <bool APPROXIMATE, DataFormat DATA_FORMAT>
inline void llk_math_eltwise_ternary_sfpu_where(
    std::uint32_t dst_index0,
    std::uint32_t dst_index1,
    std::uint32_t dst_index2,
    std::uint32_t odst,
    int vector_mode = (int)VectorMode::RC) {
    LLK_ASSERT(vector_mode == (int)VectorMode::RC, "Quasar currently only supports vector mode RC");
    SFPU_TERNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_where,
        (DATA_FORMAT, APPROXIMATE, SFPU_ITERATIONS),
        dst_index0,
        dst_index1,
        dst_index2,
        odst,
        VectorMode::RC);
}

}  // namespace ckernel
