// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#include "llk_assert.h"

#ifdef ARCH_QUASAR
#ifdef TRISC_MATH
#include "ckernel_sfpu_asin_bw_bf16.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#else
// Every TRISC: the out-of-place asin_bw_tile signature names PaddingAgnostic and TensorShape.
#include "sfpu/padding.h"
#include "tensor_shape.h"
#ifdef TRISC_MATH
#include "sfpu/macro/asin_bw.h"
#endif
#endif

namespace ckernel {

MATH(static_assert(!DST_ACCUM_MODE, "asin_bw_tile evaluates BF16 DEST"));

// clang-format off
/**
 * Computes the input gradient grad * f'(x) of asin over one tile, in BF16 DEST.
 * DEST tile idst holds x and tile idst + 1 holds grad; the result replaces x.
 *
 * Return value: None
 *
 * | Argument | Description                                   | Type     | Valid Range                                          | Required |
 * |----------|-----------------------------------------------|----------|------------------------------------------------------|----------|
 * | idst     | Index of the DST tile holding x; grad is next | uint32_t | idst + 1 must be less than the DST register capacity | True     |
 */
// clang-format on
ALWI void asin_bw_tile([[maybe_unused]] uint32_t idst) {
#ifdef ARCH_QUASAR
    // SFPU_UNARY_CALL checks idst alone; the kernel uses DEST tiles up to idst + 1.
    MATH(LLK_ASSERT(
        (idst + 2 <= get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>()),
        "asin_bw_tile needs DEST tiles idst to idst + 1"));
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_asin_bw_bf16, (32), idst, VectorMode::None));
#else
    MATH((llk::sfpu::AsinBw::execute<DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(idst, idst, idst + 1)));
#endif
}

#ifndef ARCH_QUASAR
// clang-format off
/**
 * Computes the input gradient output = grad * f'(input) of asin on the region *shape* of the tiles in BF16 DEST:
 * grad / sqrt(1 - input^2) rounded to bfloat16 where |input| < 1, the infinity of grad's sign where input is 1 or -1
 * (NaN for a zero grad), and NaN where |input| > 1 or input is not finite. Out of place; any of the three indices may be
 * the same tile.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 * Return value: None
 *
 * | Param Type | Name    | Description                                               | Type            | Valid Range                                    | Required |
 * |------------|---------|-----------------------------------------------------------|-----------------|------------------------------------------------|----------|
 * | Template   | shape   | Region of the tiles to process                            | TensorShape     | At most 2x2 faces of at most 16x16             | True     |
 * | Template   | padding | Whether the call may compute on lanes outside *shape*     | PaddingAgnostic | Yes (default) or No                            | False    |
 * | Function   | output  | The index of the tile in DST REG the result is written to | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | input   | The index of the tile in DST REG holding x                | uint32_t        | Must be less than the acquired size of DST REG | True     |
 * | Function   | grad    | The index of the tile in DST REG holding grad             | uint32_t        | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <TensorShape shape, llk::sfpu::PaddingAgnostic padding = llk::sfpu::PaddingAgnostic::Yes>
ALWI void asin_bw_tile(uint32_t output, uint32_t input, uint32_t grad) {
    MATH((llk::sfpu::AsinBw::execute<DST_SYNC_MODE, shape, padding>(output, input, grad)));
}
#endif

/**
 * Initializes asin_bw_tile. Must be called before asin_bw_tile.
 */
ALWI void asin_bw_tile_init() {
#ifdef ARCH_QUASAR
    MATH(SFPU_UNARY_INIT(unused));
#else
    MATH((llk::sfpu::AsinBw::init()));
#endif
}

}  // namespace ckernel
