/*
 * SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_mask.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#ifdef ARCH_BLACKHOLE
#include "sfpu/macro/mask.h"
#endif
#endif

namespace ckernel {

ALWI void mask_tile_init() {
#ifdef ARCH_BLACKHOLE
    MATH((llk::sfpu::Mask::init()));
#else
    MATH(SFPU_UNARY_INIT(mask));  // TODO(AP): move out init
#endif
}

// clang-format off
/**
 * Performs element-wise computation of mask on each element of a tile
 * in data and mask DST register. *mask_tile* will mask each element with 0,
 * *mask_posinf_tile* will mask each element with *float(inf)*.
 * The DST register buffer must be in acquired state via *acquire_dst* call.
 * This call is blocking and is only available on the compute engine.
 *
 *
 * TODO: fix idst2_mask.
 * currently idst2_mask is not used and (idst_data + 1) is used for mask.
 * because don't know how to use 2 dst register with sfpu.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type       | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|------------|-------------------------------------------------------|----------|
 * | dst_data_index | The index of the tile in DST REG for the data and result                   | uint32_t   | Must be less than the acquired size of DST REG        | True     |
 * | dst_mask_index | The index of the tile in DST REG for the mask                              | uint32_t   | Must be less than the acquired size of DST REG        | True     |
 * | data_format    | The format of the data and mask (supports Float16, Float16_b, and Int32)   | DataFormat | Must be a valid data format                           | False    |
 */
// clang-format on
ALWI void mask_tile(uint32_t idst_data, uint32_t idst2_mask, DataFormat data_format = DataFormat::Float16_b) {
#ifdef ARCH_BLACKHOLE
    // The mask is read from idst_data + 1, as before: idst2_mask is not used.
    if (data_format == DataFormat::Float16_b || data_format == DataFormat::Float16) {
        MATH((llk::sfpu::Mask::
                  execute<llk::sfpu::MaskFill::Zero, DataFormat::Float16_b, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                      idst_data, idst_data + 1)));
    } else if (data_format == DataFormat::Int32) {
        MATH((
            llk::sfpu::Mask::execute<llk::sfpu::MaskFill::Zero, DataFormat::Int32, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                idst_data, idst_data + 1)));
    }
#else
    if (data_format == DataFormat::Float16_b || data_format == DataFormat::Float16) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_mask, (true /* APPROXIMATE */), idst_data, VectorMode::RC));
    } else if (data_format == DataFormat::Int32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_int_mask, (true /* APPROXIMATE */), idst_data, VectorMode::RC));
    }
#endif
}

ALWI void mask_posinf_tile(uint32_t idst_data, uint32_t idst2_mask) {
#ifdef ARCH_BLACKHOLE
    // The mask is read from idst_data + 1, as before: idst2_mask is not used.
    MATH((llk::sfpu::Mask::
              execute<llk::sfpu::MaskFill::FloatPosInf, DataFormat::Float16_b, DST_SYNC_MODE, DEFAULT_TENSOR_SHAPE>(
                  idst_data, idst_data + 1)));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_mask_posinf, (true /* APPROXIMATE */), idst_data, VectorMode::RC));
#endif
}

}  // namespace ckernel
