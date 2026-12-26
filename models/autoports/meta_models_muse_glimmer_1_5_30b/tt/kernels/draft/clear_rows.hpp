// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Zeros in rows 8-15 of the upper two faces of a DEST tile. A copy or a product of a tile of 8 rows leaves there what the source registers
// held before (the math loops always move 16 rows of a face). Vectors: ckernel_sfpu_row_sum.h (bands 2 and 3).
#pragma once
#include "api/compute/common.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
namespace ckernel::sfpu {
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void calculate_clear_rows() {
    for (std::uint32_t v = 4; v < 8; ++v) {
        sfpi::dst_reg[v] = 0.0f;
        sfpi::dst_reg[v + 8] = 0.0f;
    }
}
}  // namespace ckernel::sfpu
#endif
ALWI void clear_rows_init() { MATH(SFPU_UNARY_INIT(unused)); }
ALWI void clear_rows(uint32_t t) { MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_clear_rows, (false, DST_ACCUM_MODE), t, VectorMode::None))); }
