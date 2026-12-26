// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Zeros in all rows of a DEST tile but rows 0-7 of its upper two faces, for a tile of 8 rows that is packed as one of 32.
// Rows 8-15: a copy or a product of a tile of 8 rows leaves there what the source registers held before (the math loops move 16 rows).
// Faces 2 and 3: nobody has written them, but they are not zero either. Releasing DEST only marks its rows as empty, and copy_tile of an
// fp32 tile to DEST t marks all four faces of tile t % 4 as filled again, whatever the tile's shape (llk_math_unary_datacopy_api.h). What
// lies there then is what the last program with tiles of 32 rows put there: after a decode step the attention's sums of exponentials.
// Vectors: ckernel_sfpu_row_sum.h.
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
    for (std::uint32_t v = 16; v < 32; ++v) {
        sfpi::dst_reg[v] = 0.0f;
    }
}
}  // namespace ckernel::sfpu
#endif
ALWI void clear_rows_init() { MATH(SFPU_UNARY_INIT(unused)); }
ALWI void clear_rows(uint32_t t) { MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_clear_rows, (false, DST_ACCUM_MODE), t, VectorMode::None))); }
