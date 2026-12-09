// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Column-0-scoped SFPU post-ops for REDUCE_ROW statistics tiles (op_design.md perf lamp "SFPU scope on stats tiles";
// catalog sfpu_tile_scope, `c_skip`). A row statistic lives in column 0 of its tile (the reduce helper packs that
// column only), but clamp_tile / recip_tile / log_tile run all 32 SFPU vectors of the tile. Column 0 is in faces 0
// and 2 (VectorMode::C) and, within a face, only in the even-parity vectors ([rows 4k..4k+3, even columns]), so
// visiting offsets 0, 2, 4, 6 (dst_reg += 2) covers all 32 rows of column 0 in 8 vectors instead of 32. The net
// dst_reg advance per face is 8, like the stock ITERATIONS = 8, so VectorMode::C's face stepping composes unchanged.
//
// Bodies are the library's own per-vector routines: sfpi max / min (clamp_tile's SFPSWAP min / max),
// sfpu_reciprocal (approx_recip + 2 Newton steps; recip_tile's full-tile LOADMACRO path cannot be strided) and
// calculate_log_body (log_tile's float32 body). Each *_init programs what its body reads (vConstFloatPrgm*), so call
// it before the op, after any other SFPU op that reprograms those registers.
// Only for REDUCE_ROW outputs: a REDUCE_COL statistic (row 0) needs the full-tile ops.

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_log.h"
#include "sfpi.h"

namespace ckernel::sfpu {

inline void aten_softmax_col0_noop_init() {}

constexpr int ATEN_SOFTMAX_COL0_VECTORS_PER_FACE = 4;  // even-parity vectors of a face (4 row groups)

template <std::uint32_t LO_BITS, std::uint32_t HI_BITS>
inline void calculate_aten_softmax_col0_clamp() {
    const sfpi::vFloat lo = Converter::as_float(LO_BITS);
    const sfpi::vFloat hi = Converter::as_float(HI_BITS);
    for (int rg = 0; rg < ATEN_SOFTMAX_COL0_VECTORS_PER_FACE; rg++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        v = sfpi::max(v, lo);
        v = sfpi::min(v, hi);
        sfpi::dst_reg[0] = v;
        sfpi::dst_reg += 2;  // skip the odd-parity vector (never column 0)
    }
}

inline void calculate_aten_softmax_col0_recip() {
    for (int rg = 0; rg < ATEN_SOFTMAX_COL0_VECTORS_PER_FACE; rg++) {
        sfpi::dst_reg[0] = sfpu_reciprocal<false>(sfpi::dst_reg[0]);
        sfpi::dst_reg += 2;
    }
}

inline void calculate_aten_softmax_col0_log() {
    for (int rg = 0; rg < ATEN_SOFTMAX_COL0_VECTORS_PER_FACE; rg++) {
        sfpi::dst_reg[0] = calculate_log_body<false /*FAST_APPROX*/, false /*HAS_BASE_SCALING*/, true /*fp32 DEST*/>(
            sfpi::dst_reg[0], 0);
        sfpi::dst_reg += 2;
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

// clamp column 0 of DEST tile idst to [as_float(lo_bits), as_float(hi_bits)].
ALWI void aten_softmax_col0_clamp_tile_init() {
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(ckernel::sfpu::aten_softmax_col0_noop_init)));
}
template <uint32_t lo_bits, uint32_t hi_bits>
ALWI void aten_softmax_col0_clamp_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::calculate_aten_softmax_col0_clamp<lo_bits, hi_bits>, idst, VectorMode::C)));
}

// 1 / column 0 of DEST tile idst (float32, ~1 ULP).
ALWI void aten_softmax_col0_recip_tile_init() {
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(ckernel::sfpu::sfpu_reciprocal_init<false>)));
}
ALWI void aten_softmax_col0_recip_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_aten_softmax_col0_recip, idst, VectorMode::C)));
}

// ln(column 0 of DEST tile idst) (log_tile's float32 body).
ALWI void aten_softmax_col0_log_tile_init() {
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(
        ckernel::sfpu::log_init<false /*APPROXIMATION_MODE*/, false /*FAST_APPROX*/, true /*fp32 DEST*/>)));
}
ALWI void aten_softmax_col0_log_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_aten_softmax_col0_log, idst, VectorMode::C)));
}
