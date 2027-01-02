// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"
#include "api/compute/eltwise_unary/exp.h"

// Quasar-only: the SFPU kernels live in the Quasar llk_sfpu directory.
#if defined(TRISC_MATH) && defined(ARCH_QUASAR)
#include "ckernel_sfpu_sdpa_decode.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace ckernel {

#if defined(ARCH_QUASAR)

/**
 * Initializes the SFPU state read by sdpa_scaled_exp_tile, sdpa_lazy_stats_tile and sdpa_correction_tile.
 * Call it again after any other SFPU init.
 */
ALWI void sdpa_decode_sfpu_init() { exp_tile_init<true>(); }

/**
 * exp(x * scale) in place on Dest tile idst.
 *
 * @tparam scale_fp32 fp32 bit pattern of the scale
 * @param idst Dest tile index
 * @param vector_mode faces to process
 */
template <std::uint32_t scale_fp32>
ALWI void sdpa_scaled_exp_tile(std::uint32_t idst, VectorMode vector_mode = VectorMode::RC) {
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sdpa_calculate_scaled_exp, (scale_fp32), idst, vector_mode)));
}

/**
 * Lazy softmax statistics on Dest tiles idst..idst + 3 (prev_max, cur_max, prev_sum, cur_sum):
 * tile idst becomes exp((prev_max - cur_max) * scale), tile idst + 2 becomes prev_sum * that + cur_sum.
 *
 * @tparam scale_fp32 fp32 bit pattern of the scale
 * @param idst first of the four Dest tiles
 * @param vector_mode faces to process; statistics tiles hold column 0 only
 */
template <std::uint32_t scale_fp32>
ALWI void sdpa_lazy_stats_tile(std::uint32_t idst, VectorMode vector_mode = VectorMode::C) {
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sdpa_calculate_lazy_stats, (scale_fp32), idst, vector_mode)));
}

/**
 * Flash-decode correction on Dest tiles idst..idst + 3 (prev_max, worker_max, cur_max, prev_sum) and worker_sum at
 * idst + wsum: cur_max = max(prev_max, worker_max), tiles idst and idst + 1 become exp((prev_max - cur_max) * scale)
 * and exp((worker_max - cur_max) * scale), tile idst + 3 becomes prev_sum * exp_prev + worker_sum * exp_worker.
 * wsum may be 2: worker_sum is read before cur_max is written.
 *
 * @tparam scale_fp32 fp32 bit pattern of the scale
 * @tparam wsum Dest tile offset of worker_sum from idst
 * @param idst first of the four Dest tiles
 * @param vector_mode faces to process; statistics tiles hold column 0 only
 */
template <std::uint32_t scale_fp32, std::uint32_t wsum>
ALWI void sdpa_correction_tile(std::uint32_t idst, VectorMode vector_mode = VectorMode::C) {
    MATH((SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, sdpa_calculate_correction, (scale_fp32, wsum), idst, vector_mode)));
}

#else
// WH/BH have no sdpa_decode SFPU kernels. The stubs are templates so the static_assert fires only when called.
template <bool quasar_only = false>
ALWI void sdpa_decode_sfpu_init() {
    static_assert(quasar_only, "sdpa_decode_sfpu_init is Quasar-only");
}

template <std::uint32_t scale_fp32, bool quasar_only = false>
ALWI void sdpa_scaled_exp_tile(
    [[maybe_unused]] std::uint32_t idst, [[maybe_unused]] VectorMode vector_mode = VectorMode::RC) {
    static_assert(quasar_only, "sdpa_scaled_exp_tile is Quasar-only");
}

template <std::uint32_t scale_fp32, bool quasar_only = false>
ALWI void sdpa_lazy_stats_tile(
    [[maybe_unused]] std::uint32_t idst, [[maybe_unused]] VectorMode vector_mode = VectorMode::C) {
    static_assert(quasar_only, "sdpa_lazy_stats_tile is Quasar-only");
}

template <std::uint32_t scale_fp32, std::uint32_t wsum, bool quasar_only = false>
ALWI void sdpa_correction_tile(
    [[maybe_unused]] std::uint32_t idst, [[maybe_unused]] VectorMode vector_mode = VectorMode::C) {
    static_assert(quasar_only, "sdpa_correction_tile is Quasar-only");
}
#endif

}  // namespace ckernel
