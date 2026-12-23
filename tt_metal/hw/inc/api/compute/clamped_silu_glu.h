// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"

// Blackhole and Quasar only: ckernel_sfpu_clamped_silu_glu.h is placed under those ckernel trees.
// Its primitives all have Wormhole counterparts, so enabling Wormhole is a placement and
// validation task rather than a port.
#if defined(ARCH_BLACKHOLE) || defined(ARCH_QUASAR)

#ifdef TRISC_MATH
#include "ckernel_sfpu_clamped_silu_glu.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#ifdef ARCH_BLACKHOLE
#include "sfpu/macro/clamped_silu_glu.h"
#include "sfpu/shim.h"
#endif
#endif

namespace ckernel {

// clang-format off
/**
 * Performs the element-wise clamped-SwiGLU activation over the tiles at idst0 (gate) and idst1
 * (up), writing the result to odst in DST:
 *
 *   gate_c = min(gate, limit)
 *   up_c   = clamp(up, -limit, limit)
 *   odst   = gate_c * sigmoid(gate_c) * up_c
 *
 * The gate half clamps only from above and the up half clamps both ends, so
 * |odst| <= limit * limit up to the rounding of the packed result. The limit is the compile-time
 * DeepSeek-V4 value of 10, shared by V4 Pro and V4 Flash. This entry point cannot be templated on
 * the Config: ckernel::sfpu::ClampedSiluGluConfigDsV4 is declared only under TRISC_MATH, so naming
 * it in a default template argument fails to compile on the unpack and pack threads. A model with
 * a different limit adds a config beside it and its own thin wrapper here.
 *
 * On Blackhole every call writes the limit to programmable constant register 2 (LREG14, sfpi's
 * vConstFloatPrgm2) and leaves it there. A scalar parked in that register by `sfpu_bcast_scalar_load()`
 * does not survive the call and has to be loaded again before the next `sfpu_mul_bcast_scalar()`.
 *
 * Both operands stay in DST, so no intermediate is materialized to L1 or DRAM. The DST register
 * buffer must be in acquired state via *acquire_dst* call. This call is blocking and is only
 * available on the compute engine.
 *
 * Return value: None
 *
 * | Argument       | Description                                                            | Type     | Valid Range                                           | Required |
 * |----------------|------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer holding the gate operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1          | The index of the tile in DST register buffer holding the up operand    | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output          | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | vector_mode    | The vector mode of the operation                                       | int      | Must be one of the VectorMode values                  | False    |
 */
// clang-format on
ALWI void clamped_silu_glu_tile(
    std::uint32_t idst0, std::uint32_t idst1, std::uint32_t odst, VectorMode vector_mode = VectorMode::RC) {
#ifdef ARCH_BLACKHOLE
    MATH((llk::sfpu::detail::with_legacy_shape(vector_mode, [&](auto shape) __attribute__((always_inline)) {
        llk::sfpu::ClampedSiluGlu::execute<
            DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b,
            DST_SYNC_MODE,
            decltype(shape)::value>(idst0, idst1, odst);
    })));
#else
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_clamped_silu_glu,
        (DST_ACCUM_MODE, 8 /* ITERATIONS */, sfpu::ClampedSiluGluConfigDsV4),
        idst0,
        idst1,
        odst,
        vector_mode)));
#endif
}

/**
 * Please refer to documentation for any_init.
 */
ALWI void clamped_silu_glu_tile_init() {
#ifdef ARCH_BLACKHOLE
    MATH((llk::sfpu::ClampedSiluGlu::init()));
#else
    // The SfpuType tag selects no per-op init state, so `unused` is accurate.
    MATH((SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::clamped_silu_glu_init)));
#endif
}

}  // namespace ckernel

#endif  // ARCH_BLACKHOLE || ARCH_QUASAR
