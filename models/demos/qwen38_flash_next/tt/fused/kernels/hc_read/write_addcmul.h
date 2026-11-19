// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The hyper-connection write's addcmul inside a compute kernel that runs with an fp32 dest (the boundary's write stage
// in front of the read's stream norm, tt/fused/hc_read.py hc_read_a(write=...), Task 113):
//
//   out = in0 + value * in1 * in2, rounded to bf16 (round to nearest even) and kept in the fp32 dest.
//
// ttnn.addcmul and tt/fused/hc_write.py run the same SFPU product in a bf16 dest, where the store rounds to nearest
// even (ckernel_sfpu_addcmul.h, sfpi::convert<vFloat16b>(..., RoundMode::Nearest)). With an fp32 dest that store keeps
// all 32 bits and the packer would round instead; rounding here with the same rule (float32_to_bf16_rne, the
// "+ 0x7fff + lsb" algorithm of ckernel_sfpu_conversions.h) makes the value bf16-exact, so any later pack to bf16 is
// exact and the result is bitwise the bf16-dest addcmul's. Finite inputs only (as the residual is).

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include <limits>  // ckernel_sfpu_conversions.h uses std::numeric_limits without including it

#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "ckernel_sfpu_conversions.h"  // float32_to_bf16_rne (global namespace)
#include "llk_math_eltwise_ternary_sfpu_macros.h"

namespace ckernel::sfpu {

template <int ITERATIONS>
inline void calculate_hc_write_addcmul_bf16(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_in2,
    const std::uint32_t dst_index_out,
    const std::uint32_t value) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;  // dest rows of one tile as SFPI addresses them
    const sfpi::vFloat value_float = Converter::as_float(value);
    const std::uint32_t off_in0 = dst_index_in0 * dst_tile_size_sfpi;
    const std::uint32_t off_in1 = dst_index_in1 * dst_tile_size_sfpi;
    const std::uint32_t off_in2 = dst_index_in2 * dst_tile_size_sfpi;
    const std::uint32_t off_out = dst_index_out * dst_tile_size_sfpi;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; ++d) {
        // The same operation order as calculate_addcmul: (value * in1) * in2 + in0.
        const sfpi::vFloat product = value_float * sfpi::dst_reg[off_in1];
        const sfpi::vFloat result = product * sfpi::dst_reg[off_in2] + sfpi::dst_reg[off_in0];
        sfpi::dst_reg[off_out] = ::float32_to_bf16_rne(result);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

namespace ckernel {

// odst = bf16_rne(idst0 + value * idst1 * idst2) for one tile in the fp32 dest; addcmul_tile_init() first.
ALWI void hc_write_addcmul_bf16_tile(uint32_t idst0, uint32_t idst1, uint32_t idst2, uint32_t odst, uint32_t value) {
    MATH((SFPU_TERNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_hc_write_addcmul_bf16,
        (8 /* ITERATIONS: SFPI rows per face, as addcmul_tile */),
        idst0,
        idst1,
        idst2,
        odst,
        VectorMode::RC,
        value)));
}

}  // namespace ckernel
