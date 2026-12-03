// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// LAB (Ergo): the non-gated expert activation h = relu(u)^2 on a DST tile, in place (SE_NG, gate_up_compute.cpp).
// Called through SFPU_BINARY_CALL (as the GLUs are) with both operands the same tile, under VectorMode::RC.
#pragma once
#include <cstdint>
#include "ckernel_sfpu_binary.h"

namespace ckernel::sfpu {

template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_relu2(const uint src_tile, const uint /*unused*/, const uint out_tile) {
    constexpr uint ts = 32;  // SFPU rows per tile
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat u = sfpi::dst_reg[src_tile * ts];
        v_if(u < 0.0f) { u = 0.0f; }
        v_endif;
        sfpi::vFloat r = u * u;
        if constexpr (!is_fp32_dest_acc_en) {
            r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[out_tile * ts] = r;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
