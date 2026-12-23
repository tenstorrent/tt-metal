// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"

#include "sfpi.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

// The loops must fully unroll: dst_reg[] takes a constant index. -O3 unrolls them on its own; at -O2
// (the metal JIT's level) the SFPI compiler hits an internal error on the loop-variable index.
//
// Both sums read across the faces of a 32x32 tile (the face below, the face to the right), so they take
// trisc::Tile32x32Only.
template <bool APPROXIMATION_MODE>
inline void calculate_sum_int_col(trisc::Tile32x32Only = {}) {
#pragma GCC unroll 2
    for (size_t i = 0; i < 2; ++i) {
        vInt a = dst_reg[i];

#pragma GCC unroll 3
        for (size_t j = 2; j < 8; j += 2) {
            vInt b = dst_reg[i + j];
            a += b;
        }

#pragma GCC unroll 4
        for (size_t j = 16; j < 24; j += 2) {
            vInt b = dst_reg[i + j];
            a += b;
        }

        dst_reg[i] = a;
    }
}

template <bool APPROXIMATION_MODE>
inline void calculate_sum_int_row(trisc::Tile32x32Only = {}) {
#pragma GCC unroll 4
    for (size_t i = 0; i < 8; i += 2) {
        vInt a = dst_reg[i];

        int arr[] = {1, 8, 9};
#pragma GCC unroll 3
        for (size_t j = 0; j < sizeof(arr) / sizeof(arr[0]); ++j) {
            vInt b = dst_reg[i + arr[j]];
            a += b;
        }

        dst_reg[i] = a;
    }
}

template <bool APPROXIMATION_MODE>
inline void sum_int_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
}

// Quasar builds with -Werror=unused-parameter; dst_offset is unused (the next tile is always read).
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void add_int([[maybe_unused]] const uint dst_offset) {
    // Dest tile stride in sfpi::dst_reg units, at the tile shape the last math init recorded
    const std::uint32_t dst_tile_size_sfpi = trisc::get_dest_tile_size_sfp_rows();
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vInt a = dst_reg[0];
        vInt b = dst_reg[dst_tile_size_sfpi];

        vInt r = a + b;

        dst_reg[0] = r;
        dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
