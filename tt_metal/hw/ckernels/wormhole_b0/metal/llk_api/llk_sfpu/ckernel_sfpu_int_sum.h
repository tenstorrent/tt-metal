// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"

#include "sfpi.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

// WH packs int32 tiles into Dest as sign-magnitude. Accessing dst_reg through
// DataLayout::SM32 selects the INT32_2S_COMP instruction mode, so the hardware
// converts sign-magnitude <-> two's-complement on every Dest access and the
// adds below run in plain two's-complement (SFPIADD's native format). This
// replaces the per-operand software conversions this kernel used to perform;
// Blackhole's copy of this kernel is the same simplification without the
// packed-Dest convention.
//
// One encoding behaves differently from the software conversions this
// replaces: sign-magnitude -0 (0x80000000). The hardware maps it to 0 on load
// (SFPLOAD.md INT32_SM), while the old sfpu_twos_comp_to_sign_mag passed it
// through as INT_MIN into SFPIADD; on the store side the old
// sfpu_sign_mag_to_twos_comp(INT_MIN) wrote 0, where ToSignMag(INT_MIN) writes
// 0x80000000 (SFPSTORE.md requires the input not contain -2^31). The packed -0
// lane is the more correct reading, and no current caller can produce it
// (packing -2^31 lands in this same -0 lane), but results at that encoding
// differ from the old kernel.

template <bool APPROXIMATION_MODE>
inline void calculate_sum_int_col() {
    for (unsigned i = 0; i < 2; ++i) {
        vInt a = dst_reg[i].mode<DataLayout::SM32>();

        for (unsigned j = 2; j < 8; j += 2) {
            vInt b = dst_reg[i + j].mode<DataLayout::SM32>();
            a += b;
        }

        for (unsigned j = 16; j < 24; j += 2) {
            vInt b = dst_reg[i + j].mode<DataLayout::SM32>();
            a += b;
        }

        dst_reg[i].mode<DataLayout::SM32>() = a;
    }
}

template <bool APPROXIMATION_MODE>
inline void calculate_sum_int_row() {
    for (unsigned i = 0; i < 8; i += 2) {
        vInt a = dst_reg[i].mode<DataLayout::SM32>();

        int arr[] = {1, 8, 9};
        for (unsigned j = 0; j < sizeof(arr) / sizeof(arr[0]); ++j) {
            vInt b = dst_reg[i + arr[j]].mode<DataLayout::SM32>();
            a += b;
        }

        dst_reg[i].mode<DataLayout::SM32>() = a;
    }
}

template <bool APPROXIMATION_MODE>
inline void sum_int_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void add_int(const uint dst_offset) {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vInt a = dst_reg[0].mode<DataLayout::SM32>();
        vInt b = dst_reg[32].mode<DataLayout::SM32>();

        vInt r = a + b;

        dst_reg[0].mode<DataLayout::SM32>() = r;
        dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
