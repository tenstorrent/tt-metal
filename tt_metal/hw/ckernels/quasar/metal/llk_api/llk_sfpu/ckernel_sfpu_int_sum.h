// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"

#include "sfpi.h"
#include "ckernel_sfpu_add.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

// The loops must fully unroll: dst_reg[] takes a constant index. -O3 unrolls them on its own; at -O2
// (the metal JIT's level) the SFPI compiler hits an internal error on the loop-variable index.
template <bool APPROXIMATION_MODE>
inline void calculate_sum_int_col() {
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
inline void calculate_sum_int_row() {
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
// The math is the Int32 ADD of ckernel_sfpu_add.h on two's-complement operands.
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void add_int([[maybe_unused]] const std::uint32_t dst_offset) {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    // In place on the first tile; the next tile is 32 SFPI steps further in Dest.
    const Operand in0{0};
    const Operand in1{32};
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_binary_operands<AddIntMath<false /*SIGN_MAGNITUDE_FORMAT*/>, 1 /*ITERATIONS*/>(in0, in1, in0);
        dst_reg++;
    }
}

/**
 * @brief SrcS op type of add_int: Int32 ADD, the op type @ref AddSrcs is for I32; SrcS holds sign-magnitude Int32.
 *        Sfpi only.
 */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using IntSumAddSrcs =
    SrcsBinary<AddIntMath<true /*SIGN_MAGNITUDE_FORMAT*/>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
