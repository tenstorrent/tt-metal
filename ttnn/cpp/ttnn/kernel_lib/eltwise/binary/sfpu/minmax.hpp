// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file minmax.hpp
 * @brief Floating-point and integer DEST-DEST min/max chain elements. The uint32 forms are BH/WH only
 *        (Quasar has no UInt32 data format).
 */

#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"

namespace compute_kernel_lib {

template <Dst In0 = Dst::D0, Dst In1 = Dst::D1, Dst Out = Dst::D0>
struct BinaryMax;
template <Dst In0 = Dst::D0, Dst In1 = Dst::D1, Dst Out = Dst::D0>
struct BinaryMin;
template <Dst In0 = Dst::D0, Dst In1 = Dst::D1, Dst Out = Dst::D0>
struct BinaryMaxInt32;
// binary_max_uint32_tile is BH/WH-only (binary_max_min.h: Quasar has no UInt32 data format).
#ifndef ARCH_QUASAR
template <Dst In0 = Dst::D0, Dst In1 = Dst::D1, Dst Out = Dst::D0>
struct BinaryMaxUint32;
#endif
template <Dst In0 = Dst::D0, Dst In1 = Dst::D1, Dst Out = Dst::D0>
struct BinaryMinInt32;
// binary_min_uint32_tile is BH/WH-only (binary_max_min.h: Quasar has no UInt32 data format).
#ifndef ARCH_QUASAR
template <Dst In0 = Dst::D0, Dst In1 = Dst::D1, Dst Out = Dst::D0>
struct BinaryMinUint32;
#endif

}  // namespace compute_kernel_lib

#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/minmax.inl"
