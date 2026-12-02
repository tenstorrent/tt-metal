// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// SFPI layout that issues the SFPLOAD / SFPSTORE mode SFPMEM; DEFAULT, the mode of a format with none, is FSrcB.
template <std::uint32_t SFPMEM>
inline constexpr sfpi::DataLayout _copy_dest_layout_() {
    if constexpr (SFPMEM == p_sfpu::sfpmem::FP16A) {
        return sfpi::DataLayout::F16a;
    } else if constexpr (SFPMEM == p_sfpu::sfpmem::FP16B) {
        return sfpi::DataLayout::F16b;
    } else if constexpr (SFPMEM == p_sfpu::sfpmem::FP32) {
        return sfpi::DataLayout::F32;
    } else if constexpr (SFPMEM == p_sfpu::sfpmem::INT32) {
        return sfpi::DataLayout::I32;
    } else if constexpr (SFPMEM == p_sfpu::sfpmem::INT16) {
        return sfpi::DataLayout::SM16;
    } else if constexpr (SFPMEM == p_sfpu::sfpmem::INT8) {
        return sfpi::DataLayout::SM8;
    } else if constexpr (SFPMEM == p_sfpu::sfpmem::UINT16) {
        return sfpi::DataLayout::U16;
    } else if constexpr (SFPMEM == p_sfpu::sfpmem::UINT8) {
        return sfpi::DataLayout::U8;
    } else {
        static_assert(SFPMEM == p_sfpu::sfpmem::DEFAULT, "no SFPI layout for this SFPLOAD / SFPSTORE mode");
        return sfpi::DataLayout::FSrcB;
    }
}

/** @brief Copy math policy: the value as loaded, shared by Dest and SrcS. */
template <typename VALUE>
struct CopyDestValueMath {
    using value_type = VALUE;
    sfpi_inline static VALUE apply(VALUE value) { return value; }
};

/** @brief Math of op::CopyDestValue on Dest and SrcS: the vector type LAYOUT loads and stores with no conversion. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::CopyDestValue, LAYOUT> {
    using type = CopyDestValueMath<layout_value_t<LAYOUT>>;
};

// Copy one Dest tile onto another, bit-exact; the output may alias the input. DATA_FORMAT names the SFPLOAD/SFPSTORE
// mode (_sfpu_sfpmem_type_), because DEFAULT would load a narrow-integer payload as float: it only re-derives
// FP32/FP16A/FP16B from ALU_FORMAT_SPEC_REG. (in, out, unused) is the Blackhole argument order.
template <
    DataFormat DATA_FORMAT,
    [[maybe_unused]] bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void copy_dest_value(
    const std::uint32_t dst_index_in,
    const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t dst_index_unused) {
    constexpr sfpi::DataLayout LAYOUT = _copy_dest_layout_<_sfpu_sfpmem_type_<DATA_FORMAT>()>();
    using Math = CopyDestValueMath<layout_value_t<LAYOUT>>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, layout_value_t<LAYOUT>>>;
    // sfpi dst_reg indexes in SFP_ROWS (2) units, so the tile stride is dest-rows / 2.
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    calculate_operands<Math, ITERATIONS>(
        math_setup<Math>(),
        Operand{static_cast<int>(dst_index_out * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_in * dst_tile_size_sfpi)});
    if constexpr (ITERATIONS == 1) {
        // The caller's face walk moves Dest with a raw instruction the compiler does not see: without this INCRWC
        // (no increment) it reuses the row stored here as the next call's load of the same address.
        sfpi::dst_reg += 0;
    }
}

// Format-agnostic Dest tile copy through vFloat (deprecated): the HW derives the format from the ALU config.
template <
    [[maybe_unused]] bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
[[deprecated("Use copy_dest_value<DataFormat, APPROXIMATION_MODE, ITERATIONS> instead")]]
inline void copy_dest_value(
    const std::uint32_t dst_index_in,
    const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t dst_index_unused) {
    // sfpi dst_reg indexes in SFP_ROWS (2) units, so the tile stride is dest-rows / 2
    // (32 for Tile32x32; same as BH/WH 64/SFP_DESTREG_STRIDE).
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    using Math = CopyDestValueMath<sfpi::vFloat>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::Default, sfpi::vFloat>>;
    const Operand in{static_cast<int>(dst_index_in * dst_tile_size_sfpi)};
    const Operand out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), out, in);
        sfpi::dst_reg++;
    }
}

/** @brief No-op init; Dest-to-Dest copy programs no SFPU constants. */
inline void copy_dest_value_init() {}

}  // namespace sfpu
}  // namespace ckernel
