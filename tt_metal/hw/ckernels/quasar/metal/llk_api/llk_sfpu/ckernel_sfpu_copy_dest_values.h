// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// SFPI layout that issues the SFPLOAD / SFPSTORE mode SFPMEM. DEFAULT, the mode of a format with no dedicated
// one, is FSrcB.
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

// SFPI vector type that LAYOUT loads and stores as it is, with no conversion on either side.
template <sfpi::DataLayout LAYOUT>
using _copy_dest_value_t_ = std::conditional_t<
    LAYOUT == sfpi::DataLayout::I32,
    sfpi::vInt,
    std::conditional_t<
        LAYOUT == sfpi::DataLayout::SM16 || LAYOUT == sfpi::DataLayout::SM8,
        sfpi::vSMag,
        std::conditional_t<
            LAYOUT == sfpi::DataLayout::U16 || LAYOUT == sfpi::DataLayout::U8,
            sfpi::vUInt,
            sfpi::vFloat>>>;

/** @brief Copy math policy: the value as loaded, shared by Dest and SrcS. */
template <typename VALUE>
struct CopyDestValueMath {
    using value_type = VALUE;
    sfpi_inline static VALUE apply(VALUE value) { return value; }
};

/**
 * @brief Copy one Dest tile onto another, bit-exact, using SFPLOAD/SFPSTORE.
 *
 * The SFPLOAD/SFPSTORE sfpmem mode is the canonical _sfpu_sfpmem_type_<DATA_FORMAT>()
 * mapping (Int32 → INT32 so TEN-4674 stays intact; UInt16/Int16/Int8/UInt8 keep their
 * dedicated modes; formats with no dedicated mode fall back to DEFAULT). Naming the
 * format avoids loading a narrow-integer payload as float, which is what DEFAULT
 * would do — DEFAULT only re-derives FP32/FP16A/FP16B from ALU_FORMAT_SPEC_REG.
 *
 * Dest offsets are in rows, relative to the dest counter
 * @ref _llk_math_eltwise_binary_sfpu_params_ sets. Each iteration covers one SFPU pass
 * (SFP_ROWS = 2); VectorMode::RC walks the four faces around this loop.
 *
 * @tparam DATA_FORMAT: Dest encoding; any DataFormat enumerator. Must match the
 *         format actually sitting in Dest (e.g. Float32 when dest-acc is on).
 * @tparam APPROXIMATION_MODE: unused, kept for ABI parity with the Blackhole kernel.
 * @tparam ITERATIONS: SFPU passes per face (default = SFPU_ITERATIONS).
 * @tparam TILE_SHAPE: Destination tile shape used to derive the tile stride.
 * @param dst_index_in: Dest tile index to copy from.
 * @param dst_index_out: Dest tile index to copy to; may alias @p dst_index_in.
 * @param dst_index_unused: Unused third argument. Same (in, out, unused) order as
 *        Blackhole, so the shared compute API can call this without an arch ifdef.
 * @note Stateless: no matching init is required beyond `_llk_math_eltwise_sfpu_init_()`.
 */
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
    using Value = _copy_dest_value_t_<LAYOUT>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, Value>>;
    // sfpi dst_reg indexes in SFP_ROWS (2) units, so the tile stride is dest-rows / 2.
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    calculate_unary_operands<CopyDestValueMath<Value>, ITERATIONS>(
        Operand{static_cast<int>(dst_index_in * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_out * dst_tile_size_sfpi)});
    if constexpr (ITERATIONS == 1) {
        // The caller's face walk moves Dest with a raw instruction the compiler does not see: without this INCRWC
        // (no increment) it reuses the row stored here as the next call's load of the same address.
        sfpi::dst_reg += 0;
    }
}

/** @brief SrcS copy op type: the input slice onto the output slice, bit-exact; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using CopyDestValueSrcs = SrcsUnary<
    CopyDestValueMath<typename SrcsLayout<LAYOUT>::value_type>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/**
 * @brief Format-agnostic Dest tile copy via sfpi vFloat (deprecated).
 *
 * @tparam APPROXIMATION_MODE: unused, kept for ABI parity with the Blackhole kernel.
 * @tparam ITERATIONS: SFPU passes per face (default = SFPU_ITERATIONS).
 * @tparam TILE_SHAPE: Destination tile shape used to derive the sfpi tile stride.
 * @param dst_index_in: Dest tile index to copy from.
 * @param dst_index_out: Dest tile index to copy to.
 * @param dst_index_unused: Unused third argument; the compute API passes 0 here.
 * @note Prefer the DataFormat-templated overload. Call `_llk_math_eltwise_sfpu_init_()`
 *       first.
 */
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
    // Default: the HW derives the format from the ALU config.
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::Default, sfpi::vFloat>>;
    const Operand in{static_cast<int>(dst_index_in * dst_tile_size_sfpi)};
    const Operand out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<CopyDestValueMath<sfpi::vFloat>, 1 /*ITERATIONS*/>(in, out);
        sfpi::dst_reg++;
    }
}

/** @brief No-op init; Dest-to-Dest copy programs no SFPU constants. */
inline void copy_dest_value_init() {}

}  // namespace sfpu
}  // namespace ckernel
