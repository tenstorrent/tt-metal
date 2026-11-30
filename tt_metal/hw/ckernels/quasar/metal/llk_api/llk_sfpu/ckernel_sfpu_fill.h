// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_ops.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "llk_assert.h"

// Quasar: no ckernel_sfpu_load_config.h, and nothing in this file uses it.

namespace ckernel::sfpu {

/** @brief Float fill math policy, out = value, shared by Dest and SrcS; it has no input tile. */
struct FillMath {
    using value_type = sfpi::vFloat;

    // The fill value, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat fill_val;
    };

    sfpi_inline static Setup setup(const float value) { return {value}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup) { return setup.fill_val; }
};

/**
 * @brief Float fill of a Dest span.
 *
 * @tparam LAYOUT: SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param value: the fill value.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_fill_(const float value) {
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    // SFPU microcode
    const auto setup = math_setup<FillMath>(value);

    for (int d = 0; d < ITERATIONS; d++) {
        calculate_nullary_operands<FillMath, 1 /*ITERATIONS*/>(setup, Output{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS float fill op type, run(num_tiles, value) with the fill value as a float; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using FillSrcs = SrcsNullary<FillMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/**
 * @brief Integer fill math policy, out = value, shared by Dest and SrcS; it has no input tile.
 *
 * @tparam INSTRUCTION_MODE: INT32 writes the 32-bit word as it is, UINT16 the low 16 bits of it.
 * @tparam SIGN_MAGNITUDE_FORMAT: The result is sign-magnitude; the value, a 2's complement int32 (not INT32_MIN), is
 *         cast once before the rows. INT32 only.
 */
template <InstrModLoadStore INSTRUCTION_MODE, bool SIGN_MAGNITUDE_FORMAT = false>
struct FillIntMath {
    static_assert(
        INSTRUCTION_MODE == InstrModLoadStore::INT32 || INSTRUCTION_MODE == InstrModLoadStore::UINT16,
        "INSTRUCTION_MODE must be one of: INT32, UINT16.");
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || INSTRUCTION_MODE == InstrModLoadStore::INT32,
        "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");
    static constexpr bool is_uint16 = INSTRUCTION_MODE == InstrModLoadStore::UINT16;

    using value_type = std::conditional_t<is_uint16, sfpi::vUInt, sfpi::vInt>;

    // The fill value, kept in a register across the rows.
    struct Setup {
        value_type fill_val;
    };

    sfpi_inline static Setup setup(const std::uint32_t value) {
        if constexpr (is_uint16) {
            // Materialize the 16-bit immediate once, outside the loop
            return {static_cast<std::uint16_t>(value & 0xFFFF)};
        } else if constexpr (SIGN_MAGNITUDE_FORMAT) {
            LLK_ASSERT(value != 0x80000000u, "FillIntMath: INT32_MIN has no sign-magnitude encoding");
            // Materialize the 32-bit immediate and cast it once, outside the loop
            return {sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(sfpi::vInt(value)))};
        } else {
            // Materialize the 32-bit immediate once, outside the loop
            return {value};
        }
    }

    sfpi_inline static value_type apply(const Setup& setup) { return setup.fill_val; }
};

/**
 * @brief Integer fill of a Dest span: Int32 through the I32 layout, UInt16 through U16.
 *
 * @tparam INSTRUCTION_MODE: INT32 or UINT16.
 * @param value: the fill value; UINT16 keeps its low 16 bits.
 */
template <bool APPROXIMATION_MODE, InstrModLoadStore INSTRUCTION_MODE, int ITERATIONS>
inline void _calculate_fill_int_(const std::uint32_t value) {
    using Math = FillIntMath<INSTRUCTION_MODE>;
    using Output = std::conditional_t<
        Math::is_uint16,
        SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::U16, sfpi::vUInt>>,
        SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>>;
    // SFPU microcode
    const auto setup = math_setup<Math>(value);
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_nullary_operands<Math, 1 /*ITERATIONS*/>(setup, Output{});
        sfpi::dst_reg++;
    }
}

/**
 * @brief SrcS Int32 fill op type (LAYOUT I32), run(num_tiles, value) with the fill value as a 2's complement int32
 *        (not INT32_MIN); SrcS holds sign-magnitude Int32. Sfpi only.
 */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using FillIntSrcs = SrcsNullary<
    FillIntMath<InstrModLoadStore::INT32, true /*SIGN_MAGNITUDE_FORMAT*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/** @brief Bit-pattern fill math policy, out = the float with the given fp32 bits, shared by Dest and SrcS. */
struct FillBitcastMath {
    using value_type = sfpi::vFloat;

    // The fill value, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat fill_val;
    };

    // value_bit_mask: the fill value as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t value_bit_mask) { return {Converter::as_float(value_bit_mask)}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup) { return setup.fill_val; }
};

/**
 * @brief Float fill of a Dest span from a bit pattern.
 *
 * @tparam LAYOUT: SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param value_bit_mask: the fill value as an fp32 bit pattern.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_fill_bitcast_(const std::uint32_t value_bit_mask) {
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    // SFPU microcode
    const auto setup = math_setup<FillBitcastMath>(value_bit_mask);

    for (int d = 0; d < ITERATIONS; d++) {
        calculate_nullary_operands<FillBitcastMath, 1 /*ITERATIONS*/>(setup, Output{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS bit-pattern fill op type, run(num_tiles, value_bit_mask) with an fp32 bit pattern; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using FillBitcastSrcs = SrcsNullary<FillBitcastMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

// The row-range fills (fill_rows_tile) are not ported to Quasar. The Compute API keeps their entry points on every
// arch so fill.h stays includable; a kernel that calls one fails to build.
[[gnu::error("fill_rows_tile is not supported on Quasar")]] void fill_rows_is_not_supported_on_quasar();

template <bool APPROXIMATION_MODE>
inline void _calculate_fill_rows_(
    [[maybe_unused]] const std::uint32_t row_begin,
    [[maybe_unused]] const std::uint32_t row_end,
    [[maybe_unused]] const float value) {
    fill_rows_is_not_supported_on_quasar();
}

template <bool APPROXIMATION_MODE, std::uint32_t ROW_BEGIN, std::uint32_t ROW_END>
inline void _calculate_fill_rows_ct_([[maybe_unused]] const float value) {
    fill_rows_is_not_supported_on_quasar();
}
}  // namespace ckernel::sfpu
