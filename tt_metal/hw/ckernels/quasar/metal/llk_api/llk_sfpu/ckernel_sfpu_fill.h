// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_ops.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "llk_assert.h"

// Quasar: no ckernel_sfpu_load_config.h, and nothing in this file uses it.

namespace ckernel::sfpu {

/** @brief Float fill math policy, out = value; it has no input tile. */
struct FillMath {
    using value_type = sfpi::vFloat;

    // The fill value, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat fill_val;
    };

    sfpi_inline static Setup setup(const float value) { return {value}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup) { return setup.fill_val; }
};

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_fill_(const float value) {
    // SFPU microcode
    sfpi::vFloat fill_val = value;

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = fill_val;
        sfpi::dst_reg++;
    }
}

// Integer fill math policy, out = value. UINT16 keeps the low 16 bits; SIGN_MAGNITUDE_FORMAT (INT32) casts it once.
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
            return {static_cast<std::uint16_t>(value & 0xFFFF)};
        } else if constexpr (SIGN_MAGNITUDE_FORMAT) {
            LLK_ASSERT(value != 0x80000000u, "FillIntMath: INT32_MIN has no sign-magnitude encoding");
            // Cast to sign-magnitude once, here, not per row.
            return {sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(sfpi::vInt(value)))};
        } else {
            return {value};
        }
    }

    sfpi_inline static value_type apply(const Setup& setup) { return setup.fill_val; }
};

template <bool APPROXIMATION_MODE, InstrModLoadStore INSTRUCTION_MODE, int ITERATIONS>
inline void _calculate_fill_int_(const std::uint32_t value) {
    // SFPU microcode
    if constexpr (INSTRUCTION_MODE == InstrModLoadStore::INT32) {
        // Materialize the 32-bit immediate once, outside the loop
        sfpi::vInt fill_val = value;
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = fill_val;
            sfpi::dst_reg++;
        }
    } else if constexpr (INSTRUCTION_MODE == InstrModLoadStore::UINT16) {
        // Materialize the 16-bit immediate once, outside the loop
        sfpi::vUInt fill_val = static_cast<std::uint16_t>(value & 0xFFFF);
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>() = fill_val;
            sfpi::dst_reg++;
        }
    } else {
        static_assert(false, "INSTRUCTION_MODE must be one of: INT32, UINT16.");
    }
}

/** @brief Bit-pattern fill math policy, out = the float with the given fp32 bits. */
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

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_fill_bitcast_(const std::uint32_t value_bit_mask) {
    // SFPU microcode
    sfpi::vFloat fill_val = Converter::as_float(value_bit_mask);

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = fill_val;
        sfpi::dst_reg++;
    }
}

// Math of op::Fill: a float on a float layout, an integer on I32, SM32 (stored sign-magnitude) and U16 (low 16 bits).
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Fill, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        FillIntMath<InstrModLoadStore::INT32, LAYOUT == sfpi::DataLayout::SM32>,
        std::conditional_t<
            LAYOUT == sfpi::DataLayout::U16,
            FillIntMath<InstrModLoadStore::UINT16>,
            std::conditional_t<std::is_same_v<layout_value_t<LAYOUT>, sfpi::vFloat>, FillMath, NoMath>>>;
};

/** @brief Math of op::FillBitcast; float layouts only. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::FillBitcast, LAYOUT> {
    using type = FillBitcastMath;
};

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
