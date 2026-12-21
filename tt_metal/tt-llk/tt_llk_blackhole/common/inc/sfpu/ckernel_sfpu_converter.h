// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

// Device kernels only. Host TUs include this header and do not have sfpi.
#if defined(__riscv)
#include "sfpi.h"
#endif

namespace ckernel::sfpu
{

class Converter
{
public:
    static float as_float(std::uint32_t value)
    {
        return __builtin_bit_cast(float, value);
    }

    // The IEEE-754 bits of a float constant, and the two 16-bit halves SFPLOADI takes as immediates.
    // constexpr so a call can be a template argument or fold into a TTI_ encoding.
    static constexpr std::uint32_t as_uint(float value)
    {
        return __builtin_bit_cast(std::uint32_t, value);
    }

    static constexpr std::uint16_t lo16(float value)
    {
        return static_cast<std::uint16_t>(as_uint(value) & 0xFFFFu);
    }

    static constexpr std::uint16_t hi16(float value)
    {
        return static_cast<std::uint16_t>(as_uint(value) >> 16);
    }
};

#if defined(__riscv)
// vFloat(float) lowers a runtime value through sfpxloadi: SFPLOADI of the low half, then the high
// half (tt-metal#67375). A value whose low 16 bits are zero is a bf16, and one SFPLOADI FLOATB
// writes that same pattern, so the register bits do not change. A constant folds away the other side.
// One template: uint32_t and unsigned int are distinct here, so a uint overload next to float is ambiguous.
template <typename T>
sfpi_inline sfpi::vFloat load_fp32_scalar(T value)
{
    std::uint32_t bits;
    if constexpr (std::is_integral_v<T>)
    {
        bits = static_cast<std::uint32_t>(value);
    }
    else
    {
        static_assert(std::is_same_v<T, float>, "load_fp32_scalar takes a float or an integer bit pattern");
        bits = __builtin_bit_cast(std::uint32_t, value);
    }
    if ((bits & 0xFFFFu) == 0u)
    {
        return sfpi::vFloat(sfpi::sFloat16b(static_cast<std::uint16_t>(bits >> 16)));
    }
    return sfpi::vFloat(__builtin_bit_cast(float, bits));
}
#endif

} // namespace ckernel::sfpu
