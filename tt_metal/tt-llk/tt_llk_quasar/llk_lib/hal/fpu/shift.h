// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "../sequence.h"
#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "ckernel_ops.h"
#include "types.h"

namespace hal::fpu
{

/**
 * @brief Describe one horizontal `SrcB` row shift instruction (`SHIFTXB`).
 *
 * Shifts one 16-datum `SrcB` row (`src_b_row_offset` in `[0, 63]`) horizontally by one datum and
 * applies `address_modifier`. Provide `.address_modifier` explicitly.
 *
 * @note Waits for `SrcB` valid (`src_mask = 0x2`) before executing.
 */
struct ShiftSrcB
{
    ShiftMode mode                       = ShiftMode::Rotate;
    hal::rwc::AddrModId address_modifier = detail::UNSET_ADDR_MOD;
    std::uint32_t src_b_row_offset       = 0u;
};

namespace detail
{

constexpr std::uint32_t encode(const ShiftSrcB desc)
{
    return TT_OP_SHIFTXB(hal::to_underlying(desc.address_modifier), hal::to_underlying(desc.mode), desc.src_b_row_offset);
}

} // namespace detail

namespace operation
{

/** @brief Encode a horizontal `SrcB` row shift instruction (`SHIFTXB`). */
template <ShiftSrcB Descriptor>
[[nodiscard]] constexpr hal::Operation shift_srcb()
{
    static_assert(detail::is_valid(Descriptor.mode), "FPU SHIFTXB mode must be Rotate or ZeroFill");
    detail::check_addr_mod<Descriptor.address_modifier>();
    static_assert(Descriptor.src_b_row_offset <= SRC_ROW_MAX, "FPU SHIFTXB src_b_row_offset must be in [0, 63]");
    return hal::detail::make_operation(detail::encode(Descriptor));
}

} // namespace operation

/** @brief Lower a @ref ShiftSrcB descriptor into `hal::sequence<...>`. */
template <ShiftSrcB Descriptor>
constexpr auto as_sequence(std::integral_constant<ShiftSrcB, Descriptor>)
{
    return hal::Sequence<operation::shift_srcb<Descriptor>()> {};
}

/** @brief Issue one horizontal `SrcB` row shift instruction immediately (`SHIFTXB`). */
template <ShiftSrcB Descriptor>
inline __attribute__((always_inline)) void shift_srcb()
{
    hal::detail::run_immediate<operation::shift_srcb<Descriptor>()>();
}

} // namespace hal::fpu
