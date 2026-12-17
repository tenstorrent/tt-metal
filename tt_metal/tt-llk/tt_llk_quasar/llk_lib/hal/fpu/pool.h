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
 * @brief Describe one global pooling instruction (`GAPOOL` for `Sum`, `GMPOOL` for `Maximum`).
 *
 * Always encodes the reserved bit 14 as `0`. Provide `.function` and `.address_modifier` explicitly.
 *
 * @note `Maximum` (`GMPOOL`): combines with the existing `Dest` row (seed via `ZEROACC`, which
 *       max-pool reads as the format identity such as `-inf`, rather than written zeros), requires
 *       `SrcB` datums to be `0` or `1` with matching `SrcA`/`SrcB` formats, and leaves `Dest` rows
 *       past row `+0` in the row group architecturally undefined.
 * @note `Sum` (`GAPOOL`) is affected by a nonzero fidelity counter in Quasar RTL; clear or schedule
 *       fidelity phases intentionally.
 * @note Immediate `dest_row_offset` is validated against `[0, 1023]` (16-bit Dest geometry); keep
 *       effective addresses within `[0, 511]` in 32-bit Dest mode and within the active half in
 *       `SyncHalf` mode.
 */
struct Pool
{
    PoolFunction function                = detail::UNSET_POOL_FUNCTION;
    PoolMode mode                        = PoolMode::Face16x16;
    hal::rwc::AddrModId address_modifier = detail::UNSET_ADDR_MOD;
    std::uint32_t dest_row_offset        = 0u;
    hal::rwc::ClearDvalid clear_dvalid   = hal::rwc::ClearDvalid::None;
};

namespace detail
{

constexpr std::uint32_t encode(const Pool desc)
{
    const std::uint32_t clear    = hal::to_underlying(desc.clear_dvalid);
    const std::uint32_t mode     = hal::to_underlying(desc.mode);
    const std::uint32_t addr_mod = hal::to_underlying(desc.address_modifier);
    const std::uint32_t dst      = desc.dest_row_offset;

    return desc.function == PoolFunction::Sum ? TT_OP_GAPOOL(clear, mode, addr_mod, 0u /*rsvd*/, dst) : TT_OP_GMPOOL(clear, mode, addr_mod, 0u /*rsvd*/, dst);
}

} // namespace detail

namespace operation
{

/** @brief Encode a global pooling instruction (`GAPOOL` or `GMPOOL`). */
template <Pool Descriptor>
[[nodiscard]] constexpr hal::Operation pool()
{
    static_assert(detail::is_valid(Descriptor.function), "FPU pool function must be Sum or Maximum");
    static_assert(detail::is_valid(Descriptor.mode), "FPU pool mode must be SingleRow or Face16x16");
    detail::check_counter_operands<Descriptor>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

} // namespace operation

/** @brief Lower a @ref Pool descriptor into `hal::sequence<...>`. */
template <Pool Descriptor>
constexpr auto as_sequence(std::integral_constant<Pool, Descriptor>)
{
    return hal::Sequence<operation::pool<Descriptor>()> {};
}

/** @brief Issue one global pooling instruction immediately (`GAPOOL` or `GMPOOL`). */
template <Pool Descriptor>
inline __attribute__((always_inline)) void pool()
{
    hal::detail::run_immediate<operation::pool<Descriptor>()>();
}

} // namespace hal::fpu
