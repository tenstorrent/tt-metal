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
 * @brief Describe one counter-addressed matrix multiply instruction (`MVMUL`: `Dest += SrcB @ SrcA`).
 *
 * Reads `SrcA`/`SrcB` at active RWC counters and accumulates into `Dest` at
 * `dest_row_offset + RWC_Dest + Dest_Base`. Provide `.address_modifier` explicitly.
 *
 * @note Always accumulates onto `Dest`; zero target rows via `hal::tensix_registers::Dest.zero_*`
 *       for overwrite semantics.
 * @note `MatmulMode::Sparse` requires paired `SrcB` metadata
 *       (`hal::unpack::Unpacker0.to_metadata()`). On mixed dense/sparse workloads, dense `SrcB`
 *       releases clear the paired metadata valid flag; keep metadata aligned with `SrcB` banks or
 *       reset source dvalid via `hal::tensix_registers::reset_src_dvalid()`.
 * @note Immediate `dest_row_offset` is validated against `[0, 1023]` (16-bit Dest geometry); keep
 *       effective addresses within `[0, 511]` in 32-bit Dest mode and within the active half in
 *       `SyncHalf` mode.
 */
struct Matmul
{
    MatmulMode mode                      = MatmulMode::FullBandwidth;
    hal::rwc::AddrModId address_modifier = detail::UNSET_ADDR_MOD;
    std::uint32_t dest_row_offset        = 0u;
    hal::rwc::ClearDvalid clear_dvalid   = hal::rwc::ClearDvalid::None;
};

/**
 * @brief Describe one direct-indexed matrix multiply instruction (`MVMULDI`: `Dest += SrcB @ SrcA`).
 *
 * Logical row offsets (`src_a_row_offset` and `src_b_row_offset` in `[0, 60]`, `dest_row_offset` in
 * `[0, 1020]`, all multiples of `DI_ROW_GRANULARITY = 4`) are encoded as `row >> DI_ROW_SHIFT` and
 * added by hardware onto the active RWC counters; keep RWC counters zeroed and use a stationary
 * `AddrMod` slot for pure direct indexing. Provide `.address_modifier` explicitly.
 *
 * @note Shares @ref Matmul accumulation and `MatmulMode::Sparse` metadata contracts.
 * @note `MVMULDI` does not support contiguous addressing mode.
 */
struct MatmulDi
{
    MatmulMode mode                      = MatmulMode::FullBandwidth;
    hal::rwc::AddrModId address_modifier = detail::UNSET_ADDR_MOD;
    std::uint32_t src_a_row_offset       = 0u;
    std::uint32_t src_b_row_offset       = 0u;
    std::uint32_t dest_row_offset        = 0u;
    hal::rwc::ClearDvalid clear_dvalid   = hal::rwc::ClearDvalid::None;
};

namespace detail
{

constexpr std::uint32_t encode(const Matmul desc)
{
    return TT_OP_MVMUL(hal::to_underlying(desc.clear_dvalid), hal::to_underlying(desc.mode), hal::to_underlying(desc.address_modifier), desc.dest_row_offset);
}

constexpr std::uint32_t encode(const MatmulDi desc)
{
    return TT_OP_MVMULDI(
        hal::to_underlying(desc.clear_dvalid),
        hal::to_underlying(desc.mode),
        desc.src_b_row_offset >> DI_ROW_SHIFT,
        desc.src_a_row_offset >> DI_ROW_SHIFT,
        hal::to_underlying(desc.address_modifier),
        desc.dest_row_offset >> DI_ROW_SHIFT);
}

} // namespace detail

namespace operation
{

/** @brief Encode a counter-addressed matrix multiply instruction (`MVMUL`). */
template <Matmul Descriptor>
[[nodiscard]] constexpr hal::Operation matmul()
{
    static_assert(detail::is_valid(Descriptor.mode), "FPU matmul mode must be FullBandwidth, OneFourthBandwidth, or Sparse");
    detail::check_counter_operands<Descriptor>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a direct-indexed matrix multiply instruction (`MVMULDI`). */
template <MatmulDi Descriptor>
[[nodiscard]] constexpr hal::Operation matmul_di()
{
    static_assert(detail::is_valid(Descriptor.mode), "FPU matmul mode must be FullBandwidth, OneFourthBandwidth, or Sparse");
    detail::check_di_operands<Descriptor>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

} // namespace operation

/** @brief Lower a counter-addressed @ref Matmul descriptor into `hal::sequence<...>`. */
template <Matmul Descriptor>
constexpr auto as_sequence(std::integral_constant<Matmul, Descriptor>)
{
    return hal::Sequence<operation::matmul<Descriptor>()> {};
}

/** @brief Lower a direct-indexed @ref MatmulDi descriptor into `hal::sequence<...>`. */
template <MatmulDi Descriptor>
constexpr auto as_sequence(std::integral_constant<MatmulDi, Descriptor>)
{
    return hal::Sequence<operation::matmul_di<Descriptor>()> {};
}

/** @brief Issue one counter-addressed matrix multiply instruction immediately (`MVMUL`). */
template <Matmul Descriptor>
inline __attribute__((always_inline)) void matmul()
{
    hal::detail::run_immediate<operation::matmul<Descriptor>()>();
}

/** @brief Issue one direct-indexed matrix multiply instruction immediately (`MVMULDI`). */
template <MatmulDi Descriptor>
inline __attribute__((always_inline)) void matmul_di()
{
    hal::detail::run_immediate<operation::matmul_di<Descriptor>()>();
}

} // namespace hal::fpu
