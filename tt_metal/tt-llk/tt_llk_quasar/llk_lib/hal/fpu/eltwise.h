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
 * @brief Describe one counter-addressed elementwise instruction (`ELWADD`, `ELWSUB`, or `ELWMUL`).
 *
 * Reads `SrcA`/`SrcB` at active RWC counters and writes `Dest` at
 * `dest_row_offset + RWC_Dest + Dest_Base`. Provide `.operation` and `.address_modifier` explicitly.
 *
 * @note All three operations (including `Multiply`) honor `DestWriteMode::Overwrite` and
 *       `DestWriteMode::Accumulate` on Quasar; multi-phase high-fidelity `ELWMUL` must accumulate
 *       on phases after the first.
 * @note `Subtract` (`ELWSUB`) inverts the `SrcB` sign at read time and requires source zero-flag
 *       detection disabled (`hal::cfg::AluAccCtrl::Zero_Flag_disabled_src = 1`).
 * @note `Add` and `Subtract` are affected by a nonzero fidelity counter in Quasar RTL; clear the
 *       fidelity counter (`hal::rwc::Clear {}`) before issuing them after multi-phase math.
 * @note Immediate `dest_row_offset` is validated against `[0, 1023]` (16-bit Dest geometry); keep
 *       effective addresses within `[0, 511]` in 32-bit Dest mode and within the active half in
 *       `SyncHalf` mode.
 */
struct Eltwise
{
    EltwiseOperation operation           = detail::UNSET_ELTWISE_OPERATION;
    Broadcast broadcast                  = Broadcast::None;
    DestWriteMode dest_write             = DestWriteMode::Overwrite;
    hal::rwc::AddrModId address_modifier = detail::UNSET_ADDR_MOD;
    std::uint32_t dest_row_offset        = 0u;
    hal::rwc::ClearDvalid clear_dvalid   = hal::rwc::ClearDvalid::None;
};

/**
 * @brief Describe one direct-indexed elementwise instruction (`ELWADDDI`, `ELWSUBDI`, or `ELWMULDI`).
 *
 * Logical row offsets (`src_a_row_offset` and `src_b_row_offset` in `[0, 60]`, `dest_row_offset` in
 * `[0, 1020]`, all multiples of `DI_ROW_GRANULARITY = 4`) are encoded as `row >> DI_ROW_SHIFT` and
 * added by hardware onto the active RWC counters; keep RWC counters zeroed and use a stationary
 * `AddrMod` slot for pure direct indexing. Provide `.operation` and `.address_modifier` explicitly.
 *
 * @note Shares @ref Eltwise hardware contracts (`DestWriteMode` on all three ops including
 *       `ELWMULDI`, `Zero_Flag_disabled_src = 1` for `ELWSUBDI`, and fidelity-phase sensitivity on
 *       `ELWADDDI`/`ELWSUBDI`).
 */
struct EltwiseDi
{
    EltwiseOperation operation           = detail::UNSET_ELTWISE_OPERATION;
    Broadcast broadcast                  = Broadcast::None;
    DestWriteMode dest_write             = DestWriteMode::Overwrite;
    hal::rwc::AddrModId address_modifier = detail::UNSET_ADDR_MOD;
    std::uint32_t src_a_row_offset       = 0u;
    std::uint32_t src_b_row_offset       = 0u;
    std::uint32_t dest_row_offset        = 0u;
    hal::rwc::ClearDvalid clear_dvalid   = hal::rwc::ClearDvalid::None;
};

namespace detail
{

constexpr std::uint32_t encode(const Eltwise desc)
{
    const std::uint32_t clear     = hal::to_underlying(desc.clear_dvalid);
    const std::uint32_t accum     = hal::to_underlying(desc.dest_write);
    const std::uint32_t broadcast = hal::to_underlying(desc.broadcast);
    const std::uint32_t addr_mod  = hal::to_underlying(desc.address_modifier);
    const std::uint32_t dst       = desc.dest_row_offset;

    switch (desc.operation)
    {
        case EltwiseOperation::Add:
            return TT_OP_ELWADD(clear, accum, broadcast, addr_mod, dst);
        case EltwiseOperation::Subtract:
            return TT_OP_ELWSUB(clear, accum, broadcast, addr_mod, dst);
        default:
            return TT_OP_ELWMUL(clear, accum, broadcast, addr_mod, dst);
    }
}

constexpr std::uint32_t encode(const EltwiseDi desc)
{
    const std::uint32_t clear    = hal::to_underlying(desc.clear_dvalid);
    const std::uint32_t ins_mod  = (static_cast<std::uint32_t>(hal::to_underlying(desc.dest_write)) << 2u) | hal::to_underlying(desc.broadcast);
    const std::uint32_t srcb     = desc.src_b_row_offset >> DI_ROW_SHIFT;
    const std::uint32_t srca     = desc.src_a_row_offset >> DI_ROW_SHIFT;
    const std::uint32_t addr_mod = hal::to_underlying(desc.address_modifier);
    const std::uint32_t dst      = desc.dest_row_offset >> DI_ROW_SHIFT;

    switch (desc.operation)
    {
        case EltwiseOperation::Add:
            return TT_OP_ELWADDDI(clear, ins_mod, srcb, srca, addr_mod, dst);
        case EltwiseOperation::Subtract:
            return TT_OP_ELWSUBDI(clear, ins_mod, srcb, srca, addr_mod, dst);
        default:
            return TT_OP_ELWMULDI(clear, ins_mod, srcb, srca, addr_mod, dst);
    }
}

} // namespace detail

namespace operation
{

/** @brief Encode a counter-addressed elementwise instruction (`ELWADD`, `ELWSUB`, or `ELWMUL`). */
template <Eltwise Descriptor>
[[nodiscard]] constexpr hal::Operation eltwise()
{
    detail::check_eltwise_options<Descriptor.operation, Descriptor.broadcast, Descriptor.dest_write>();
    detail::check_counter_operands<Descriptor>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a direct-indexed elementwise instruction (`ELWADDDI`, `ELWSUBDI`, or `ELWMULDI`). */
template <EltwiseDi Descriptor>
[[nodiscard]] constexpr hal::Operation eltwise_di()
{
    detail::check_eltwise_options<Descriptor.operation, Descriptor.broadcast, Descriptor.dest_write>();
    detail::check_di_operands<Descriptor>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

} // namespace operation

/** @brief Lower a counter-addressed @ref Eltwise descriptor into `hal::sequence<...>`. */
template <Eltwise Descriptor>
constexpr auto as_sequence(std::integral_constant<Eltwise, Descriptor>)
{
    return hal::Sequence<operation::eltwise<Descriptor>()> {};
}

/** @brief Lower a direct-indexed @ref EltwiseDi descriptor into `hal::sequence<...>`. */
template <EltwiseDi Descriptor>
constexpr auto as_sequence(std::integral_constant<EltwiseDi, Descriptor>)
{
    return hal::Sequence<operation::eltwise_di<Descriptor>()> {};
}

/** @brief Issue one counter-addressed elementwise instruction immediately (`ELWADD`, `ELWSUB`, or `ELWMUL`). */
template <Eltwise Descriptor>
inline __attribute__((always_inline)) void eltwise()
{
    hal::detail::run_immediate<operation::eltwise<Descriptor>()>();
}

/** @brief Issue one direct-indexed elementwise instruction immediately (`ELWADDDI`, `ELWSUBDI`, or `ELWMULDI`). */
template <EltwiseDi Descriptor>
inline __attribute__((always_inline)) void eltwise_di()
{
    hal::detail::run_immediate<operation::eltwise_di<Descriptor>()>();
}

} // namespace hal::fpu
