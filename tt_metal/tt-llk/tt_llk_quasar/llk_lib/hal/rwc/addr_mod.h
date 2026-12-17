// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../cfg.h"
#include "../trisc.h"
#include "types.h"

namespace hal::rwc
{

namespace detail
{

// Store the requested transition, not the register bits. In particular, preserve the
// full StepBack amount until validation, before reducing it modulo 1024.
enum class ModOp : std::uint8_t
{
    Step,
    AdvanceCr,
    Clear,
    Save,
    StepBack,
};

} // namespace detail

/** @brief SrcA or SrcB modifier entry (`Step`, `AdvanceCr`, `Rewind`, or `Clear`; 7-bit increment `0..127`). */
struct SrcMod
{
    detail::ModOp op    = detail::ModOp::Step;
    std::uint32_t value = 0u;

    constexpr SrcMod() = default;

    constexpr SrcMod(const Step s) : value(s.value)
    {
    }

    constexpr SrcMod(const AdvanceCr s) : op(detail::ModOp::AdvanceCr), value(s.value)
    {
    }

    constexpr SrcMod(Rewind) : SrcMod(AdvanceCr {})
    {
    }

    constexpr SrcMod(Clear) : op(detail::ModOp::Clear)
    {
    }
};

/** @brief Dest modifier entry (`Step`, `StepBack`, `AdvanceCr`, `Rewind`, `Save`, or `Clear`; 10-bit increment `0..1023`). */
struct DestMod
{
    detail::ModOp op    = detail::ModOp::Step;
    std::uint32_t value = 0u;

    constexpr DestMod() = default;

    constexpr DestMod(const Step s) : value(s.value)
    {
    }

    constexpr DestMod(const StepBack s) : op(detail::ModOp::StepBack), value(s.amount)
    {
    }

    constexpr DestMod(const AdvanceCr s) : op(detail::ModOp::AdvanceCr), value(s.value)
    {
    }

    constexpr DestMod(Rewind) : DestMod(AdvanceCr {})
    {
    }

    constexpr DestMod(const Save s) : op(detail::ModOp::Save), value(s.value)
    {
    }

    constexpr DestMod(Clear) : op(detail::ModOp::Clear)
    {
    }
};

/** @brief Fidelity phase modifier entry (`Step` or `Clear`; 2-bit increment `0..3`). */
struct FidelityMod
{
    detail::ModOp op    = detail::ModOp::Step;
    std::uint32_t value = 0u;

    constexpr FidelityMod() = default;

    constexpr FidelityMod(const Step s) : value(s.value)
    {
    }

    constexpr FidelityMod(Clear) : op(detail::ModOp::Clear)
    {
    }
};

namespace detail
{

constexpr bool is_valid(const SrcMod mod)
{
    return mod.op == ModOp::Clear ? mod.value == 0u : (mod.op == ModOp::Step || mod.op == ModOp::AdvanceCr) && mod.value <= ADDR_MOD_SRC_INCR_MAX;
}

constexpr bool is_valid(const DestMod mod)
{
    return mod.op == ModOp::Clear ? mod.value == 0u
                                  : (mod.op == ModOp::Step || mod.op == ModOp::AdvanceCr || mod.op == ModOp::Save || mod.op == ModOp::StepBack) &&
                                        mod.value <= ADDR_MOD_DEST_INCR_MAX;
}

constexpr bool is_valid(const FidelityMod mod)
{
    return mod.op == ModOp::Clear ? mod.value == 0u : mod.op == ModOp::Step && mod.value <= ADDR_MOD_FIDELITY_INCR_MAX;
}

} // namespace detail

/** @brief Complete configuration for one math address modifier slot (`addr_mod<0..7>`). */
struct AddrMod
{
    SrcMod src_a         = {};
    SrcMod src_b         = {};
    DestMod dest         = {};
    FidelityMod fidelity = {};
};

/**
 * @brief Zero-size handle to one math address modifier slot (`0..7`) on `hal::CurrentThread`.
 *
 * Always writes `AddrModAb`, `AddrModAb2`, and `AddrModDst` so bit 6 of 7-bit `SrcA`/`SrcB`
 * increments is never left stale from an earlier kernel.
 */
template <std::uint32_t SlotId>
class AddrModSlot
{
    static_assert(SlotId < SLOT_COUNT, "AddrMod index must be in [0, 7]");

public:
    /** @brief Return the underlying @ref AddrModId of this slot. */
    static constexpr AddrModId id()
    {
        return static_cast<AddrModId>(SlotId);
    }

    /** @brief Implicitly convert this slot handle to its @ref AddrModId for math/register ops. */
    constexpr operator AddrModId() const noexcept
    {
        return id();
    }

    /** @brief Program this slot via @p A, e.g. `addr_mod<0>.write<AddrMod {.dest = Step(8)}>()`. */
    template <AddrMod Config, hal::cfg::Access A = hal::cfg::Access::MMIO>
    inline __attribute__((always_inline)) void write() const
    {
        using detail::ModOp;
        static_assert(detail::is_valid(Config.src_a), "AddrMod src_a operation or increment is invalid (<= 127)");
        static_assert(detail::is_valid(Config.src_b), "AddrMod src_b operation or increment is invalid (<= 127)");
        static_assert(detail::is_valid(Config.dest), "AddrMod dest operation or increment is invalid (<= 1023)");
        static_assert(detail::is_valid(Config.fidelity), "AddrMod fidelity operation or increment is invalid (<= 3)");

        constexpr auto dest_incr = Config.dest.op == ModOp::StepBack ? (0u - Config.dest.value) & ADDR_MOD_DEST_INCR_MAX : Config.dest.value;
        constexpr auto ab_entry  = hal::cfg::AddrModAb[hal::CurrentThread][SlotId];
        constexpr auto ab2_entry = hal::cfg::AddrModAb2[hal::CurrentThread][SlotId];
        constexpr auto dst_entry = hal::cfg::AddrModDst[hal::CurrentThread][SlotId];

        hal::cfg::write<A>(
            hal::cfg::set<ab_entry.SrcAIncr, Config.src_a.value & 0x3fu>(),
            hal::cfg::set<ab_entry.SrcACR, Config.src_a.op == ModOp::AdvanceCr>(),
            hal::cfg::set<ab_entry.SrcAClear, Config.src_a.op == ModOp::Clear>(),
            hal::cfg::set<ab_entry.SrcBIncr, Config.src_b.value & 0x3fu>(),
            hal::cfg::set<ab_entry.SrcBCR, Config.src_b.op == ModOp::AdvanceCr>(),
            hal::cfg::set<ab_entry.SrcBClear, Config.src_b.op == ModOp::Clear>(),
            hal::cfg::set<ab2_entry.SrcAIncr, (Config.src_a.value >> 6u)>(),
            hal::cfg::set<ab2_entry.SrcBIncr, (Config.src_b.value >> 6u)>(),
            hal::cfg::set<dst_entry.DestIncr, dest_incr>(),
            hal::cfg::set<dst_entry.DestCR, Config.dest.op == ModOp::AdvanceCr>(),
            hal::cfg::set<dst_entry.DestClear, Config.dest.op == ModOp::Clear>(),
            hal::cfg::set<dst_entry.DestCToCR, Config.dest.op == ModOp::Save>(),
            hal::cfg::set<dst_entry.FidelityIncr, Config.fidelity.value>(),
            hal::cfg::set<dst_entry.FidelityClear, Config.fidelity.op == ModOp::Clear>());
    }

    /** @brief Zero all fields of this slot. */
    template <hal::cfg::Access A = hal::cfg::Access::MMIO>
    inline __attribute__((always_inline)) void reset() const
    {
        write<AddrMod {}, A>();
    }
};

/** @brief Address modifier slot handle `addr_mod<0..7>` on `hal::CurrentThread`. */
template <std::uint32_t SlotId>
inline constexpr AddrModSlot<SlotId> addr_mod {};

} // namespace hal::rwc
