// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../cfg.h"
#include "../trisc.h"
#include "../utils/helpers.h"
#include "../utils/validate.h"
#include "types.h"

namespace hal::rwc
{

template <std::uint32_t SlotId>
class AddrModSlot;

/** @brief SrcA or SrcB modifier entry (`Step`, `AdvanceCr`, `Rewind`, or `Clear`; 7-bit increment `0..127`). */
class SrcMod
{
public:
    constexpr SrcMod() = default;

    constexpr __attribute__((always_inline)) SrcMod(const Step s) : incr_(s.value)
    {
        hal::detail::require(s.value <= ADDR_MOD_SRC_INCR_MAX, "AddrMod Src increment must fit in 7 bits (<= 127)");
    }

    constexpr __attribute__((always_inline)) SrcMod(const AdvanceCr s) : incr_(s.value), cr_(1u)
    {
        hal::detail::require(s.value <= ADDR_MOD_SRC_INCR_MAX, "AddrMod Src increment must fit in 7 bits (<= 127)");
    }

    constexpr __attribute__((always_inline)) SrcMod(Rewind) : cr_(1u)
    {
    }

    constexpr __attribute__((always_inline)) SrcMod(Clear) : clear_(1u)
    {
    }

private:
    std::uint32_t incr_  = 0u;
    std::uint32_t cr_    = 0u;
    std::uint32_t clear_ = 0u;

    template <std::uint32_t>
    friend class AddrModSlot;
};

/** @brief Dest modifier entry (`Step`, `StepBack`, `AdvanceCr`, `Rewind`, `Save`, or `Clear`; 10-bit increment `0..1023`). */
class DestMod
{
public:
    constexpr DestMod() = default;

    constexpr __attribute__((always_inline)) DestMod(const Step s) : incr_(s.value)
    {
        hal::detail::require(s.value <= ADDR_MOD_DEST_INCR_MAX, "AddrMod Dest increment must fit in 10 bits (<= 1023)");
    }

    constexpr __attribute__((always_inline)) DestMod(const StepBack s) : incr_((0u - s.amount) & ADDR_MOD_DEST_INCR_MAX)
    {
        hal::detail::require(s.amount <= ADDR_MOD_DEST_INCR_MAX, "AddrMod Dest step-back must fit in 10 bits (<= 1023)");
    }

    constexpr __attribute__((always_inline)) DestMod(const AdvanceCr s) : incr_(s.value), cr_(1u)
    {
        hal::detail::require(s.value <= ADDR_MOD_DEST_INCR_MAX, "AddrMod Dest increment must fit in 10 bits (<= 1023)");
    }

    constexpr __attribute__((always_inline)) DestMod(Rewind) : cr_(1u)
    {
    }

    constexpr __attribute__((always_inline)) DestMod(const Save s) : incr_(s.value), c_to_cr_(1u)
    {
        hal::detail::require(s.value <= ADDR_MOD_DEST_INCR_MAX, "AddrMod Dest increment must fit in 10 bits (<= 1023)");
    }

    constexpr __attribute__((always_inline)) DestMod(Clear) : clear_(1u)
    {
    }

private:
    std::uint32_t incr_    = 0u;
    std::uint32_t cr_      = 0u;
    std::uint32_t clear_   = 0u;
    std::uint32_t c_to_cr_ = 0u;

    template <std::uint32_t>
    friend class AddrModSlot;
};

/** @brief Fidelity phase modifier entry (`Step` or `Clear`; 2-bit increment `0..3`). */
class FidelityMod
{
public:
    constexpr FidelityMod() = default;

    constexpr __attribute__((always_inline)) FidelityMod(const Step s) : incr_(s.value)
    {
        hal::detail::require(s.value <= ADDR_MOD_FIDELITY_INCR_MAX, "AddrMod fidelity increment must fit in 2 bits (<= 3)");
    }

    constexpr __attribute__((always_inline)) FidelityMod(Clear) : clear_(1u)
    {
    }

private:
    std::uint32_t incr_  = 0u;
    std::uint32_t clear_ = 0u;

    template <std::uint32_t>
    friend class AddrModSlot;
};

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

    /** @brief Program this slot via @p A. */
    template <hal::cfg::Access A = hal::cfg::Access::MMIO>
    inline __attribute__((always_inline)) void write(const AddrMod& config) const
    {
        constexpr auto ab_entry  = hal::cfg::AddrModAb[hal::CurrentThread][SlotId];
        constexpr auto ab2_entry = hal::cfg::AddrModAb2[hal::CurrentThread][SlotId];
        constexpr auto dst_entry = hal::cfg::AddrModDst[hal::CurrentThread][SlotId];

        hal::cfg::write<A>(
            hal::cfg::set<ab_entry.SrcAIncr>(config.src_a.incr_ & 0x3fu),
            hal::cfg::set<ab_entry.SrcACR>(config.src_a.cr_),
            hal::cfg::set<ab_entry.SrcAClear>(config.src_a.clear_),
            hal::cfg::set<ab_entry.SrcBIncr>(config.src_b.incr_ & 0x3fu),
            hal::cfg::set<ab_entry.SrcBCR>(config.src_b.cr_),
            hal::cfg::set<ab_entry.SrcBClear>(config.src_b.clear_),
            hal::cfg::set<ab2_entry.SrcAIncr>((config.src_a.incr_ >> 6u) & 1u),
            hal::cfg::set<ab2_entry.SrcBIncr>((config.src_b.incr_ >> 6u) & 1u),
            hal::cfg::set<dst_entry.DestIncr>(config.dest.incr_),
            hal::cfg::set<dst_entry.DestCR>(config.dest.cr_),
            hal::cfg::set<dst_entry.DestClear>(config.dest.clear_),
            hal::cfg::set<dst_entry.DestCToCR>(config.dest.c_to_cr_),
            hal::cfg::set<dst_entry.FidelityIncr>(config.fidelity.incr_),
            hal::cfg::set<dst_entry.FidelityClear>(config.fidelity.clear_));
    }

    /** @brief Zero all fields of this slot. */
    template <hal::cfg::Access A = hal::cfg::Access::MMIO>
    inline __attribute__((always_inline)) void reset() const
    {
        write<A>({});
    }
};

/** @brief Address modifier slot handle `addr_mod<0..7>` on `hal::CurrentThread`. */
template <std::uint32_t SlotId>
inline constexpr AddrModSlot<SlotId> addr_mod {};

} // namespace hal::rwc
