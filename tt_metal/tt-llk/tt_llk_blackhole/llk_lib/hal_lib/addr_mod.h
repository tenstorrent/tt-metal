// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// ADDR_MOD slot configuration shared by the math and pack kernels: the hal::cfg form of
// ckernel::addr_mod_t {...}.set(n) and addr_mod_pack_t {...}.set(n).

#pragma once

#include <cstdint>

#include "hal/cfg.h"
#include "hal/utils/address_modifier.h"

namespace hal_lib::addr_mod
{

/// One SrcA or SrcB counter of a math ADDR_MOD slot.
struct Source
{
    std::uint32_t incr = 0;
    std::uint32_t clr  = 0;
    std::uint32_t cr   = 0;
};

/// The Dest counter of a math ADDR_MOD slot; incr is the 10-bit two's-complement encoding, as addr_mod_dest_t::val().
struct Dest
{
    std::uint32_t incr = 0;
    std::uint32_t clr  = 0;
    std::uint32_t cr   = 0;
    std::uint32_t c2cr = 0;
};

/// The fidelity-phase counter of a math ADDR_MOD slot.
struct Fidelity
{
    std::uint32_t incr = 0;
    std::uint32_t clr  = 0;
};

/// One math ADDR_MOD slot, as ckernel::addr_mod_t; fields left out are zero, and the bias counter is always zero.
struct Math
{
    Source srca;
    Source srcb;
    Dest dest;
    Fidelity fidelity;
};

/// The Y counter of a packer ADDR_MOD slot.
struct PackY
{
    std::uint32_t incr = 0;
    std::uint32_t clr  = 0;
    std::uint32_t cr   = 0;
};

/// The Z counter of a packer ADDR_MOD slot; Z has no CR.
struct PackZ
{
    std::uint32_t incr = 0;
    std::uint32_t clr  = 0;
};

/// One packer ADDR_MOD slot, as ckernel::addr_mod_pack_t; fields left out are zero.
struct Pack
{
    PackY y_src;
    PackY y_dst;
    PackZ z_src;
    PackZ z_dst;
};

namespace detail
{
template <hal::AddressModifier Slot>
inline constexpr hal::cfg::Sec section = static_cast<hal::cfg::Sec>(static_cast<std::uint32_t>(Slot));
} // namespace detail

/**
 * @brief Program math ADDR_MOD slot Slot with M: one SETC16 per word (SrcA|SrcB, Dest|Fidelity, Bias), each fully
 *        specified, as addr_mod_t::set().
 */
template <hal::AddressModifier Slot, Math M>
inline void set()
{
    namespace cfg        = hal::cfg;
    constexpr cfg::Sec S = detail::section<Slot>;
    cfg::write<cfg::Access::TensixCfgUnit>(
        // SrcA
        cfg::set<cfg::AddrMod[cfg::SrcA].Incr, S, M.srca.incr>(),
        cfg::set<cfg::AddrMod[cfg::SrcA].CR, S, M.srca.cr>(),
        cfg::set<cfg::AddrMod[cfg::SrcA].Clear, S, M.srca.clr>(),
        // SrcB
        cfg::set<cfg::AddrMod[cfg::SrcB].Incr, S, M.srcb.incr>(),
        cfg::set<cfg::AddrMod[cfg::SrcB].CR, S, M.srcb.cr>(),
        cfg::set<cfg::AddrMod[cfg::SrcB].Clear, S, M.srcb.clr>(),
        // Dest
        cfg::set<cfg::AddrMod[cfg::Dest].Incr, S, M.dest.incr>(),
        cfg::set<cfg::AddrMod[cfg::Dest].CR, S, M.dest.cr>(),
        cfg::set<cfg::AddrMod[cfg::Dest].Clear, S, M.dest.clr>(),
        cfg::set<cfg::AddrMod[cfg::Dest].CToCR, S, M.dest.c2cr>(),
        // Fidelity
        cfg::set<cfg::AddrMod[cfg::Fidelity].Incr, S, M.fidelity.incr>(),
        cfg::set<cfg::AddrMod[cfg::Fidelity].Clear, S, M.fidelity.clr>(),
        // Bias: unused, always zero
        cfg::set<cfg::AddrMod[cfg::Bias].Incr, S, 0>(),
        cfg::set<cfg::AddrMod[cfg::Bias].Clear, S, 0>());
}

/**
 * @brief Program math ADDR_MOD slot Slot with M and a runtime Dest increment, which replaces M.dest.incr: the
 *        Dest|Fidelity word is written at runtime, the other two stay immediate.
 * @param dest_incr: Dest increment in its 10-bit two's-complement encoding.
 */
template <hal::AddressModifier Slot, Math M>
inline void set(const std::uint32_t dest_incr)
{
    namespace cfg        = hal::cfg;
    constexpr cfg::Sec S = detail::section<Slot>;
    cfg::write<cfg::Access::TensixCfgUnit>(
        // SrcA
        cfg::set<cfg::AddrMod[cfg::SrcA].Incr, S, M.srca.incr>(),
        cfg::set<cfg::AddrMod[cfg::SrcA].CR, S, M.srca.cr>(),
        cfg::set<cfg::AddrMod[cfg::SrcA].Clear, S, M.srca.clr>(),
        // SrcB
        cfg::set<cfg::AddrMod[cfg::SrcB].Incr, S, M.srcb.incr>(),
        cfg::set<cfg::AddrMod[cfg::SrcB].CR, S, M.srcb.cr>(),
        cfg::set<cfg::AddrMod[cfg::SrcB].Clear, S, M.srcb.clr>(),
        // Dest
        cfg::set<cfg::AddrMod[cfg::Dest].Incr, S>(dest_incr),
        cfg::set<cfg::AddrMod[cfg::Dest].CR, S, M.dest.cr>(),
        cfg::set<cfg::AddrMod[cfg::Dest].Clear, S, M.dest.clr>(),
        cfg::set<cfg::AddrMod[cfg::Dest].CToCR, S, M.dest.c2cr>(),
        // Fidelity
        cfg::set<cfg::AddrMod[cfg::Fidelity].Incr, S, M.fidelity.incr>(),
        cfg::set<cfg::AddrMod[cfg::Fidelity].Clear, S, M.fidelity.clr>(),
        // Bias: unused, always zero
        cfg::set<cfg::AddrMod[cfg::Bias].Incr, S, 0>(),
        cfg::set<cfg::AddrMod[cfg::Bias].Clear, S, 0>());
}

/**
 * @brief Program packer ADDR_MOD slot Slot with M: one immediate SETC16 of the whole 16-bit word, as
 *        addr_mod_pack_t::set().
 */
template <hal::AddressModifier Slot, Pack M>
inline void set()
{
    namespace cfg = hal::cfg;
    static_assert(static_cast<std::uint32_t>(Slot) < 4, "the packer has four ADDR_MOD slots");
    constexpr cfg::Sec S = detail::section<Slot>;
    cfg::write<cfg::Access::TensixCfgUnit>(
        // Y src
        cfg::set<cfg::AddrMod[cfg::Src][cfg::Y].Incr, S, M.y_src.incr>(),
        cfg::set<cfg::AddrMod[cfg::Src][cfg::Y].CR, S, M.y_src.cr>(),
        cfg::set<cfg::AddrMod[cfg::Src][cfg::Y].Clear, S, M.y_src.clr>(),
        // Y dst
        cfg::set<cfg::AddrMod[cfg::Dest][cfg::Y].Incr, S, M.y_dst.incr>(),
        cfg::set<cfg::AddrMod[cfg::Dest][cfg::Y].CR, S, M.y_dst.cr>(),
        cfg::set<cfg::AddrMod[cfg::Dest][cfg::Y].Clear, S, M.y_dst.clr>(),
        // Z src
        cfg::set<cfg::AddrMod[cfg::Src][cfg::Z].Incr, S, M.z_src.incr>(),
        cfg::set<cfg::AddrMod[cfg::Src][cfg::Z].Clear, S, M.z_src.clr>(),
        // Z dst
        cfg::set<cfg::AddrMod[cfg::Dest][cfg::Z].Incr, S, M.z_dst.incr>(),
        cfg::set<cfg::AddrMod[cfg::Dest][cfg::Z].Clear, S, M.z_dst.clr>());
}

/// ADDR_MOD_7 invariant: zero advance, so it behaves like a NOP. hw_configure sets it on the math and pack threads.
inline constexpr Math InvariantAddrMod7 {};
/// ADDR_MOD_6 invariant: Dest += 2, so it behaves like dst_reg++. hw_configure sets it on the math and pack threads.
inline constexpr Math InvariantAddrMod6 {.dest = {.incr = 2}};

/// Restore the ADDR_MOD_7 invariant after an op that reprogrammed the slot.
inline void restore_addr_mod7()
{
    set<hal::AddressModifier::AddrMod7, InvariantAddrMod7>();
}

/// Restore the ADDR_MOD_6 invariant after an op that reprogrammed the slot.
inline void restore_addr_mod6()
{
    set<hal::AddressModifier::AddrMod6, InvariantAddrMod6>();
}

/// Establish the ADDR_MOD_6/7 invariants this thread's SFPU ops assume.
inline void set_invariants()
{
    restore_addr_mod7();
    restore_addr_mod6();
}

} // namespace hal_lib::addr_mod
