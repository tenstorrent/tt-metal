// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// ADDR_MOD slot configuration shared by the math and pack kernels: the hal::cfg form of
// ckernel::addr_mod_t {...}.set(n) and addr_mod_pack_t {...}.set(n).

#pragma once

#include <cstddef>
#include <cstdint>

#include "hal/cfg.h"
#include "hal/utils/address_modifier.h"
#include "hal/utils/helpers.h"
#include "hal/utils/validate.h"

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

/// One field of an ADDR_MOD word and the value to place in it.
struct FieldValue
{
    const hal::cfg::Field& field;
    std::uint32_t value;
};

/**
 * @brief The thread-CFG word of section s that fields[0] starts, holding every value of fields.
 *        Fails constant evaluation on a value wider than its field or a field outside that word.
 */
template <std::size_t N>
constexpr std::uint32_t word_value(const hal::cfg::Sec s, const FieldValue (&fields)[N])
{
    std::uint32_t word = 0;
    for (const FieldValue& f : fields)
    {
        hal::detail::require(f.field.addr32(s) == fields[0].field.addr32(s), "ADDR_MOD field outside the word being written");
        hal::detail::require(f.value <= (f.field.mask(s) >> f.field.shamt(s)), "value exceeds field width");
        word |= f.value << f.field.shamt(s);
    }
    return word;
}

/// The SrcA|SrcB word of math slot s.
constexpr std::uint32_t src_word(const hal::cfg::Sec s, const Math& m)
{
    namespace cfg = hal::cfg;
    return word_value(
        s,
        {{cfg::AddrMod[cfg::SrcA].Incr, m.srca.incr},
         {cfg::AddrMod[cfg::SrcA].CR, m.srca.cr},
         {cfg::AddrMod[cfg::SrcA].Clear, m.srca.clr},
         {cfg::AddrMod[cfg::SrcB].Incr, m.srcb.incr},
         {cfg::AddrMod[cfg::SrcB].CR, m.srcb.cr},
         {cfg::AddrMod[cfg::SrcB].Clear, m.srcb.clr}});
}

/// The Dest|Fidelity word of math slot s.
constexpr std::uint32_t dest_word(const hal::cfg::Sec s, const Math& m)
{
    namespace cfg = hal::cfg;
    return word_value(
        s,
        {{cfg::AddrMod[cfg::Dest].Incr, m.dest.incr},
         {cfg::AddrMod[cfg::Dest].CR, m.dest.cr},
         {cfg::AddrMod[cfg::Dest].Clear, m.dest.clr},
         {cfg::AddrMod[cfg::Dest].CToCR, m.dest.c2cr},
         {cfg::AddrMod[cfg::Fidelity].Incr, m.fidelity.incr},
         {cfg::AddrMod[cfg::Fidelity].Clear, m.fidelity.clr}});
}

/// The word of packer slot s.
constexpr std::uint32_t pack_word(const hal::cfg::Sec s, const Pack& m)
{
    namespace cfg = hal::cfg;
    return word_value(
        s,
        {{cfg::AddrMod[cfg::Src][cfg::Y].Incr, m.y_src.incr},
         {cfg::AddrMod[cfg::Src][cfg::Y].CR, m.y_src.cr},
         {cfg::AddrMod[cfg::Src][cfg::Y].Clear, m.y_src.clr},
         {cfg::AddrMod[cfg::Dest][cfg::Y].Incr, m.y_dst.incr},
         {cfg::AddrMod[cfg::Dest][cfg::Y].CR, m.y_dst.cr},
         {cfg::AddrMod[cfg::Dest][cfg::Y].Clear, m.y_dst.clr},
         {cfg::AddrMod[cfg::Src][cfg::Z].Incr, m.z_src.incr},
         {cfg::AddrMod[cfg::Src][cfg::Z].Clear, m.z_src.clr},
         {cfg::AddrMod[cfg::Dest][cfg::Z].Incr, m.z_dst.incr},
         {cfg::AddrMod[cfg::Dest][cfg::Z].Clear, m.z_dst.clr}});
}
} // namespace detail

/**
 * @brief Program math ADDR_MOD slot Slot with M: one SETC16 per word (SrcA|SrcB, Dest|Fidelity, Bias), each fully
 *        specified, as addr_mod_t::set(). The bias counter is always zero.
 */
template <hal::AddressModifier Slot, Math M>
inline void set()
{
    namespace cfg                = hal::cfg;
    constexpr cfg::Sec S         = detail::section<Slot>;
    constexpr std::uint32_t src  = detail::src_word(S, M);
    constexpr std::uint32_t dest = detail::dest_word(S, M);
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AddrMod[cfg::SrcA].Incr>(hal::to_underlying(S), src);
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AddrMod[cfg::Dest].Incr>(hal::to_underlying(S), dest);
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AddrMod[cfg::Bias].Incr>(hal::to_underlying(S), 0);
}

/**
 * @brief Program math ADDR_MOD slot Slot with M, with or without the bias word. WriteBias true is set<Slot, M>(); false
 *        writes the SrcA|SrcB and Dest|Fidelity words only, so it is only valid while the slot's bias word holds 0.
 *        Blackhole's ApplyAddrMod does not read the ADDR_MOD_BIAS_SEC fields (the ISA documentation,
 *        TensixTile/TensixCoprocessor/RWCs.md, reads them on Wormhole only), so the word that is not written does not change
 *        any address. Math has no bias field and no Blackhole code sets a nonzero bias increment.
 */
template <hal::AddressModifier Slot, Math M, bool WriteBias>
inline void set_with_bias()
{
    if constexpr (WriteBias)
    {
        set<Slot, M>();
    }
    else
    {
        namespace cfg                = hal::cfg;
        constexpr cfg::Sec S         = detail::section<Slot>;
        constexpr std::uint32_t src  = detail::src_word(S, M);
        constexpr std::uint32_t dest = detail::dest_word(S, M);
        cfg::write<cfg::Access::TensixCfgUnit, cfg::AddrMod[cfg::SrcA].Incr>(hal::to_underlying(S), src);
        cfg::write<cfg::Access::TensixCfgUnit, cfg::AddrMod[cfg::Dest].Incr>(hal::to_underlying(S), dest);
    }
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
 * @brief Program only the SrcA|SrcB word of math slot Slot with M, one immediate SETC16; the slot's other words keep their value.
 */
template <hal::AddressModifier Slot, Math M>
inline void set_src()
{
    namespace cfg               = hal::cfg;
    constexpr cfg::Sec S        = detail::section<Slot>;
    constexpr std::uint32_t src = detail::src_word(S, M);
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AddrMod[cfg::SrcA].Incr>(hal::to_underlying(S), src);
}

/**
 * @brief Program only the Dest|Fidelity word of math slot Slot with M, one immediate SETC16; the slot's other words keep their value.
 */
template <hal::AddressModifier Slot, Math M>
inline void set_dest()
{
    namespace cfg                = hal::cfg;
    constexpr cfg::Sec S         = detail::section<Slot>;
    constexpr std::uint32_t dest = detail::dest_word(S, M);
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AddrMod[cfg::Dest].Incr>(hal::to_underlying(S), dest);
}

/**
 * @brief As set_dest<Slot, M>(), with a runtime Dest increment, which replaces M.dest.incr.
 * @param dest_incr: Dest increment in its 10-bit two's-complement encoding.
 */
template <hal::AddressModifier Slot, Math M>
inline void set_dest(const std::uint32_t dest_incr)
{
    namespace cfg        = hal::cfg;
    constexpr cfg::Sec S = detail::section<Slot>;
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::AddrMod[cfg::Dest].Incr, S>(dest_incr),
        cfg::set<cfg::AddrMod[cfg::Dest].CR, S, M.dest.cr>(),
        cfg::set<cfg::AddrMod[cfg::Dest].Clear, S, M.dest.clr>(),
        cfg::set<cfg::AddrMod[cfg::Dest].CToCR, S, M.dest.c2cr>(),
        cfg::set<cfg::AddrMod[cfg::Fidelity].Incr, S, M.fidelity.incr>(),
        cfg::set<cfg::AddrMod[cfg::Fidelity].Clear, S, M.fidelity.clr>());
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
    constexpr cfg::Sec S         = detail::section<Slot>;
    constexpr std::uint32_t word = detail::pack_word(S, M);
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AddrMod[cfg::Src][cfg::Y].Incr>(hal::to_underlying(S), word);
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
