// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// offsets source: tt_metal/tt-llk/tt_llk_quasar/common/inc/cfg_defines.h
#pragma once

#include <cstdint>

#include "../utils/validate.h"
#include "detail/for_each.h"
#include "field.h"

namespace hal::cfg
{

// ============================================================
// GLOBAL (words 80..375, unshadowed live registers)
// ============================================================

namespace detail
{
inline constexpr std::uint32_t BufferDescriptorCount = 32u;
inline constexpr std::uint32_t WatchpointCount       = 4u;
inline constexpr std::uint32_t AddrModsPerThread     = 8u;
} // namespace detail

/** @brief Master PRNG seed register (word 80). @note Writing this word triggers hardware PRNG seeding. */
class PrngSeed
{
public:
    static constexpr Field SeedVal {80, 0, 32};
};

class PrngSeedOverrideCtrl
{
public:
    static constexpr Field Raw {82, 0, 32};
    static constexpr Field PrngId {82, 0, 16};
    static constexpr Field OverrideEnable {82, 16, 1};
};

class PrngSeedOverrideData
{
public:
    static constexpr Field SeedOverride {83, 0, 32};
};

/**
 * @brief 16 integer descale value words (INT_DESCALE_VALUES_SEC0..15 -> words 84..99).
 *
 * @note The packer must be idle when reprogramming IntDescaleValues.
 */
inline constexpr detail::IndexedFieldTable<84u, 0u, 32u, 16u> IntDescaleValues {};

/** @brief 4 per-TRISC scratch words (SCRATCH_SEC0..3 -> words 100..103). */
inline constexpr detail::ThreadFieldTable<100u, 0u, 32u> Scratch {};

class DestAccessCfg
{
public:
    static constexpr Field ZeroaccAbsoluteTileMode {104, 0, 1};
};

class SrcAccessCfg
{
public:
    static constexpr Field Raw {105, 0, 32};
    static constexpr Field MathViewSrcaAsOneBank {105, 0, 1};
    static constexpr Field MathViewSrcbAsOneBank {105, 1, 1};
    static constexpr Field DisableContigSrcaDvalidPhase {105, 2, 1};
    static constexpr Field DisableContigSrcbDvalidPhase {105, 3, 1};
};

/**
 * @brief Format control register (word 106).
 *
 * @note ResetPacker0ExpStats (bit 2) and ResetPacker1ExpStats (bit 3) pulse whenever their
 *       bit-enables are asserted by a write. Use Access::TensixCfgUnit (RMWCIB) to update
 *       other fields in this word without pulsing the exponent-stats reset bits.
 */
class FmtCtrl
{
public:
    static constexpr Field Raw {106, 0, 32};
    static constexpr Field MxintNegzeroEqNeginf {106, 0, 1};
    static constexpr Field Fp8OvfEn {106, 1, 1};
    static constexpr Field ResetPacker0ExpStats {106, 2, 1};
    static constexpr Field ResetPacker1ExpStats {106, 3, 1};
    static constexpr Field MxBlockExpRndToInf {106, 4, 1};
};

/** @brief One 128-bit (4-word) entry of BUFFER_DESCRIPTOR_TABLE_REG0..31 (words 108..235). */
struct BufferDescriptorEntry
{
    Field Raw;
    Field L1BaseAddr;
    Field TileFormat;
    Field L1LimitAddr;
    Field TileXDim;
    Field TileYDim;
    Field TileZDim;
};

namespace detail
{
constexpr BufferDescriptorEntry make_buffer_descriptor(const std::uint32_t reg)
{
    const std::uint32_t base = 108u + reg * 4u;
    return {
        {base, 0, 128},
        {base + 0u, 0, 20},
        {base + 0u, 20, 8},
        {base + 1u, 0, 20},
        {base + 1u, 20, 8},
        {base + 2u, 0, 8},
        {base + 2u, 8, 8},
    };
}
} // namespace detail

class BufferDescriptorTableView
{
public:
    constexpr BufferDescriptorEntry operator[](const std::uint32_t index) const
    {
        hal::detail::require(index < detail::BufferDescriptorCount, "BufferDescriptorTable index must be in [0, 31]");
        return detail::make_buffer_descriptor(index);
    }

    template <typename Function>
    constexpr void forEach(Function&& function) const
    {
        detail::for_each_index<detail::BufferDescriptorCount>(static_cast<Function&&>(function));
    }
};

inline constexpr BufferDescriptorTableView BufferDescriptorTable {};

class UnpackToDestDvalidCtrl
{
public:
    static constexpr Field Raw {236, 0, 32};
    static constexpr Field WaitMask {236, 0, 4};
    static constexpr Field WaitPolarity {236, 4, 4};
    static constexpr Field ToggleMask {236, 8, 4};
    static constexpr Field DisableAutoBankIdToggle {236, 12, 1};
};

class MathDestDvalidCtrl
{
public:
    static constexpr Field Raw {237, 0, 32};
    static constexpr Field WaitMask {237, 0, 4};
    static constexpr Field WaitPolarity {237, 4, 4};
    static constexpr Field ToggleMask {237, 8, 4};
    static constexpr Field DisableAutoBankIdToggle {237, 12, 1};
};

class SfpuDestDvalidCtrl
{
public:
    static constexpr Field Raw {238, 0, 32};
    static constexpr Field WaitMask {238, 0, 4};
    static constexpr Field WaitPolarity {238, 4, 4};
    static constexpr Field ToggleMask {238, 8, 4};
    static constexpr Field DisableAutoBankIdToggle {238, 12, 1};
};

class PackDestDvalidCtrl
{
public:
    static constexpr Field Raw {239, 0, 32};
    static constexpr Field WaitMask {239, 0, 4};
    static constexpr Field WaitPolarity {239, 4, 4};
    static constexpr Field ToggleMask {239, 8, 4};
    static constexpr Field DisableAutoBankIdToggle {239, 12, 1};
};

/** @brief One CFG watchpoint register (bits 30:22 are read-only reserved and omitted). */
struct CfgWatchpointEntry
{
    Field Raw;
    Field LoAddr;
    Field HiAddr;
    Field Enable;
};

namespace detail
{
constexpr CfgWatchpointEntry make_watchpoint(const std::uint32_t index)
{
    const std::uint32_t base = 240u + index;
    return {
        {base, 0, 32},
        {base, 0, 11},
        {base, 11, 11},
        {base, 31, 1},
    };
}
} // namespace detail

class CfgWatchpointsTable
{
public:
    constexpr CfgWatchpointEntry operator[](const std::uint32_t index) const
    {
        hal::detail::require(index < detail::WatchpointCount, "CfgWatchpoints index must be in [0, 3]");
        return detail::make_watchpoint(index);
    }

    template <typename Function>
    constexpr void forEach(Function&& function) const
    {
        detail::for_each_index<detail::WatchpointCount>(static_cast<Function&&>(function));
    }
};

inline constexpr CfgWatchpointsTable CfgWatchpoints {};

// ============================================================
// Per-TRISC global registers (words 244..375; 4 entries: Unpack, Math, Pack, Sfpu)
// ============================================================

inline constexpr detail::ThreadFieldTable<244u, 0u, 1u> DisableImpliedSrcaFmt {};
inline constexpr detail::ThreadFieldTable<248u, 0u, 1u> DisableImpliedSrcbFmt {};

struct SfpuDestFmtEntry
{
    Field Raw;
    Field Enable;
    Field Base;
};

namespace detail
{
constexpr SfpuDestFmtEntry make_sfpu_dest_fmt(const std::uint32_t thread)
{
    const std::uint32_t w = 252u + thread;
    return {{w, 0, 32}, {w, 0, 1}, {w, 1, 4}};
}
} // namespace detail

inline constexpr detail::ThreadEntryTable<SfpuDestFmtEntry, detail::make_sfpu_dest_fmt> SfpuDestFmt {};

// Words >= 256: RMWCIB and CFGSHIFTMASK select bit-8-aliased opcodes internally.

struct ClrDvalidEntry
{
    Field Raw;
    Field SrcA_Disable;
    Field SrcB_Disable;
};

struct FidelityBaseEntry
{
    Field Raw;
    Field Phase;
};

namespace detail
{
constexpr ClrDvalidEntry make_clr_dvalid(const std::uint32_t thread)
{
    const std::uint32_t w = 256u + thread;
    return {{w, 0, 32}, {w, 0, 1}, {w, 1, 1}};
}

constexpr FidelityBaseEntry make_fidelity_base(const std::uint32_t thread)
{
    const std::uint32_t w = 260u + thread;
    return {{w, 0, 32}, {w, 0, 2}};
}
} // namespace detail

inline constexpr detail::ThreadEntryTable<ClrDvalidEntry, detail::make_clr_dvalid> ClrDvalid {};
inline constexpr detail::ThreadEntryTable<FidelityBaseEntry, detail::make_fidelity_base> FidelityBase {};

// 2D Address Modifiers: 4 TRISCs x 8 addr mods (word = base + 8 * thread + mod).

struct AddrModAbEntry
{
    Field Raw;
    Field SrcAIncr;
    Field SrcACR;
    Field SrcAClear;
    Field SrcBIncr;
    Field SrcBCR;
    Field SrcBClear;
};

struct AddrModAb2Entry
{
    Field Raw;
    Field SrcAIncr;
    Field SrcBIncr;
};

struct AddrModDstEntry
{
    Field Raw;
    Field DestIncr;
    Field DestCR;
    Field DestClear;
    Field DestCToCR;
    Field FidelityIncr;
    Field FidelityClear;
};

namespace detail
{
constexpr AddrModAbEntry make_addr_mod_ab(const std::uint32_t thread, const std::uint32_t mod)
{
    const std::uint32_t base = 264u + thread * AddrModsPerThread + mod;
    return {
        {base, 0, 32},
        {base, 0, 6},
        {base, 6, 1},
        {base, 7, 1},
        {base, 8, 6},
        {base, 14, 1},
        {base, 15, 1},
    };
}

constexpr AddrModAb2Entry make_addr_mod_ab2(const std::uint32_t thread, const std::uint32_t mod)
{
    const std::uint32_t base = 296u + thread * AddrModsPerThread + mod;
    return {
        {base, 0, 32},
        {base, 0, 1},
        {base, 1, 1},
    };
}

constexpr AddrModDstEntry make_addr_mod_dst(const std::uint32_t thread, const std::uint32_t mod)
{
    const std::uint32_t base = 328u + thread * AddrModsPerThread + mod;
    return {
        {base, 0, 32},
        {base, 0, 10},
        {base, 10, 1},
        {base, 11, 1},
        {base, 12, 1},
        {base, 13, 2},
        {base, 15, 1},
    };
}
} // namespace detail

template <typename Entry, Entry (*Factory)(std::uint32_t, std::uint32_t)>
class AddrModThreadRow
{
public:
    std::uint32_t thread;

    constexpr Entry operator[](const std::uint32_t mod) const
    {
        hal::detail::require(thread < TriscThreadCount && mod < detail::AddrModsPerThread, "AddrMod index out of range");
        return Factory(thread, mod);
    }

    template <typename Function>
    constexpr void forEach(Function&& function) const
    {
        detail::for_each_index<detail::AddrModsPerThread>(static_cast<Function&&>(function));
    }
};

template <typename Entry, Entry (*Factory)(std::uint32_t, std::uint32_t)>
class AddrModTable
{
public:
    using Row = AddrModThreadRow<Entry, Factory>;

    constexpr Row operator[](const std::uint32_t thread) const
    {
        hal::detail::require(thread < TriscThreadCount, "AddrMod thread index must be in [0, 3]");
        return Row {thread};
    }

    constexpr Row operator[](const Thread thread) const
    {
        return (*this)[hal::to_underlying(thread)];
    }

    template <typename Function>
    constexpr void forEach(Function&& function) const
    {
        detail::for_each_index<TriscThreadCount>(static_cast<Function&&>(function));
    }
};

inline constexpr AddrModTable<AddrModAbEntry, detail::make_addr_mod_ab> AddrModAb {};
inline constexpr AddrModTable<AddrModAb2Entry, detail::make_addr_mod_ab2> AddrModAb2 {};
inline constexpr AddrModTable<AddrModDstEntry, detail::make_addr_mod_dst> AddrModDst {};

struct SfpuStackEntry
{
    Field Raw;
    Field Incr;
};

struct PerfCntCmdEntry
{
    Field Raw;
    Field Cmd0Start;
    Field Cmd0Stop;
    Field Cmd1Start;
    Field Cmd1Stop;
    Field Cmd2Start;
    Field Cmd2Stop;
    Field Cmd3Start;
    Field Cmd3Stop;
};

namespace detail
{
constexpr SfpuStackEntry make_sfpu_stack(const std::uint32_t thread)
{
    const std::uint32_t w = 360u + thread;
    return {{w, 0, 32}, {w, 0, 10}};
}

constexpr PerfCntCmdEntry make_perf_cnt_cmd(const std::uint32_t thread)
{
    const std::uint32_t w = 364u + thread;
    return {
        {w, 0, 32},
        {w, 0, 1},
        {w, 1, 1},
        {w, 2, 1},
        {w, 3, 1},
        {w, 4, 1},
        {w, 5, 1},
        {w, 6, 1},
        {w, 7, 1},
    };
}
} // namespace detail

inline constexpr detail::ThreadEntryTable<SfpuStackEntry, detail::make_sfpu_stack> SfpuStack {};
inline constexpr detail::ThreadEntryTable<PerfCntCmdEntry, detail::make_perf_cnt_cmd> PerfCntCmd {};
inline constexpr detail::ThreadFieldTable<368u, 0u, 1u> EnableAccStats {};
inline constexpr detail::ThreadFieldTable<372u, 0u, 1u> Fp16aForce {};

} // namespace hal::cfg
