// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_ops.h"
#include "t6_debug_map.h"
#include "tensix.h"
#include "trisc.h"
#include "utils/helpers.h"
#include "utils/memory_ordering.h"
#include "utils/operation.h"
#include "utils/validate.h"

namespace hal::sync
{

/**
 * @brief Select which RISC MMIO <-> Tensix resource classes TTSync tracks for the calling TRISC.
 *
 * Values are active-high disable masks for TENSIX_TRISC_SYNC[TRISC_ID] (bit 4 always cleared).
 * @note GPR-only tracking is omitted because a stalled GPR access can strand untracked shadow CFG writes.
 */
enum class Track : std::uint8_t
{
    All  = 0x00u,
    Cfg  = T6_DEBUG_REGS__TENSIX_TRISC_SYNC__DISABLETRACKGPR_bm,
    None = T6_DEBUG_REGS__TENSIX_TRISC_SYNC__DISABLETRACKGLOBALCFG_bm | T6_DEBUG_REGS__TENSIX_TRISC_SYNC__DISABLETRACKGPR_bm
};

/**
 * @brief Quasar TTSync instruction classes for RESOURCEDECL (0..14).
 *
 * MOP- and REPLAY-expanded ops inherit the parent Mop / Replay declaration; Default covers
 * unclassified instructions including barrier ops (STALLWAIT, SEMWAIT, WAIT_TILES, WAIT_FREE).
 */
enum class InstructionClass : std::uint8_t
{
    Default  = 0,
    Atomics  = 1,
    Cfg      = 2,
    Gpr      = 3,
    LdStInd  = 4,
    LoadReg  = 5,
    Mop      = 6,
    Pack     = 7,
    RdCfg    = 8,
    Replay   = 9,
    RvWrCfg  = 10,
    Shadow   = 11,
    StoreReg = 12,
    Unpack   = 13,
    WrCfg    = 14
};

/** @brief 4-bit TTSync resource bitmask declared by RESOURCEDECL. */
enum class Resource : std::uint8_t
{
    None     = 0,
    CfgRead  = 1u << 0,
    CfgWrite = 1u << 1,
    GprRead  = 1u << 2,
    GprWrite = 1u << 3,
    Cfg      = CfgRead | CfgWrite,
    Gpr      = GprRead | GprWrite,
    All      = 0xfu
};

inline constexpr Resource operator|(const Resource lhs, const Resource rhs)
{
    return static_cast<Resource>(hal::to_underlying(lhs) | hal::to_underlying(rhs));
}

inline constexpr Resource operator&(const Resource lhs, const Resource rhs)
{
    return static_cast<Resource>(hal::to_underlying(lhs) & hal::to_underlying(rhs));
}

/**
 * @brief Bitmask of Tensix execution units reported by CSR tensix_busy_status (0xBC1).
 *
 * With TENSIX_CSR_CONFIG.RawBusyStatus == 0 (hardware reset default), bits [0..10] report the
 * issuing TRISC's pending issue-queue + executing units and bits [11..21] report the OR-reduction
 * across all four TRISCs in the NEO core.
 */
enum class BusyUnit : std::uint32_t
{
    None         = 0u,
    Replay       = 1u << 0,
    Mop          = 1u << 1,
    Scalar       = 1u << 2,
    Xmov         = 1u << 3,
    Unpack       = 1u << 4,
    Pack         = 1u << 5,
    Cfg          = 1u << 6,
    Sync         = 1u << 7,
    Tdma         = 1u << 8,
    Sfpu         = 1u << 9,
    Fpu          = 1u << 10,
    GlobalReplay = 1u << 11,
    GlobalMop    = 1u << 12,
    GlobalScalar = 1u << 13,
    GlobalXmov   = 1u << 14,
    GlobalUnpack = 1u << 15,
    GlobalPack   = 1u << 16,
    GlobalCfg    = 1u << 17,
    GlobalSync   = 1u << 18,
    GlobalTdma   = 1u << 19,
    GlobalSfpu   = 1u << 20,
    GlobalFpu    = 1u << 21,
    AllLocal     = 0x0007ffu,
    AllGlobal    = 0x3ff800u,
    All          = 0x3fffffu
};

inline constexpr BusyUnit operator|(const BusyUnit lhs, const BusyUnit rhs)
{
    return static_cast<BusyUnit>(hal::to_underlying(lhs) | hal::to_underlying(rhs));
}

inline constexpr BusyUnit operator&(const BusyUnit lhs, const BusyUnit rhs)
{
    return static_cast<BusyUnit>(hal::to_underlying(lhs) & hal::to_underlying(rhs));
}

namespace detail
{

inline constexpr std::uint32_t MutexCount           = 6u;
inline constexpr std::uint32_t CoprocessorDoneCheck = 1u;
inline constexpr std::uint32_t MopExpanderDoneCheck = 2u;
inline constexpr std::uint8_t MaxLingerCycles       = 4u;

constexpr bool is_valid(const Track tracks)
{
    return tracks == Track::All || tracks == Track::Cfg || tracks == Track::None;
}

constexpr bool is_valid(const InstructionClass instruction_class)
{
    return hal::to_underlying(instruction_class) <= hal::to_underlying(InstructionClass::WrCfg);
}

constexpr bool is_valid(const Resource resources)
{
    return hal::to_underlying(resources) <= hal::to_underlying(Resource::All);
}

constexpr bool is_valid(const BusyUnit units)
{
    const std::uint32_t raw = hal::to_underlying(units);
    return raw != 0u && raw <= hal::to_underlying(BusyUnit::All);
}

} // namespace detail

/**
 * @brief Zero-size handle to one of Quasar's six Tensix mutexes (`mutex<0..5>`).
 *
 * @tparam Id: Physical mutex index in `[0, 5]`.
 */
template <std::uint32_t Id>
class MutexHandle
{
    static_assert(Id < detail::MutexCount, "Quasar mutex index must be in [0, 5]");

public:
    /** @brief Encode ATGETM / ATRELM for this mutex without issuing them. */
    class Operations
    {
    public:
        /** @brief Encode ATGETM without issuing it. */
        constexpr hal::Operation acquire() const
        {
            return hal::detail::make_operation(TT_OP_ATGETM(Id));
        }

        /** @brief Encode ATRELM without issuing it. */
        constexpr hal::Operation release() const
        {
            return hal::detail::make_operation(TT_OP_ATRELM(Id));
        }
    };

    /** @brief Return an encoding view for this mutex. */
    constexpr Operations operation() const
    {
        return {};
    }

    /**
     * @brief Acquire this mutex with one immediate ATGETM.
     *
     * @note Re-entrant per thread (non-counted: one ATRELM releases it). Any preceding STALLWAIT must
     *       include STALL_SYNC, or ATGETM can slip past the wait and stall while holding the mutex.
     */
    inline __attribute__((always_inline)) void acquire() const
    {
        hal::detail::run_immediate<Operations {}.acquire()>();
    }

    /**
     * @brief Release this mutex with one immediate ATRELM.
     *
     * @note Has no effect if the issuing thread does not currently hold the mutex.
     */
    inline __attribute__((always_inline)) void release() const
    {
        hal::detail::run_immediate<Operations {}.release()>();
    }
};

/** @brief Mutex handle `mutex<0..5>`. */
template <std::uint32_t Id>
inline constexpr MutexHandle<Id> mutex {};

namespace fence
{

/**
 * @brief RISC-V hardware memory fence ordering prior loads/stores before subsequent ones.
 *
 * @note Also invalidates the TRISC L1 read cache. Does not wait for Tensix execution units
 *       (use hal::sync::wait for unit drains).
 */
inline __attribute__((always_inline)) void memory()
{
    asm volatile("fence" ::: "memory");
}

} // namespace fence

namespace wait
{

/**
 * @brief Block the issuing TRISC until its Tensix thread has no instruction in flight (PC buffer).
 *
 * @note Call mop_expander_idle() first if ops are queued behind a long MOP with MOP_CFG/SWITCH_BANK.
 *       Does not commit pending shadow words (hal::cfg::commit_pending_shadow()), drain an RDCFG GPR
 *       write (unit_idle<BusyUnit::Cfg>()), or cover CFGSHIFTMASK's second cycle (hal::cfg::Completion::Wait).
 */
inline __attribute__((always_inline)) void thread_idle()
{
    hal::detail::store_blocking(&ckernel::pc_buf_base[detail::CoprocessorDoneCheck], 0u);
}

/**
 * @brief Block the issuing TRISC until its MOP expander finishes expanding earlier MOPs.
 *
 * Call before reprogramming MOP configuration while a MOP may still be expanding.
 */
inline __attribute__((always_inline)) void mop_expander_idle()
{
    hal::detail::store_blocking(&ckernel::pc_buf_base[detail::MopExpanderDoneCheck], 0u);
}

/**
 * @brief Read CSR tensix_busy_status (0xBC1) after fence::memory().
 *
 * @note Calling fence::memory() also invalidates the TRISC L1 read cache.
 */
[[nodiscard]] inline __attribute__((always_inline)) BusyUnit read_busy_status()
{
    fence::memory();
    std::uint32_t raw;
    asm volatile("csrr %[ret], %[csr]" : [ret] "=r"(raw) : [csr] "i"(static_cast<std::uint16_t>(ckernel::CSR::tensix_busy_status)));
    return static_cast<BusyUnit>(raw);
}

/** @brief Poll CSR tensix_busy_status (0xBC1) until every selected unit is idle. */
template <BusyUnit Units>
inline __attribute__((always_inline)) void unit_idle()
{
    static_assert(detail::is_valid(Units), "BusyUnit mask must be non-zero and fit in bits [21:0]");
    while ((read_busy_status() & Units) != BusyUnit::None)
    {
    }
}

} // namespace wait

namespace ttsync
{

/**
 * @brief Configure TTSync MMIO tracking for the calling TRISC.
 *
 * @note Not ordered by TTSync against in-flight work; drain first (hal::cfg::commit_pending_shadow()
 *       then wait::thread_idle()) when changing tracking mid-kernel.
 */
template <Track Tracks>
inline __attribute__((always_inline)) void set_tracking()
{
    static_assert(detail::is_valid(Tracks), "TTSync Track must be All, Cfg, or None");
    hal::detail::store_blocking(&RISCV_DEBUG_REGS->TENSIX_TRISC_SYNC[hal::to_underlying(hal::CurrentThread)], hal::to_underlying(Tracks));
}

/**
 * @brief Declare persistent per-thread TTSync resources for one instruction class (RESOURCEDECL).
 *
 * LingerCycles in [0, 4] sets consecutive post-MMIO stall delay cycles via mask (1 << LingerCycles) - 1.
 * @note MOP/REPLAY expansions inherit their parent class. Consumed at the TRISC->TTSync boundary
 *       (no effect inside MOP or replay buffers), so not exposed as a hal::Operation.
 */
template <InstructionClass Class, Resource Resources, std::uint8_t LingerCycles = 1u>
inline __attribute__((always_inline)) void declare()
{
    static_assert(detail::is_valid(Class), "RESOURCEDECL instruction class must be in [0, 14]");
    static_assert(detail::is_valid(Resources), "RESOURCEDECL resource mask must fit in 4 bits");
    static_assert(LingerCycles <= detail::MaxLingerCycles, "RESOURCEDECL linger cycles must be in [0, 4]");
    constexpr std::uint32_t linger_mask = (1u << LingerCycles) - 1u;
    hal::detail::run_immediate<TT_OP_RESOURCEDECL(linger_mask, hal::to_underlying(Resources), hal::to_underlying(Class))>();
}

} // namespace ttsync

} // namespace hal::sync
