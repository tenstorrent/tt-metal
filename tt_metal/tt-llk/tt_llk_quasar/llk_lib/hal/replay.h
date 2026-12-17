// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

#include "ckernel.h"
#include "ckernel_ops.h"
#include "sequence.h"
#include "sync.h"
#include "t6_debug_map.h"
#include "trisc.h"
#include "tt_t6_trisc_map.h"
#include "utils/helpers.h"
#include "utils/validate.h"

namespace hal::replay
{

namespace detail
{

template <hal::Thread T>
constexpr bool is_double_banked()
{
    static_assert(hal::is_valid(T), "Quasar Thread must be Unpack, Math, Pack, or Sfpu");
    return ((T6_DEBUG_REGS__CHICKEN_BITS__REPLAY_DISABLE_BANKED_MODE_reset >> hal::to_underlying(T)) & 1u) == 0u;
}

template <hal::Thread T>
constexpr std::uint32_t buffer_size()
{
    static_assert(hal::is_valid(T), "Quasar Thread must be Unpack, Math, Pack, or Sfpu");
    return (T == hal::Thread::Pack) ? 16u : 32u;
}

} // namespace detail

/**
 * @brief Whether a TRISC's replay unit is double-banked under default reset configuration.
 *
 * Derived from T6_DEBUG_REGS__CHICKEN_BITS__REPLAY_DISABLE_BANKED_MODE_reset: at reset, Unpack
 * (TRISC0) runs single-banked while Math (TRISC1), Pack (TRISC2), and Sfpu (TRISC3) run
 * double-banked.
 *
 * @note Requires the default reset CHICKEN_BITS.replay_disable_banked_mode configuration; bounds
 *       and BankAction checks in this header assume firmware does not override it.
 * @tparam T: Target TRISC thread (defaults to hal::CurrentThread).
 */
template <hal::Thread T = hal::CurrentThread>
inline constexpr bool DOUBLE_BANKED = detail::is_double_banked<T>();

/**
 * @brief Number of replay slots in one active bank on a TRISC under default reset configuration.
 *
 * - Unpack (TRISC0): 32 slots (single bank)
 * - Math (TRISC1):   32 slots per bank (2 banks, 64 slots total)
 * - Pack (TRISC2):   16 slots per bank (2 banks, 32 slots total)
 * - Sfpu (TRISC3):   32 slots per bank (2 banks, 64 slots total)
 *
 * @note Requires the default reset CHICKEN_BITS.replay_disable_banked_mode configuration; if
 *       banked mode is disabled on a double-banked thread, its full depth is exposed as one bank
 *       and these bounds no longer apply.
 * @tparam T: Target TRISC thread (defaults to hal::CurrentThread).
 */
template <hal::Thread T = hal::CurrentThread>
inline constexpr std::uint32_t BUFFER_SIZE = detail::buffer_size<T>();

/**
 * @brief Describe a contiguous sequence in the current TRISC's active replay bank.
 *
 * Valid ranges satisfy count >= 1 and start + count <= BUFFER_SIZE<>, keeping accesses within the
 * active bank without wrapping or spilling into the alternate bank.
 */
template <std::uint32_t Start, std::uint32_t Count>
struct Range
{
    static_assert(Start < BUFFER_SIZE<> && Count > 0 && Count <= BUFFER_SIZE<> - Start, "Replay range must be nonempty and fit in the active bank");
    static constexpr std::uint32_t start = Start;
    static constexpr std::uint32_t count = Count;

    /** @brief Select slots relative to this image, not the entire bank. */
    template <std::uint32_t Offset, std::uint32_t Length>
    constexpr auto subrange() const
    {
        static_assert(Offset < Count && Length > 0 && Length <= Count - Offset, "Replay subrange must fit in the recorded image");
        return Range<Start + Offset, Length> {};
    }
};

/**
 * @brief Select bank-switching (REPLAY.last) and MMIO mutex handoff (REPLAY.set_mutex) behavior
 *        when a replay command finishes.
 *
 * Bit 0 encodes REPLAY.set_mutex (hand the finished bank to software MMIO); bit 1 encodes
 * REPLAY.last (advance the hardware read/write bank pointer to the alternate bank).
 *
 * - Keep                  (last = 0, set_mutex = 0): stay on the current bank; HW keeps it.
 * - LockForMmio           (last = 0, set_mutex = 1): stay on the current bank and set its mutex
 *                         to 1 for software MMIO (valid on all threads, including Unpack).
 * - Release               (last = 1, set_mutex = 0): advance to the alternate bank; HW keeps it
 *                         (double-banked threads only: Math, Pack, Sfpu).
 * - ReleaseAndLockForMmio (last = 1, set_mutex = 1): advance to the alternate bank and set the
 *                         finished bank's mutex to 1 for software MMIO (double-banked only).
 */
enum class BankAction : std::uint8_t
{
    Keep                  = 0b00u,
    LockForMmio           = 0b01u,
    Release               = 0b10u,
    ReleaseAndLockForMmio = 0b11u
};

namespace detail
{
constexpr std::uint32_t bank_last(const BankAction action)
{
    return (hal::to_underlying(action) >> 1u) & 1u;
}

constexpr std::uint32_t bank_set_mutex(const BankAction action)
{
    return hal::to_underlying(action) & 1u;
}

constexpr bool is_valid(const BankAction action)
{
    return hal::to_underlying(action) <= hal::to_underlying(BankAction::ReleaseAndLockForMmio);
}

constexpr bool is_supported_on_current_thread(const BankAction action)
{
    return DOUBLE_BANKED<> || bank_last(action) == 0u;
}

template <bool Load, BankAction Action, std::uint32_t Start, std::uint32_t Count>
constexpr std::uint32_t encode(Range<Start, Count>)
{
    static_assert(is_valid(Action), "Replay BankAction must be Keep, LockForMmio, Release, or ReleaseAndLockForMmio");
    static_assert(
        is_supported_on_current_thread(Action),
        "Replay BankAction::Release and BankAction::ReleaseAndLockForMmio require a double-banked TRISC (Math, Pack, or Sfpu)");
    return TT_OP_REPLAY(Start, Count, bank_last(Action), bank_set_mutex(Action), 0 /*execute_while_loading*/, Load);
}

constexpr bool recordable(const hal::Operation op)
{
    const auto opcode = op.word & 0xff000000u;
    return opcode != TT_OP_REPLAY(0, 0, 0, 0, 0, 0) && opcode != TT_OP_MOP(0, 0, 0, 0) && opcode != TT_OP_MOP_CFG(0) &&
           opcode != TT_OP_RV_WRCFG(0, 0, 0, 0, 0) && opcode != TT_OP_RV_UNPACR(0, 0, 0) && opcode != TT_OP_RV_PACR(0, 0, 0);
}
} // namespace detail

/**
 * @brief Record a static program from hal/sequence.h and return its exact playback range.
 *
 * Recording does not execute the body. The range describes slots in the active bank;
 * it neither owns the bank nor changes the caller's bank handoff responsibilities.
 */
template <std::uint32_t Start, BankAction Action = BankAction::Keep, hal::Operation... Ops>
inline __attribute__((always_inline)) auto record(hal::Sequence<Ops...> body)
{
    static_assert((detail::recordable(Ops) && ...), "Replay cannot record REPLAY, MOP, MOP_CFG, RV_WRCFG, RV_UNPACR or RV_PACR");
    constexpr Range<Start, decltype(body)::count> image {};
    hal::detail::run_immediate<detail::encode<true, Action>(image)>();
    hal::run(body);
    return image;
}

/**
 * @brief Record a fixed-length body with live payloads (e.g. SFPU tile offsets).
 *
 * @tparam Start: First slot in this TRISC's active bank.
 * @tparam Count: Exact number of instructions emitted by the callback.
 * @tparam Action: Bank-switching and MMIO mutex handoff action when recording finishes.
 * @tparam Callable: Callable that emits exactly Count instructions.
 * @tparam Args: Arguments forwarded to callable.
 * @param callable: Instruction-emitting callable invoked immediately after recording begins.
 * @param args: Arguments forwarded to callable.
 * @note Ensure callable produces exactly Count instructions. Recording starts immediately after
 *       the REPLAY and has no terminator: with fewer instructions, subsequent Tensix instructions are
 *       captured without executing; with more, surplus instructions execute immediately without being
 *       recorded.
 * @note Ensure the recorded body contains no REPLAY, MOP, MOP_CFG, RV_WRCFG, RV_UNPACR, or RV_PACR
 *       instructions (the RV_* instructions pop register payloads from a sideband FIFO at issue time,
 *       corrupting subsequent replays).
 * @note Recorded instructions do not enter the Tensix retire queue while loading. Replayed
 *       instructions inherit the parent REPLAY's TTSync resource class
 *       (hal::sync::InstructionClass::Replay).
 */
template <
    std::uint32_t Start,
    std::uint32_t Count,
    BankAction Action = BankAction::Keep,
    typename Callable,
    typename... Args,
    std::enable_if_t<std::is_invocable_v<Callable, Args...>, int> = 0>
inline __attribute__((always_inline, flatten)) Range<Start, Count> record_callback(Callable &&callable, Args &&...args)
{
    constexpr Range<Start, Count> image {};
    hal::detail::run_immediate<detail::encode<true, Action>(image)>();
    std::forward<Callable>(callable)(std::forward<Args>(args)...);
    return image;
}

/**
 * @brief Replay a buffer range on the current TRISC.
 *
 * @tparam Action: Bank-switching and MMIO mutex handoff action when replay finishes.
 * @param range: Buffer range to expand into the instruction stream.
 * @note Call @ref record or commit a bank via @ref mmio before the first replay after reset;
 *       hardware stalls execute-replay until a replay load has completed.
 */
template <BankAction Action = BankAction::Keep, std::uint32_t Start, std::uint32_t Count>
inline __attribute__((always_inline)) void run(Range<Start, Count> range)
{
    hal::detail::run_immediate<detail::encode<false, Action>(range)>();
}

/**
 * @brief Encode a replay operation without issuing it.
 *
 * @tparam Action: Bank-switching and MMIO mutex handoff action when replay finishes.
 * @param range: Buffer range the encoded operation will replay.
 * @note Use the result where another expander accepts an encoded operation, such as a MOP field, or
 *       issue it later with @ref hal::run.
 * @note Usable in constant expressions, where an invalid range is a compile error.
 */
template <BankAction Action = BankAction::Keep, std::uint32_t Start, std::uint32_t Count>
constexpr hal::Operation operation(Range<Start, Count> range)
{
    return hal::detail::make_operation(detail::encode<false, Action>(range));
}

/**
 * @brief Software MMIO bank ownership and staging primitives for the current TRISC's replay unit.
 *
 * Pair @ref enter / @ref exit around MMIO-driven replay sessions. Inside a session, wait for a
 * software-owned bank (@ref wait_bank_available), stage encoded instructions (@ref write), and
 * release the bank back to hardware (@ref commit_bank)—or use @ref load_bank to bracket all three
 * for a contiguous sequence of operations. Hardware returns a bank to software when a replay
 * finishes with @ref BankAction::LockForMmio or @ref BankAction::ReleaseAndLockForMmio.
 */
namespace mmio
{

namespace detail
{
inline constexpr std::uintptr_t MMIO_BASE            = IBUFFER_BASE + 0x400u;
inline constexpr std::uint32_t LIVE_MUTEX_WORD       = 256u >> 2;
inline constexpr std::uint32_t MUTEX_0_WORD          = 264u >> 2;
inline constexpr std::uint32_t MUTEX_1_WORD          = 268u >> 2;
inline constexpr std::uint32_t REPLAY_WRITE_ID       = 272u >> 2;
inline constexpr std::uint32_t REPLAY_READ_ID        = 276u >> 2;
inline constexpr std::uint32_t MMIO_WRITE_ID         = 280u >> 2;
inline constexpr std::uint16_t CSR_CFG_0             = 0x7c0u;
inline constexpr std::uint32_t CFG_DIS_LD_BUF_BYP_BM = 1u;

inline __attribute__((always_inline)) volatile std::uint32_t *regs()
{
    return reinterpret_cast<volatile std::uint32_t *>(MMIO_BASE);
}

inline __attribute__((always_inline)) void enable_ordered_mmio()
{
    // Ensure MMIO reads and writes issue in program order (CSR 0x7c0 bit 0).
    hal::sync::fence::memory();
    asm volatile("csrrsi zero, %[csr], %[bit]" : : [csr] "i"(CSR_CFG_0), [bit] "i"(CFG_DIS_LD_BUF_BYP_BM) : "memory");
}
} // namespace detail

/**
 * @brief Enter an MMIO replay loading session on the current TRISC.
 *
 * Enables ordered MMIO, drains the upstream MOP expander and waits until the replay unit is idle,
 * aligns the MMIO write bank pointer with the hardware read bank pointer on double-banked threads
 * (without altering REPLAY_READ_ID or overwriting buffer slots), and claims active bank mutex(es)
 * for software so @ref wait_bank_available can guard every subsequent load.
 *
 * @note Sets CSR 0x7c0 bit 0 (disables relaxed memory ordering) permanently for this TRISC because
 *       CSR 0x7c0 is write-only and cannot be saved/restored by @ref exit.
 */
inline __attribute__((always_inline)) void enter()
{
    detail::enable_ordered_mmio();
    hal::sync::wait::mop_expander_idle();
    hal::sync::wait::unit_idle<hal::sync::BusyUnit::Replay>();

    volatile std::uint32_t *const aperture = detail::regs();
    if constexpr (DOUBLE_BANKED<>)
    {
        if (aperture[detail::MMIO_WRITE_ID] != aperture[detail::REPLAY_READ_ID])
        {
            // Writing 0 to the live mutex toggles the MMIO write bank pointer in hardware, aligning
            // it to REPLAY_READ_ID without modifying REPLAY_READ_ID or clobbering any replay slot.
            aperture[detail::LIVE_MUTEX_WORD] = 0u;
        }
        aperture[detail::MUTEX_0_WORD] = 1u;
        aperture[detail::MUTEX_1_WORD] = 1u;
    }
    else
    {
        aperture[detail::MUTEX_0_WORD] = 1u;
    }
}

/**
 * @brief Exit an MMIO replay loading session and return bank ownership to hardware.
 *
 * Drains the upstream MOP expander and waits until the replay unit is idle, clears bank mutex(es)
 * to 0, and (on double-banked threads) realigns the hardware write bank pointer with the hardware
 * read bank pointer so subsequent @ref record calls target the expected bank without extra
 * synchronization.
 *
 * @note On double-banked threads, realignment overwrites slot 0 with a NOP via @ref record and
 *       leaves that alignment LDREPLAY in the instruction pipeline; subsequent @ref record / @ref run
 *       instructions are FIFO-ordered behind it and a subsequent @ref enter drains it, but a manual
 *       `unit_idle<BusyUnit::Replay>()` immediately after @ref exit may return before the LDREPLAY
 *       reaches the replay unit.
 * @note Does not restore CSR 0x7c0 bit 0 (write-only CSR).
 */
inline __attribute__((always_inline)) void exit()
{
    hal::sync::wait::mop_expander_idle();
    hal::sync::wait::unit_idle<hal::sync::BusyUnit::Replay>();

    volatile std::uint32_t *const aperture = detail::regs();
    aperture[detail::MUTEX_0_WORD]         = 0u;
    if constexpr (DOUBLE_BANKED<>)
    {
        aperture[detail::MUTEX_1_WORD] = 0u;
        if (aperture[detail::REPLAY_WRITE_ID] != aperture[detail::REPLAY_READ_ID])
        {
            record_callback<0u, 1u, BankAction::Release>([] { TTI_NOP; });
        }
    }
}

/**
 * @brief Spin until the active MMIO write bank's mutex is owned by software (live_mutex != 0).
 *
 * @note Must be called inside an @ref enter / @ref exit MMIO session.
 */
inline __attribute__((always_inline)) void wait_bank_available()
{
    volatile std::uint32_t *const aperture = detail::regs();
    while (aperture[detail::LIVE_MUTEX_WORD] == 0u)
    {
    }
}

/**
 * @brief Write one encoded Tensix operation into the active MMIO write bank.
 *
 * @param slot: Slot index within the active bank; must satisfy `slot < BUFFER_SIZE<>`.
 * @param op: Encoded Tensix instruction to store.
 * @note Call @ref wait_bank_available before writing to ensure software owns the target bank.
 */
inline __attribute__((always_inline)) void write(const std::uint32_t slot, const hal::Operation op)
{
    hal::detail::require(slot < BUFFER_SIZE<>, "Replay MMIO slot must be < hal::replay::BUFFER_SIZE<>");
    detail::regs()[slot] = static_cast<std::uint32_t>(op);
}

void write(hal::Operation, hal::Operation) = delete;
template <typename T, std::enable_if_t<std::is_same_v<T, bool>, int> = 0>
void write(T, hal::Operation) = delete;

/** @brief Release the active MMIO write bank back to hardware and advance the MMIO write bank pointer. */
inline __attribute__((always_inline)) void commit_bank()
{
    detail::regs()[detail::LIVE_MUTEX_WORD] = 0u;
}

/**
 * @brief Wait for a bank, stage consecutive encoded operations at a fixed offset, and commit.
 *
 * @tparam Start: First slot in the active bank.
 * @param ops: One or more encoded operations, which may contain live payloads.
 * @return The exact playback range, checked against this thread's bank at compile time.
 */
template <auto Start, typename... Ops, std::enable_if_t<(sizeof...(Ops) > 0 && (std::is_same_v<Ops, hal::Operation> && ...)), int> = 0>
inline __attribute__((always_inline)) auto load_bank(const Ops... ops)
{
    static_assert(std::is_integral_v<decltype(Start)> && !std::is_same_v<decltype(Start), bool>, "Replay MMIO start must be a non-bool integer");
    constexpr Range<Start, sizeof...(Ops)> image {};

    wait_bank_available();
    volatile std::uint32_t *const aperture = detail::regs();
    std::uint32_t slot                     = image.start;
    ((aperture[slot++] = static_cast<std::uint32_t>(ops)), ...);
    commit_bank();
    return image;
}

} // namespace mmio

} // namespace hal::replay
