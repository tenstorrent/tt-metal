// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_ops.h"
#include "ckernel_proj_params.h"
#include "llk_assert.h"
#include "scalar.h"
#include "sync.h"
#include "utils/gpr.h"
#include "utils/helpers.h"
#include "utils/operation.h"
#include "utils/validate.h"

/**
 * @brief Quasar L1 atomic instructions executed by the Scalar Unit (ThCon): wrapping counters
 *        (ATINCGET), hardware-managed FIFO pointers (ATINCGETPTR), whole-word compare-and-set
 *        (ATCAS), and masked 16-byte line writes (ATSWAP).
 *
 * @note All four instructions target L1 unconditionally using an unbiased 16-byte line address
 *       (`l1_byte_address >> 4`) prepared in a GPR via @ref set_address.
 * @note Ordering with consumers:
 *       - Posted atomics (@ref Counter::fetch_add, @ref store_masked) release the instruction queue
 *         once the L1 request is accepted; @ref Counter::fetch_add returns the pre-increment value
 *         to its destination GPR asynchronously.
 *       - Blocking atomics (@ref Fifo::pop, @ref Fifo::push, @ref Fifo::wait_while, @ref Lock)
 *         retry in hardware until their condition succeeds, blocking subsequent Scalar-unit
 *         instructions; stall dependent non-Scalar units (FPU, UNPACK, PACK, CFG) on
 *         @ref hal::sync::StallCondition::ScalarIdle when they depend on the atomic result.
 *       - Drain the Scalar unit (@ref hal::sync::wait::unit_idle<BusyUnit::Scalar>()) before
 *         reading atomic-written GPRs via RISC MMIO or observing atomic L1 writes from the RISC.
 */
namespace hal::atomic
{
namespace detail
{
inline constexpr std::uint32_t WordsPerLine        = 4u;
inline constexpr std::uint8_t CounterWidthMax      = 32u;
inline constexpr std::uint8_t FifoCapacityLog2Max  = 14u;
inline constexpr std::uint8_t CompareSetValueLimit = 16u;
inline constexpr std::uint32_t GprsPerQuad         = 4u;
inline constexpr std::uint32_t L1LineShift         = 4u;
inline constexpr std::uint32_t L1LineAlignMask     = (1u << L1LineShift) - 1u;
inline constexpr std::uint32_t L1SizeBytes         = L1_SIZE_IN_BYTES;
inline constexpr std::uint8_t LockFree             = 0u;
inline constexpr std::uint8_t LockHeld             = 1u;

enum class FifoPointer : std::uint8_t
{
    Read  = 0,
    Write = 1
};

constexpr bool is_valid_l1_line_address(const std::uint32_t l1_byte_address)
{
    return l1_byte_address < L1SizeBytes && (l1_byte_address & L1LineAlignMask) == 0u;
}

} // namespace detail

/** @brief Select the FIFO condition that blocks a readiness wait (@ref Fifo::wait_while). */
enum class FifoState : std::uint8_t
{
    Empty,
    Full
};

namespace detail
{
template <FifoState State>
constexpr FifoPointer pointer_for()
{
    static_assert(State == FifoState::Empty || State == FifoState::Full, "FIFO state must be Empty or Full");
    return State == FifoState::Empty ? FifoPointer::Read : FifoPointer::Write;
}

// A single producer/consumer (or externally serialized endpoint) keeps a successful snapshot
// check valid until the update: the opposite endpoint can only add availability.
// MOP encodings cannot perform this RISC-side diagnostic on each execution.
// Evaluated only inside LLK_ASSERT so disabled assertions perform no synchronization or reads.
template <std::uint8_t CapacityLog2, FifoPointer Pointer, std::uint32_t Addr>
inline __attribute__((always_inline)) bool is_valid_fifo_batch(const hal::Gpr<Addr> control_address, const std::uint8_t increment_log2)
{
    if (increment_log2 == 0u || increment_log2 > CapacityLog2)
    {
        return true;
    }

    // Complete earlier Tensix and scalar work before reading the address GPR and L1 control line.
    sync::wait::thread_idle();
    sync::wait::unit_idle<sync::BusyUnit::Scalar>();
    const std::uint32_t line_address = scalar::mmio::read(control_address);

    // Invalidate the TRISC L1 read cache before observing externally updated L1 counters.
    sync::fence::memory();
    const volatile std::uint32_t* const control = reinterpret_cast<const volatile std::uint32_t*>(line_address << L1LineShift);
    const std::uint32_t read                    = control[0];
    const std::uint32_t write                   = control[1];
    constexpr std::uint32_t capacity            = 1u << CapacityLog2;
    constexpr std::uint32_t pointer_mask        = (capacity << 1u) - 1u;
    const std::uint32_t used                    = (write - read) & pointer_mask;
    const std::uint32_t increment               = 1u << increment_log2;
    return ((read | write) & ~pointer_mask) == 0u && used <= capacity && (Pointer == FifoPointer::Read ? increment <= used : increment <= capacity - used);
}

template <std::uint8_t CapacityLog2, FifoPointer Pointer, std::uint32_t Addr>
inline __attribute__((always_inline)) void check_fifo_update(const hal::Gpr<Addr> control_address, const std::uint8_t increment_log2)
{
    if constexpr (Pointer == FifoPointer::Read)
    {
        LLK_ASSERT((is_valid_fifo_batch<CapacityLog2, Pointer>(control_address, increment_log2)), "FIFO pop requires valid counters and enough occupied slots");
    }
    else
    {
        LLK_ASSERT((is_valid_fifo_batch<CapacityLog2, Pointer>(control_address, increment_log2)), "FIFO push requires valid counters and enough free slots");
    }
}

} // namespace detail

/**
 * @brief Load an atomic address GPR from a 16-byte-aligned L1 byte address.
 *
 * @param address GPR to receive the unbiased 16-byte L1 line address (`l1_byte_address >> 4`).
 * @param l1_byte_address 16-byte-aligned L1 byte address in `[0, L1_SIZE_IN_BYTES)`.
 */
template <std::uint32_t Addr>
inline __attribute__((always_inline)) void set_address(const hal::Gpr<Addr> address, const std::uint32_t l1_byte_address)
{
    hal::detail::require(detail::is_valid_l1_line_address(l1_byte_address), "Atomic L1 byte address must be 16-byte aligned within [0, L1_SIZE_IN_BYTES)");
    scalar::set(address, l1_byte_address >> detail::L1LineShift);
}

/**
 * @brief Access a wrapping counter in one 32-bit word of a 16-byte L1 line (ATINCGET).
 *
 * Bits `[WidthBits - 1 : 0]` wrap modulo `2^WidthBits`; bits `[31 : WidthBits]` are preserved.
 *
 * @tparam WidthBits Counter width in bits, in `[1, 32]`.
 * @tparam Addr Address GPR index prepared with @ref set_address.
 */
template <std::uint8_t WidthBits, std::uint32_t Addr>
struct Counter
{
    static_assert(WidthBits >= 1u && WidthBits <= detail::CounterWidthMax, "ATINCGET counter width must be in [1, 32]");

    /** @brief Encode counter operations without issuing instructions. */
    struct Operations
    {
        hal::Gpr<Addr> address;
        std::uint8_t word;

        /**
         * @brief Encode a posted atomic fetch-and-add (ATINCGET) without issuing it.
         *
         * @param data GPR supplying the 32-bit addend and receiving the pre-increment L1 word.
         */
        template <std::uint32_t Data>
        constexpr __attribute__((always_inline)) hal::Operation fetch_add(const hal::Gpr<Data>) const
        {
            static_assert(Data != Addr, "ATINCGET data GPR must not alias the Counter address GPR");
            hal::detail::require(word < detail::WordsPerLine, "ATINCGET word selection must be in [0, 3]");
            return hal::detail::make_operation(TT_OP_ATINCGET(static_cast<std::uint32_t>(WidthBits - 1u), static_cast<std::uint32_t>(word) & 0x3u, Data, Addr));
        }
    };

    hal::Gpr<Addr> address;
    std::uint8_t word = 0u;

    /** @brief Load the counter's 16-byte-aligned L1 byte address into @ref address. */
    inline __attribute__((always_inline)) void set_address(const std::uint32_t l1_byte_address) const
    {
        atomic::set_address(address, l1_byte_address);
    }

    /** @brief Return an encoding view holding a copy of this counter's operands. */
    constexpr Operations operation() const noexcept
    {
        return {address, word};
    }

    /**
     * @brief Issue a posted atomic fetch-and-add (ATINCGET).
     *
     * @param data GPR supplying the 32-bit addend and receiving the pre-increment L1 word
     *             asynchronously; stall on @ref hal::sync::StallCondition::ScalarIdle or drain
     *             @ref hal::sync::BusyUnit::Scalar before consuming @p data.
     */
    template <std::uint32_t Data>
    inline __attribute__((always_inline)) void fetch_add(const hal::Gpr<Data> data) const
    {
        hal::run(operation().fetch_add(data));
    }
};

/**
 * @brief Construct a @ref Counter handle, deducing the address GPR index.
 *
 * @tparam WidthBits Counter width in bits, in `[1, 32]`.
 * @param address Address GPR to prepare with @ref Counter::set_address.
 * @param word 32-bit word within the 16-byte L1 line, in `[0, 3]`.
 */
template <std::uint8_t WidthBits, std::uint32_t Addr>
inline constexpr Counter<WidthBits, Addr> counter(const hal::Gpr<Addr> address, const std::uint8_t word = 0u) noexcept
{
    return {address, word};
}

/**
 * @brief Access hardware-managed FIFO pointers in one 16-byte L1 control line (ATINCGETPTR).
 *
 * Word 0 of the control line holds the 32-bit read pointer and word 1 holds the 32-bit write
 * pointer. Returned values include the wrap bit at bit @p CapacityLog2; mask with
 * `(1u << CapacityLog2) - 1` when deriving a slot index.
 *
 * @tparam CapacityLog2 Base-two logarithm of FIFO capacity, in `[0, 14]`.
 * @tparam Addr Control-line address GPR index prepared with @ref set_address.
 * @note Establish that the full batch is available and serialize callers advancing the same
 *       endpoint for multi-slot operations (`increment_log2 > 0`). With LLK assertions enabled,
 *       @ref pop and @ref push synchronize with earlier work and verify the live L1 counters
 *       before advancing. Encodings from @ref operation() perform no live-state check.
 */
template <std::uint8_t CapacityLog2, std::uint32_t Addr>
struct Fifo
{
    static_assert(CapacityLog2 <= detail::FifoCapacityLog2Max, "ATINCGETPTR FIFO capacity logarithm must be in [0, 14]");

    /** @brief Encode FIFO operations without issuing instructions or checking live counters. */
    struct Operations
    {
        hal::Gpr<Addr> control_address;

        /**
         * @brief Encode a blocking read-pointer advance (ATINCGETPTR) without issuing it.
         *
         * @param result GPR receiving the raw pre-increment read pointer (must not alias @ref control_address).
         * @param increment_log2 Base-two logarithm of slot count, in `[0, CapacityLog2]` (`0` = 1 slot).
         */
        template <std::uint32_t Result>
        constexpr __attribute__((always_inline)) hal::Operation pop(const hal::Gpr<Result>, const std::uint8_t increment_log2 = 0u) const
        {
            static_assert(Result != Addr, "ATINCGETPTR result GPR must not alias the Fifo control-address GPR");
            hal::detail::require(increment_log2 <= CapacityLog2, "ATINCGETPTR increment logarithm must not exceed the FIFO capacity logarithm");
            return hal::detail::make_operation(TT_OP_ATINCGETPTR(
                0u,
                static_cast<std::uint32_t>(increment_log2) & 0xfu,
                static_cast<std::uint32_t>(CapacityLog2) + 1u,
                hal::to_underlying(detail::FifoPointer::Read),
                Result,
                Addr));
        }

        /**
         * @brief Encode a blocking write-pointer advance (ATINCGETPTR) without issuing it.
         *
         * @param result GPR receiving the raw pre-increment write pointer (must not alias @ref control_address).
         * @param increment_log2 Base-two logarithm of slot count, in `[0, CapacityLog2]` (`0` = 1 slot).
         */
        template <std::uint32_t Result>
        constexpr __attribute__((always_inline)) hal::Operation push(const hal::Gpr<Result>, const std::uint8_t increment_log2 = 0u) const
        {
            static_assert(Result != Addr, "ATINCGETPTR result GPR must not alias the Fifo control-address GPR");
            hal::detail::require(increment_log2 <= CapacityLog2, "ATINCGETPTR increment logarithm must not exceed the FIFO capacity logarithm");
            return hal::detail::make_operation(TT_OP_ATINCGETPTR(
                0u,
                static_cast<std::uint32_t>(increment_log2) & 0xfu,
                static_cast<std::uint32_t>(CapacityLog2) + 1u,
                hal::to_underlying(detail::FifoPointer::Write),
                Result,
                Addr));
        }

        /**
         * @brief Encode a blocking FIFO-state readiness wait (ATINCGETPTR, NoIncr = 1) without issuing it.
         *
         * @tparam State Blocking condition (@ref FifoState::Empty or @ref FifoState::Full).
         * @param result GPR receiving the raw read pointer (for Empty) or write pointer (for Full);
         *               must not alias @ref control_address.
         */
        template <FifoState State, std::uint32_t Result>
        constexpr __attribute__((always_inline)) hal::Operation wait_while(const hal::Gpr<Result>) const
        {
            static_assert(Result != Addr, "ATINCGETPTR result GPR must not alias the Fifo control-address GPR");
            return hal::detail::make_operation(
                TT_OP_ATINCGETPTR(1u, 0u, static_cast<std::uint32_t>(CapacityLog2) + 1u, hal::to_underlying(detail::pointer_for<State>()), Result, Addr));
        }
    };

    hal::Gpr<Addr> control_address;

    /** @brief Load the control line's 16-byte-aligned L1 byte address into @ref control_address. */
    inline __attribute__((always_inline)) void set_address(const std::uint32_t l1_byte_address) const
    {
        atomic::set_address(control_address, l1_byte_address);
    }

    /** @brief Return an encoding view holding a copy of this FIFO's operands. */
    constexpr Operations operation() const noexcept
    {
        return {control_address};
    }

    /** @brief Issue a blocking read-pointer advance (@see Operations::pop). */
    template <std::uint32_t Result>
    inline __attribute__((always_inline)) void pop(const hal::Gpr<Result> result, const std::uint8_t increment_log2 = 0u) const
    {
        static_assert(Result != Addr, "ATINCGETPTR result GPR must not alias the Fifo control-address GPR");
        hal::detail::require(increment_log2 <= CapacityLog2, "ATINCGETPTR increment logarithm must not exceed the FIFO capacity logarithm");
        detail::check_fifo_update<CapacityLog2, detail::FifoPointer::Read>(control_address, increment_log2);
        hal::run(operation().pop(result, increment_log2));
    }

    /** @brief Issue a blocking write-pointer advance (@see Operations::push). */
    template <std::uint32_t Result>
    inline __attribute__((always_inline)) void push(const hal::Gpr<Result> result, const std::uint8_t increment_log2 = 0u) const
    {
        static_assert(Result != Addr, "ATINCGETPTR result GPR must not alias the Fifo control-address GPR");
        hal::detail::require(increment_log2 <= CapacityLog2, "ATINCGETPTR increment logarithm must not exceed the FIFO capacity logarithm");
        detail::check_fifo_update<CapacityLog2, detail::FifoPointer::Write>(control_address, increment_log2);
        hal::run(operation().push(result, increment_log2));
    }

    /** @brief Issue a blocking FIFO-state wait without advancing either pointer (@see Operations::wait_while). */
    template <FifoState State, std::uint32_t Result>
    inline __attribute__((always_inline)) void wait_while(const hal::Gpr<Result> result) const
    {
        hal::run(operation().template wait_while<State>(result));
    }
};

/**
 * @brief Construct a @ref Fifo handle, deducing the control-line address GPR index.
 *
 * @tparam CapacityLog2 Base-two logarithm of FIFO capacity, in `[0, 14]`.
 * @param control_address Address GPR to prepare with @ref Fifo::set_address.
 */
template <std::uint8_t CapacityLog2, std::uint32_t Addr>
inline constexpr Fifo<CapacityLog2, Addr> fifo(const hal::Gpr<Addr> control_address) noexcept
{
    return {control_address};
}

/**
 * @brief Access a lock or 4-bit state flag in one 32-bit word of a 16-byte L1 line (ATCAS).
 *
 * Hardware compares the entire 32-bit L1 word against zero-extended `compare` (`[0, 15]`, so
 * upper 28 bits must be zero) and retries automatically until equal, then writes zero-extended
 * `set` (`[0, 15]`).
 *
 * @tparam Addr Address GPR index prepared with @ref set_address.
 * @note Ordering with critical sections:
 *       - **Acquire side**: ATCAS retries in hardware and blocks subsequent Scalar-unit
 *         instructions, but does not block Tensix issue to other units or the RISC. Follow
 *         @ref acquire with @ref hal::sync::wait::stall on @ref hal::sync::StallCondition::ScalarIdle
 *         for non-Scalar Tensix critical sections (FPU, UNPACK, PACK, CFG, SFPU), or
 *         @ref hal::sync::wait::unit_idle<BusyUnit::Scalar>() for RISC critical sections.
 *       - **Release side**: Before calling @ref release, ensure all critical-section work has
 *         completed so another holder cannot observe partial updates: stall
 *         @ref hal::sync::StallTarget::Scalar on the relevant unit-idle conditions for non-Scalar
 *         Tensix work, and issue @ref hal::sync::fence::memory() after RISC L1 writes.
 */
template <std::uint32_t Addr>
struct Lock
{
    /** @brief Encode lock and compare-and-set operations without issuing instructions. */
    struct Operations
    {
        hal::Gpr<Addr> address;
        std::uint8_t word;

        /** @brief Encode blocking lock acquire (`0 -> 1`, ATCAS) without issuing it. */
        constexpr __attribute__((always_inline)) hal::Operation acquire() const
        {
            return compare_set(detail::LockFree, detail::LockHeld);
        }

        /** @brief Encode blocking lock release (`1 -> 0`, ATCAS) without issuing it. */
        constexpr __attribute__((always_inline)) hal::Operation release() const
        {
            return compare_set(detail::LockHeld, detail::LockFree);
        }

        /**
         * @brief Encode a whole-word compare-and-set (ATCAS) without issuing it.
         *
         * @param compare Whole-word comparison value, in `[0, 15]`.
         * @param set Whole-word replacement value, in `[0, 15]`.
         */
        constexpr __attribute__((always_inline)) hal::Operation compare_set(const std::uint8_t compare, const std::uint8_t set) const
        {
            hal::detail::require(word < detail::WordsPerLine, "ATCAS word selection must be in [0, 3]");
            hal::detail::require(compare < detail::CompareSetValueLimit, "ATCAS compare value must fit in four bits");
            hal::detail::require(set < detail::CompareSetValueLimit, "ATCAS replacement value must fit in four bits");
            return hal::detail::make_operation(
                TT_OP_ATCAS(static_cast<std::uint32_t>(set) & 0xfu, static_cast<std::uint32_t>(compare) & 0xfu, static_cast<std::uint32_t>(word) & 0x3u, Addr));
        }
    };

    hal::Gpr<Addr> address;
    std::uint8_t word = 0u;

    /** @brief Load the lock's 16-byte-aligned L1 byte address into @ref address. */
    inline __attribute__((always_inline)) void set_address(const std::uint32_t l1_byte_address) const
    {
        atomic::set_address(address, l1_byte_address);
    }

    /** @brief Return an encoding view holding a copy of this lock's operands. */
    constexpr Operations operation() const noexcept
    {
        return {address, word};
    }

    /**
     * @brief Issue blocking lock acquire (`0 -> 1`, ATCAS).
     *
     * @note Follow with a ScalarIdle stall (for non-Scalar Tensix units) or
     *       @ref hal::sync::wait::unit_idle<BusyUnit::Scalar>() (for RISC) before entering a
     *       non-Scalar critical section.
     */
    inline __attribute__((always_inline)) void acquire() const
    {
        hal::run(operation().acquire());
    }

    /**
     * @brief Issue blocking lock release (`1 -> 0`, ATCAS).
     *
     * @note Stall @ref hal::sync::StallTarget::Scalar on completing non-Scalar Tensix work and
     *       issue @ref hal::sync::fence::memory() after RISC L1 stores before releasing.
     */
    inline __attribute__((always_inline)) void release() const
    {
        hal::run(operation().release());
    }

    /** @brief Issue blocking compare-and-set (@see Operations::compare_set). */
    inline __attribute__((always_inline)) void compare_set(const std::uint8_t compare, const std::uint8_t set) const
    {
        hal::run(operation().compare_set(compare, set));
    }
};

template <std::uint32_t Addr>
Lock(hal::Gpr<Addr>, std::uint8_t = 0u) -> Lock<Addr>;

/**
 * @brief Construct a @ref Lock handle, deducing the address GPR index.
 *
 * @param address Address GPR to prepare with @ref Lock::set_address.
 * @param word 32-bit word within the 16-byte L1 line, in `[0, 3]`.
 */
template <std::uint32_t Addr>
inline constexpr Lock<Addr> lock(const hal::Gpr<Addr> address, const std::uint8_t word = 0u) noexcept
{
    return {address, word};
}

/**
 * @brief Encode a posted masked 16-byte L1 write from a 4-word-aligned GPR quad (ATSWAP) without issuing it.
 *
 * Each set bit `i` in @p granule_mask writes 16-bit lane `i` of `data..data+3` to the corresponding
 * 16-bit lane of the target L1 line; cleared bits preserve existing L1 data. Returned L1 data is not
 * written back to the GPR file.
 *
 * @param address GPR prepared by @ref set_address with a 16-byte-aligned L1 address.
 * @param data Four-word-aligned base GPR of four consecutive source GPRs (`Data..Data+3`).
 * @param granule_mask Eight 16-bit granule write enables.
 */
template <std::uint32_t Addr, std::uint32_t Data>
inline constexpr __attribute__((always_inline)) hal::Operation store_masked_operation(
    const hal::Gpr<Addr>, const hal::Gpr<Data>, const std::uint8_t granule_mask)
{
    static_assert((Data & (detail::GprsPerQuad - 1u)) == 0u, "ATSWAP data GPR must be four-word aligned");
    return hal::detail::make_operation(TT_OP_ATSWAP(static_cast<std::uint32_t>(granule_mask), Data, Addr));
}

/** @brief Issue a posted masked 16-byte L1 write (ATSWAP) (@see store_masked_operation). */
template <std::uint32_t Addr, std::uint32_t Data>
inline __attribute__((always_inline)) void store_masked(const hal::Gpr<Addr> address, const hal::Gpr<Data> data, const std::uint8_t granule_mask)
{
    hal::run(store_masked_operation(address, data, granule_mask));
}

} // namespace hal::atomic
