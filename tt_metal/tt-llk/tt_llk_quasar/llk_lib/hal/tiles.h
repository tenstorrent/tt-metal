// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_ops.h"
#include "sync.h"
#include "tt_t6_trisc_map.h"
#include "utils/helpers.h"
#include "utils/operation.h"
#include "utils/validate.h"

/**
 * @brief Quasar hardware tile-counter flow control (WAIT_TILES, WAIT_FREE, PUSH_TILES, POP_TILES)
 *        and TRISC MMIO tile-counter access (`TILE_COUNTERS_BASE`).
 *
 * Quasar provides 32 hardware 16-bit tile counters (`counter<0>()..counter<31>()`, or
 * runtime-selected via `counter(id)`). Counters `0..15` also connect to the overlay channel;
 * `16..31` are local-only on the overlay channel. Circular-buffer / dataflow-buffer allocation and
 * multi-counter scheduling live above HAL.
 *
 * @code
 * auto tc = hal::tiles::counter(tc_id);
 * tc.wait_tiles<hal::sync::StallTarget::Unpack>(num_tiles);
 * tc.pop<hal::tiles::UnpackerMask::Unpacker01>(num_tiles);
 * const std::uint16_t avail = tc.mmio().tiles_available();
 * constexpr hal::Operation op = hal::tiles::counter<0>().operation().wait_tiles<hal::sync::StallTarget::Unpack>(4u);
 * @endcode
 *
 * @note Posted waits: @ref TileCounter::wait_tiles (WAIT_TILES) and @ref TileCounter::wait_free
 *       (WAIT_FREE) return immediately to the calling RISC and gate only subsequent Tensix
 *       instructions selected by `Targets`. Before a RISC-side L1 read/write that depends on a
 *       Tensix wait, drain the Sync unit via `hal::sync::wait::unit_idle<hal::sync::BusyUnit::Sync>()`
 *       (which already issues `hal::sync::fence::memory()` on each poll). With TTSync CFG/GPR
 *       tracking enabled, avoid RISC MMIO CFG/GPR writes while a wait-gate barrier may be pending.
 * @note WAIT -> TDMA -> POP/PUSH ordering: PUSH_TILES and POP_TILES do not check the wait-gate
 *       stall. After `wait_tiles` or `wait_free` on a counter, issue at least one stalled TDMA op
 *       (UNPACR/PACR, or DMANOP/UNPACR_NOP in directed tests) before issuing the matching `pop` or
 *       `push` on the same counter, or the wait can resolve prematurely.
 * @note MMIO vs Tensix ordering: do not mix `mmio().post()` / `mmio().ack()` with in-flight Tensix
 *       `push()` / `pop()` on the same counter (MMIO updates bypass the Tensix push/pop queues and
 *       can desynchronize the wait gate's in-flight accounting). MMIO reads/writes at
 *       `TILE_COUNTERS_BASE` are not ordered behind queued Tensix PUSH_TILES/POP_TILES; drain
 *       with `hal::sync::wait::mop_expander_idle()` followed by `hal::sync::wait::thread_idle()`
 *       before polling MMIO after Tensix counter updates.
 */
namespace hal::tiles
{

/** @brief Total number of Quasar hardware tile counters (`counter<0..31>()`). */
inline constexpr std::uint32_t COUNTER_COUNT = 32u;

/** @brief Number of tile counters connected to the overlay channel (`C0..C15`). */
inline constexpr std::uint32_t OVERLAY_COUNTER_COUNT = 16u;

/** @brief Maximum 10-bit tile count accepted by WAIT_TILES, WAIT_FREE, PUSH_TILES, and POP_TILES (`0x3ff`). */
inline constexpr std::uint32_t INSTRN_TILES_MAX = (1u << 10u) - 1u;

/**
 * @brief Maximum 16-bit register value for MMIO tile-counter accesses (`0xffff`).
 *
 * @note Although capacity, posted, and acked are 16-bit registers, hardware `tiles_available` and
 *       `space_available` are 15-bit unsigned differences clamped to 0 when negative; configuring
 *       capacity `> MMIO_AVAIL_MAX` or exceeding `MMIO_AVAIL_MAX` outstanding tiles wraps the
 *       difference and clamps availability/space to 0.
 */
inline constexpr std::uint32_t MMIO_TILES_MAX = (1u << 16u) - 1u;

/** @brief Maximum 15-bit observable value of hardware `tiles_available` / `space_available` (`0x7fff`). */
inline constexpr std::uint32_t MMIO_AVAIL_MAX = (1u << 15u) - 1u;

/**
 * @brief 2-bit packer write-done wait mask for PUSH_TILES (`{Packer1, Packer0}`).
 *
 * When a bit is set, PUSH_TILES delays posting tiles until older L1 writes started on that
 * packer have finished writing to L1 (without flushing the packer pipeline). @ref None posts
 * immediately without waiting for any packer.
 */
enum class PackerMask : std::uint8_t
{
    None    = 0u,
    Packer0 = 1u << 0,
    Packer1 = 1u << 1,
    All     = Packer0 | Packer1,
};

inline constexpr PackerMask operator|(const PackerMask lhs, const PackerMask rhs)
{
    return static_cast<PackerMask>(hal::to_underlying(lhs) | hal::to_underlying(rhs));
}

inline constexpr PackerMask operator&(const PackerMask lhs, const PackerMask rhs)
{
    return static_cast<PackerMask>(hal::to_underlying(lhs) & hal::to_underlying(rhs));
}

/**
 * @brief 3-bit unpacker read-done wait mask for POP_TILES (`{Unpacker2, Unpacker1, Unpacker0}`).
 *
 * When a bit is set, POP_TILES delays acknowledging tiles until older L1 reads started on that
 * unpacker have finished reading from L1 (without flushing the unpacker pipeline). @ref None
 * acknowledges immediately without waiting for any unpacker.
 */
enum class UnpackerMask : std::uint8_t
{
    None       = 0u,
    Unpacker0  = 1u << 0,
    Unpacker1  = 1u << 1,
    Unpacker2  = 1u << 2,
    Unpacker01 = Unpacker0 | Unpacker1,
    All        = Unpacker0 | Unpacker1 | Unpacker2,
};

inline constexpr UnpackerMask operator|(const UnpackerMask lhs, const UnpackerMask rhs)
{
    return static_cast<UnpackerMask>(hal::to_underlying(lhs) | hal::to_underlying(rhs));
}

inline constexpr UnpackerMask operator&(const UnpackerMask lhs, const UnpackerMask rhs)
{
    return static_cast<UnpackerMask>(hal::to_underlying(lhs) & hal::to_underlying(rhs));
}

class TileCounter;

namespace detail
{
inline constexpr std::uint32_t COUNTER_STRIDE_SHIFT = 5u; // 32 bytes (8 x 32-bit words) per counter.
inline constexpr std::uint32_t RESET_WORD           = 1u;
inline constexpr std::uint32_t POSTED_WORD          = 2u; // Write: atomic add posted; Read: tiles_available.
inline constexpr std::uint32_t ACKED_WORD           = 3u; // Write: atomic add acked;  Read: space_available.
inline constexpr std::uint32_t CAPACITY_WORD        = 4u;

constexpr bool is_valid(const PackerMask mask)
{
    return hal::to_underlying(mask) <= hal::to_underlying(PackerMask::All);
}

constexpr bool is_valid(const UnpackerMask mask)
{
    return hal::to_underlying(mask) <= hal::to_underlying(UnpackerMask::All);
}

constexpr TileCounter make_counter(std::uint32_t id);
} // namespace detail

/**
 * @brief Lightweight handle to one of Quasar's 32 hardware tile counters (`counter<0..31>()`).
 *
 * Holds only a 32-bit counter index so runtime handles pass in one RISC-V register without
 * narrowing overhead, while compile-time handles (@ref C0 .. @ref C31) fold to immediate `TTI_*`
 * instructions. Use @ref operation for `constexpr` instruction encoding and @ref mmio for direct
 * RISC MMIO access at `TILE_COUNTERS_BASE`.
 */
class TileCounter
{
public:
    /** @brief Encode flow-control instructions for this counter without issuing them. */
    class Operations
    {
    public:
        /** @brief Encode WAIT_TILES stalling @p Targets until at least @p num_tiles are available. */
        template <hal::sync::StallTarget Targets>
        constexpr __attribute__((always_inline)) hal::Operation wait_tiles(const std::uint32_t num_tiles) const
        {
            static_assert(
                hal::sync::detail::is_valid(Targets),
                "Quasar WAIT_TILES target mask must be non-zero and fit in nine bits (bit 4 valid only in StallTarget::All)");
            hal::detail::require(num_tiles <= INSTRN_TILES_MAX, "WAIT_TILES num_tiles must fit in 10 bits (<= INSTRN_TILES_MAX)");
            return hal::detail::make_operation(TT_OP_WAIT_TILES(hal::to_underlying(Targets), num_tiles, id_));
        }

        /** @brief Encode WAIT_FREE stalling @p Targets until at least @p num_tiles of free space are available. */
        template <hal::sync::StallTarget Targets>
        constexpr __attribute__((always_inline)) hal::Operation wait_free(const std::uint32_t num_tiles) const
        {
            static_assert(
                hal::sync::detail::is_valid(Targets),
                "Quasar WAIT_FREE target mask must be non-zero and fit in nine bits (bit 4 valid only in StallTarget::All)");
            hal::detail::require(num_tiles <= INSTRN_TILES_MAX, "WAIT_FREE num_tiles must fit in 10 bits (<= INSTRN_TILES_MAX)");
            return hal::detail::make_operation(TT_OP_WAIT_FREE(hal::to_underlying(Targets), num_tiles, id_));
        }

        /** @brief Encode PUSH_TILES posting @p num_tiles after older L1 writes on @p WaitFor complete. */
        template <PackerMask WaitFor>
        constexpr __attribute__((always_inline)) hal::Operation push(const std::uint32_t num_tiles) const
        {
            static_assert(detail::is_valid(WaitFor), "PUSH_TILES PackerMask must fit in two bits (Packer0 / Packer1)");
            hal::detail::require(num_tiles <= INSTRN_TILES_MAX, "PUSH_TILES num_tiles must fit in 10 bits (<= INSTRN_TILES_MAX)");
            return hal::detail::make_operation(TT_OP_PUSH_TILES(hal::to_underlying(WaitFor), num_tiles, id_));
        }

        /** @brief Encode POP_TILES acknowledging @p num_tiles after older L1 reads on @p WaitFor complete. */
        template <UnpackerMask WaitFor>
        constexpr __attribute__((always_inline)) hal::Operation pop(const std::uint32_t num_tiles) const
        {
            static_assert(detail::is_valid(WaitFor), "POP_TILES UnpackerMask must fit in three bits (Unpacker0 / Unpacker1 / Unpacker2)");
            hal::detail::require(num_tiles <= INSTRN_TILES_MAX, "POP_TILES num_tiles must fit in 10 bits (<= INSTRN_TILES_MAX)");
            return hal::detail::make_operation(TT_OP_POP_TILES(hal::to_underlying(WaitFor), num_tiles, id_));
        }

    private:
        constexpr explicit Operations(const std::uint32_t id) : id_(id)
        {
        }

        std::uint32_t id_;
        friend class TileCounter;
    };

    /**
     * @brief TRISC MMIO view for this tile counter at `TILE_COUNTERS_BASE`.
     *
     * Interrupt threshold registers are omitted because tile-counter interrupts are not wired on
     * the Tensix TRISC side.
     *
     * @note Asymmetric read/write registers: writing `post` or `ack` atomically adds to posted/acked
     *       counts, whereas reading `tiles_available` or `space_available` returns live occupancy
     *       and live free space, not cumulative totals.
     * @note Not ordered behind queued Tensix PUSH_TILES/POP_TILES; drain with
     *       `hal::sync::wait::mop_expander_idle()` followed by `hal::sync::wait::thread_idle()`
     *       before polling after Tensix updates.
     */
    class Mmio
    {
    public:
        /** @brief Reset posted and acked counts to 0 (preserves configured capacity). */
        inline __attribute__((always_inline)) void reset() const
        {
            regs()[detail::RESET_WORD] = 1u;
        }

        /**
         * @brief Program this counter's buffer capacity (`0..MMIO_AVAIL_MAX`).
         *
         * @note Hardware `tiles_available` and `space_available` (used by both MMIO reads and
         *       WAIT_TILES / WAIT_FREE) are 15-bit differences clamped to 0 when negative, so
         *       capacities `>= 0x8000` wrap and clamp free space to 0.
         */
        inline __attribute__((always_inline)) void set_capacity(const std::uint32_t tile_capacity) const
        {
            hal::detail::require(tile_capacity <= MMIO_AVAIL_MAX, "Tile counter capacity must fit in 15 bits (<= MMIO_AVAIL_MAX)");
            regs()[detail::CAPACITY_WORD] = tile_capacity;
        }

        /** @brief Read this counter's configured 16-bit buffer capacity. */
        [[nodiscard]] inline __attribute__((always_inline)) std::uint16_t capacity() const
        {
            return static_cast<std::uint16_t>(regs()[detail::CAPACITY_WORD]);
        }

        /**
         * @brief Atomically add @p num_tiles to posted via MMIO (`0..MMIO_TILES_MAX`).
         *
         * @note Bypasses the Tensix PUSH_TILES queue; do not mix with in-flight Tensix `push()`.
         */
        inline __attribute__((always_inline)) void post(const std::uint32_t num_tiles) const
        {
            hal::detail::require(num_tiles <= MMIO_TILES_MAX, "Tile counter MMIO post count must fit in 16 bits (<= MMIO_TILES_MAX)");
            regs()[detail::POSTED_WORD] = num_tiles;
        }

        /**
         * @brief Atomically add @p num_tiles to acked via MMIO (`0..MMIO_TILES_MAX`).
         *
         * @note Bypasses the Tensix POP_TILES queue; do not mix with in-flight Tensix `pop()`.
         */
        inline __attribute__((always_inline)) void ack(const std::uint32_t num_tiles) const
        {
            hal::detail::require(num_tiles <= MMIO_TILES_MAX, "Tile counter MMIO ack count must fit in 16 bits (<= MMIO_TILES_MAX)");
            regs()[detail::ACKED_WORD] = num_tiles;
        }

        /** @brief Read live tiles available (occupancy), not cumulative posted. */
        [[nodiscard]] inline __attribute__((always_inline)) std::uint16_t tiles_available() const
        {
            return static_cast<std::uint16_t>(regs()[detail::POSTED_WORD]);
        }

        /** @brief Read live free tile slots available, not cumulative acked. */
        [[nodiscard]] inline __attribute__((always_inline)) std::uint16_t space_available() const
        {
            return static_cast<std::uint16_t>(regs()[detail::ACKED_WORD]);
        }

        /**
         * @brief Block the calling RISC polling MMIO until at least @p num_tiles are available.
         *
         * @note Drain prior Tensix POP_TILES with `hal::sync::wait::mop_expander_idle()` followed by
         *       `hal::sync::wait::thread_idle()` before calling, and call `hal::sync::fence::memory()`
         *       before RISC L1 reads of the received tiles.
         */
        inline __attribute__((always_inline)) void wait_tiles(const std::uint32_t num_tiles) const
        {
            hal::detail::require(num_tiles <= MMIO_AVAIL_MAX, "Tile counter MMIO wait_tiles count must fit in 15 bits (<= MMIO_AVAIL_MAX)");
            volatile std::uint32_t *const reg = &regs()[detail::POSTED_WORD];
            while (static_cast<std::uint16_t>(*reg) < num_tiles)
            {
            }
        }

        /**
         * @brief Block the calling RISC polling MMIO until at least @p num_tiles of free space are available.
         *
         * @note Drain prior Tensix PUSH_TILES with `hal::sync::wait::mop_expander_idle()` followed by
         *       `hal::sync::wait::thread_idle()` before calling.
         */
        inline __attribute__((always_inline)) void wait_free(const std::uint32_t num_tiles) const
        {
            hal::detail::require(num_tiles <= MMIO_AVAIL_MAX, "Tile counter MMIO wait_free count must fit in 15 bits (<= MMIO_AVAIL_MAX)");
            volatile std::uint32_t *const reg = &regs()[detail::ACKED_WORD];
            while (static_cast<std::uint16_t>(*reg) < num_tiles)
            {
            }
        }

    private:
        constexpr explicit Mmio(const std::uint32_t id) : id_(id)
        {
        }

        inline __attribute__((always_inline)) volatile std::uint32_t *regs() const
        {
            const std::uintptr_t offset = static_cast<std::uintptr_t>(id_) << detail::COUNTER_STRIDE_SHIFT;
            return reinterpret_cast<volatile std::uint32_t *>(static_cast<std::uintptr_t>(TILE_COUNTERS_BASE) + offset);
        }

        std::uint32_t id_;
        friend class TileCounter;
    };

    /** @brief Return the underlying hardware counter index (`0..31`). */
    constexpr std::uint32_t id() const
    {
        return id_;
    }

    /** @brief Return an encoding view for this tile counter. */
    constexpr Operations operation() const
    {
        return Operations {id_};
    }

    /** @brief Return a TRISC MMIO access view for this tile counter. */
    constexpr Mmio mmio() const
    {
        return Mmio {id_};
    }

    /** @brief Stall @p Targets in the wait gate until at least @p num_tiles are available (WAIT_TILES). */
    template <hal::sync::StallTarget Targets>
    inline __attribute__((always_inline)) void wait_tiles(const std::uint32_t num_tiles) const
    {
        hal::run(operation().wait_tiles<Targets>(num_tiles));
    }

    /** @brief Stall @p Targets in the wait gate until at least @p num_tiles of free space are available (WAIT_FREE). */
    template <hal::sync::StallTarget Targets>
    inline __attribute__((always_inline)) void wait_free(const std::uint32_t num_tiles) const
    {
        hal::run(operation().wait_free<Targets>(num_tiles));
    }

    /** @brief Post @p num_tiles after older L1 writes on @p WaitFor complete (PUSH_TILES). */
    template <PackerMask WaitFor>
    inline __attribute__((always_inline)) void push(const std::uint32_t num_tiles) const
    {
        hal::run(operation().push<WaitFor>(num_tiles));
    }

    /** @brief Acknowledge @p num_tiles after older L1 reads on @p WaitFor complete (POP_TILES). */
    template <UnpackerMask WaitFor>
    inline __attribute__((always_inline)) void pop(const std::uint32_t num_tiles) const
    {
        hal::run(operation().pop<WaitFor>(num_tiles));
    }

    constexpr bool operator==(const TileCounter rhs) const
    {
        return id_ == rhs.id_;
    }

    constexpr bool operator!=(const TileCounter rhs) const
    {
        return id_ != rhs.id_;
    }

private:
    constexpr explicit TileCounter(const std::uint32_t id) : id_(id)
    {
    }

    std::uint32_t id_;

    friend constexpr TileCounter detail::make_counter(std::uint32_t id);
    friend constexpr TileCounter counter(std::uint32_t index);
};

namespace detail
{
constexpr TileCounter make_counter(const std::uint32_t id)
{
    return TileCounter {id};
}
} // namespace detail

/** @brief Construct a checked @ref TileCounter handle from a runtime or compile-time index in `[0, 31]`. */
constexpr __attribute__((always_inline)) TileCounter counter(const std::uint32_t index)
{
    hal::detail::require(index < COUNTER_COUNT, "Tile counter index must be in [0, 31]");
    return TileCounter {index};
}

/** @brief Construct a compile-time-checked @ref TileCounter handle `counter<0..31>()`. */
template <std::uint32_t Index>
inline constexpr __attribute__((always_inline)) TileCounter counter()
{
    static_assert(Index < COUNTER_COUNT, "Tile counter index must be in [0, 31]");
    return detail::make_counter(Index);
}

} // namespace hal::tiles
