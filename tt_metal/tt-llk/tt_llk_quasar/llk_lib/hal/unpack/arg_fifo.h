// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../tdma/buffer_descriptor.h"
#include "../utils/helpers.h"
#include "../utils/validate.h"
#include "tensix_types.h"
#include "tt_t6_trisc_map.h"
#include "types.h"

namespace hal::unpack
{

/** @brief Maximum 8-bit tile index in an argument-FIFO Mode 0 override (`0..255`). */
inline constexpr std::uint32_t ARG_FIFO_TILE_MAX = 0xffu;

/** @brief Maximum 2-bit face index in an argument-FIFO Mode 0 override (`0..3`). */
inline constexpr std::uint32_t ARG_FIFO_FACE_MAX = 0x3u;

/** @brief Maximum 4-bit row index in an argument-FIFO Mode 0 override (`0..15`). */
inline constexpr std::uint32_t ARG_FIFO_ROW_MAX = 0xfu;

/** @brief Maximum number of 32-bit entries pushed by one 128-bit vector store to the argument FIFO. */
inline constexpr std::uint32_t ARG_FIFO_MAX_VECTOR_WORDS = 4u;

/**
 * @brief Argument-FIFO Mode 0 entry (`ArgFifoMode = 0`): source tile, face, and row index override.
 *
 * Overrides absolute source indices on non-increment `TILE`, `FACE`, `ROW`, and `UNPACR_TILE_MISC`
 * row-broadcast instructions (where it overrides `src_tile` as well as `{src_face, src_row}`)
 * when `THCON_UNPACKER*_REG0.EnableArgFifo` is set.
 */
struct IndexOverride
{
    std::uint32_t tile = 0u; ///< Source tile index (`0..255`).
    std::uint32_t face = 0u; ///< Source face index (`0..3`).
    std::uint32_t row  = 0u; ///< Source row index (`0..15`).
};

/**
 * @brief Argument-FIFO Mode 1 entry (`ArgFifoMode = 1`): L1 tile address and format override.
 *
 * Overrides the L1 source address and format on non-increment whole-tile `TILE` instructions
 * (`UNPACR{0,1,2,_DEST}_TILE`) when `THCON_UNPACKER*_REG0.EnableArgFifo` and `ArgFifoMode = 1`
 * are set. Mode 1 is not supported on `FACE`, `ROW`, or `UNPACR_TILE_MISC`.
 */
struct AddressOverride
{
    std::uint32_t l1_addr_16b = 0u;                  ///< L1 address in 16-byte units (`<= hal::tdma::L1_ADDR_16B_MAX`).
    DataFormat format         = DataFormat::Float32; ///< Hardware-legal Quasar L1 data format.
};

/** @brief Pack an @ref IndexOverride into the 32-bit Mode 0 argument-FIFO word. */
constexpr std::uint32_t encode(const IndexOverride entry)
{
    hal::detail::require(entry.tile <= ARG_FIFO_TILE_MAX, "ArgFifo IndexOverride tile must be in [0, 255]");
    hal::detail::require(entry.face <= ARG_FIFO_FACE_MAX, "ArgFifo IndexOverride face must be in [0, 3]");
    hal::detail::require(entry.row <= ARG_FIFO_ROW_MAX, "ArgFifo IndexOverride row must be in [0, 15]");
    return (entry.row << 10u) | (entry.face << 8u) | entry.tile;
}

/** @brief Pack an @ref AddressOverride into the 32-bit Mode 1 argument-FIFO word. */
constexpr std::uint32_t encode(const AddressOverride entry)
{
    hal::detail::require(
        entry.l1_addr_16b <= hal::tdma::L1_ADDR_16B_MAX, "ArgFifo AddressOverride l1_addr_16b must lie within Quasar L1 (<= hal::tdma::L1_ADDR_16B_MAX)");
    hal::detail::require(hal::tdma::is_valid_l1_format(entry.format), "ArgFifo AddressOverride format must be a valid Quasar L1 DataFormat");
    return (static_cast<std::uint32_t>(hal::to_underlying(entry.format)) << 20u) | entry.l1_addr_16b;
}

namespace detail
{

inline constexpr std::uintptr_t ARG_FIFO_VECTOR_STRIDE_BYTES = 0x10u;
inline constexpr std::uintptr_t ARG_FIFO_STATUS_CLEAR_OFFSET = 0x80u;

constexpr std::uintptr_t arg_fifo_base(const Engine engine)
{
    switch (engine)
    {
        case Engine::Unpacker0:
            return UNPACKER_ARG_MAILBOX_BASE0;
        case Engine::Unpacker1:
            return UNPACKER_ARG_MAILBOX_BASE1;
        default:
            return UNPACKER_ARG_MAILBOX_BASE2;
    }
}

} // namespace detail

/**
 * @brief Zero-size TRISC MMIO handle to one unpacker engine's private 8-deep argument FIFO.
 *
 * Each TRISC owns an independent 8-entry argument FIFO per unpacker engine
 * (`UNPACKER_ARG_MAILBOX_BASE0..2`). `Unpacker0` (including `.to_dest()` and `.to_metadata()`)
 * shares `ArgFifo<Engine::Unpacker0>`.
 *
 * @tparam Eng: Physical unpacker engine (@ref Engine::Unpacker0, Unpacker1, or Unpacker2).
 *
 * @note Enable/disable and Mode 0 vs. Mode 1 selection are programmed via `hal::cfg::Unpacker*.Reg0`
 *       (`EnableArgFifo`, `ArgFifoMode`) so callers can coalesce them with sibling Reg0 fields.
 * @note Scalar `push` / `push_raw` write to `BASE + 0x30` (`vector_write_port<1>()`) so a single
 *       32-bit store pushes exactly 1 entry on both vector-capable TRISC0 and scalar TRISC1..3.
 *       Use `vector_write_port<Count>()` (`Count` in `[1, 4]`) only with 128-bit RVV vector stores
 *       on TRISC0; a scalar store to a `Count > 1` port on TRISC0 pushes `Count` entries.
 * @note MMIO `is_empty()` and `clear()` are not ordered behind queued Tensix/MOP unpack instructions;
 *       drain the unpacker / MOP pipeline before polling `is_empty()` or flushing with `clear()`.
 */
template <Engine Eng>
class ArgFifo
{
    static_assert(detail::is_valid(Eng), "ArgFifo Engine must be Unpacker0, Unpacker1, or Unpacker2");

    static inline __attribute__((always_inline)) volatile std::uint32_t* status_clear_port()
    {
        return reinterpret_cast<volatile std::uint32_t*>(base_address() + detail::ARG_FIFO_STATUS_CLEAR_OFFSET);
    }

public:
    /** @brief Return the physical @ref Engine owning this argument FIFO. */
    static constexpr Engine engine()
    {
        return Eng;
    }

    /** @brief Return the MMIO base address (`UNPACKER_ARG_MAILBOX_BASE{0,1,2}`) for this engine. */
    static constexpr std::uintptr_t base_address()
    {
        return detail::arg_fifo_base(Eng);
    }

    /**
     * @brief Return the 16-byte-aligned MMIO write port that pushes @p Count 32-bit entries per vector store.
     *
     * On vector-capable TRISC0, `Count = 4` maps to `BASE + 0x00`, `3` to `BASE + 0x10`,
     * `2` to `BASE + 0x20`, and `1` to `BASE + 0x30`. On scalar TRISC1..3 every port pushes 1 word.
     *
     * @tparam Count: Required number of valid 32-bit words per store (`1..4`).
     * @note For scalar 32-bit writes, use @ref push or @ref push_raw instead of `vector_write_port`.
     */
    template <std::uint32_t Count>
    static inline __attribute__((always_inline)) volatile std::uint32_t* vector_write_port()
    {
        static_assert(Count >= 1u && Count <= ARG_FIFO_MAX_VECTOR_WORDS, "ArgFifo vector_write_port Count must be in [1, 4]");
        return reinterpret_cast<volatile std::uint32_t*>(base_address() + (ARG_FIFO_MAX_VECTOR_WORDS - Count) * detail::ARG_FIFO_VECTOR_STRIDE_BYTES);
    }

    /** @brief Push one raw 32-bit argument-FIFO word (safe single-word push on all TRISCs). */
    inline __attribute__((always_inline)) void push_raw(const std::uint32_t word) const
    {
        *vector_write_port<1u>() = word;
    }

    /** @brief Encode and push one Mode 0 @ref IndexOverride entry. */
    inline __attribute__((always_inline)) void push(const IndexOverride entry) const
    {
        push_raw(encode(entry));
    }

    /** @brief Encode and push one Mode 1 @ref AddressOverride entry. */
    inline __attribute__((always_inline)) void push(const AddressOverride entry) const
    {
        push_raw(encode(entry));
    }

    /** @brief Return whether this TRISC's argument FIFO for @p Eng is currently empty. */
    [[nodiscard]] inline __attribute__((always_inline)) bool is_empty() const
    {
        return (*status_clear_port() & 1u) != 0u;
    }

    /** @brief Flush all queued entries from this TRISC's argument FIFO for @p Eng. */
    inline __attribute__((always_inline)) void clear() const
    {
        *status_clear_port() = 0u;
    }
};

/** @brief Generic accessor for unpacker engine @p Eng's argument FIFO handle. */
template <Engine Eng>
inline constexpr ArgFifo<Eng> arg_fifo {};

} // namespace hal::unpack
