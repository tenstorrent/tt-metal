// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// offsets source: tt_metal/tt-llk/tt_llk_quasar/common/inc/cfg_defines.h
#pragma once

#include <cstdint>
#include <type_traits>

#include "../utils/helpers.h"
#include "../utils/validate.h"
#include "ckernel_trisc_id.h"
#include "detail/for_each.h"

namespace hal::cfg
{

/** @brief Bit width of every Quasar CFG register word. */
inline constexpr std::uint32_t CfgWordBits = 32u;

/** @brief Number of compute TRISC threads per Quasar Tensix NEO core. */
inline constexpr std::uint32_t TriscThreadCount = 4u;

/** @brief Identifies one of the four compute TRISC threads within a Quasar NEO core. */
enum class Thread : std::uint8_t
{
    Unpack = 0,
    Math   = 1,
    Pack   = 2,
    Sfpu   = 3
};

/** @brief NEO-local thread enumerator of the TRISC being compiled. */
inline constexpr Thread CurrentThread = static_cast<Thread>(ckernel::TRISC_ID);

/**
 * @brief A self-contained Quasar 32-bit CFG field or multi-word Raw anchor descriptor.
 */
struct Field
{
    std::uint32_t word;  ///< Absolute 32-bit CFG word address in [0, 375].
    std::uint32_t shamt; ///< Bit offset within the word (0 for multi-word anchors).
    std::uint32_t width; ///< Field width in bits.

    /** @brief CFG word address containing the field (or first word for a multi-word anchor). */
    constexpr std::uint32_t addr32() const
    {
        return word;
    }

    /** @brief Bit mask selecting the field within its CFG word (valid for width <= 32). */
    constexpr std::uint32_t mask() const
    {
        return width >= CfgWordBits ? 0xffffffffu : (((std::uint32_t {1} << width) - 1u) << shamt);
    }
};

namespace detail
{

/** @brief Table of Count consecutive single-field CFG words starting at BaseWord. */
template <std::uint32_t BaseWord, std::uint32_t Shamt, std::uint32_t Width, std::uint32_t Count>
class IndexedFieldTable
{
public:
    constexpr Field operator[](const std::uint32_t index) const
    {
        hal::detail::require(index < Count, "CFG descriptor index out of range");
        return Field {BaseWord + index, Shamt, Width};
    }

    template <typename Function>
    constexpr void forEach(Function&& function) const
    {
        for_each_index<Count>(static_cast<Function&&>(function));
    }
};

/** @brief Per-TRISC table of 4 consecutive single-field CFG words (Unpack, Math, Pack, Sfpu) starting at BaseWord. */
template <std::uint32_t BaseWord, std::uint32_t Shamt, std::uint32_t Width>
class ThreadFieldTable
{
public:
    constexpr Field operator[](const std::uint32_t thread) const
    {
        hal::detail::require(thread < TriscThreadCount, "CFG thread index must be in [0, 3]");
        return Field {BaseWord + thread, Shamt, Width};
    }

    constexpr Field operator[](const Thread thread) const
    {
        return (*this)[hal::to_underlying(thread)];
    }

    template <typename Function>
    constexpr void forEach(Function&& function) const
    {
        for_each_index<TriscThreadCount>(static_cast<Function&&>(function));
    }
};

/** @brief Per-TRISC table of 4 multi-field register entries (Unpack, Math, Pack, Sfpu) built on the fly via Factory. */
template <typename Entry, Entry (*Factory)(std::uint32_t)>
class ThreadEntryTable
{
public:
    constexpr Entry operator[](const std::uint32_t thread) const
    {
        hal::detail::require(thread < TriscThreadCount, "CFG thread index must be in [0, 3]");
        return Factory(thread);
    }

    constexpr Entry operator[](const Thread thread) const
    {
        return (*this)[hal::to_underlying(thread)];
    }

    template <typename Function>
    constexpr void forEach(Function&& function) const
    {
        for_each_index<TriscThreadCount>(static_cast<Function&&>(function));
    }
};

} // namespace detail

/**
 * @brief Extract field F from a 32-bit CFG register word, shifted down to bit zero.
 *
 * @tparam F: Field descriptor selecting the bits to extract.
 * @param word: Complete 32-bit CFG word.
 * @return Field value shifted down to bit zero.
 */
template <Field F>
inline constexpr std::uint32_t extract(const std::uint32_t word)
{
    static_assert(F.width <= CfgWordBits, "field wider than 32b cannot be extracted from a single value");
    static_assert(F.shamt + F.width <= CfgWordBits, "field crosses a CFG word boundary");

    return (word & F.mask()) >> F.shamt;
}

} // namespace hal::cfg
