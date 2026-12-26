// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../field.h"
#include "register_layout.h"

namespace hal::cfg::detail
{

/** @brief Return whether CFG word @p addr lies in the shadowed ALU + THCON range (words 0..79). */
inline constexpr bool is_shadowed(const std::uint32_t addr)
{
    return addr < ShadowWordCount;
}

/** @brief Return the 128-bit COMMIT_SHADOW slot index in [0, 19] for a shadowed CFG word. */
inline constexpr std::uint8_t shadow_slot(const std::uint32_t addr)
{
    return static_cast<std::uint8_t>(addr / ShadowSlotWords);
}

/**
 * @brief Return the union of all defined (non-reserved/non-unused) field bit masks in CFG word @p addr.
 *
 * Used by MMIO writes to treat any write covering all defined fields of a word as a full-word
 * store (avoiding unnecessary RMW loads on unshadowed words and permitting typed full-word MMIO
 * batches on shadowed words that have reserved bits).
 */
inline constexpr std::uint32_t word_defined_mask(const std::uint32_t addr)
{
    if (addr >= CfgWordCount)
    {
        return 0u;
    }

    // Buffer Descriptor Table (32 x 4 words: 108..235).
    if (addr >= 108u && addr <= 235u)
    {
        switch ((addr - 108u) & 3u)
        {
            case 0u:
            case 1u:
                return 0x0fffffffu;
            case 2u:
                return 0x0000ffffu;
            default:
                return 0x00000000u;
        }
    }

    // Per-TRISC global tables (words 236..375).
    if (addr >= 236u)
    {
        if (addr <= 239u)
        {
            return 0x00001fffu; // *_DEST_DVALID_CTRL
        }
        if (addr <= 243u)
        {
            return 0x803fffffu; // CFG_WATCHPOINTS[0..3]
        }
        if (addr <= 251u)
        {
            return 0x00000001u; // DISABLE_IMPLIED_SRCA/B_FMT
        }
        if (addr <= 255u)
        {
            return 0x0000001fu; // SFPU_DEST_FMT
        }
        if (addr <= 263u)
        {
            return 0x00000003u; // CLR_DVALID, FIDELITY_BASE
        }
        if (addr <= 295u)
        {
            return 0x0000ffffu; // ADDR_MOD_AB
        }
        if (addr <= 327u)
        {
            return 0x00000003u; // ADDR_MOD_AB2
        }
        if (addr <= 359u)
        {
            return 0x0000ffffu; // ADDR_MOD_DST
        }
        if (addr <= 363u)
        {
            return 0x000003ffu; // SFPU_STACK
        }
        if (addr <= 367u)
        {
            return 0x000000ffu; // PERF_CNT_CMD
        }
        return 0x00000001u; // ENABLE_ACC_STATS, FP16A_FORCE (368..375)
    }

    // ALU (0..11), THCON (12..79), and low GLOBAL (80..107).
    switch (addr)
    {
        case 0u:
            return 0x07ffffffu;
        case 1u:
            return 0x7ffffff9u;
        case 2u:
            return 0x000007ffu;
        case 3u:
            return 0x7fffc003u;
        case 4u:
            return 0x00000001u;
        case 5u:
        case 15u:
        case 27u:
        case 39u:
        case 67u:
        case 81u:
        case 107u:
            return 0x00000000u;
        case 6u:
        case 14u:
        case 26u:
        case 38u:
            return 0x0000ffffu;
        case 7u:
        case 37u:
            return 0x0fffffffu;
        case 8u:
        case 9u:
        case 10u:
        case 11u:
            return 0x00000fffu;
        case 13u:
        case 25u:
        case 49u:
        case 50u:
            return 0x000fffffu;
        case 18u:
        case 30u:
        case 54u:
            return 0x03ffffffu;
        case 24u:
        case 65u:
            return 0x7fffffffu;
        case 36u:
            return 0x000006ffu;
        case 42u:
        case 70u:
            return 0x00000003u;
        case 48u:
            return 0x3effffffu;
        case 51u:
        case 66u:
            return 0x0003ffffu;
        case 60u:
        case 76u:
            return 0x00ffffffu;
        case 64u:
            return 0x1efff0ffu;
        case 82u:
            return 0x0001ffffu;
        case 104u:
            return 0x00000001u;
        case 105u:
            return 0x0000000fu;
        case 106u:
            return 0x0000001fu;
        default:
            return 0xffffffffu;
    }
}

/** @brief Return whether @p mask covers every defined field bit in CFG word @p addr. */
inline constexpr bool covers_defined_word(const std::uint32_t addr, const std::uint32_t mask)
{
    const std::uint32_t defined = word_defined_mask(addr);
    return mask == 0xffffffffu || (mask & defined) == defined;
}

/**
 * @brief Return whether @p field is a valid whole-word CFG anchor.
 *
 * Accepts bit-0 whole-word / multi-word Raw anchors (width a positive multiple of 32)
 * and bit-0 sole-field descriptors covering every defined bit in their word.
 */
inline constexpr bool is_whole_word_anchor(const Field& field)
{
    if (field.shamt != 0u)
    {
        return false;
    }
    if (field.width >= CfgWordBits)
    {
        return (field.width % CfgWordBits) == 0u;
    }
    const std::uint32_t defined = word_defined_mask(field.addr32());
    return defined != 0u && (field.mask() & defined) == defined;
}

} // namespace hal::cfg::detail
