// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "helpers.h"

namespace hal
{

/**
 * @brief Select one of the thread's address modifiers, the ADDR_MOD sections an instruction applies to its counters.
 *
 * The Matrix Unit operations (hal::fpu, hal::move, hal::tensix_registers) select one of the eight math
 * address modifiers. A packer transfer (hal::pack) selects one of its own four, AddrMod0 to AddrMod3. Program a
 * modifier's increments with the hal::cfg AddrMod fields, whose section Sec::S0 to Sec::S7 matches AddrMod0 to AddrMod7.
 */
enum class AddressModifier : std::uint8_t
{
    AddrMod0,
    AddrMod1,
    AddrMod2,
    AddrMod3,
    AddrMod4,
    AddrMod5,
    AddrMod6,
    AddrMod7
};

namespace detail
{

/** @brief Return whether a value names one of the eight address modifiers. */
constexpr bool is_valid(const AddressModifier modifier)
{
    return hal::to_underlying(modifier) < 8u;
}

// The field value keeps the 8-bit type the encoders always took, so the instruction words fold as before.
/** @brief Return the address modifier's instruction field value. */
constexpr std::uint8_t value(const AddressModifier modifier)
{
    return hal::to_underlying(modifier);
}

} // namespace detail

} // namespace hal
