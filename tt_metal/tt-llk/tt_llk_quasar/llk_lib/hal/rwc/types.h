// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../utils/helpers.h"
#include "../utils/register_geometry.h"

namespace hal::rwc
{

/** @brief Number of per-thread math address modifier slots (`addr_mod<0..7>`). */
inline constexpr std::uint32_t SLOT_COUNT = 8u;

/** @brief Maximum 10-bit counter value accepted by `SETRWC` (`0..1023`; instruction immediate is 12 bits, counters are 10 bits). */
inline constexpr std::uint32_t SETRWC_VAL_MAX = hal::register_geometry::DEST_COUNTER_MASK;

/** @brief Maximum 5-bit `SrcA` / `SrcB` increment accepted by `INCRWC` (`0..31`). */
inline constexpr std::uint32_t INCRWC_SRC_MAX = 0x1fu;

/** @brief Maximum 8-bit `Dest` increment accepted by `INCRWC` (`0..255`). */
inline constexpr std::uint32_t INCRWC_DEST_MAX = 0xffu;

/** @brief Maximum 7-bit `SrcA` / `SrcB` increment in `AddrMod` (`0..127`). */
inline constexpr std::uint32_t ADDR_MOD_SRC_INCR_MAX = 0x7fu;

/** @brief Maximum 10-bit `Dest` increment in `AddrMod` (`0..1023`, wraps modulo 1024). */
inline constexpr std::uint32_t ADDR_MOD_DEST_INCR_MAX = hal::register_geometry::DEST_COUNTER_MASK;

/** @brief Maximum 2-bit fidelity phase increment in `AddrMod` (`0..3`, wraps modulo 4). */
inline constexpr std::uint32_t ADDR_MOD_FIDELITY_INCR_MAX = 0x3u;

/** @brief Identify one of the issuing thread's eight math address modifier slots (`0..7`). */
enum class AddrModId : std::uint8_t
{
};

/** @brief Select source register banks to clear data-valid and advance bank on `SETRWC` (`clear_ab_vld`). */
enum class ClearDvalid : std::uint32_t
{
    None = 0u,
    SrcA = 1u << 0,
    SrcB = 1u << 1,
    Both = SrcA | SrcB,
};

inline constexpr ClearDvalid operator|(const ClearDvalid lhs, const ClearDvalid rhs)
{
    return static_cast<ClearDvalid>(hal::to_underlying(lhs) | hal::to_underlying(rhs));
}

inline constexpr ClearDvalid operator&(const ClearDvalid lhs, const ClearDvalid rhs)
{
    return static_cast<ClearDvalid>(hal::to_underlying(lhs) & hal::to_underlying(rhs));
}

/** @brief Assign the counter and its carriage-return shadow: `X = X_Cr = value`. */
struct Set
{
    std::uint32_t value;

    constexpr explicit __attribute__((always_inline)) Set(const std::uint32_t value) : value(value)
    {
    }
};

/** @brief Advance only the live counter: `X += value`, leaving `X_Cr` unchanged. */
struct Step
{
    std::uint32_t value;

    constexpr explicit __attribute__((always_inline)) Step(const std::uint32_t value) : value(value)
    {
    }
};

/** @brief Dest only (`AddrMod`): step the live 10-bit Dest counter backward modulo 1024. */
struct StepBack
{
    std::uint32_t amount;

    constexpr explicit __attribute__((always_inline)) StepBack(const std::uint32_t amount) : amount(amount)
    {
    }
};

/** @brief Advance the carriage-return shadow and reload the live counter: `X = X_Cr = X_Cr + value`. */
struct AdvanceCr
{
    std::uint32_t value;

    constexpr explicit __attribute__((always_inline)) AdvanceCr(const std::uint32_t value = 0u) : value(value)
    {
    }
};

/** @brief Reload the live counter from its carriage-return shadow: `X = X_Cr` (shorthand for `AdvanceCr(0)`). */
struct Rewind
{
};

/** @brief Reset the counter and its carriage-return shadow (or fidelity phase) to 0. */
struct Clear
{
};

/** @brief Dest only: advance the live Dest counter and save to CR (`Dest = Dest_Cr = (Dest + value) mod 1024`). */
struct Save
{
    std::uint32_t value;

    constexpr explicit __attribute__((always_inline)) Save(const std::uint32_t value = 0u) : value(value)
    {
    }
};

namespace detail
{

constexpr bool is_valid(const AddrModId id)
{
    return hal::to_underlying(id) < SLOT_COUNT;
}

constexpr bool is_valid(const ClearDvalid clear)
{
    return hal::to_underlying(clear) <= hal::to_underlying(ClearDvalid::Both);
}

} // namespace detail

} // namespace hal::rwc
