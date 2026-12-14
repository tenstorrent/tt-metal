// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "utils/helpers.h"

#ifndef COMPILE_FOR_TRISC
#error "COMPILE_FOR_TRISC must be defined for Quasar compute (TRISC) builds"
#endif

namespace hal
{

/** @brief Number of compute TRISC threads per Quasar Tensix NEO core. */
inline constexpr std::uint32_t TriscThreadCount = 4u;

static_assert(COMPILE_FOR_TRISC >= 0 && COMPILE_FOR_TRISC < 16, "COMPILE_FOR_TRISC must be a Quasar compute processor id in [0, 15]");

/**
 * @brief Identifies one of the four compute TRISC threads within a Quasar NEO core.
 */
enum class Thread : std::uint8_t
{
    Unpack = 0,
    Math   = 1,
    Pack   = 2,
    Sfpu   = 3
};

/** @brief NEO-local thread enumerator of the TRISC being compiled. */
inline constexpr Thread CurrentThread = static_cast<Thread>(static_cast<std::uint32_t>(COMPILE_FOR_TRISC) % TriscThreadCount);

/** @brief Return whether @p thread is a valid Thread enumerator (Unpack, Math, Pack, or Sfpu). */
inline constexpr bool is_valid(const Thread thread)
{
    return hal::to_underlying(thread) < TriscThreadCount;
}

} // namespace hal
