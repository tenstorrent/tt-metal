// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Gap: the Dest size constants (tensix_types.h) and the L1 address form the unpackers and packers take.

#include <cstdint>

#include "tensix_types.h"

namespace llk::platform
{

inline constexpr std::uint32_t dest_rows_16bit = DEST_REGISTER_FULL_SIZE; // 1024 rows of 16-bit datums
inline constexpr std::uint32_t dest_half_rows  = DEST_REGISTER_HALF_SIZE; // 512

// Unpackers and packers take L1 addresses in 16-byte words, minus one (as tt-metal's buffer pointers feed them).
constexpr std::uint32_t l1_word_address(const std::uint32_t byte_address)
{
    return (byte_address >> 4) - 1;
}

} // namespace llk::platform
