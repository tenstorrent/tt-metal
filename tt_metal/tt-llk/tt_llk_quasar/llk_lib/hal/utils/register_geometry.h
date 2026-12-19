// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_proj_params.h"

namespace hal::register_geometry
{

/** @brief Rows per 16x16 register face. */
inline constexpr std::uint32_t ROWS_PER_FACE = 16u;

/** @brief Standard rows per SrcA or SrcB register bank (`0..63`). */
inline constexpr std::uint32_t SRC_BANK_ROWS = 64u;

/** @brief Logical Dest row capacity in 16-bit mode (`0..1023`). */
inline constexpr std::uint32_t DEST_ROWS_16B = 1024u;

/** @brief Logical Dest row capacity in 32-bit mode (`0..511`). */
inline constexpr std::uint32_t DEST_ROWS_32B = 512u;

/** @brief Total 16-row Dest faces in 16-bit mode (`0..63`). */
inline constexpr std::uint32_t DEST_FACES_16B = DEST_ROWS_16B / ROWS_PER_FACE;

/** @brief Total 16-row Dest faces in 32-bit mode (`0..31`). */
inline constexpr std::uint32_t DEST_FACES_32B = DEST_ROWS_32B / ROWS_PER_FACE;

/** @brief Bitmask of the 10-bit Dest RWC / counter-relative wrap space (`0x3ff`). */
inline constexpr std::uint32_t DEST_COUNTER_MASK = 0x3ffu;

/** @brief Maximum rows issued by one FPU operation (`8` on base Quasar, `4` on 4-row variants). */
inline constexpr std::uint32_t FPU_MATH_ROWS = MATH_ROWS;

} // namespace hal::register_geometry
