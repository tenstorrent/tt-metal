// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

// A 512-channel KV row. Two identical exponent arrays allow aligned reads at
// either half of a 64-byte line. Each data byte holds the even channel in the
// low nibble and the odd channel in the high nibble, both sign-magnitude.
namespace bfp4_row {
constexpr uint32_t CHANNELS = 512;
constexpr uint32_t GROUP_SIZE = 16;
constexpr uint32_t EXP_BYTES = CHANNELS / GROUP_SIZE;
constexpr uint32_t DATA_OFFSET = 2 * EXP_BYTES;
constexpr uint32_t GROUP_BYTES = GROUP_SIZE / 2;
constexpr uint32_t DATA_BYTES = EXP_BYTES * GROUP_BYTES;
constexpr uint32_t ROW_BYTES = DATA_OFFSET + DATA_BYTES;
constexpr uint32_t BF16_BYTES = CHANNELS * sizeof(uint16_t);
static_assert(ROW_BYTES == 320);
}  // namespace bfp4_row
