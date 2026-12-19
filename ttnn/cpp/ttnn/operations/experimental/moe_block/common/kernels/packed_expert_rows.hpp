// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Each token starts at the original BF16 page address. The packed prefix has
// one exponent byte per 16 values followed by one mantissa byte per value.
// A final half tile keeps all exponents and only the first half of the mantissas.
namespace packed_expert_rows {
constexpr uint32_t kRows = 32;
constexpr uint32_t kColumns = 32;
constexpr uint32_t kMantissas = kRows * kColumns;
constexpr uint32_t kBfpExponents = kMantissas / 16;
constexpr uint32_t kBfpTile = kBfpExponents + kMantissas;
}  // namespace packed_expert_rows
