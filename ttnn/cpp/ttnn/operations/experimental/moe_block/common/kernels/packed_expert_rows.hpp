// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Each token occupies one packed DRAM page. Its tiles have
// one exponent byte per 16 values followed by one mantissa byte per value.
// A final half tile keeps all exponents and only the first half of the mantissas.
namespace packed_expert_rows {
constexpr uint32_t kRows = 32;
constexpr uint32_t kColumns = 32;
constexpr uint32_t kMantissas = kRows * kColumns;
constexpr uint32_t kValuesPerExponent = 16;
constexpr uint32_t kBfpExponents = kMantissas / kValuesPerExponent;
constexpr uint32_t kBfpTile = kBfpExponents + kMantissas;
constexpr uint32_t row_bytes(uint32_t width) { return width + ((width + kMantissas - 1) / kMantissas) * kBfpExponents; }
}  // namespace packed_expert_rows
