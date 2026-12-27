// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace flash_gdp {
// Q, K0..K2, V0..V2 each contain three head lanes. A lane owns
// four pairs of 64-channel records and three single records.
constexpr uint32_t owner_record(uint32_t column) {
    if (column < 24) {
        return ((column % 6) / 2) * 11 + (column / 6) * 2 + column % 2;
    }
    return ((column - 24) % 3) * 11 + 8 + (column - 24) / 3;
}
}  // namespace flash_gdp
