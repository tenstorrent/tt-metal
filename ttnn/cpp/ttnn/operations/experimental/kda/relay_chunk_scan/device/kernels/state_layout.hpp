// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace kda_relay {
// E and B stay square. Only the live columns of the entry and carry state
// travel along the SP chain. A state is row-major by tile in the slab and
// column-major by tile in flight. One column is one unit of all relay counters.
template <uint32_t Kt, uint32_t Vt>
struct StateLayout {
    static_assert(Vt > 0 && Vt <= Kt);
    static constexpr uint32_t tiles = Kt * Vt;
    static constexpr uint32_t summary_tiles = Kt * Kt;

    static constexpr uint32_t slab_tile(uint32_t head, uint32_t row, uint32_t column) {
        return head * tiles + row * Vt + column;
    }

    static constexpr uint32_t column_offset(uint32_t slot, uint32_t column) { return slot * Vt + column; }

    // The first half of landing also backs the full FP32 E for a separated tail.
    // A final state must start past all of E, even when the entry state is narrow.
    static constexpr uint32_t final_begin(uint32_t slots) { return slots * Kt; }
};
}  // namespace kda_relay
