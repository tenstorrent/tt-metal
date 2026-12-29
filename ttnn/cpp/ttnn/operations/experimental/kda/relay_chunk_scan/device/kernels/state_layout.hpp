// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ttnn/cpp/ttnn/operations/experimental/kda/relay_chunk_scan/device/kernels/relay_config.hpp"

namespace kda_relay {
// E and B stay square. Only the live columns of the entry and carry state
// travel along the SP chain. A state is row-major by tile in the slab and
// column-major by tile in flight. One column is one unit of all relay counters.
inline constexpr uint32_t kt = get_named_compile_time_arg_val("key_tiles");
inline constexpr uint32_t vt = get_named_compile_time_arg_val("state_value_tiles");

struct State {
    static_assert(vt > 0 && vt <= kt);
    static constexpr uint32_t tiles = kt * vt;
    static constexpr uint32_t summary_tiles = kt * kt;

    static constexpr uint32_t slab_tile(uint32_t head, uint32_t row, uint32_t column) {
        return head * tiles + row * vt + column;
    }

    static constexpr uint32_t column_offset(uint32_t slot, uint32_t column) { return slot * vt + column; }

    // The first half of landing also backs the full FP32 E for a separated tail.
    // A final state must start past all of E, even when the entry state is narrow.
    static constexpr uint32_t final_begin(uint32_t slots) { return slots * kt; }
};

inline constexpr uint32_t state_tiles = State::tiles;

}  // namespace kda_relay
