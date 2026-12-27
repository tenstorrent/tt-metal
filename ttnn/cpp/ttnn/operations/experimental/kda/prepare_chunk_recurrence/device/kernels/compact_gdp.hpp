// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace kda_prep::gdp {
// Per SP shard, the convolution produces four history owners with three heads each.
// K and V are [owner, update, head within owner, channel]. The recurrence
// consumes [head, token * updates + update, channel], with square transitions.
constexpr uint32_t heads = 12;
constexpr uint32_t group = 3;
constexpr uint32_t updates = 3;
constexpr uint32_t key_tiles = 4;
constexpr uint32_t value_tiles = 2;
constexpr uint32_t tile_bytes = 2048;
constexpr uint32_t gate_start = 0;
constexpr uint32_t beta_start = gate_start + 1;
constexpr uint32_t q_start = beta_start + updates;
constexpr uint32_t v_start = q_start + key_tiles;
constexpr uint32_t reader_tiles = v_start + updates * value_tiles;
constexpr uint32_t writer_tiles = updates * key_tiles;

enum class Field { gate, beta, q, v, k };

template <Field field>
constexpr uint32_t source_page(uint32_t token_tile, uint32_t head, uint32_t tile) {
    if constexpr (field == Field::gate) {
        return token_tile;
    } else if constexpr (field == Field::beta) {
        return token_tile * updates + tile;
    } else if constexpr (field == Field::q) {
        return (token_tile * heads + head) * key_tiles + tile;
    } else {
        constexpr uint32_t width = field == Field::v ? value_tiles : key_tiles;
        const uint32_t owner = token_tile * heads / group + head / group;
        const uint32_t offset = (owner * updates + tile / width) * group + head % group;
        return offset * width + tile % width;
    }
}
}  // namespace kda_prep::gdp
