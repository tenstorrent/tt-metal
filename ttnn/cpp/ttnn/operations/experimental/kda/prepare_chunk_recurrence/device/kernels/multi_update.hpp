// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace kda_prep::multi_update {
// Source K and V are [group, update, head within group, channel].
// The recurrence consumes [head, token * updates + update, channel].
struct Layout {
    uint32_t heads;
    uint32_t group;
    uint32_t updates;
    uint32_t key_tiles;
    uint32_t value_tiles;

    constexpr uint32_t gate_tiles() const { return updates > 1 ? 1 : key_tiles; }
    constexpr uint32_t q_start() const { return 1 + updates; }  // gate, then beta
    constexpr uint32_t v_start() const { return q_start() + key_tiles; }
    constexpr uint32_t reader_tiles() const { return v_start() + updates * value_tiles; }
    constexpr uint32_t writer_tiles() const { return updates * key_tiles; }
};

enum class Field { gate, beta, q, v, k };

template <Field field, Layout layout>
constexpr uint32_t source_page(uint32_t token_tile, uint32_t head, uint32_t tile) {
    if constexpr (field == Field::gate) {
        return token_tile;
    } else if constexpr (field == Field::beta) {
        return token_tile * layout.updates + tile;
    } else if constexpr (field == Field::q) {
        return (token_tile * layout.heads + head) * layout.key_tiles + tile;
    } else {
        constexpr uint32_t width = field == Field::v ? layout.value_tiles : layout.key_tiles;
        const uint32_t owner = token_tile * (layout.heads / layout.group) + head / layout.group;
        const uint32_t offset = (owner * layout.updates + tile / width) * layout.group + head % layout.group;
        return offset * width + tile % width;
    }
}
}  // namespace kda_prep::multi_update
