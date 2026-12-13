// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Bit i selects the column that moves seven K tiles. Each mask covers two
// 28-tile panels, with different columns reserved for ports and output workers.
namespace moe_tail_transport {
inline constexpr unsigned kRectangular = 0b10111011110;
inline constexpr unsigned kFolded = 0b11001111011;
inline constexpr unsigned kStepWordBytes = 16;
constexpr unsigned step_words_bytes(unsigned steps, unsigned columns) {
    // Three per-step counters, one block gate and one arrival per step and column.
    return kStepWordBytes * (3 * steps + 1 + steps * columns);
}
}  // namespace moe_tail_transport
