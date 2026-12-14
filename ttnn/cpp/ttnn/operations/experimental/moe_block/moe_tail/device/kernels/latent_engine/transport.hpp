// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Bit i selects the column that moves seven K tiles. Each mask covers two
// 28-tile panels, with different columns reserved for ports and output workers.
namespace moe_tail_transport {
inline constexpr unsigned kStagingPackets = 24;
inline constexpr unsigned kRectangular = 0b10111011110;
inline constexpr unsigned kFolded = 0b11001111011;
inline constexpr unsigned kStepWordBytes = 16;
// The planner sets kRectangular only for the 56-tile half with two 28-tile panels.
constexpr bool is_short_projection(unsigned mask, unsigned blocks, unsigned steps) {
    return mask == kRectangular && blocks == 1 && steps == 4;
}

constexpr unsigned step_words_bytes(unsigned steps, unsigned columns) {
    // Landing and square counters, four control words and one arrival per step and column.
    return kStepWordBytes * (2 * steps + 4 + steps * columns);
}
}  // namespace moe_tail_transport
