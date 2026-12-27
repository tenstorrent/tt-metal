// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace moe_tail_transport {
inline constexpr unsigned kStagingPackets = 24;
inline constexpr unsigned kStepWordBytes = 16;
inline constexpr unsigned kPacketCountBytes = 4 * kStepWordBytes;

// One K half spans two panels. Each set bit owns one equal share.
inline constexpr unsigned kColumns = 11;
inline constexpr unsigned kPanelColumns = kColumns / 2;
inline constexpr unsigned kShareTiles = 7;
inline constexpr unsigned kPanelTiles = 4 * kShareTiles;
inline constexpr unsigned kHalfTiles = 2 * kPanelTiles;
inline constexpr unsigned kRectangular = 0b10111011110;
inline constexpr unsigned kCompactShareTiles = 3;
inline constexpr unsigned kCompactHalfTiles = __builtin_popcount(kRectangular) * kCompactShareTiles;

// Fold row zero down the right edge. Its last two cores sit between the
// four ports and five output workers on the top row.
inline constexpr unsigned kPairs = 5;
inline constexpr unsigned kEdgeCores = 2 * kPairs - 1;
inline constexpr unsigned kFinishX = kColumns - kPairs;
inline constexpr unsigned kDisplacedX = kFinishX - (kColumns - kEdgeCores);
static_assert(kColumns - kEdgeCores == 2);  // The gate unicasts to both displaced peers.

// Each folded relay takes one adjacent pair from each panel.
constexpr unsigned relay_start(unsigned part, bool second_panel) {
    return second_panel ? (part == 1 ? 5 : 9) : (part == 1 ? 0 : 3);
}
constexpr unsigned relay_mask(unsigned part) {
    return (3u << relay_start(part, false)) | (3u << relay_start(part, true));
}
inline constexpr unsigned kFolded = relay_mask(1) | relay_mask(2);

// Borrow one idle column per panel for the weight arrival flags.
constexpr unsigned weight_flag_column(unsigned mask, unsigned part) {
    return (mask == kFolded ? 2 : 0) + (part % 2) * kPanelColumns;
}
inline constexpr unsigned kFoldedReductionColumn = weight_flag_column(kFolded, 1);

constexpr bool valid_panels(unsigned mask) {
    return __builtin_popcount(mask & ((1u << kPanelColumns) - 1)) == 4 &&
           __builtin_popcount(mask >> kPanelColumns) == 4 && (mask >> kColumns) == 0 &&
           !(mask & ((1u << weight_flag_column(mask, 0)) | (1u << weight_flag_column(mask, 1))));
}
static_assert(valid_panels(kRectangular) && valid_panels(kFolded));

constexpr bool panel_layout(unsigned mask, unsigned half_tiles) {
    return half_tiles == kHalfTiles || (mask == kRectangular && half_tiles == kCompactHalfTiles);
}

constexpr bool split_share(unsigned mask, unsigned share_tiles) { return mask && share_tiles == kShareTiles; }

constexpr unsigned packet_pages(unsigned mask, unsigned share_tiles, unsigned tiles_per_packet) {
    return split_share(mask, share_tiles) ? (kShareTiles + 1) / 2 : tiles_per_packet;
}

static_assert(packet_pages(kRectangular, kCompactShareTiles, 3) == 3);
static_assert(packet_pages(kRectangular, kShareTiles, 3) == 4);
static_assert(packet_pages(kFolded, kShareTiles, 3) == 4);
static_assert(packet_pages(0, kShareTiles, 3) == 3);

constexpr bool is_short_projection(unsigned mask, unsigned blocks, unsigned steps) {
    return mask == kRectangular && blocks == 1 && steps == 4;
}

constexpr unsigned share_word_base(unsigned steps) { return 2 * steps + 4; }

constexpr unsigned step_words_bytes(unsigned steps, unsigned columns) {
    // Landing and square counters, four control words and one arrival per step and column.
    return kStepWordBytes * (share_word_base(steps) + steps * columns);
}
}  // namespace moe_tail_transport
