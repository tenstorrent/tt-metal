// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"

// Single-chunk TP4. Each owner computes half the columns for five of its own
// rows, two of its next neighbor's rows and three of its previous neighbor's.
namespace moe_head_pair {
constexpr uint32_t ranks = 4, owners = 5, rows = 2 * owners, columns = 11;
constexpr uint32_t output_columns = 192, half_columns = output_columns / 2;
constexpr uint32_t links = 2, strip = 8, link_columns = half_columns / links, panel = 8, banks = 8;
constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;
constexpr uint32_t slice_tiles = links * strip, hidden_tiles = ranks * slice_tiles;
constexpr uint32_t tile_rows = ranks * owners / rows;
constexpr uint32_t packet_tiles = 3, segment = 4 * packet_tiles;  // signal once per four output packets
static_assert(link_columns % segment == 0);
constexpr uint32_t panels = hidden_tiles / panel, weight_pages_per_bank = half_columns * hidden_tiles / banks;
static_assert(panels * panel == hidden_tiles);
constexpr uint32_t local_rows_forward = 2, max_remote_rows = owners - local_rows_forward;
constexpr uint32_t max_width = 9;
constexpr uint32_t rank_order[ranks] = {0, 1, 3, 2};
constexpr uint32_t remote_rows(bool forward) { return forward ? local_rows_forward : max_remote_rows; }
constexpr uint32_t row_owner_delta(uint32_t row) {
    return row < owners ? 0 : row < owners + local_rows_forward ? 1 : ranks - 1;
}
constexpr uint32_t source_row(uint32_t rank, uint32_t row) {
    return owners * ((rank + row_owner_delta(row)) % ranks) + row % owners;
}
constexpr uint32_t first_column(uint32_t rank, uint32_t x) {
    // The existing ring changes direction at tile 90. Keep that boundary
    // intact so a core needs only one reduction order.
    // Odd ranks need three eight-column workers after the first eight.
    constexpr uint32_t wide_columns = 8, narrow_width = 8;
    return rank % 2 && x >= wide_columns ? wide_columns * max_width + (x - wide_columns) * narrow_width : x * max_width;
}
constexpr uint32_t width(uint32_t rank, uint32_t x) {
    return x == columns - 1 ? half_columns - first_column(rank, x) : first_column(rank, x + 1) - first_column(rank, x);
}
// Port storage follows the X and router staging area. Direct and forwarded
// strips have disjoint slots. Rows are packed by link, then by column.
constexpr uint32_t direct = rows * strip, far = 2 * direct, incoming = far + owners * strip;
constexpr uint32_t arena_bytes = 1280 * 1024;
constexpr uint32_t wire_offset = arena_bytes - (incoming + max_remote_rows * link_columns) * tile_bytes;
constexpr uint32_t output_offset = wire_offset - max_remote_rows * link_columns * tile_bytes;
// The intermediate row and weight panels alias router buffers after the router
// operands have been consumed. Keep the dispatch input and its untilize CB live.
constexpr uint32_t hidden_offset = 490 * 1024;
constexpr uint32_t prep_offset = hidden_offset + hidden_tiles * tile_bytes;
constexpr uint32_t scratch_offset = 100 * 1024;
// Scratch and Held each hold two FP32 rows. Packed holds two BF16 rows,
// followed by one BF16 row each for Relay and Output.
constexpr uint32_t scratch_end = scratch_offset + 4 * max_width * (moe_block_tiles::kFp32TileBytes + tile_bytes);
// Local semaphores are reused across disjoint core sets. On matrix cores four
// count arriving ranks and three order the row and column multicasts.
constexpr uint32_t hidden_ready = 4, row_ready = 8, turn = 9, column_ready = 10;
constexpr uint32_t direct_ready = 4, far_ready = 5, output_ready = 6, send_output = 7, send_hidden = 10;
constexpr uint32_t group_rows = 3, sem_end = send_hidden + (rows + group_rows - 1) / group_rows;
static_assert(rows % group_rows == 1);  // The last group signals a single row.
constexpr const char* enabled = "paired_down";
constexpr const char* cb_base = "paired_cb_base";
enum Buffer : uint32_t { Hidden, Weights, Scratch, Held, Packed, Relay, Output };
}  // namespace moe_head_pair
