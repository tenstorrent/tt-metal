// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Shared by the host planner, program factory and all-to-all kernels.
namespace moe_tail_all_to_all {
enum : uint8_t {
    CB_ROWS = 0,  // a worker's owned rows, row-major
    CB_TILIZED = 1,
    CB_SHARED_EXPERT = 2,
    CB_OUTPUT = 3,
    CB_PORT_STAGING = 4,     // port_staging_reader -> port_fabric_sender
    CB_Z_READY = 5,          // the z-ready words, a row tile's 16 B apart
    CB_PADDING_SCRATCH = 6,  // a padded forward: the span's words, the workers' zero tile (padded_row_tiles.hpp)
    CB_LIVE_ROW_TILES = 7,   // a padded forward: the workers' reader -> compute hand-off of a block's live row tiles
    CB_OUTPUT_FENCE = 8,
    CB_ARGS = 9,  // the data-movement kernels' args blocks (one_program): the last CB, sized to them
};

inline constexpr uint32_t ZERO_GATE_SEM = 0;
inline constexpr uint32_t kPaddingArgs = 7;
inline constexpr uint32_t kArrivalIncrementEvery = 8;
inline constexpr uint32_t kMaxPortDestinations = 8;
inline constexpr uint32_t kFlushRuns = 8;
inline constexpr uint32_t kHeaderPages = 1;

// Separate metadata slots for reader and writer precede the worker's zero tile.
inline constexpr uint32_t kScratchPageBytes = 128;
inline constexpr uint32_t kWriterOffset = 2 * kScratchPageBytes;
inline constexpr uint32_t kZeroTileOffset = 2 * kWriterOffset;

inline constexpr uint32_t kPacketSlots = 2 * kFlushRuns;
}  // namespace moe_tail_all_to_all
