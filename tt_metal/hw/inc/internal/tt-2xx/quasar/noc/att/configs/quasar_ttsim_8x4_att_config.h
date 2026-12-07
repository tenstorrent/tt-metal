// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "internal/tt-2xx/quasar/noc/att/att.h"
#include "internal/tt-2xx/quasar/noc/att/att_address.h"

/**
 * @file
 * @brief The map for ttsim's Quasar model (quasar_32_arch.yaml and
 * quasar_32_arch_ttsim.yaml): the 8x4 worker grid, the three dispatch engines
 * and the two DRAM channels the descriptor declares. grendel_qsr1 covers the
 * same grid but in the QSR1 boot image's frame, where worker 2-2 is (4,4);
 * ttsim's NOC_NODE_ID is the descriptor's frame, where it is (2,2).
 *
 * No boot image exists for this frame, so the map is ours to shape and takes
 * quasar_aether_2x3_uncapped's geometry: a translating LOCAL window, one
 * REMOTE window for workers and dispatch engines, and a DRAM window carrying
 * the descriptor's 1 GiB per channel.
 *
 * Data only. Address resolution over this data lives in noc/att/att_address.h.
 */
namespace quasar_ttsim_8x4_att_config {

// The descriptor's functional_workers: 2-2..9-5.
constexpr std::uint32_t ATT_WORKER_API_ORIGIN_X = 2;
constexpr std::uint32_t ATT_WORKER_API_ORIGIN_Y = 2;
constexpr std::uint32_t ATT_WORKER_GRID_X = 8;
constexpr std::uint32_t ATT_WORKER_GRID_Y = 4;

// Row-major, so the L1 banks form one ascending selector run (qa_att_windows.hpp).
// clang-format off
inline constexpr std::uint8_t ATT_WORKER_SELECTORS[] = {
     0,  1,  2,  3,  4,  5,  6,  7,
     8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31,
};

// Endpoint words ((y << 6) | x) by selector. They are both the inverse map a
// core resolves its own selector with and the source the bring-up replay
// programs the hardware endpoint table from.
inline constexpr std::uint16_t ATT_WORKER_ENDPOINT_WORDS[] = {
    0x082, 0x083, 0x084, 0x085, 0x086, 0x087, 0x088, 0x089,
    0x0c2, 0x0c3, 0x0c4, 0x0c5, 0x0c6, 0x0c7, 0x0c8, 0x0c9,
    0x102, 0x103, 0x104, 0x105, 0x106, 0x107, 0x108, 0x109,
    0x142, 0x143, 0x144, 0x145, 0x146, 0x147, 0x148, 0x149,
};

// The workers again, at the same selectors, then the dispatch engines in the
// descriptor's order: (10,1), (10,6), (1,6).
inline constexpr std::uint16_t ATT_FULL_TILE_ENDPOINT_WORDS[] = {
    0x082, 0x083, 0x084, 0x085, 0x086, 0x087, 0x088, 0x089,
    0x0c2, 0x0c3, 0x0c4, 0x0c5, 0x0c6, 0x0c7, 0x0c8, 0x0c9,
    0x102, 0x103, 0x104, 0x105, 0x106, 0x107, 0x108, 0x109,
    0x142, 0x143, 0x144, 0x145, 0x146, 0x147, 0x148, 0x149,
    0x04a, 0x18a, 0x181,
};
// clang-format on

// DRAM channels 0 and 1 are the descriptor's dram tiles (2,7) and (4,0).
inline constexpr std::uint16_t ATT_DRAM_ENDPOINT_WORDS[] = {0x1c2, 0x004};
inline constexpr std::uint8_t ATT_LOGICAL_DRAM_SELECTORS[] = {0, 1};

// Selector bits [31:26] of the base are 0, so base | local selects row 0, the
// self endpoint the replay patches per tile. translate=1 with BAR 0 delivers
// the bare local address.
constexpr noc_att::Window LOCAL_WINDOW{
    .compare = 0x1800000000ull,
    .mask_bits = 33,
    .endpoint_shift = 26,
    .endpoint_size = 6,
    .endpoint_table_offset = 0,
    .translate_address = true,
};  // mask-table slot 0

constexpr noc_att::Window REMOTE_WINDOW{
    .compare = 0x1000000000ull,
    .mask_bits = 32,
    .endpoint_shift = 26,
    .endpoint_size = 6,
    .endpoint_table_offset = 1,
    .translate_address = true,
};  // mask-table slot 1

// One selector bit picks the channel; the 30 bits below it carry the 1 GiB
// offset, delivered bare, the address XY addressing delivers.
constexpr noc_att::Window DRAM_WINDOW{
    .compare = 0x1400000000ull,
    .mask_bits = 31,
    .endpoint_shift = 30,
    .endpoint_size = 1,
    .endpoint_table_offset = 36,
    .translate_address = true,
};  // mask-table slot 2

static_assert(DRAM_WINDOW.local_address_limit() == (std::uint64_t{1} << 30));

// The DRAM rows follow the local row and the 35 remote rows, so a DRAM operand
// never shares an endpoint row with a tile and is_self_address cannot take it
// for self.
static_assert(
    DRAM_WINDOW.endpoint_table_offset ==
    REMOTE_WINDOW.endpoint_table_offset + sizeof(ATT_FULL_TILE_ENDPOINT_WORDS) / sizeof(std::uint16_t));

// Every operand for this initiator's own L1 is LOCAL_WINDOW_BASE | local_address
// (NOC_ATT_LOCAL_WINDOW_BASE in att_config.h, static_asserted against this).
constexpr std::uint64_t LOCAL_WINDOW_BASE = LOCAL_WINDOW.make_address(/*selector*/ 0, /*local_address*/ 0);
static_assert(LOCAL_WINDOW_BASE == 0x1800000000ull);

// The dispatch engines, then the workers TT_METAL_TENSIX_DISPATCH_CORES=1 dispatches from
// (quasar_simulation_8x4_arch_tensix_dispatch.yaml: the last column's last and first rows), which are
// ordinary worker selectors.
inline constexpr noc_att::MapData::DispatchEntry DISPATCH_ENTRIES[] = {
    {.x = 10, .y = 1, .selector = 32, .window = noc_att::WindowClass::FullTile},
    {.x = 10, .y = 6, .selector = 33, .window = noc_att::WindowClass::FullTile},
    {.x = 1, .y = 6, .selector = 34, .window = noc_att::WindowClass::FullTile},
    {.x = 9, .y = 5, .selector = 31, .window = noc_att::WindowClass::Worker},
    {.x = 9, .y = 2, .selector = 7, .window = noc_att::WindowClass::Worker},
};

constexpr bool dispatch_entries_match_endpoint_words() {
    for (const noc_att::MapData::DispatchEntry& entry : DISPATCH_ENTRIES) {
        if (ATT_FULL_TILE_ENDPOINT_WORDS[entry.selector] != ((entry.y << 6) | entry.x)) {
            return false;
        }
    }
    return true;
}
static_assert(dispatch_entries_match_endpoint_words(), "a dispatch entry's selector does not program its tile");

// Windows are indexed by WindowClass (LoopbackScratch, Worker, Dram, FullTile, Local).
inline constexpr noc_att::MapData MAP{
    .windows = {{noc_att::NO_WINDOW, REMOTE_WINDOW, DRAM_WINDOW, REMOTE_WINDOW, LOCAL_WINDOW}},
    .local_window_class = noc_att::WindowClass::Local,
    .worker_origin_x = ATT_WORKER_API_ORIGIN_X,
    .worker_origin_y = ATT_WORKER_API_ORIGIN_Y,
    .worker_grid_x = ATT_WORKER_GRID_X,
    .worker_grid_y = ATT_WORKER_GRID_Y,
    .worker_selectors = {ATT_WORKER_SELECTORS},
    .node_id_offset_x = 0,
    .node_id_offset_y = 0,
    .worker_endpoint_words = {ATT_WORKER_ENDPOINT_WORDS},
    .full_tile_endpoint_words = {ATT_FULL_TILE_ENDPOINT_WORDS},
    .dram_endpoint_words = {ATT_DRAM_ENDPOINT_WORDS},
    .dram_selectors = {ATT_LOGICAL_DRAM_SELECTORS},
    .dispatch_entries = {DISPATCH_ENTRIES},
};

}  // namespace quasar_ttsim_8x4_att_config
