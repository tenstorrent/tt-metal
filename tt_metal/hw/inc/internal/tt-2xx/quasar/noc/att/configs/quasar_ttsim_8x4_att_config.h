// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "internal/tt-2xx/quasar/noc/att/att.h"
#include "internal/tt-2xx/quasar/noc/att/att_address.h"
#include "internal/tt-2xx/quasar/noc/att/configs/grendel_qsr1_att_config.h"

/**
 * @file
 * @brief grendel_qsr1 for ttsim's Quasar model (quasar_32_arch.yaml and
 * quasar_32_arch_ttsim.yaml). The windows, selectors, endpoint rows and
 * dispatch entries are grendel_qsr1's, so the operand for a worker, a dispatch
 * engine or the issuing tile's own L1 is the same number under both maps. Two
 * things differ, because ttsim differs from QSR1 in them:
 *
 * - The frame. ttsim's NOC_NODE_ID is the soc descriptor's coordinate, so
 *   worker 2-2 reads (2,2); under the QSR1 boot image it reads (4,4). The
 *   endpoint words here are grendel_qsr1's with its frame offset taken off,
 *   and this map's offset is zero.
 * - DRAM. ttsim has the descriptor's 4 Mimirs, two lane tiles each, and each
 *   takes a bare offset. QSR1's Mimir nodes take the whole address. The DRAM
 *   window keeps grendel_qsr1's place and shape but translates, and its rows
 *   are grendel_qsr1's in the descriptor frame.
 *
 * The frame conversion below (package_to_descriptor_frame) is here only
 * because of the first difference. Which frame Quasar uses is being settled in
 * tenstorrent/tt-umd#4151. If ttsim moves to the package frame, the conversion
 * and this map's zero offset go away and only the DRAM difference is left.
 *
 * ttsim has no boot firmware, so the firmware's bring-up replay programs these
 * tables (temporary_programming/quasar_ttsim_8x4_att_data.h).
 *
 * Data only. Address resolution over this data lives in noc/att/att_address.h.
 */
namespace quasar_ttsim_8x4_att_config {

namespace qsr1 = grendel_qsr1_att_config;

// The descriptor's functional_workers 2-2..9-5, numbered row-major.
using qsr1::ATT_WORKER_API_ORIGIN_X;
using qsr1::ATT_WORKER_API_ORIGIN_Y;
using qsr1::ATT_WORKER_GRID_X;
using qsr1::ATT_WORKER_GRID_Y;
using qsr1::ATT_WORKER_SELECTORS;

using qsr1::LOCAL_WINDOW;
using qsr1::LOCAL_WINDOW_BASE;
using qsr1::LOOPBACK_SCRATCH_WINDOW;
using qsr1::TILE_WINDOW;
using qsr1::WORKER_WINDOW;

// The three dispatch engines and the workers TT_METAL_TENSIX_DISPATCH_CORES=1
// dispatches from. The entries are keyed by descriptor coordinate, which is
// the same on both maps.
using qsr1::DISPATCH_ENTRIES;

template <std::size_t N>
struct EndpointWords {
    std::uint16_t words[N];
};

// A grendel_qsr1 endpoint word ((y << 6) | x, package frame) moved to the
// descriptor's frame: the same tile, without grendel_qsr1's frame offset.
constexpr std::uint16_t package_to_descriptor_frame(std::uint16_t package_word) {
    const std::uint32_t x = (package_word & 0x3f) - qsr1::ATT_NODE_ID_OFFSET_X;
    const std::uint32_t y = (package_word >> 6) - qsr1::ATT_NODE_ID_OFFSET_Y;
    return static_cast<std::uint16_t>((y << 6) | x);
}

template <std::size_t N>
constexpr EndpointWords<N> package_to_descriptor_frame(const std::uint16_t (&package_words)[N]) {
    EndpointWords<N> descriptor_words{};
    for (std::size_t i = 0; i < N; ++i) {
        descriptor_words.words[i] = package_to_descriptor_frame(package_words[i]);
    }
    return descriptor_words;
}

// No package word may sit left of or below the offset: it has no descriptor coordinate.
template <std::size_t N>
constexpr bool every_word_has_a_descriptor_coordinate(const std::uint16_t (&package_words)[N]) {
    for (std::size_t i = 0; i < N; ++i) {
        if ((package_words[i] & 0x3fu) < qsr1::ATT_NODE_ID_OFFSET_X ||
            (package_words[i] >> 6) < qsr1::ATT_NODE_ID_OFFSET_Y) {
            return false;
        }
    }
    return true;
}
static_assert(every_word_has_a_descriptor_coordinate(qsr1::ATT_WORKER_ENDPOINT_WORDS));
static_assert(every_word_has_a_descriptor_coordinate(qsr1::ATT_FULL_TILE_ENDPOINT_WORDS));

// Endpoint words by selector: worker window rows 128..159 and full-tile window
// rows 256..315. They are both the inverse map a core finds its own selector
// with and the source the bring-up replay programs the endpoint table from.
//
// The full-tile table is grendel_qsr1's in full. Selectors 0..31 are the
// workers and 56..58 the dispatch engines. Selectors 32..55 and 59 (rows
// 288..311 and 315) are QSR1 perimeter tiles that ttsim's descriptor does not
// have; the replay writes their rows and nothing addresses them.
inline constexpr EndpointWords<sizeof(qsr1::ATT_WORKER_ENDPOINT_WORDS) / sizeof(std::uint16_t)> WORKER_ENDPOINTS =
    package_to_descriptor_frame(qsr1::ATT_WORKER_ENDPOINT_WORDS);
inline constexpr EndpointWords<sizeof(qsr1::ATT_FULL_TILE_ENDPOINT_WORDS) / sizeof(std::uint16_t)> FULL_TILE_ENDPOINTS =
    package_to_descriptor_frame(qsr1::ATT_FULL_TILE_ENDPOINT_WORDS);
inline constexpr const auto& ATT_WORKER_ENDPOINT_WORDS = WORKER_ENDPOINTS.words;
inline constexpr const auto& ATT_FULL_TILE_ENDPOINT_WORDS = FULL_TILE_ENDPOINTS.words;

// Worker 2-2 is selector 0 and reads (2,2).
static_assert(ATT_WORKER_ENDPOINT_WORDS[0] == ((2u << 6) | 2u));

// DRAM channels 0..3 are the descriptor's 4 Mimirs: lane A (d2d0) at selectors 0..3, lane B (d2d1) at 16..19, as
// grendel_qsr1's table in the descriptor frame (written out: package_to_descriptor_frame would wrap the zero rows).
// clang-format off
inline constexpr std::uint16_t ATT_DRAM_ENDPOINT_WORDS[] = {
    0x1c4, 0x1c8, 0x007, 0x003, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0x1c5, 0x1c9, 0x006, 0x002, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};
// clang-format on
inline constexpr std::uint8_t ATT_LOGICAL_DRAM_SELECTORS[] = {0, 1, 2, 3};

constexpr bool dram_words_are_grendel_qsr1s() {
    constexpr std::size_t rows = sizeof(ATT_DRAM_ENDPOINT_WORDS) / sizeof(std::uint16_t);
    static_assert(rows == sizeof(qsr1::ATT_DRAM_ENDPOINT_WORDS) / sizeof(std::uint16_t));
    for (std::size_t i = 0; i < rows; ++i) {
        const std::uint16_t package_word = qsr1::ATT_DRAM_ENDPOINT_WORDS[i];
        if (ATT_DRAM_ENDPOINT_WORDS[i] != (package_word == 0 ? 0 : package_to_descriptor_frame(package_word))) {
            return false;
        }
    }
    return true;
}
static_assert(dram_words_are_grendel_qsr1s(), "a DRAM row is not grendel_qsr1's tile in the descriptor frame");

// grendel_qsr1's DRAM window with translate on (BAR 0), so a channel receives
// the bare offset, the address XY addressing delivers. The window carries
// 8 GiB per channel and a ttsim channel is 1 GiB; the allocator stays inside
// the smaller of the two.
constexpr noc_att::Window DRAM_WINDOW{
    .compare = qsr1::DRAM_WINDOW.compare,
    .mask_bits = qsr1::DRAM_WINDOW.mask_bits,
    .endpoint_shift = qsr1::DRAM_WINDOW.endpoint_shift,
    .endpoint_size = qsr1::DRAM_WINDOW.endpoint_size,
    .endpoint_table_offset = qsr1::DRAM_WINDOW.endpoint_table_offset,
    .translate_address = true,
};  // mask-table slot 5

constexpr bool dispatch_entries_match_endpoint_words() {
    for (const noc_att::MapData::DispatchEntry& entry : DISPATCH_ENTRIES) {
        const std::uint32_t word = (std::uint32_t{entry.y} << 6) | entry.x;
        const std::uint32_t programmed = entry.window == noc_att::WindowClass::Worker
                                             ? ATT_WORKER_ENDPOINT_WORDS[entry.selector]
                                             : ATT_FULL_TILE_ENDPOINT_WORDS[entry.selector];
        if (programmed != word) {
            return false;
        }
    }
    return true;
}
static_assert(dispatch_entries_match_endpoint_words(), "a dispatch entry's selector does not program its tile");

// Windows are indexed by WindowClass (LoopbackScratch, Worker, Dram, FullTile, Local).
inline constexpr noc_att::MapData MAP{
    .windows = {{LOOPBACK_SCRATCH_WINDOW, WORKER_WINDOW, DRAM_WINDOW, TILE_WINDOW, LOCAL_WINDOW}},
    .local_window_class = noc_att::WindowClass::Local,  // row 256, which the replay sets to the issuing tile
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
