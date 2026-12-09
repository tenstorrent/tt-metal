// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "compressed_routing_path.hpp"

#include <algorithm>
#include <cstring>

#include <tt-metalium/experimental/fabric/control_plane.hpp>
#include <tt_stl/assert.hpp>
#include "hostdev/fabric_common.h"
#include "tt_metal/fabric/fabric_context.hpp"

namespace tt::tt_fabric {

void fill_1d_routing_path_table(std::span<std::uint8_t> paths, const ControlPlane& control_plane, uint16_t num_chips) {
    std::fill(paths.begin(), paths.end(), std::uint8_t{0});

    // Query FabricContext to determine routing mode (16-hop vs 32-hop)
    const uint32_t extension_words = control_plane.get_fabric_context().get_1d_pkt_hdr_extension_words();

    // Calculate words per entry and populate table
    // 16-hop mode: 1 word (4 bytes), 32-hop mode: 2 words (8 bytes)
    const uint32_t words_per_entry = 1 + extension_words;
    uint32_t entry[SINGLE_ROUTE_SIZE_1D / sizeof(uint32_t)] = {};
    TT_FATAL(words_per_entry <= std::size(entry), "1D routing path: {} words a route", words_per_entry);
    TT_FATAL(
        static_cast<size_t>(num_chips) * words_per_entry * sizeof(uint32_t) <= paths.size(),
        "1D routing path table: {} routes of {} words exceed its {} bytes",
        num_chips,
        words_per_entry,
        paths.size());

    // Generate routing pattern for each chip, at the entry's stride
    for (uint16_t hops = 0; hops < num_chips; ++hops) {
        routing_encoding::encode_1d_unicast(hops, entry, words_per_entry);
        std::memcpy(
            paths.data() + (static_cast<size_t>(hops) * words_per_entry * sizeof(uint32_t)),
            entry,
            words_per_entry * sizeof(uint32_t));
    }
}

}  // namespace tt::tt_fabric
