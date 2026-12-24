// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host math of the sparse 2D dispatch that is not shared with the other ops: each port's input rings and output
// streams (wiring), and the program geometry (CB sizes, the row group limits). Device-free.

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/operations/experimental/moe_block/common/mesh_routing.hpp"
#include "ttnn/operations/experimental/moe_block/common/port_placement.hpp"
#include "ttnn/operations/experimental/moe_block/sparse_dispatch_2d/device/kernels/sparse_dispatch_2d_layout.hpp"

namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d {

// Port placement and the program factory must reserve the same codec workers on every chip.
inline tt::tt_metal::CoreRangeSet codec_worker_grid() {
    namespace relay = sparse_dispatch_2d_layout::relay;
    return tt::tt_metal::CoreRange(
        {relay::kOriginX, relay::kOriginY},
        {relay::kOriginX + relay::kWidth - 1, relay::kOriginY + relay::kHeight - 1});
}

inline tt::tt_metal::CoreRangeSet port_candidate_grid(tt::tt_metal::CoreCoord grid) {
    const tt::tt_metal::CoreRangeSet all_cores(tt::tt_metal::CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    return all_cores.subtract(codec_worker_grid());
}

// CB indices of the port cores (the manifest is listed first so it sits at the program's CB base: the same address on
// every port core of every chip).
inline constexpr uint32_t CB_ROWS = 0, CB_META = 1, CB_PLAN = 2, CB_STAGE = 3, CB_MANIFEST = 5;
// Codec workers share CB_ARGS with the ports. Both worker kernels get the same CB bindings.
inline constexpr uint32_t CB_INCOMING = 7, CB_INPUT = 8, CB_ENCODED = 16;
// The port kernels' per-core values (common/args_table.hpp): a CB of ARGS_BYTES on every port core, the reader's block
// at ARGS_READER_OFF and the sender's at ARGS_SENDER_OFF (each at most ARGS_KERNEL_BYTES: the args, then the fixups).
inline constexpr uint32_t CB_ARGS = 6, ARGS_KERNEL_BYTES = 128, ARGS_READER_OFF = 0,
                          ARGS_SENDER_OFF = ARGS_KERNEL_BYTES;
inline constexpr uint32_t ARGS_BYTES = 2 * ARGS_KERNEL_BYTES;
// One counter per inbound stream and a ready word.
inline constexpr uint32_t SEM_WORDS =
    (sparse_dispatch_2d_layout::kStreamCount + 1) * sparse_dispatch_2d_layout::kSemaphoreStride / sizeof(uint32_t);

struct StreamWiring {
    uint32_t on = 0;          // 0 off, 1 on
    Dir target = Dir::XPlus;  // the port's direction at the neighbour
    uint32_t ring = 0;        // its ring there
};

// Port (chip, d)'s inputs and output streams. ring_mask bit k: input ring k exists
// (0: rows continuing in d from the chip behind, its port d; 1 / 2: rows turning into d's axis that arrived moving
// + / - along the other axis); streams[s] (0: continue, 1 / 2: turn + / -).
struct PortWiring {
    uint32_t ring_mask = 0;
    std::array<StreamWiring, sparse_dispatch_2d_layout::kStreamCount> streams{};
};
PortWiring wiring(const MeshPlan& plan, ChipCoord chip, Dir d);

// One single-core range per distinct port cell of every chip, in port-map order. The port kernels, CBs and semaphore
// words sit on the union: a cell is one address on every chip, so a port addresses its peer's.
std::vector<tt::tt_metal::CoreRange> port_cell_ranges(const PortCores& cores);

void validate_dispatch_axes(const MeshTopology& topo);

// Longest arm of a line or a minimum-link ring tree, including both tie choices.
uint32_t axis_hops(uint32_t size, bool wrap, const std::vector<uint8_t>& ring);

// The row groups the dispatch supports (rows a reader -> sender hand-off; its port cores hold 2 x group rows). In the
// MoE block the block's L1 plan picks one (BlockL1Plan.dispatch_group: the largest that leaves the block's plan as
// the smallest does). This is an upper bound, as is the standalone default of eight.
inline constexpr std::array<uint32_t, 3> kGroups = {2, 4, 8};
// Default entries per fused write and counter increment. With a Blackhole arena
// the factory may tune this limit. Each stream reserves one batch in CB_STAGE.
inline constexpr uint32_t kManifestBatch = 16;

}  // namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d
