// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/distributed/types.hpp"
#include "ttnn/tensor/tensor.hpp"

// The planner of the all_to_all_matmul converse direction (in_dim=2 -> out_dim=1; migrated from the code-gen
// a2a_wkv_b2 op, whose Python program descriptor the comments below refer to): geometry, ring stream plan, worker /
// fabric_tx core placement and the per-chip head assignment. Runs on a program-cache miss only (the ring proof walks
// the fabric control plane), except heads_per_core_upper_bound, which the entry uses to size the per-mesh block
// counters.
namespace ttnn::operations::experimental::ccl::all_to_all_matmul::converse {

// Block knobs (the source's only selected values; TX_ORDER "ready", HEAD_PLACEMENT "spread",
// READ_NOC_SPLIT "halves", MUX_OVERFLOW_HEADS 0 collapse to the code paths they select).
constexpr uint32_t kMtBlock = 1;      // token tile rows per block
constexpr uint32_t kAttnRmDepth = 2;  // cb_attn_rm depth in blocks
constexpr uint32_t kTxBatch = 8;      // packets per fabric_tx batch
constexpr uint32_t kTxBuffers = 2;    // cb_tx_stage depth in batches
constexpr uint32_t kReadGateNum = 7;  // READ_GATE_FRACTION = 7 / 12 (computed in double)
constexpr uint32_t kReadGateDen = 12;
constexpr uint32_t kMaxMatmulCores = 110;      // matmul di/dt cap
constexpr uint32_t kScatterMaxChunks = 4;      // NOC_SCATTER_WRITE_MAX_CHUNKS
constexpr uint32_t kDestTilesHalfSync16b = 8;  // DEST capacity (half sync, 16-bit)
constexpr uint32_t kMaxCommonRuntimeArgs = 341;
constexpr uint32_t kAddrEntryBytes = 8;  // one 64-bit NoC address per tile slot

// Shape contract of the op (per chip).
constexpr uint32_t kRingSize = 4;

struct Geometry {
    uint32_t n = 0;  // ring size
    uint32_t H = 0, T = 0, L = 0, V = 0;
    uint32_t hpc = 0;  // heads per chip after the exchange
    uint32_t Mt = 0, Kt = 0, Nt = 0;
    uint32_t num_mt_blocks = 0;
    uint32_t attn_tile_bytes = 0;  // tile_size(bfloat16)
    uint32_t w_tile_bytes = 0;     // tile_size(bfloat8_b)
    uint32_t out_tile_bytes = 0;   // tile_size(bfloat8_b)
    uint32_t stick_bytes = 0;      // L * element_size
    uint32_t attn_page_bytes = 0;  // input buffer aligned page size
    uint32_t tiles_per_packet = 0;
    uint32_t packets_per_head = 0;
    uint32_t l1_alignment = 0;
    uint32_t meta_page_bytes = 0;
};
// TT_FATALs the planner asserts (mt_block, Nt <= DEST, tiles_per_packet >= 1).
Geometry make_geometry(const Tensor& input_tensor, const Tensor& weight, uint32_t ring_size);

// One stream leaving a chip: heads sent to one destination over one (direction, link).
struct Stream {
    int dir = 1;  // +1 towards r+1, -1 towards r-1
    uint32_t hops = 0;
    uint32_t link = 0;
    uint32_t offset = 0;  // destination = ring_dst(r, offset)
    uint32_t slot = 0;
    std::vector<uint32_t> heads;
};

struct RingPlan {
    std::vector<Stream> streams;  // sorted by (-dir, link, slot)
    bool folded = false;
    uint32_t max_stream_heads = 0;
    uint32_t max_stream_packets = 0;
};
std::vector<Stream> ring_streams(uint32_t n, uint32_t hpc);
std::vector<Stream> folded_streams(uint32_t n, uint32_t hpc);
// _ring_streams, then _ring_is_straight over every chip; folded plan when not straight. Checks
// links per direction == num_links.
RingPlan solve_ring_plan(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t cluster_axis,
    const Geometry& geom,
    uint32_t num_links);
// (dir, link, slot) of the destination's stream that targets this chip.
std::tuple<int, uint32_t, uint32_t> peer_key(const Stream& s, const RingPlan& plan, uint32_t n);

struct CorePlan {
    CoreCoord grid;
    std::vector<std::pair<CoreCoord, uint32_t>> core_slots;  // (worker core, num heads), row-major
    std::vector<CoreCoord> worker_cores;
    std::vector<CoreCoord> tx_cores;  // last num_streams logical cores, in stream order
    uint32_t heads_per_core = 0;
    CoreRangeSet worker_set;
    CoreRangeSet tx_set;
    CoreRangeSet program_set;
    uint32_t table_size = 0;  // max(y * grid.x + x) + 1 over worker cores
};
CorePlan plan_cores(const CoreCoord& grid, uint32_t num_heads, uint32_t num_streams);
// heads_per_core of the straight-ring plan (the most streams, so the fewest workers): the block counters the
// per-mesh state holds; the factory checks it covers its plan.
uint32_t heads_per_core_upper_bound(const CoreCoord& grid, uint32_t num_heads, uint32_t ring_size);

struct WorkerAssign {
    CoreCoord core;
    uint32_t head_start = 0;
    uint32_t num_heads = 0;
};

struct ChipPlan {
    ttnn::MeshCoordinate coord;
    uint32_t r = 0;              // position along cluster_axis
    std::vector<uint32_t> ring;  // logical ring indices in physical cycle order
    std::vector<WorkerAssign> worker_assign;
    std::map<uint32_t, std::pair<CoreCoord, uint32_t>> head_owner;  // global head -> (core, index in core)
    // Per stream: (neighbour fabric node to connect to, link index on that router).
    std::vector<std::pair<tt::tt_fabric::FabricNodeId, uint32_t>> connections;
};
ChipPlan plan_chip(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const ttnn::MeshCoordinate& coord,
    uint32_t cluster_axis,
    const Geometry& geom,
    const RingPlan& ring_plan,
    const CorePlan& core_plan);

std::vector<uint32_t> physical_ring(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const ttnn::MeshCoordinate& coord,
    uint32_t cluster_axis,
    uint32_t n);
uint32_t ring_dst(uint32_t r, uint32_t step, uint32_t n, const std::vector<uint32_t>& ring);
ttnn::MeshCoordinate coord_with(const ttnn::MeshCoordinate& coord, uint32_t axis, uint32_t value);

// READ_NOC_SPLIT "halves": the right half of the grid reads on NoC 1.
bool reads_on_noc1(const CoreCoord& core, const CoreCoord& grid);
// NOC1_BANK_MASKS on the 12-wide, <= 8-row grid; else the "halves" equivalent.
uint32_t noc1_bank_mask(const CoreCoord& core, const CoreCoord& grid, const std::vector<CoreCoord>& worker_cores);
// gate_k = min(n_remote, round(7/12 * n_remote)) with Python's round-half-even.
uint32_t read_gate_k(uint32_t n_remote);

}  // namespace ttnn::operations::experimental::ccl::all_to_all_matmul::converse
