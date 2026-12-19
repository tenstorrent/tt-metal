// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/distributed/types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

// The planner of the all_to_all_matmul converse direction (in_dim=2 -> out_dim=1): geometry, ring or line stream plan,
// worker / fabric_tx core placement and the per-chip head assignment. The ring plan walks the fabric control plane; the
// entry plans once per call to check it (L1 fit, the ready_semaphore's cores), the factory once per program-cache miss.
namespace ttnn::operations::experimental::all_to_all_matmul::converse {

// Block and transport constants.
constexpr uint32_t kMtBlock = 1;      // token tile rows per block
constexpr uint32_t kAttnRmDepth = 2;  // cb_attn_rm depth in blocks
constexpr uint32_t kTxBatch = 8;      // packets per fabric_tx batch
constexpr uint32_t kTxBuffers = 2;    // cb_tx_stage depth in batches
constexpr uint32_t kReadGateNum = 7;  // read gate fraction 7 / 12 (computed in double)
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
    // Row blocks: the call's Mt tile rows in row_blocks blocks of Mt / row_blocks; cb_out then holds two blocks (of
    // every head of a core) instead of all Mt rows.
    uint32_t row_blocks = 1;
};
// TT_FATALs the planner asserts (mt_block, Nt <= DEST, tiles_per_packet >= 1, row_blocks | Mt).
Geometry make_geometry(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const Tensor& input_tensor,
    const Tensor& weight,
    uint32_t ring_size,
    uint32_t row_blocks = 1);

// One stream leaving a chip: heads sent to one destination over one (direction, link).
struct Stream {
    int dir = 1;  // +1 towards r+1, -1 towards r-1
    uint32_t hops = 0;
    uint32_t link = 0;
    uint32_t offset = 0;  // destination = ring_dst(r, offset)
    uint32_t slot = 0;
    std::vector<uint32_t> heads;
};

// What one fabric_tx core sends over its one fabric connection: the heads of one or more destinations (several only on
// a line, where an end chip has more destinations in one direction than links).
struct TxSub {
    uint32_t dst = 0;  // destination position along cluster_axis
    uint32_t hops = 0;
    std::vector<uint32_t> heads;  // local head indices on the destination, in send order
};
struct TxStream {
    int dir = 1;  // +1 towards higher positions (ring: r+1), -1 towards lower
    uint32_t link = 0;
    std::vector<TxSub> subs;  // empty: an idle tx core (a line end with fewer streams than tx cores)
    uint32_t num_heads() const;
};

struct RingPlan {
    bool line = false;            // false: ring streams (chip-relative offsets); true: per-position line streams
    std::vector<Stream> streams;  // ring only: sorted by (-dir, link, slot)
    uint32_t num_tx = 0;          // fabric_tx cores per chip (the same on every chip)
    uint32_t num_links = 0;
    uint32_t max_dests_per_tx = 1;  // most destinations one tx core carries on any chip
    uint32_t max_stream_heads = 0;
    uint32_t max_stream_packets = 0;
};
// One stream per destination offset k (dir +1 for 2k <= n, else -1; one link per stream within a dir). The antipode is
// sent whole, not split over both ports: plan_chip connects every stream to the port the fabric routes it through.
std::vector<Stream> folded_streams(uint32_t n, uint32_t hpc);
// The tx streams of position r on a line of n chips: per direction and link, one tx core carrying every destination of
// that direction (nearest first) with the heads h % num_links == link, so both routing planes of every edge carry equal
// shares. Always 2 * num_links entries (idle ones at the end of a line's ends).
std::vector<TxStream> line_tx_streams(uint32_t r, uint32_t n, uint32_t num_links, uint32_t hpc);
// Ring: folded_streams plus the per-stream maxima (checks links per direction == num_links). Line: the tx core count
// and the per-core maxima over every position.
RingPlan solve_ring_plan(const Geometry& geom, uint32_t num_links, bool line = false);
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
    std::vector<TxStream> tx;  // per fabric_tx core (RingPlan::num_tx), destinations as positions
    // Per tx core: (neighbour fabric node to connect to, link index on that router); none for an idle core.
    std::vector<std::optional<std::pair<tt::tt_fabric::FabricNodeId, uint32_t>>> connections;
};
// The tx streams of the chip at position r (ring: the folded streams at r's offsets on `ring`; line: line_tx_streams).
std::vector<TxStream> chip_tx_streams(
    const RingPlan& plan, uint32_t r, uint32_t n, uint32_t hpc, const std::vector<uint32_t>& ring);
// Index of the tx core on `dst_tx` (the destination's streams) that sends to position r, on `link` when one does (every
// line pair and every ring pair; otherwise the first that sends to r).
uint32_t peer_tx_index(const std::vector<TxStream>& dst_tx, uint32_t r, uint32_t link);
ChipPlan plan_chip(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const ttnn::MeshCoordinate& coord,
    uint32_t cluster_axis,
    const Geometry& geom,
    const RingPlan& ring_plan,
    const CorePlan& core_plan);

// Ring: logical indices in physical cycle order. Line: 0 .. n-1.
std::vector<uint32_t> physical_ring(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const ttnn::MeshCoordinate& coord,
    uint32_t cluster_axis,
    uint32_t n,
    bool line = false);
uint32_t ring_dst(uint32_t r, uint32_t step, uint32_t n, const std::vector<uint32_t>& ring);
ttnn::MeshCoordinate coord_with(const ttnn::MeshCoordinate& coord, uint32_t axis, uint32_t value);

// gate_k = min(n_remote, round(7/12 * n_remote)), rounding half to even.
uint32_t read_gate_k(uint32_t n_remote);

}  // namespace ttnn::operations::experimental::all_to_all_matmul::converse
