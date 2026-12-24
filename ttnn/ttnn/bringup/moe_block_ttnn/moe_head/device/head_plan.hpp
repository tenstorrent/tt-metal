// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The MoE head's layout planner: every candidate layout of the shape (matmul cores engine_columns x engine_rows,
// row_tiles_per_core row tiles a core row, row_chunks row chunks, K step k_step_tiles, the router's logits on the
// matmul cores or on router cores, P-tile or compact RS zones), the ones whose L1 fits and whose per-core requirements
// hold (head_sizing.hpp), ranked by a cost model calibrated on measured heads. Rows no layout fits at once run as row
// blocks (plan_moe_head picks the count, HeadFit.row_blocks). fit() is the head's whole host plan: a shape it accepts
// builds; a shape it refuses says which requirement failed, with the numbers and what would fit. Host only.

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "head_sizing.hpp"

namespace ttnn::operations::bringup::moe_block::moe_head {

// Host-only defaults (a shape planned without a device): a Galaxy chip's compute grid (kHeadGrid, head_sizing.hpp) and
// free L1. A block plans on its device's grid and measured free L1 (moe_head_l1_free).
inline constexpr int64_t kL1Free = 1383 * 1024;
// L1 the block allocates after the head is planned (its own words: 128 B a bank in L1 with the persistent words in
// L1_SMALL, ~4.3 KB without) and the allocator's alignment
inline constexpr int64_t kL1Margin = 8 * 1024;
inline constexpr int64_t kUnlimited = int64_t(1) << 40;
// Host-only default fabric packet payload, bytes (a block plans on its fabric's: get_tt_fabric_max_payload_size_bytes):
// (source not recorded) - it is what the MoE block tests' fabric router config sets, max_packet_payload_size_bytes =
// (2 H + 32 + 63) / 64 x 64 (a bf16 row of H and 32 B, to 64 B; models/demos/moe_block/tests), at H 4096; not the
// fabric's default (4352). TODO: confirm its source
inline constexpr uint32_t kHeadPayload = 8256;
// Fabric packet headers a RISC: Blackhole's packet header pool, NUM_PACKET_HEADERS (6 directions x 2 conventions x 2
// DM RISCs) over MaxDMProcessorsPerCoreType RISCs (tt_metal/hw/inc/internal/tt-1xx/blackhole/dev_mem_map.h,
// fabric/hw/inc/packet_header_pool.h HEADER_GROUP_SIZE_PER_RISC) - 8 on Wormhole
inline constexpr uint32_t kPacketHeadersPerRisc = 12;
// 1D: the most routing-exchange relay slots a chip (a parity) - router_fabric_sends.hpp routing_exchange_relay's bound
inline constexpr uint32_t kMaxRelaySlotsPerParity = 64;
// 1D: the relay slots' arrival flags in the watcher's "yhello" words, past the hello's 64 B (16 B a slot, 2 parities)
inline constexpr uint32_t kRelayFlagsOffset = 64;

// What the head computes, a chip.
struct HeadShape {
    uint32_t rows = 0;  // a mesh row's tokens
    uint32_t hidden_dim = 0;
    uint32_t shared_expert_dim = 0;  // the shared expert's intermediate a TP chip
    uint32_t tp_size = 0;
    uint32_t router_candidates = 0;  // router candidates (num_experts x fold)
    uint32_t top_k = 0;
    std::optional<uint32_t> latent;
    uint32_t fold = 1;
    uint32_t links = 2;
    bool ring = false;  // the TP axis wraps
    std::array<uint32_t, 2> grid = kHeadGrid;
    uint32_t sp_rows = 1;     // mesh rows
    bool sp_ring = false;     // the SP axis wraps
    bool transposed = false;  // SP on mesh axis 1 (mesh_routing.hpp MeshTopology.transposed)
    // the fabric's first hop between every pair of chips (MoEBlockResources::first_hops: FirstHops.dirs, [src N + dst]
    // in the block's chip order): the routing exchange's ports follow it
    std::vector<uint8_t> first_hops;
    // 1D fabric (FABRIC_1D / FABRIC_1D_RING): every head send travels one axis by hops; the routing exchange's
    // off-axis packets go X first into a relay slot on the turn chip's watcher, whose Y sender forwards them
    // (P1D_HEAD_DESIGN.md). false: a 2D fabric, the fabric routes every packet (today's)
    bool fabric_1d = false;
    uint32_t payload = kHeadPayload;  // the fabric's packet payload bytes
    uint32_t accumulators = 16;       // the combine's accumulators
    WeightDtype w_dtype = WeightDtype::Bf8;
    // row blocks: a call's mesh row runs as `row_blocks` blocks of `rows` rows each (the kernels' loop); the routing
    // planner and exchange are sized for all of them (tokens_per_chip_all_blocks() a chip) and plan them in the last
    // block
    uint32_t row_blocks = 1;
    uint32_t splits = 1;  // the block's splits (chunk_splits): a padded chunk's rows of the whole chunk
    // the caller's tokens an SP row (chunk_tokens / SP: without the padding rows, MoEBlockConfig.pad_tokens) - main's
    // closed form of an SP row's real rows; 0: splits x row_blocks x rows
    uint32_t row_tokens = 0;
    // the chunks packed in a forward (MoEBlockConfig.forward_chunks): an SP row holds each chunk's row_tokens /
    // forward_chunks rows back to back
    uint32_t forward_chunks = 1;
    // (rf-pstep) replica slots a chip (MoEBlockConfig.replica_slots): the routing rows carry slot ids, chip id / EPC
    uint32_t replica_slots = 0;
    // (MoEBlockConfig.rows_capacity_floor) the routed rows' capacity at least this (0: the worst case only)
    uint32_t rows_capacity_floor = 0;

    int reduce_scatter_dim() const { return latent ? -1 : -2; }
    uint32_t num_chips() const { return sp_rows * tp_size; }
    uint32_t tokens_per_chip() const { return rows / tp_size; }
    uint32_t tokens_per_chip_all_blocks() const {
        return tokens_per_chip() * row_blocks;
    }  // a chip's owned tokens of the whole chunk (every block's)
    // (expert slots a chip: the router's experts a chip plus the replica slots - MoEBlockConfig.replica_slots)
    uint32_t experts_per_chip() const { return router_candidates / fold / num_chips() + replica_slots; }
    bool operator==(const HeadShape&) const = default;
};

// A layout of the head; ordered field by field (the planner's tie order).
struct HeadLayout {
    uint32_t engine_rows = 0;
    uint32_t row_tiles_per_core = 0;
    uint32_t row_chunks = 0;
    uint32_t k_step_tiles = 0;
    uint32_t engine_columns = kHeadEngineColumns;
    bool compact_reduce_scatter_zones = false;  // compact RS arrival zones
    // router iterations: the router stage (logits, top-K, routing rows) runs router_iterations times, each over
    // row_chunks / router_iterations row chunks on the router cores of one iteration (a barrier across the TP ring
    // between iterations); 1 - all rows at once
    uint32_t router_iterations = 1;
    auto operator<=>(const HeadLayout&) const = default;
};

using Parts = std::vector<std::pair<std::string, int64_t>>;

// A sized layout and its predicted time; predicted_us is +inf for a refused layout (note: the reason).
struct HeadPlanned {
    HeadLayout layout;
    int64_t arena = 0;  // bytes a core
    double predicted_us = 0;
    Parts parts;
    std::string note;
};

// head_plan_fit's answer.
struct HeadFit {
    bool ok = false;
    std::vector<HeadPlanned> planned;  // best first
    std::string reason;
    std::optional<HeadPlanned> unconstrained;  // the cost model's pick with unlimited L1
    std::string note;                          // what L1 forced
    // the row blocks the head runs a call's rows as (plan_moe_head's pick: 1 wherever the rows fit at once, else the
    // count with the least predicted time; HeadShape.row_blocks of the planned shape)
    uint32_t row_blocks = 1;
};

// A constraint on the head's layout (MoEBlockConfig.head_engine_rows / head_row_tiles_per_core / head_k_step_tiles /
// head_engine_columns): the planner keeps only the layouts whose set (non-zero) fields equal these, so a block plans on
// another block's layout and can take that block's prepared head weights, whose layout depends on these four fields
// alone (row chunks, router iterations and row blocks only split the rows). 0: that field is free.
struct HeadLayoutLike {
    uint32_t engine_rows = 0;
    uint32_t row_tiles_per_core = 0;
    uint32_t k_step_tiles = 0;
    uint32_t engine_columns = 0;

    bool any() const { return engine_rows || row_tiles_per_core || k_step_tiles || engine_columns; }
    bool matches(const HeadLayout& layout) const {
        return (!engine_rows || layout.engine_rows == engine_rows) &&
               (!row_tiles_per_core || layout.row_tiles_per_core == row_tiles_per_core) &&
               (!k_step_tiles || layout.k_step_tiles == k_step_tiles) &&
               (!engine_columns || layout.engine_columns == engine_columns);
    }
    bool operator==(const HeadLayoutLike&) const = default;
};

struct HeadFitOptions {
    std::optional<int64_t> l1_free;  // free L1 a core at the head's build (default kL1Free - kL1Margin)
    int64_t cb_floor = 0;  // other programs' static CBs under the arena (arena_cap_of: the MoE block's flat + dispatch)
    bool largest = true;   // on an L1 refusal, also the largest rows a mesh row that fit
    bool explain = true;   // the unconstrained pick and the L1 note
    uint32_t min_router_iterations = 1;  // MoEBlockConfig.head_router_iterations (at least; 1: the planner's)
    // only layouts that match (none set or every field 0: every layout). A constraint no layout meets in L1 is a
    // refusal that names it, never another layout: the caller shares weights on the strength of it.
    std::optional<HeadLayoutLike> like;
};

// head_plan_fit: the head's whole host plan.
HeadFit head_plan_fit(const HeadShape& shape, const HeadFitOptions& options);
std::string describe_layout(const HeadLayout& layout);
std::string describe_like(const HeadLayoutLike& like);  // its set fields ("any layout" when none)

}  // namespace ttnn::operations::bringup::moe_block::moe_head
