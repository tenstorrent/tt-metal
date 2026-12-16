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
#include "ttnn/operations/experimental/moe_block/common/mesh_routing.hpp"

namespace ttnn::operations::experimental::moe_block::moe_head {

// Per-instance routing planner table, including the instance ID and router flag.
constexpr uint32_t planner_arg_words(uint32_t chips, uint32_t instances, uint32_t senders) {
    constexpr uint32_t sources_and_counters = 10, port_lut = 4 * kMaxLinks, sync_words = 3;
    const uint32_t hops = (chips + kFirstHopsPerWord - 1) / kFirstHopsPerWord;
    // Each record holds virtual x/y and one base address or semaphore.
    return sources_and_counters + port_lut + hops + 1 + 3 * (instances + chips + senders) + sync_words + 1;
}

// Host-only defaults (a shape planned without a device): a Galaxy chip's compute grid (kHeadGrid, head_sizing.hpp) and
// free L1. A block plans on its device's grid and measured free L1 (moe_head_l1_free).
inline constexpr int64_t kL1Free = 1383 * 1024;
// L1 the block allocates after the head is planned (its own words: 128 B a bank in L1 with the persistent words in
// L1_SMALL, ~4.3 KB without) and the allocator's alignment
inline constexpr int64_t kL1Margin = 8 * 1024;
inline constexpr int64_t kUnlimited = int64_t(1) << 40;
// Host-only default fabric packet payload, bytes (a block plans on its fabric's: get_tt_fabric_max_payload_size_bytes):
// (source not recorded) - it is what the MoE block tests' fabric router config sets, max_packet_payload_size_bytes =
// (2 H + 32 + 63) / 64 x 64 (a bf16 row of H and 32 B, to 64 B; models/demos/deepseek_v3_d_p/tests/moe_block), at
// H 4096; not the fabric's default (4352). TODO: confirm its source
inline constexpr uint32_t kHeadPayload = 8256;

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
    uint32_t dram_banks = 8;  // Galaxy default for planning without a mesh
    // gate / up holds DEST over a shard's K (a SiTU activation, long enough to hide)
    bool gate_up_holds_dest = false;
    bool ring = false;  // the TP axis wraps
    std::array<uint32_t, 2> grid = kHeadGrid;
    uint32_t sp_rows = 1;     // mesh rows
    bool sp_ring = false;     // the SP axis wraps
    bool transposed = false;  // SP on mesh axis 1 (mesh_routing.hpp MeshTopology.transposed)
    // the fabric's first hop between every pair of chips (MoEBlockResources::first_hops: FirstHops.dirs, [src N + dst]
    // in the block's chip order): the routing exchange's ports follow it
    std::vector<uint8_t> first_hops;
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

    int reduce_scatter_dim() const { return latent ? -1 : -2; }
    uint32_t num_chips() const { return sp_rows * tp_size; }
    uint32_t tokens_per_chip() const { return rows / tp_size; }
    uint32_t tokens_per_chip_all_blocks() const {
        return tokens_per_chip() * row_blocks;
    }  // a chip's owned tokens of the whole chunk (every block's)
    uint32_t experts_per_chip() const { return router_candidates / fold / num_chips(); }
    bool operator==(const HeadShape&) const = default;
};

// The x gather's and the reduce-scatter's port packet group (a port stages and flushes this many packets at a time):
// what the port sender's fabric packet headers leave (moe_head_port_headers: kHeadersPerRisc less
// headers_besides_group) - at most
// kMaxPortGroup. Small packets want the larger group: at GLM-5.3's 6 KB payload 8 over 4 is -2% moe_head (4x4 carve
// 10k), at 12 KB nothing.
inline constexpr uint32_t kMaxPortGroup = 8;
uint32_t port_group(const HeadShape& shape);

// A layout of the head; ordered field by field (the planner's tie order).
struct HeadLayout {
    uint32_t engine_rows = 0;
    uint32_t row_tiles_per_core = 0;
    uint32_t row_chunks = 0;
    uint32_t k_step_tiles = 0;                // X and weight transfer width
    uint32_t gate_up_accumulation_tiles = 0;  // K tiles between FP32 partial sum updates
    uint32_t engine_columns = kHeadEngineColumns;
    bool compact_reduce_scatter_zones = false;  // compact RS arrival zones
    // router iterations: the router stage (logits, top-K, routing rows) runs router_iterations times, each over
    // row_chunks / router_iterations row chunks on the router cores of one iteration (a barrier across the TP ring
    // between iterations); 1 - all rows at once
    uint32_t router_iterations = 1;
    // the x family sizes divide half the whole K's steps, not half a shard's
    bool whole_k_families = false;
    bool separate_down = false;  // share gate/up, latent and router across both down shardings
    bool owner_down = false;     // down weights sharded by output instead of input
    // Preserve K accumulation order when trimming the row grid changes the gate/up pass count.
    uint32_t segment_steps = 0;

    // TP ownership still uses HeadShape::rows, including any trailing alignment tiles.
    uint32_t matrix_rows() const { return engine_rows * row_tiles_per_core * row_chunks * 32; }
    auto operator<=>(const HeadLayout&) const = default;
};

ReduceScatterPlan make_reduce_scatter_plan(const HeadShape& shape, const HeadLayout& layout);
SharedExpertSizing size_shared_expert(
    const HeadShape& shape, const HeadLayout& layout, const ReduceScatterPlan& scatter, int64_t arena_cap);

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
    std::string note;                          // what L1 forced, or plan_moe_head's row-chunk preference
    // the row blocks the head runs a call's rows as (plan_moe_head's pick; HeadShape.row_blocks of the planned shape)
    uint32_t row_blocks = 1;
};

struct HeadFitOptions {
    std::optional<int64_t> l1_free;  // free L1 a core at the head's build (default kL1Free - kL1Margin)
    int64_t cb_floor = 0;  // other programs' static CBs under the arena (arena_cap_of: the MoE block's flat + dispatch)
    bool largest = true;   // on an L1 refusal, also the largest rows a mesh row that fit
    bool explain = true;   // the unconstrained pick and the L1 note
    uint32_t min_router_iterations = 1;  // MoEBlockConfig.head_router_iterations (at least; 1: the planner's)
};

// head_plan_fit: the head's whole host plan.
HeadFit head_plan_fit(const HeadShape& shape, const HeadFitOptions& options);
std::string describe_layout(const HeadLayout& layout);

}  // namespace ttnn::operations::experimental::moe_block::moe_head
