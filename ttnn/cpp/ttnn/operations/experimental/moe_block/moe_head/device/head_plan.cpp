// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "head_plan.hpp"
#include "kernels/owner_down.hpp"
#include "ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/operations/experimental/moe_block/common/kernels/combine_plan_words.hpp"
#include "ttnn/operations/experimental/moe_block/moe_head/device/kernels/head_shared_words.hpp"

#include <tt-metalium/workload/legacy/kernel_types.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <tuple>

using moe_block_tiles::kBf16TileBytes;
using moe_block_tiles::kFp32TileBytes;

namespace ttnn::operations::experimental::moe_block::moe_head {

// The cost model's arithmetic with every operation rounded on its own, no fused multiply-add: the ranking of close
// layouts does not depend on what the compiler contracts.
#if defined(__clang__)
#define HEAD_PLAN_NO_FP_CONTRACT _Pragma("clang fp contract(off)")
#else
#define HEAD_PLAN_NO_FP_CONTRACT
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

namespace head_plan_detail {

// fabric packet headers a RISC (head_plan.hpp)
constexpr uint32_t kHeaders = moe_head_port_headers::kHeadersPerRisc;
// a router core's runtime-arg bound: tt-metal's portable floor of runtime args a core (kernel_types.hpp)
constexpr uint32_t kRouterArgs = tt::tt_metal::max_runtime_args;
constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kEngineLogitsOverhead =
    3.0;  // the logits on the matmul cores: their matmul's cost over the router cores'

using head_math::align_to_64;
using head_math::ceil_div;
std::string kilobytes(double bytes) { return format_fixed(bytes / 1024, 0); }
std::string to_text(int64_t value) { return std::to_string(value); }

int64_t round_us(double value) { return static_cast<int64_t>(std::nearbyint(value)); }

enum class Cells : uint8_t { None, Column, Row, Rows };

// router_cells: where the router cores go.
// router_cores: the router cores (a row tile each of the chip's owned rows of one router iteration).
Cells router_cells(const HeadShape& shape, uint32_t engine_rows, uint32_t engine_columns, uint32_t router_cores) {
    const uint32_t grid_rows = shape.grid[1];
    if (router_cores + 2 * shape.links + 1 <= grid_rows) {
        return Cells::Column;
    }
    if (engine_rows < grid_rows && router_cores <= engine_columns) {
        return Cells::Row;
    }
    if (engine_rows < grid_rows && router_cores <= engine_columns * (grid_rows - engine_rows)) {
        return Cells::Rows;
    }
    return Cells::None;
}

int64_t region_of(const Regions& regions, const std::string& name) {
    for (const auto& [region_name, bytes] : regions) {
        if (region_name == name) {
            return bytes;
        }
    }
    return 0;
}

// cores_check: every per-core requirement past the matmul cores' arena; "" or why not. The ports' buffers
// (logits sub-blocks, routing exchange packets, x-gather staging) and the watcher's grow the arena up to arena_cap, as
// the program grows it (head_program: the arena is one size on every core).
std::string cores_check(
    const HeadShape& shape,
    const HeadLayout& layout,
    const ReduceScatterPlan& reduce_scatter,
    int64_t& arena,
    int64_t arena_cap) {
    const uint32_t tp_size = shape.tp_size, links = shape.links, grid_rows = shape.grid[1];
    const bool ring = shape.ring && tp_size > 2;
    namespace counts_words = moe_head_reduce_scatter_words;  // (the counts word: a byte a block, up to 4 blocks)
    if (reduce_scatter.core_block_tiles >= counts_words::counts_block(0).limit() ||
        (tp_size > counts_words::kCountsBlocks && reduce_scatter.scatter != -2)) {
        return "reduce-scatter counts word: blocks of < " + to_text(counts_words::counts_block(0).limit()) +
               " tiles (P " + to_text(reduce_scatter.core_block_tiles) + "), past TP " +
               to_text(counts_words::kCountsBlocks) + " the rows scatter only";
    }
    if (port_group(shape) == 0) {
        return "packet headers: none left for the port's packet group (" + to_text(kHeaders) + " a RISC)";
    }
    if (shape.latent) {
        const uint32_t num_destinations = max_direction_destinations(tp_size, ring);
        constexpr uint32_t kMaxLatentDestinations = moe_head_port_headers::kMaxLatentDestinations;  // (3)
        if (num_destinations > kMaxLatentDestinations) {
            return "latent all-to-all: " + to_text(num_destinations) + " destination blocks a port > " +
                   to_text(kMaxLatentDestinations);
        }
    }
    const uint32_t num_router_cores =
        shape.rows / 32 / tp_size / layout.router_iterations;  // (the router cores: one router iteration's row tiles)
    if (layout.engine_columns * layout.engine_rows / links > moe_head_reduce_scatter_words::kMaxPortCores) {
        return "a port's reduce-scatter cores: " + to_text(layout.engine_columns * layout.engine_rows / links) + " > " +
               to_text(moe_head_reduce_scatter_words::kMaxPortCores) + " (the port reader's rdc / seen tables)";
    }
    if (3 * links > grid_rows) {
        return "mover column: " + to_text(2 * links) + " ports + " + to_text(links) + " copy cores > " +
               to_text(grid_rows) + " cells";
    }
    if (num_router_cores + 2 * links + 1 > grid_rows) {
        const int64_t free_cells = (int64_t(grid_rows) - layout.engine_rows) * layout.engine_columns;
        if (layout.engine_rows >= grid_rows ||
            !(num_router_cores <= layout.engine_columns || num_router_cores <= free_cells)) {
            return "router cores: " + to_text(num_router_cores) +
                   " (a row tile each of a chip's owned rows of a router iteration) fit neither the mover column (" +
                   to_text(grid_rows) + " cells less " + to_text(2 * links) + " ports and the watcher) nor the " +
                   to_text(free_cells) + " free cells under the matmul cores (" + to_text(layout.engine_columns) + "x" +
                   to_text(layout.engine_rows) + ")";
        }
    }
    const uint32_t num_planner_only_cores = planner_only_cores(
        shape.row_blocks,
        head_free_cells(
            shape.grid[0],
            grid_rows,
            layout.engine_columns,
            layout.engine_rows,
            num_router_cores + 2 * links + 1 > grid_rows ? num_router_cores : 0)
            .size());
    const uint32_t expert_tiles = shape.router_candidates / 32;
    const auto [router_offsets, router_bytes] =
        router_layout(tp_size, expert_tiles, shape.top_k, expert_tiles, shape.row_blocks > 1);
    if (router_bytes > arena) {
        return "router cores: " + kilobytes(router_bytes) + " KB > the arena's " + kilobytes(arena) + " KB";
    }
    const RouterLogitsLayout logits{num_router_cores, links, max_direction_destinations(tp_size, ring)};
    const int64_t logits_partials_bytes = int64_t(logits.slots(0, 1)) * expert_tiles * kFp32TileBytes;
    if (logits_partials_bytes > arena_cap) {
        return "the ports' logits sub-blocks: " + kilobytes(logits_partials_bytes) + " KB > the arena's " +
               kilobytes(arena_cap) + " KB";
    }
    // (the planner and the exchange: the whole chunk's tokens - every row block's)
    const uint32_t num_chips = shape.num_chips(), tokens_per_chip = shape.tokens_per_chip_all_blocks(),
                   top_k = shape.top_k, experts_per_chip = shape.experts_per_chip(), accumulators = shape.accumulators;
    namespace routing_words = moe_head_routing_words;  // (the planner's limits: its entries' fields, its counters)
    if (num_chips * experts_per_chip > routing_words::kLocalCounterWords ||
        tokens_per_chip > routing_words::kMaxTokens || experts_per_chip > routing_words::kMaxExpertsPerChip ||
        shape.tokens_per_chip() % 32) {
        return "routing planner: N EPC " + to_text(num_chips * experts_per_chip) +
               " <= " + to_text(routing_words::kLocalCounterWords) + ", S " + to_text(tokens_per_chip) +
               " <= " + to_text(routing_words::kMaxTokens) + " tokens a chip, EPC " + to_text(experts_per_chip) +
               " <= " + to_text(routing_words::kMaxExpertsPerChip);
    }
    // (the last row block's planner - or the only one's - over the router's dead buffers [0, bias) where it fits)
    const auto placement = place_planner(
        num_chips,
        tokens_per_chip,
        top_k,
        experts_per_chip,
        accumulators,
        num_router_cores,
        region_of(router_offsets, "bias"),
        router_bytes,
        arena,
        num_planner_only_cores);
    const uint32_t planner_instances = placement.planner_instances;
    if (!placement.ok) {
        const std::string what = !placement.sizes.reason.empty() ? placement.sizes.reason
                                                                 : kilobytes(placement.step) + " KB past " +
                                                                       kilobytes(placement.router_region_start) + " KB";
        return "routing planner: " + what + " > the arena's " + kilobytes(arena) + " KB";
    }
    const auto paths = routing_paths(shape.sp_rows, tp_size, ring, links, shape.first_hops);
    if (std::holds_alternative<std::string>(paths)) {
        return "routing exchange: " + std::get<std::string>(paths);
    }
    const auto [max_x_packets, max_y_packets, max_senders] = std::get<RoutingPaths>(paths);
    const int64_t slot_bytes = routing_slot_bytes(tokens_per_chip, top_k, experts_per_chip, planner_instances);
    const int64_t x_gather_bytes =
        port_cb_bytes(layout.k_step_tiles, shape.payload, port_group(shape));  // (the x-gather's staging, after them)
    const int64_t port_bytes =
        align_to_64(align_to_64(logits_partials_bytes) + int64_t(max_x_packets) * slot_bytes) + x_gather_bytes;
    if (port_bytes > arena_cap) {
        return "routing exchange: a port's buffers " + kilobytes(port_bytes) + " KB (logits " +
               kilobytes(logits_partials_bytes) + " + " + to_text(max_x_packets) + " packets of " +
               format_fixed(slot_bytes / 1024.0, 1) + " KB + x-gather staging " + kilobytes(x_gather_bytes) +
               " KB) > the arena's " + kilobytes(arena_cap) + " KB";
    }
    if (2 * int64_t(max_y_packets) * slot_bytes > arena_cap) {
        return "routing exchange: the watcher's Y buffers " + kilobytes(2 * int64_t(max_y_packets) * slot_bytes) +
               " KB > the arena's " + kilobytes(arena_cap) + " KB";
    }
    arena = std::max({arena, align_to_64(port_bytes), align_to_64(2 * int64_t(max_y_packets) * slot_bytes)});
    const int64_t planner_args_length = planner_arg_words(num_chips, planner_instances, max_senders);
    const int64_t iteration_args =
        layout.router_iterations > 1 ? 8 + 2 * links + layout.engine_columns + layout.engine_rows : 0;
    const int64_t writer_args = 10 + iteration_args + 2 + 2 * (num_router_cores + num_planner_only_cores);
    const std::vector<std::pair<std::string, int64_t>> runtime_args_counts = {
        {"BRISC", writer_args + (planner_instances > num_planner_only_cores ? planner_args_length : 0)},
        {"planner BRISC", 2 + planner_args_length},
        {"NCRISC", 9},
        {"compute", tp_size + 9},
    };
    std::string too_many;
    for (const auto& [risc, count] : runtime_args_counts) {
        if (count > kRouterArgs) {
            too_many += (too_many.empty() ? "" : ", ") + ("'" + risc + "': ") + to_text(count);
        }
    }
    if (!too_many.empty()) {
        return "router cores' runtime args: {" + too_many + "} > " + to_text(kRouterArgs) + " (" +
               to_text(num_router_cores) + " router cores, " + to_text(planner_instances) + " planner instances, N " +
               to_text(num_chips) + ")";
    }
    return "";
}

bool is_l1(const HeadPlanned& planned) {
    return planned.note.starts_with("arena") || planned.note.starts_with("router cores' arena") ||
           planned.note.find("of L1") != std::string::npos;
}

// summary: why no candidate fits.
std::string summary(const std::vector<HeadPlanned>& unfit, int64_t arena_max) {
    std::vector<const HeadPlanned*> l1_refused, other_refused;
    for (const auto& planned : unfit) {
        (is_l1(planned) ? l1_refused : other_refused).push_back(&planned);
    }
    std::vector<std::string> out;
    if (!l1_refused.empty()) {
        const HeadPlanned* least = nullptr;
        int64_t least_excess = 0;
        for (const auto* planned : l1_refused) {
            int64_t excess = (planned->arena ? planned->arena : kUnlimited) - arena_max;
            if (!least || excess < least_excess) {
                least = planned;
                least_excess = excess;
            }
        }
        std::set<uint32_t> tried_k_steps, tried_row_chunks;
        for (const auto* planned : l1_refused) {
            tried_k_steps.insert(planned->layout.k_step_tiles);
            tried_row_chunks.insert(planned->layout.row_chunks);
        }
        out.push_back(
            "L1: the least arena any layout needs is " + kilobytes(least->arena) + " KB (" +
            describe_layout(least->layout) + "), a core has " + kilobytes(arena_max) + " KB; tried K steps " +
            list_string({tried_k_steps.begin(), tried_k_steps.end()}) + ", row chunks " +
            list_string({tried_row_chunks.begin(), tried_row_chunks.end()}) + ", W rings off / 5 / 4 / 3");
    }
    if (!other_refused.empty()) {
        auto sorted = other_refused;
        std::stable_sort(sorted.begin(), sorted.end(), [](const HeadPlanned* left, const HeadPlanned* right) {
            return std::make_pair(left->layout.row_chunks, -int64_t(left->layout.k_step_tiles)) <
                   std::make_pair(right->layout.row_chunks, -int64_t(right->layout.k_step_tiles));
        });
        std::vector<std::string> reasons;
        const HeadPlanned* first = nullptr;
        for (const auto* planned : sorted) {
            std::string reason = planned->note.substr(0, planned->note.find(':'));
            if (std::find(reasons.begin(), reasons.end(), reason) == reasons.end()) {
                reasons.push_back(reason);
                if (!first) {
                    first = planned;
                }
            }
        }
        std::string more =
            reasons.size() > 1 ? " (and " + to_text(reasons.size() - 1) + " other reason(s))" : std::string();
        out.push_back(first->note + " at " + describe_layout(first->layout) + more);
    }
    std::string joined;
    for (size_t i = 0; i < out.size(); ++i) {
        joined += (i ? "; " : "") + out[i];
    }
    return joined;
}

// degradation: what L1 forced.
std::string degradation(const HeadPlanned& chosen, const std::optional<HeadPlanned>& unlimited) {
    HEAD_PLAN_NO_FP_CONTRACT
    if (!unlimited || chosen.predicted_us <= unlimited->predicted_us * 1.005) {
        return "";
    }
    const auto &chosen_layout = chosen.layout, &unlimited_layout = unlimited->layout;
    std::vector<std::string> changes;
    if (chosen_layout.k_step_tiles != unlimited_layout.k_step_tiles) {
        changes.push_back(
            "K step " + to_text(unlimited_layout.k_step_tiles) + " -> " + to_text(chosen_layout.k_step_tiles));
    }
    if (chosen_layout.row_chunks != unlimited_layout.row_chunks) {
        changes.push_back(
            "row chunks " + to_text(unlimited_layout.row_chunks) + " -> " + to_text(chosen_layout.row_chunks));
    }
    if (chosen_layout.engine_rows != unlimited_layout.engine_rows ||
        chosen_layout.row_tiles_per_core != unlimited_layout.row_tiles_per_core) {
        changes.push_back(
            "matmul core rows x row_tiles_per_core " + to_text(unlimited_layout.engine_rows) + "x" +
            to_text(unlimited_layout.row_tiles_per_core) + " -> " + to_text(chosen_layout.engine_rows) + "x" +
            to_text(chosen_layout.row_tiles_per_core));
    }
    if (chosen_layout.compact_reduce_scatter_zones != unlimited_layout.compact_reduce_scatter_zones) {
        changes.push_back("compact RS zones");
    }
    for (const auto& [name, value] : chosen.parts) {
        if (name == "wring" && value) {
            changes.push_back("W streamed from DRAM every chunk (a ring of " + to_text(value) + " slots)");
        }
    }
    std::string joined;
    for (size_t i = 0; i < changes.size(); ++i) {
        joined += (i ? ", " : "") + changes[i];
    }
    return "L1-limited: " + (joined.empty() ? std::string("another layout") : joined) + " - predicted " +
           format_fixed(chosen.predicted_us, 0) + " us vs " + format_fixed(unlimited->predicted_us, 0) +
           " us with unlimited L1 (+" + format_fixed(chosen.predicted_us - unlimited->predicted_us, 0) + " us, +" +
           format_fixed(100 * (chosen.predicted_us / unlimited->predicted_us - 1), 0) + "%)";
}

uint32_t engine_width(const HeadShape& shape) {
    int64_t engine_columns = std::min<int64_t>(int64_t(shape.grid[0]) - 1, shape.shared_expert_dim / 32);
    if (shape.latent) {
        engine_columns = std::min<int64_t>(engine_columns, *shape.latent / 32 / shape.tp_size);
    }
    return engine_columns < 0 ? 0 : uint32_t(engine_columns);
}

// (engine_rows, row_tiles_per_core, row_chunks; a gate / up pair a row tile in a DEST half)
std::vector<std::array<uint32_t, 3>> head_layouts(const HeadShape& shape) {
    constexpr uint32_t max_row_tiles_per_core = kDestTiles / 2;
    const uint32_t tp_size = shape.tp_size, grid_rows = shape.grid[1];
    const uint32_t engine_columns = engine_width(shape);
    const uint32_t row_tiles = shape.rows / 32;
    std::vector<std::array<uint32_t, 3>> out;
    if (shape.rows % 32 || row_tiles % tp_size) {
        return out;
    }
    const uint32_t owned_row_tiles = row_tiles / tp_size;
    for (uint32_t row_chunks = 1; row_chunks <= owned_row_tiles; ++row_chunks) {
        if (owned_row_tiles % row_chunks) {
            continue;
        }
        const uint32_t chunk_row_tiles = row_tiles / row_chunks;
        for (uint32_t engine_rows = grid_rows; engine_rows > 0; --engine_rows) {
            if (chunk_row_tiles % engine_rows || chunk_row_tiles / engine_rows > max_row_tiles_per_core) {
                continue;
            }
            bool router_fits = false;  // (the router cores fit for some router iteration count)
            for (uint32_t iterations = 1; iterations <= row_chunks && !router_fits; ++iterations) {
                router_fits =
                    row_chunks % iterations == 0 &&
                    router_cells(shape, engine_rows, engine_columns, owned_row_tiles / iterations) != Cells::None;
            }
            if (!router_fits) {
                continue;
            }
            out.push_back({engine_rows, chunk_row_tiles / engine_rows, row_chunks});
        }
    }
    return out;
}

std::vector<uint32_t> k_steps(const HeadShape& shape) {
    const uint32_t k_shard_tiles = shape.hidden_dim / 32 / shape.tp_size;
    std::vector<uint32_t> out;
    for (uint32_t step = 16; step >= 1; --step) {
        if (k_shard_tiles % step == 0 && (k_shard_tiles / step) % 2 == 0) {
            out.push_back(step);
        }
    }
    return out;
}

}  // namespace head_plan_detail

using namespace head_plan_detail;

uint32_t port_group(const HeadShape& shape) {
    const uint32_t others = moe_head_port_headers::headers_besides_group(
        shape.latent ? max_direction_destinations(shape.tp_size, shape.ring && shape.tp_size > 2) : 0);
    return kHeaders > others ? std::min(kMaxPortGroup, kHeaders - others) : 0;
}

std::string describe_layout(const HeadLayout& layout) {
    return "matmul cores " + to_text(layout.engine_columns) + "x" + to_text(layout.engine_rows) +
           " row_tiles_per_core " + to_text(layout.row_tiles_per_core) + ", " + to_text(layout.row_chunks) +
           " row chunk" + (layout.row_chunks > 1 ? "s" : "") + ", K step " + to_text(layout.k_step_tiles) +
           (layout.router_iterations > 1 ? ", " + to_text(layout.router_iterations) + " router iterations" : "") +
           (layout.whole_k_families ? ", x families over the whole K" : "");
}

ReduceScatterPlan make_reduce_scatter_plan(const HeadShape& shape, const HeadLayout& layout) {
    return ReduceScatterPlan(
        shape.tp_size,
        shape.ring && shape.tp_size > 2,
        layout.engine_columns,
        layout.engine_rows,
        layout.row_tiles_per_core,
        shape.hidden_dim / 32,
        shape.reduce_scatter_dim(),
        shape.links,
        kWidePassTiles / layout.row_tiles_per_core,
        port_packet_tiles(layout.k_step_tiles, shape.payload),
        layout.compact_reduce_scatter_zones,
        !shape.gate_up_holds_dest,
        shape.tokens_per_chip() / 32 / layout.row_chunks);
}

SharedExpertSizing size_shared_expert(
    const HeadShape& shape, const HeadLayout& layout, const ReduceScatterPlan& scatter, int64_t arena_cap) {
    SharedExpertArgs sizing_args;
    sizing_args.rows = layout.matrix_rows();
    sizing_args.hidden_dim = shape.hidden_dim;
    sizing_args.shared_expert_dim = shape.shared_expert_dim;
    sizing_args.engine_columns = layout.engine_columns;
    sizing_args.engine_rows = layout.engine_rows;
    sizing_args.row_tiles_per_core = layout.row_tiles_per_core;
    sizing_args.k_step_tiles = layout.k_step_tiles;
    sizing_args.shards = shape.tp_size;
    if (shape.latent) {
        sizing_args.latent = *shape.latent / 32 / shape.tp_size;
    }
    sizing_args.router = std::make_pair(
        shape.router_candidates / 32, shape.hidden_dim / shape.tp_size / 32);  // (the logits on the matmul cores)
    sizing_args.router_iterations = layout.router_iterations;
    sizing_args.arena_max = arena_cap;
    sizing_args.w_dtype = shape.w_dtype;
    sizing_args.gate_up_holds_dest = shape.gate_up_holds_dest;
    sizing_args.whole_k_families = layout.whole_k_families;
    sizing_args.segment_steps = layout.segment_steps;
    return SharedExpertSizing(sizing_args, scatter);
}

namespace head_plan_detail {

// (sized engine or nullopt, arena bytes, why not)
struct HeadSized {
    std::optional<SharedExpertSizing> sizing;
    int64_t arena = 0;
    std::string reason;
};

HeadSized head_size(const HeadShape& shape, const HeadLayout& layout, int64_t arena_cap) {
    std::optional<ReduceScatterPlan> reduce_scatter;
    std::optional<SharedExpertSizing> sizing;
    try {
        reduce_scatter = make_reduce_scatter_plan(shape, layout);
        sizing = size_shared_expert(shape, layout, *reduce_scatter, arena_cap);
    } catch (const ArenaTooLarge& error) {
        return {
            std::nullopt,
            error.need,
            "arena " + kilobytes(error.need) + " KB > " + kilobytes(arena_cap) + " KB (W ring at the least)"};
    } catch (const SizingError& error) {
        const std::string why = error.what();
        return {std::nullopt, 0, why.empty() ? "sizing failed" : why};
    }
    const int64_t need = align_to_64(router_min_bytes(shape.tp_size, shape.router_candidates, shape.top_k));
    if (need > arena_cap) {
        return {std::nullopt, need, "router cores' arena " + kilobytes(need) + " KB > " + kilobytes(arena_cap) + " KB"};
    }
    int64_t arena = std::max(sizing->arena_bytes, need);
    std::string why = cores_check(shape, layout, *reduce_scatter, arena, arena_cap);
    if (!why.empty()) {
        return {std::nullopt, arena, why};
    }
    return {std::move(sizing), arena, ""};
}

// The cost model's rates, us. Measured on a Blackhole LoudBox (bh-lb-09) with its Ethernet firmware modified for 200G
// links; the code version is not recorded and there is no calibration script. Production firmware may give other link
// rates (link_gbs, round_us). TODO: a calibration script to re-measure these
struct HeadCost {
    double clock_mhz = 1.35e3;
    double tile_cycles = 20;
    double round_us = 0.9774;
    double link_gbs = 20.89;
    double dram_gbs = 244.5;
    double router_tile_cycles = 20;
    double chain_us = 83.11;
    double chunk_us = 48.04;
    double base_us = 26.21;
    double noc_gbs = 11.69;
    double chain_us_per_expert_tile_k = 0.1852;
    double router_barrier_us = 5.0;  // (a router iteration's barrier across the TP ring: estimated, not calibrated)
    double x_multicast_gbs = 43.98;
    // a fabric packet's cost past its bytes (link_gbs prices full packets; ~0.18 us a packet, the x gather on the
    // GLM-5.3 4x4 carve): a K step that is not a multiple of a packet's tiles sends a partial packet each step,
    // charged the share of a packet it leaves empty
    double packet_us = 0.18;
};

std::pair<double, Parts> head_cost(
    const HeadShape& shape, const HeadLayout& layout, const SharedExpertSizing& sizing, const HeadCost& cost = {}) {
    HEAD_PLAN_NO_FP_CONTRACT
    const int64_t tp_size = shape.tp_size, row_tiles_per_core = layout.row_tiles_per_core,
                  row_chunks = layout.row_chunks;
    const int64_t hidden_tiles = shape.hidden_dim / 32, shared_expert_tiles = shape.shared_expert_dim / 32;
    int64_t gate_up_width = 0;  // (the busiest column's gate / up and latent tiles)
    for (uint32_t column = 0; column < sizing.column_pairs.size(); ++column) {
        gate_up_width = std::max<int64_t>(
            gate_up_width, 2 * sizing.column_pairs[column] + (shape.latent ? sizing.latent_column_tiles[column] : 0));
    }
    const int64_t down_width = sizing.max_down_column_tiles;
    const double gate_up_us =
        double(row_chunks * row_tiles_per_core * hidden_tiles * gate_up_width) * cost.tile_cycles / cost.clock_mhz +
        double(row_chunks * sizing.gate_up_passes * sizing.num_k_steps) * cost.round_us;
    const double down_us =
        double(row_chunks * row_tiles_per_core * shared_expert_tiles * down_width) * cost.tile_cycles / cost.clock_mhz +
        double(row_chunks * sizing.down_passes * sizing.down_k_steps) * cost.round_us;
    const bool ring_hops = shape.ring && tp_size > 2;
    const double rate = double(shape.links) * cost.link_gbs * 1e3;
    double x_us, latent_us = 0.0;
    if (ring_hops) {
        const double hops = double(tp_size - 1) / 2;
        x_us = std::floor(hops * sizing.rows * shape.hidden_dim / double(tp_size)) * 2 / rate;
        if (shape.latent) {
            latent_us = std::floor(std::floor(hops * shape.rows * *shape.latent / double(tp_size)) / double(tp_size)) *
                        2 / rate;
        }
    } else {
        const int64_t hops = tp_size - 1;
        const int64_t x_bytes = hops * sizing.rows * shape.hidden_dim / tp_size * 2;
        x_us = double(x_bytes) / rate;
        if (shape.latent) {
            const int64_t latent_bytes = hops * shape.rows * int64_t(*shape.latent) / tp_size / tp_size * 2;
            latent_us = double(latent_bytes) / rate;
        }
    }
    const double reduce_scatter_us = x_us;  // (its packets: sub-blocks, not K steps)
    {  // the x gather's partial packets: ceil(K step / tiles a packet) packets a row tile's K step
        const double tiles_per_packet = double(std::max<int64_t>(1, int64_t(shape.payload) / kBf16TileBytes));
        const double packets_per_step = std::ceil(double(layout.k_step_tiles) / tiles_per_packet);
        const double step_units = x_us * rate / (double(layout.k_step_tiles) * kBf16TileBytes);  // (row tile x K step)
        x_us += step_units * (packets_per_step - double(layout.k_step_tiles) / tiles_per_packet) * cost.packet_us /
                double(shape.links);
    }
    const int64_t w_bytes = sizing.dram_w_bytes();
    const double w_us = double(w_bytes * (sizing.w_ring_slots ? row_chunks : 1)) / (cost.dram_gbs * 1e3);
    const double w_noc_us = double(row_chunks * w_bytes) / double(layout.engine_columns) / (cost.noc_gbs * 1e3);
    const double math_us = gate_up_us + down_us;
    const double x_multicast_us =
        double(row_chunks * sizing.gate_up_passes) * (double(hidden_tiles) / 2) * double(row_tiles_per_core) *
        kBf16TileBytes / double(std::min(sizing.family0_size, sizing.family1_size)) / (cost.x_multicast_gbs * 1e3);
    const double compute_us =
        std::max({math_us, w_noc_us, x_multicast_us}) / double(row_chunks) + cost.chunk_us * (row_chunks > 1 ? 1 : 0);
    const double steady_us =
        std::max({compute_us, (x_us + latent_us + reduce_scatter_us) / double(row_chunks), w_us / double(row_chunks)});
    double shared_expert_us = (x_us + latent_us) / double(row_chunks) + double(row_chunks - 1) * steady_us +
                              compute_us + reduce_scatter_us / double(row_chunks);
    if (row_chunks == 1) {
        shared_expert_us = std::max(shared_expert_us, w_us + down_us + reduce_scatter_us);
    }
    const int64_t expert_tiles = shape.router_candidates / 32;
    const double router_chain_us =
        cost.chain_us + cost.chain_us_per_expert_tile_k * double(expert_tiles) * double(shape.top_k);
    const int64_t expert_tiles_per_column = ceil_div(expert_tiles, layout.engine_columns);
    const int64_t hidden_tiles_per_chip = hidden_tiles / tp_size;
    const double engine_logits_us = kEngineLogitsOverhead * double(row_chunks) * double(row_tiles_per_core) *
                                    double(expert_tiles_per_column) * double(hidden_tiles_per_chip) *
                                    cost.router_tile_cycles / cost.clock_mhz;
    shared_expert_us += engine_logits_us;  // (the logits on the matmul cores)
    // (router iterations: the router cores' chain once an iteration, a barrier across the TP ring between them)
    const double router_stage_us = engine_logits_us + double(layout.router_iterations) * router_chain_us +
                                   double(layout.router_iterations - 1) * cost.router_barrier_us;
    const double total_us = cost.base_us + std::max(shared_expert_us, router_stage_us);
    Parts parts = {
        {"gu", round_us(gate_up_us)},
        {"down", round_us(down_us)},
        {"x", round_us(x_us)},
        {"rs", round_us(reduce_scatter_us)},
        {"w", round_us(w_us)},
        {"wnoc", round_us(w_noc_us)},
        {"xmc", round_us(x_multicast_us)},
        {"owners", int64_t(std::min(sizing.family0_size, sizing.family1_size))},
        {"se", round_us(shared_expert_us)},
        {"chain", round_us(router_stage_us)},
        {"wring", int64_t(sizing.w_ring_slots)},
    };
    return {total_us, parts};
}

// The owner protocol relies on the same per-column order for packing, multicasts and packet waits.
static bool owner_passes_match(const SharedExpertSizing& sizing) {
    namespace owner = moe_head_owner;
    if (sizing.gate_up_passes != owner::groups) {
        return false;
    }
    for (uint32_t x = 0; x < owner::columns; ++x) {
        if (sizing.gate_up_pass_widths[x].size() != owner::groups ||
            sizing.gate_up_pass_latent[x].size() != owner::groups) {
            return false;
        }
        for (uint32_t pass = 0; pass < owner::groups; ++pass) {
            const auto width = sizing.gate_up_pass_widths[x][pass] - sizing.gate_up_pass_latent[x][pass];
            if (width != (owner::produces(x, pass) ? 2u : 0u)) {
                return false;
            }
        }
    }
    return true;
}

// Across lengths, pack the same gate/up and latent streams. Only down
// changes ownership when a single row chunk can exchange H directly.
static bool separate_down_weights(const HeadShape& shape, const HeadLayout& layout) {
    namespace owner = moe_head_owner;
    // The weight stream follows a fixed bank rotation, grid and pair permutation.
    const bool compatible = shape.dram_banks == owner::banks && shape.tp_size == owner::ranks &&
                            layout.engine_columns == owner::columns && layout.engine_rows == owner::rows &&
                            layout.row_tiles_per_core == owner::tile_rows && shape.w_dtype == WeightDtype::Bf8 &&
                            shape.hidden_dim == owner::output_tiles * owner::ranks * tt::constants::TILE_WIDTH &&
                            shape.shared_expert_dim == owner::input_tiles * tt::constants::TILE_WIDTH &&
                            shape.latent == shape.hidden_dim / 2 && shape.gate_up_holds_dest &&
                            port_packet_tiles(layout.k_step_tiles, shape.payload) >= 3;
    // Limit the exchange and router overlap to the measured Kimi 4x4 schedule.
    const bool tuned = shape.sp_rows == 4 && shape.ring && shape.sp_ring && !shape.transposed && shape.links == 2 &&
                       shape.grid == kHeadGrid && shape.router_candidates == 896 && shape.fold == 1 &&
                       shape.top_k == 16 && shape.accumulators == 24 && layout.k_step_tiles == 14;
    return compatible && tuned;
}

static bool supports_owner_down(const HeadShape& shape, const HeadLayout& layout, const SharedExpertSizing& sizing) {
    namespace owner = moe_head_owner;
    const auto panel_bytes = owner::slot_tiles * sizing.w_tile_bytes;
    return layout.separate_down && shape.rows == owner::rows * owner::tile_rows * tt::constants::TILE_HEIGHT &&
           shape.row_blocks == 1 && shape.splits == 1 && shape.forward_chunks == 1 &&
           (!shape.row_tokens || shape.row_tokens == shape.rows) && layout.row_chunks == 1 &&
           layout.router_iterations == 1 && !layout.whole_k_families && !layout.compact_reduce_scatter_zones &&
           sizing.at("wown") + 2 * panel_bytes <= sizing.at("win") &&
           sizing.at("wown") + owner::slots * panel_bytes <= sizing.at("hown");
}

// For multi-pass gate/up, break cost ties by grouping two full fabric packets per X and W handoff.
// Keep each FP32 accumulation and gather segment intact so that the order of additions stays the same.
static void pair_gate_up_transfers(const HeadShape& shape, int64_t arena_max, std::vector<HeadPlanned>& plans) {
    if (plans.empty() || shape.latent || shape.gate_up_holds_dest || plans.front().predicted_us == kInfinity) {
        return;
    }
    auto& best = plans.front();
    const uint32_t step = best.layout.k_step_tiles;
    if (step != shape.payload / kBf16TileBytes) {
        return;
    }
    // Keep the smaller step for earlier relays on a TP line with just one chunk.
    if ((!shape.ring || shape.tp_size == 2) && best.layout.row_chunks == 1) {
        return;
    }
    auto paired = best.layout;
    paired.k_step_tiles = paired.gate_up_accumulation_tiles = 2 * step;
    for (auto& candidate : plans) {
        // X ownership and arrival buffer offsets can change to fit the wider transfer in L1.
        paired.compact_reduce_scatter_zones = candidate.layout.compact_reduce_scatter_zones;
        paired.whole_k_families = candidate.layout.whole_k_families;
        if (candidate.predicted_us != best.predicted_us || candidate.layout != paired) {
            continue;
        }
        const auto narrow = head_size(shape, best.layout, arena_max);
        const auto wide = head_size(shape, candidate.layout, arena_max);
        if (narrow.sizing && wide.sizing && narrow.sizing->gate_up_passes > 1 &&
            // Pairing streaming steps can delay the first multicast. Require reuse on both schedules.
            narrow.sizing->can_retain_x_segment() && wide.sizing->can_retain_x_segment() &&
            narrow.sizing->x_segment_steps() == 2 * wide.sizing->x_segment_steps() &&
            narrow.sizing->router_k_chunk_tiles == wide.sizing->router_k_chunk_tiles) {
            candidate.layout.gate_up_accumulation_tiles = step;
            std::swap(best, candidate);
        }
        return;
    }
}

// The row scatter and router address equal TP slices. The engine only needs
// the prefix that can contain real tokens. Keep complete row pairs for the
// two directions of the X gather and keep every TP owner represented.
// Latent heads scatter columns, where changing the grid changes the reduction order.
static void trim_padded_rows(const HeadShape& shape, int64_t arena_max, std::vector<HeadPlanned>& plans) {
    if (plans.empty() || plans.front().predicted_us == kInfinity || shape.latent || !shape.row_tokens ||
        shape.splits != 1 || shape.row_blocks != 1 || shape.forward_chunks != 1) {
        return;
    }
    auto layout = plans.front().layout;
    const uint32_t engine_rows = 2 * ceil_div(shape.row_tokens, 2 * 32);
    const uint32_t padded_tiles = shape.rows / 32;
    const uint32_t owner_tiles = padded_tiles / shape.tp_size;
    if (layout.row_chunks != 1 || layout.row_tiles_per_core != 2 || engine_rows > shape.grid[1] ||
        engine_rows >= padded_tiles || padded_tiles - engine_rows >= owner_tiles ||
        router_cells(shape, engine_rows, layout.engine_columns, owner_tiles) == Cells::None) {
        return;
    }
    // Fewer gate/up passes can change how K segments from different TP ranks
    // interleave. Preserve the original segment boundaries and FP32 add order.
    const auto full = head_size(shape, layout, arena_max);
    layout.segment_steps = full.sizing.value().x_segment_steps();
    layout.engine_rows = engine_rows;
    layout.row_tiles_per_core = 1;
    const auto trimmed = head_size(shape, layout, arena_max);
    if (trimmed.sizing) {
        auto [us, parts] = head_cost(shape, layout, *trimmed.sizing);
        if (us < plans.front().predicted_us) {
            plans.insert(plans.begin(), HeadPlanned{layout, trimmed.arena, us, std::move(parts), ""});
        }
    }
}

std::vector<HeadPlanned> head_plan_layouts(
    const HeadShape& shape, int64_t arena_max, bool keep_unfit, uint32_t min_router_iterations = 1) {
    const uint32_t engine_columns = engine_width(shape);
    // each layout with the fewest router iterations (from min_router_iterations) that fit - for one layout more
    // iterations only add router chains and barriers - and the layouts ranked by cost: a layout that needs router
    // iterations wins where its matmul cores outweigh them (e.g. 10x10 row_tiles_per_core 2 at 1280 rows on a 10-wide
    // grid over 10x8 row_tiles_per_core 1 in 5 chunks)
    std::vector<HeadPlanned> out;
    for (const auto& [engine_rows, row_tiles_per_core, row_chunks] : head_layouts(shape)) {
        for (uint32_t k_step_tiles : k_steps(shape)) {
            // (the fewest router iterations that fit: router_iterations divides the row chunks)
            for (uint32_t iterations = min_router_iterations; iterations <= row_chunks; ++iterations) {
                if (row_chunks % iterations) {
                    continue;
                }
                const std::vector<bool> compacts = shape.reduce_scatter_dim() == -2 && shape.tp_size <= 4
                                                       ? std::vector<bool>{false, true}
                                                       : std::vector<bool>{false};
                HeadLayout layout;
                HeadSized sized;
                // (the x families of a shard's K first, then the whole K's)
                for (bool whole_k_families : {false, true}) {
                    for (bool compact : compacts) {
                        layout = HeadLayout{
                            .engine_rows = engine_rows,
                            .row_tiles_per_core = row_tiles_per_core,
                            .row_chunks = row_chunks,
                            .k_step_tiles = k_step_tiles,
                            .gate_up_accumulation_tiles = k_step_tiles,
                            .engine_columns = engine_columns,
                            .compact_reduce_scatter_zones = compact,
                            .router_iterations = iterations,
                            .whole_k_families = whole_k_families};
                        sized = head_size(shape, layout, arena_max);
                        if (sized.sizing) {
                            layout.separate_down =
                                separate_down_weights(shape, layout) && owner_passes_match(*sized.sizing);
                            layout.owner_down = supports_owner_down(shape, layout, *sized.sizing);
                            break;
                        }
                    }
                    if (sized.sizing) {
                        break;
                    }
                }
                if (!sized.sizing) {
                    if (keep_unfit) {
                        out.push_back(HeadPlanned{layout, sized.arena, kInfinity, {}, sized.reason});
                    }
                    continue;
                }
                auto [predicted_us, parts] = head_cost(shape, layout, *sized.sizing);
                out.push_back(HeadPlanned{layout, sized.arena, predicted_us, parts, ""});
                break;
            }
        }
    }
    // (a tie: the smaller K step - GLM-5.3 at 6 KB, K step 6 over 12: up to -1% moe_head)
    std::stable_sort(out.begin(), out.end(), [](const HeadPlanned& left, const HeadPlanned& right) {
        return std::make_pair(left.predicted_us, int64_t(left.layout.k_step_tiles)) <
               std::make_pair(right.predicted_us, int64_t(right.layout.k_step_tiles));
    });
    pair_gate_up_transfers(shape, arena_max, out);
    trim_padded_rows(shape, arena_max, out);
    return out;
}

std::string shape_checks(const HeadShape& shape) {
    const uint32_t tp_size = shape.tp_size, hidden_dim = shape.hidden_dim;
    if (tp_size < 2) {
        return "TP " + to_text(tp_size) + ": the MoE head gathers x over the TP axis (TP >= 2)";
    }
    if (tp_size > 4 && shape.latent) {
        return "TP " + to_text(tp_size) +
               " > 4 with a latent: the latent all-to-all sends a port's destination blocks under one packet header "
               "each - at most 3 (a port's latent block) - a mesh with TP 2 or 4";
    }
    if (tp_size > 8) {
        return "TP " + to_text(tp_size) + " > 8: the routing / combine port tables (a mesh with TP <= 8)";
    }
    if (shape.grid[0] < 2 || shape.grid[0] > kMaxGridColumns) {
        return "a " + to_text(shape.grid[0]) + "-column compute grid: the head is at most " +
               to_text(kMaxEngineColumns) + " matmul-core columns and the movers' column (2 to " +
               to_text(kMaxGridColumns) + " columns)";
    }
    if (shape.links != 1 && shape.links != 2) {
        return to_text(shape.links) + " links: 1 or 2 (a port per direction and link)";
    }
    if (hidden_dim % (32 * tp_size)) {
        return "H " + to_text(hidden_dim) + " is not whole tiles over TP " + to_text(tp_size) + " (a multiple of " +
               to_text(32 * tp_size) + ")";
    }
    const uint32_t k_shard_tiles = hidden_dim / 32 / tp_size;
    if (k_steps(shape).empty()) {
        return "H / 32 / TP = " + to_text(k_shard_tiles) +
               " tiles a shard: no K step <= 16 gives an even count a shard (an even shard)";
    }
    if (shape.shared_expert_dim < 32 || shape.shared_expert_dim % 32) {
        return "the shared expert's I / TP = " + to_text(shape.shared_expert_dim) +
               ": whole tiles, at least one (I_s a multiple of " + to_text(32 * tp_size) + ")";
    }
    if (shape.latent && (*shape.latent % (32 * tp_size))) {
        return "latent " + to_text(*shape.latent) + " is not whole tiles over TP " + to_text(tp_size) +
               " (a multiple of " + to_text(32 * tp_size) + ")";
    }
    if (shape.top_k % 2 || shape.top_k > 16) {
        return "top-K " + to_text(shape.top_k) +
               ": even and <= 16 (joint routing rows - K ids + K weights in 64 B - dispatch prep, routing exchange)";
    }
    if (shape.router_candidates % 32) {
        return to_text(shape.router_candidates) + " router candidates: whole tiles (a multiple of 32)";
    }
    if (shape.rows % (32 * tp_size)) {
        const int64_t nearest = ceil_div(shape.rows, 32 * tp_size) * 32 * tp_size;
        return "rows a mesh row " + to_text(shape.rows) + " must be a multiple of 32 x TP = " + to_text(32 * tp_size) +
               "; nearest valid " + to_text(nearest);
    }
    const uint32_t num_chips = shape.num_chips(), tokens_per_chip = shape.tokens_per_chip_all_blocks(),
                   experts_per_chip = shape.experts_per_chip();
    if (num_chips > moe_block_plan_words::kMaxChips || shape.accumulators > moe_block_plan_words::kAccMax) {
        return "routing planner: N " + to_text(num_chips) + " <= 32 chips, accumulators " +
               to_text(shape.accumulators) + " <= " + to_text(moe_block_plan_words::kAccMax);
    }
    namespace routing_words = moe_head_routing_words;  // (an entry's token / expert fields, the local counters)
    if (tokens_per_chip > routing_words::kMaxTokens) {
        return "routing planner: " + to_text(tokens_per_chip) + " tokens a chip > " +
               to_text(routing_words::kMaxTokens) +
               " (an entry's token field); chunk <= " + to_text(routing_words::kMaxTokens * num_chips) + " tokens";
    }
    if (experts_per_chip > routing_words::kMaxExpertsPerChip ||
        num_chips * experts_per_chip > routing_words::kLocalCounterWords) {
        return "routing planner: " + to_text(experts_per_chip) +
               " experts a chip <= " + to_text(routing_words::kMaxExpertsPerChip) + " and N x EPC " +
               to_text(num_chips * experts_per_chip) + " <= " + to_text(routing_words::kLocalCounterWords) +
               " (fold the router)";
    }
    if (engine_width(shape) < 1) {
        return "no matmul core column: I / TP " + to_text(shape.shared_expert_dim) + " or latent tiles a chip";
    }
    return "";
}

HeadFit head_plan_fit(const HeadShape& shape, int64_t arena_max, const HeadFitOptions& options) {
    HeadFit fit;
    fit.reason = shape_checks(shape);
    if (!fit.reason.empty()) {
        return fit;
    }
    if (head_layouts(shape).empty()) {
        const uint32_t owned_row_tiles = shape.rows / 32 / shape.tp_size;
        fit.reason =
            "no matmul-core layout for " + to_text(shape.rows) + " rows a mesh row (" + to_text(owned_row_tiles) +
            " row tiles an owner: row chunks of whole owner blocks, row_tiles_per_core <= " + to_text(kDestTiles / 2) +
            ", the router cores' cells)";
        return fit;
    }
    const auto candidates = head_plan_layouts(shape, arena_max, true, options.min_router_iterations);
    std::vector<HeadPlanned> fitting;
    for (const auto& planned : candidates) {
        if (planned.predicted_us != kInfinity) {
            fitting.push_back(planned);
        }
    }
    if (fitting.empty()) {
        std::vector<HeadPlanned> unfit;
        for (const auto& planned : candidates) {
            if (planned.predicted_us == kInfinity) {
                unfit.push_back(planned);
            }
        }
        if (unfit.empty()) {
            fit.reason = "no layout";
            return fit;
        }
        std::string why = summary(unfit, arena_max);
        if (options.largest && why.find("L1:") != std::string::npos) {
            const uint32_t step = 32 * shape.tp_size;
            int64_t low = 0, high = int64_t(shape.rows / step) - 1;
            HeadFitOptions sub_options = options;
            sub_options.largest = false;
            sub_options.explain = false;
            while (low < high) {
                const int64_t middle = (low + high + 1) / 2;
                HeadShape smaller = shape;
                smaller.rows = uint32_t(middle * step);
                if (head_plan_fit(smaller, arena_max, sub_options).ok) {
                    low = middle;
                } else {
                    high = middle - 1;
                }
            }
            if (low) {
                why += "; the largest rows a mesh row that fit: " + to_text(low * step) + " (chunk " +
                       to_text(low * step * shape.sp_rows) + ")";
            }
        }
        fit.reason = why;
        return fit;
    }
    fit.ok = true;
    fit.planned = fitting;
    if (!options.explain) {
        return fit;
    }
    try {
        const auto unlimited = head_plan_layouts(shape, kUnlimited, false);
        if (!unlimited.empty()) {
            fit.unconstrained = unlimited.front();
        }
    } catch (const std::exception&) {  // (the unconstrained pick only explains the note)
        fit.unconstrained.reset();
    }
    fit.note = degradation(fit.planned[0], fit.unconstrained);
    return fit;
}

}  // namespace head_plan_detail

HeadFit head_plan_fit(const HeadShape& shape, const HeadFitOptions& options) {
    return head_plan_detail::head_plan_fit(
        shape, arena_cap_of(options.l1_free.value_or(kL1Free - kL1Margin), options.cb_floor), options);
}

}  // namespace ttnn::operations::experimental::moe_block::moe_head

#if !defined(__clang__)
#pragma GCC pop_options
#endif
#undef HEAD_PLAN_NO_FP_CONTRACT
