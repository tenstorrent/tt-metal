// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_tail's host plans (moe_tail_plan.hpp has the overview): the pure sizing and scheduling functions first, then
// TailSchedule (the all-to-all's routing and fence counts), the all-to-all plan, and the latent engine's geometry,
// watchers and plan.

#include "moe_tail_plan.hpp"
#include "kernels/latent_engine/config.hpp"
#include "ttnn/operations/experimental/moe_block/common/l1_budget.hpp"

#include <algorithm>
#include <numeric>
#include <set>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_resources.hpp"
#include "ttnn/operations/experimental/moe_block/common/port_placement.hpp"

namespace ttnn::operations::experimental::moe_block::moe_tail {

namespace moe_tail_plan_detail {
namespace transport = moe_tail_transport;

using moe_block_tiles::kBf16TileBytes;
using moe_block_tiles::kFp32TileBytes;
using tt::constants::TILE_HEIGHT;
using tt::constants::TILE_WIDTH;

uint32_t ceil_div(uint32_t numerator, uint32_t denominator) { return (numerator + denominator - 1) / denominator; }

// len(range(start, stop, step))
uint32_t range_length(uint32_t start, uint32_t stop, uint32_t step) {
    return start < stop ? ceil_div(stop - start, step) : 0;
}

}  // namespace moe_tail_plan_detail
using namespace moe_tail_plan_detail;

std::optional<uint32_t> row_neighbor(uint32_t position, uint32_t tp_size, bool ring, TailDirection direction) {
    if (direction == TailDirection::Forward) {
        return (ring || position + 1 < tp_size) ? std::optional<uint32_t>((position + 1) % tp_size) : std::nullopt;
    }
    return (ring || position > 0) ? std::optional<uint32_t>((position + tp_size - 1) % tp_size) : std::nullopt;
}

std::pair<std::vector<Unit>, std::vector<Unit>> gather_schedule(uint32_t position, uint32_t tp_size, bool ring) {
    std::vector<Unit> forward, backward;
    if (ring && tp_size % 2 == 0 && tp_size >= 4) {
        const uint32_t half = tp_size / 2;
        for (uint32_t i = 0; i < half; ++i) {
            forward.push_back({(position + tp_size - i) % tp_size, i == half - 1 ? 1u : 0u});
            backward.push_back({(position + i) % tp_size, i == half - 1 ? 2u : 0u});
        }
        return {forward, backward};
    }
    if (ring) {
        const uint32_t num_forward = tp_size / 2, num_backward = tp_size - 1 - num_forward;
        for (uint32_t i = 0; i < num_forward; ++i) {
            forward.push_back({(position + tp_size - i) % tp_size, 0});
        }
        for (uint32_t i = 0; i < num_backward; ++i) {
            backward.push_back({(position + i) % tp_size, 0});
        }
        return {forward, backward};
    }
    if (position + 1 < tp_size) {
        for (uint32_t i = 0; i <= position; ++i) {
            forward.push_back({position - i, 0});
        }
    }
    if (position > 0) {
        for (uint32_t i = 0; i < tp_size - position; ++i) {
            backward.push_back({position + i, 0});
        }
    }
    return {forward, backward};
}

std::vector<uint32_t> chunk_order(uint32_t position, uint32_t tp_size, bool ring) {
    auto distance = [&](uint32_t other) {
        return ring ? std::min((other + tp_size - position) % tp_size, (position + tp_size - other) % tp_size)
                    : (other > position ? other - position : position - other);
    };
    std::vector<uint32_t> out(tp_size);
    std::iota(out.begin(), out.end(), 0u);
    std::stable_sort(out.begin(), out.end(), [&](uint32_t left, uint32_t right) {
        const auto key = [&](uint32_t other) {
            return std::make_tuple(distance(other), (other + tp_size - position) % tp_size != tp_size - 1, other);
        };
        return key(left) < key(right);
    });
    return out;
}

std::vector<std::pair<uint32_t, uint32_t>> even_split(uint32_t count, uint32_t parts) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    const uint32_t base = count / parts, remainder = count % parts;
    uint32_t first = 0;
    for (uint32_t i = 0; i < parts; ++i) {
        const uint32_t width = base + (i < remainder ? 1 : 0);
        out.emplace_back(first, first + width);
        first += width;
    }
    return out;
}

// ---- TailSchedule ----

TailSchedule::TailSchedule(
    const TailAllToAllGeometry& geometry, const MeshTopology& topology, uint32_t num_links, const FirstHops& hops) :
    tp_size(geometry.tp_size), destinations_(tp_size), runs_per_block_(num_links) {
    // Each bank contributes one packet per full or partial pass. A link carries
    // the same number of runs for each of its destinations.
    const uint32_t stride = geometry.pages_per_run * geometry.num_dram_banks;
    for (uint32_t bank = 0; bank < std::min(geometry.block_tiles, geometry.num_dram_banks); ++bank) {
        runs_per_block_[bank % num_links] += geometry.owned_row_tiles * ceil_div(geometry.block_tiles - bank, stride);
    }
    auto direction = [&](uint32_t source, uint32_t destination) {
        const auto dir = hops.at({0, source}, {0, destination}, topology);
        TT_FATAL(is_x(dir), "moe_tail: a TP route must stay in its mesh row");
        for (uint32_t row = 1; row < topology.R; ++row) {
            TT_FATAL(
                hops.at({row, source}, {row, destination}, topology) == dir,
                "moe_tail: TP routes differ between mesh rows");
        }
        return dir == Dir::XPlus ? TailDirection::Forward : TailDirection::Backward;
    };
    for (uint32_t source = 0; source < tp_size; ++source) {
        for (TailDirection toward : {TailDirection::Forward, TailDirection::Backward}) {
            auto& ordered = destinations_[source][static_cast<size_t>(toward)];
            // Send the longest paths first, respecting the fabric's choice for ties.
            for (uint32_t distance = tp_size - 1; distance > 0; --distance) {
                const uint32_t destination = toward == TailDirection::Forward ? (source + distance) % tp_size
                                                                              : (source + tp_size - distance) % tp_size;
                if (direction(source, destination) != toward) {
                    continue;
                }
                ordered.push_back({destination, direction(destination, source)});
                for (uint32_t link = 0; link < num_links; ++link) {
                    expected_arrivals_[{destination, opposite(toward), link}] +=
                        ceil_div(runs_per_block_[link], moe_tail_all_to_all::kArrivalIncrementEvery);
                }
            }
        }
    }
}

std::vector<uint32_t> TailSchedule::start_groups(uint32_t source) const {
    std::vector<uint32_t> groups(tp_size);
    for (auto direction : {TailDirection::Forward, TailDirection::Backward}) {
        uint32_t rank = 0;
        for (const auto& peer : destinations(source, direction)) {
            groups[peer.position] = rank++;
        }
        groups[source] = std::max(groups[source], rank);
    }
    return groups;
}

uint32_t TailSchedule::expected_arrivals(const Port& port) const {
    auto found = expected_arrivals_.find(port);
    return found == expected_arrivals_.end() ? 0 : found->second;
}

TailAllToAllGeometry TailAllToAllGeometry::make(
    uint32_t tp_size,
    uint32_t rows,
    uint32_t hidden_dim,
    uint32_t num_dram_banks,
    size_t max_payload_bytes,
    uint32_t free_cores) {
    TailAllToAllGeometry geometry;
    geometry.tp_size = tp_size;
    geometry.rows = rows;
    geometry.hidden_dim = hidden_dim;
    geometry.owned_rows = rows / tp_size;
    TT_FATAL(
        rows % tp_size == 0 && geometry.owned_rows % TILE_HEIGHT == 0 && hidden_dim % (TILE_WIDTH * tp_size) == 0,
        "moe_tail (all-to-all): {} rows, H {} over TP {}: whole tiles",
        rows,
        hidden_dim,
        tp_size);
    geometry.owned_row_tiles = geometry.owned_rows / TILE_HEIGHT;
    geometry.hidden_tiles = hidden_dim / TILE_WIDTH;
    geometry.block_tiles = geometry.hidden_tiles / tp_size;
    for (uint32_t divisor = 1; divisor <= 8;
         ++divisor) {  // (a worker's tile columns: up to 8, the add's DEST tiles at bfloat16)
        if (geometry.block_tiles % divisor == 0) {
            geometry.worker_columns = divisor;
        }
    }
    geometry.num_dram_banks = num_dram_banks;
    geometry.pages_per_run = max_payload_bytes / kBf16TileBytes;
    TT_FATAL(geometry.pages_per_run > 0, "moe_tail: a fabric payload must hold at least one BF16 tile");
    // Multi-pass transfers benefit from more readers and smaller bursts when zeroing padding.
    constexpr uint32_t burst_columns = 6;
    if (geometry.block_tiles > geometry.pages_per_run * num_dram_banks && geometry.worker_columns > burst_columns &&
        geometry.block_tiles % burst_columns == 0 && geometry.hidden_tiles / burst_columns <= free_cores) {
        geometry.worker_columns = burst_columns;
    }
    return geometry;
}

static CoreRangeSet place_row_ports(
    MoEBlockResources& resources,
    std::map<ChipCoord, RowPorts>& chip_ports,
    const std::optional<std::vector<CoreCoord>>& allowed = std::nullopt) {
    MeshPlan row_plan = resources.mesh_plan();
    for (auto& [chip, directions] : row_plan.chips) {
        directions[static_cast<size_t>(Dir::YPlus)].reset();
        directions[static_cast<size_t>(Dir::YMinus)].reset();
    }
    std::set<CoreCoord> taken;
    std::vector<CoreRange> ranges;
    for (const auto& [key, core] : place_ports(resources.mesh_device(), row_plan, allowed, &resources.first_hops())) {
        const auto direction = key.dir == Dir::XPlus ? TailDirection::Forward : TailDirection::Backward;
        chip_ports[key.chip][{direction, key.link_index}] = core;
        if (taken.insert(core).second) {
            ranges.emplace_back(core, core);
        }
    }
    return CoreRangeSet(ranges);
}

std::shared_ptr<const TailAllToAllPlan> make_tail_all_to_all_plan(
    MoEBlockResources& resources, uint32_t rows, uint32_t row_blocks) {
    auto& mesh = resources.mesh_device();
    const auto& topology = resources.topology();
    const uint32_t tp_size = topology.C;
    TT_FATAL(tp_size >= 2, "moe_tail (all-to-all): a TP group (mesh row) of {} chips", tp_size);
    TT_FATAL(
        tp_size - 1 <= moe_tail_all_to_all::kMaxPortDestinations,
        "moe_tail (all-to-all): TP {}: a port sends to at most {} chips",
        tp_size,
        moe_tail_all_to_all::kMaxPortDestinations);
    const auto dram_grid = mesh.dram_grid_size();
    auto plan = std::make_shared<TailAllToAllPlan>();
    plan->topology = topology;
    plan->num_links = resources.config().num_links;
    plan->port_union = place_row_ports(resources, plan->chip_ports);
    const auto grid = mesh.compute_with_storage_grid_size();
    const uint32_t free_cores = grid.x * grid.y - plan->port_union.num_cores();
    plan->geometry = TailAllToAllGeometry::make(
        tp_size,
        rows,
        resources.dims().emb_dim,
        dram_grid.x * dram_grid.y,
        resources.fabric_max_payload_bytes(),
        free_cores);
    const auto& geometry = plan->geometry;
    plan->links = row_links(resources.mesh_plan());
    plan->schedule = TailSchedule(geometry, topology, plan->num_links, resources.first_hops());

    const uint32_t num_workers = geometry.hidden_tiles / geometry.worker_columns;
    TT_FATAL(num_workers <= free_cores, "moe_tail (all-to-all): {} workers, {} free cores", num_workers, free_cores);
    for (uint32_t y = 0; y < grid.y && plan->workers.size() < num_workers; ++y) {
        for (uint32_t x = 0; x < grid.x && plan->workers.size() < num_workers; ++x) {
            if (!plan->port_union.contains(CoreCoord(x, y))) {
                plan->workers.emplace_back(x, y);
            }
        }
    }
    // Reserve 4 KiB for padding scratch, the live mask, aligned argument blocks
    // and CB alignment. Ports also need one XY per worker.
    constexpr uint32_t scratch_bytes =
        moe_tail_all_to_all::kZeroTileOffset + kBf16TileBytes + moe_tail_all_to_all::kScratchPageBytes;
    constexpr uint32_t overhead = 4096;
    static_assert(scratch_bytes <= overhead);
    const uint32_t available = free_cb_l1_bytes(mesh);
    const uint32_t worker_bytes = 5 * geometry.worker_columns * kBf16TileBytes + kOutputFenceBytes;
    const uint32_t port_bytes = plan->staging_pages() * kBf16TileBytes;
    const uint32_t fixed = std::max(worker_bytes, port_bytes) + overhead + num_workers * sizeof(uint32_t);
    const uint32_t per_slot = geometry.worker_columns * kBf16TileBytes + plan->ready_words() * sizeof(uint32_t);
    TT_FATAL(
        available >= fixed + per_slot,
        "moe_tail: one all-to-all slot needs {} bytes of L1, {} available",
        fixed + per_slot,
        available);
    constexpr uint32_t max_slots = 20;  // At most 320 KiB of resident output.
    plan->slots = std::min({max_slots, geometry.owned_row_tiles * row_blocks, (available - fixed) / per_slot});
    return plan;
}

// ---- latent engine ----

TailEngineGeometry TailEngineGeometry::make(
    uint32_t rows,
    uint32_t latent_dim,
    uint32_t output_dim,
    uint32_t num_chunks,
    uint32_t engine_columns,
    uint32_t engine_rows,
    uint32_t w_tile_bytes,
    uint32_t capacity_bytes) {
    TailEngineGeometry geometry;
    TT_FATAL(engine_rows % 2 == 0, "moe_tail (engine): {} engine rows is odd", engine_rows);
    TT_FATAL(
        latent_dim % (2 * TILE_WIDTH) == 0 && output_dim % TILE_WIDTH == 0,
        "moe_tail (engine): latent_dim {} / output_dim {}: whole tiles of each K half",
        latent_dim,
        output_dim);
    TT_FATAL(
        rows > 0 && rows % (TILE_HEIGHT * num_chunks) == 0,
        "moe_tail (engine): {} rows: whole row tiles a chunk ({} chunks)",
        rows,
        num_chunks);
    geometry.rows = rows;
    geometry.latent_dim = latent_dim;
    geometry.output_dim = output_dim;
    geometry.num_chunks = num_chunks;
    geometry.engine_columns = engine_columns;
    geometry.engine_rows = engine_rows;
    geometry.w_tile_bytes = w_tile_bytes;
    geometry.latent_tiles = latent_dim / TILE_WIDTH;
    geometry.output_tiles = output_dim / TILE_WIDTH;
    geometry.row_tiles_per_chunk = rows / TILE_HEIGHT / num_chunks;
    geometry.num_pairs = engine_rows / 2;
    const uint32_t row_tiles = num_chunks * geometry.row_tiles_per_chunk;
    for (uint32_t pair = 0; pair < geometry.num_pairs; ++pair) {
        geometry.steps.push_back(range_length(pair, row_tiles, geometry.num_pairs));
        geometry.own_steps.push_back(range_length(pair, geometry.row_tiles_per_chunk, geometry.num_pairs));
    }
    geometry.max_steps = *std::max_element(geometry.steps.begin(), geometry.steps.end());
    geometry.max_own_steps = *std::max_element(geometry.own_steps.begin(), geometry.own_steps.end());
    geometry.k_half_tiles = geometry.latent_tiles / 2;
    TT_FATAL(
        geometry.k_half_tiles >= engine_columns && geometry.k_half_tiles >= geometry.num_pairs,
        "moe_tail (engine): {} K tiles per half must cover {} columns and {} weight partitions",
        geometry.k_half_tiles,
        engine_columns,
        geometry.num_pairs);
    // Each half finishes one projection group. The peer's partials share
    // the exchange with one tile for the sum of squares.
    geometry.column_ranges = even_split(geometry.output_tiles, engine_columns);
    std::set<uint32_t> counts;
    for (const auto& [first, end] : geometry.column_ranges) {
        const uint32_t tiles = end - first;
        TT_FATAL(
            tiles >= 2 && tiles <= 2 * (kExchangeTiles - 1),
            "moe_tail (engine): cannot split {} tiles into two exchange groups",
            tiles);
        geometry.max_column_tiles = std::max(geometry.max_column_tiles, tiles);
        counts.insert(tiles / 2);
        counts.insert(ceil_div(tiles, 2));
    }
    geometry.finished_counts.assign(counts.begin(), counts.end());
    // Every possible finish count (1, 2, 3) divides twice the largest count present.
    static_assert(kExchangeTiles == 4);
    geometry.finished_ring_pages = 2 * geometry.finished_counts.back();
    geometry.w_k_ranges = even_split(geometry.k_half_tiles, geometry.num_pairs);
    geometry.share_k_ranges = even_split(geometry.k_half_tiles, engine_columns);
    for (const auto& [k_first, k_end] : geometry.share_k_ranges) {
        geometry.max_share_tiles = std::max(geometry.max_share_tiles, k_end - k_first);
    }
    // the z ring and the squares slots: a slot a step where L1 has room (no slot reused: no free waits), else fewer
    const uint32_t lowest = std::min<uint32_t>(2, geometry.max_steps);
    uint32_t slots = geometry.max_steps, total = 0;
    for (;; --slots) {
        total = geometry.arena_size_bytes(slots);
        if (total <= capacity_bytes || slots == lowest) {
            break;
        }
    }
    TT_FATAL(
        total <= capacity_bytes,
        "moe_tail (engine): its L1 {} KB > {} KB at {} ring slots",
        total >> 10,
        capacity_bytes >> 10,
        lowest);
    geometry.ring_slots = slots;
    geometry.arena_bytes = total;
    return geometry;
}

uint32_t TailEngineGeometry::arena_size_bytes(uint32_t slots) const {
    auto align = [](uint32_t bytes) { return (bytes + 63) / 64 * 64; };
    const uint32_t sizes[] = {
        kOutputFenceBytes,
        transport::step_words_bytes(max_steps, engine_columns),
        k_half_tiles * max_column_tiles * w_tile_bytes,    // up weights
        slots * k_half_tiles * kBf16TileBytes,             // ring
        max_steps * max_share_tiles * kBf16TileBytes,      // landing
        slots * engine_columns * kFp32TileBytes,           // row squares
        kFp32TileBytes,                                    // my squares
        kBf16TileBytes,                                    // ones
        finished_ring_pages * kFp32TileBytes,              // finished
        2 * kExchangeTiles * kFp32TileBytes,               // exchange send
        2 * kFp32TileBytes,                                // sum of squares
        2 * kExchangeTiles * kFp32TileBytes,               // exchange receive
        finished_ring_pages * kBf16TileBytes,              // shared expert
        finished_ring_pages * kBf16TileBytes,              // output
        max_own_steps * max_share_tiles * kBf16TileBytes,  // own rows
    };
    uint32_t offset = 0;
    for (uint32_t region_bytes : sizes) {
        offset = align(offset + region_bytes);
    }
    return offset;
}

uint32_t TailEngineGeometry::region_tiles() const {
    uint32_t max_range_tiles = 0;
    for (const auto& [k_first, k_end] : w_k_ranges) {
        max_range_tiles = std::max(max_range_tiles, k_end - k_first);
    }
    return max_range_tiles * max_column_tiles;
}

std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> engine_watchers(
    uint32_t position, uint32_t tp_size, bool ring, const TailEngineGeometry& geometry, uint32_t group_columns) {
    std::set<Unit> units;  // (every block landed here by a port: from either neighbour)
    for (uint32_t sender = 0; sender < tp_size; ++sender) {
        const auto [forward, backward] = gather_schedule(sender, tp_size, ring);
        if (row_neighbor(sender, tp_size, ring, TailDirection::Forward) == position) {
            units.insert(forward.begin(), forward.end());
        }
        if (row_neighbor(sender, tp_size, ring, TailDirection::Backward) == position) {
            units.insert(backward.begin(), backward.end());
        }
    }
    const auto order = chunk_order(position, geometry.num_chunks, ring);
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> out;
    for (const auto& [source_position, part] : units) {
        const uint32_t first_column = part == 2 ? geometry.engine_columns / 2 : 0;
        const uint32_t end_column = part == 1 ? geometry.engine_columns / 2 : geometry.engine_columns;
        const uint32_t chunk_position =
            static_cast<uint32_t>(std::find(order.begin(), order.end(), source_position) - order.begin());
        // Match the port walk. A column with no transport share sends no packet.
        std::vector<uint32_t> owners;
        for (uint32_t column = first_column; column < end_column; ++column) {
            const auto [begin, end] = geometry.share_k_ranges[column];
            if (begin != end) {
                owners.push_back(column);
            }
        }
        for (uint32_t chunk_row_tile = 0; chunk_row_tile < geometry.row_tiles_per_chunk; ++chunk_row_tile) {
            const uint32_t row_tile = chunk_position * geometry.row_tiles_per_chunk + chunk_row_tile,
                           pair = row_tile % geometry.num_pairs, step = row_tile / geometry.num_pairs;
            for (uint32_t first = 0; first < owners.size(); first += group_columns) {
                const uint32_t end = std::min<uint32_t>(first + group_columns, owners.size());
                if (end - first < 2) {
                    continue;
                }
                const uint32_t watcher = owners[end - 1];
                for (uint32_t half = 0; half < 2; ++half) {
                    out[{watcher, pair + geometry.num_pairs * half}].push_back(
                        step | owners[first] << 8 | (watcher + 1) << 16);
                }
            }
        }
    }
    for (auto& [watcher_core, watched_steps] : out) {
        TT_FATAL(
            watched_steps.size() <= std::min<uint32_t>(geometry.max_steps, 32),
            "moe_tail (engine): {} watched steps",
            watched_steps.size());
        std::sort(watched_steps.begin(), watched_steps.end());
    }
    return out;
}

std::shared_ptr<const TailEnginePlan> make_tail_engine_plan(
    MoEBlockResources& resources,
    uint32_t rows,
    uint32_t latent_dim,
    uint32_t output_dim,
    uint32_t w_tile_bytes,
    uint32_t capacity_bytes) {
    auto& mesh = resources.mesh_device();
    const auto& topology = resources.topology();
    const auto grid = mesh.compute_with_storage_grid_size();
    // (the engine: every row of the grid, an even count of them, and every column but the last)
    const uint32_t engine_rows = grid.y / 2 * 2;
    TT_FATAL(
        grid.x >= 2 && engine_rows >= 4,
        "moe_tail (engine): a {}x{} grid (at least 2 columns, 4 rows)",
        grid.x,
        grid.y);
    TT_FATAL(
        resources.config().num_links == 2,
        "moe_tail (engine): {} links (a link a K half)",
        resources.config().num_links);
    const uint32_t engine_columns = grid.x - 1;  // (the last column: the gather's ports)
    auto plan = std::make_shared<TailEnginePlan>();
    plan->geometry = TailEngineGeometry::make(
        rows, latent_dim, output_dim, topology.C, engine_columns, engine_rows, w_tile_bytes, capacity_bytes);
    plan->topology = topology;
    plan->ring = topology.wrap_x;
    plan->num_dram_banks = mesh.dram_grid_size().x;
    plan->tiles_per_packet = resources.fabric_max_payload_bytes() / kBf16TileBytes;
    TT_FATAL(plan->tiles_per_packet > 0, "moe_tail: a fabric payload must hold at least one BF16 tile");
    // On the 11-column K3 engine each of the two relay directions carries half of K/2.
    // A column is one landing destination, so its last partial packet cannot be combined
    // with the next column. Balance bytes AND packets per direction (28 tiles in 10 packets
    // each instead of 26 in 10 and 30 in 12) without growing the six-tile landing slots.
    if (plan->ring && topology.C == 4 && plan->tiles_per_packet == 3 && engine_columns == transport::kColumns &&
        plan->geometry.k_half_tiles == transport::kHalfTiles) {
        constexpr std::array<uint32_t, transport::kColumns> widths = {6, 6, 6, 6, 4, 6, 6, 6, 4, 3, 3};
        uint32_t first = 0;
        for (uint32_t col = 0; col < widths.size(); ++col) {
            plan->geometry.share_k_ranges[col] = {first, first + widths[col]};
            first += widths[col];
        }
    }
    plan->norm_eps = resources.dims().norm_eps;
    plan->links = row_links(resources.mesh_plan());
    const auto& g = plan->geometry;
    // A TP group sees one row block at a time. Changing the number of SP
    // ranks leaves the gather and projection unchanged at equal local work.
    const uint32_t blocks = resources.config().split_tokens() / topology.R / rows;
    const bool one_block = blocks == 1;
    const uint32_t finish_bytes =
        moe_tail_finish::group_pages * g.max_steps * moe_tail_finish::groups * kFp32TileBytes +
        2 * moe_tail_finish::buffer_pages * kBf16TileBytes;
    const bool short_rows = g.row_tiles_per_chunk == g.num_pairs;
    const bool long_rows = g.row_tiles_per_chunk == 2 * g.num_pairs;
    // Seven BF16 tiles fit in two packets of 7,168 bytes at the model's
    // 7,232-byte payload limit. Eight owners cover both 28-tile panels.
    const bool eight_owners = mesh.arch() == tt::ARCH::BLACKHOLE && grid.x == transport::kColumns + 1 &&
                              grid.y == 2 * transport::kPairs && topology.C == 4 && !topology.transposed &&
                              w_tile_bytes == tt::tile_size(tt::DataFormat::Bfp8_b) &&
                              resources.fabric_max_payload_bytes() == 7232;
    const bool seven_tile_owners = eight_owners && g.k_half_tiles == transport::kHalfTiles && g.output_tiles == 56;
    // Flash F1 uses the same eight rectangular owners. A 24-tile half splits into two
    // panels of four 3-tile shares, so each share fits a single 6,144-byte packet.
    const bool three_tile_owners = eight_owners && plan->ring && short_rows && one_block &&
                                   g.k_half_tiles == transport::kCompactHalfTiles && g.output_tiles == 44;
    // Only a ring can split its opposite rank's rows across two directions.
    const bool folded = seven_tile_owners && plan->ring && blocks == 2 && long_rows && capacity_bytes >= finish_bytes &&
                        g.ring_slots >= 4 && g.finished_ring_pages == 6;
    // Repeated four-step blocks reuse the same landing window. Two
    // eight-step blocks on a line also use this rectangular layout.
    const bool rectangular =
        three_tile_owners ||
        (seven_tile_owners && (short_rows || (long_rows && (one_block || (!plan->ring && blocks == 2)))));
    if (folded || rectangular) {
        auto wide = g;
        wide.max_share_tiles = three_tile_owners ? transport::kCompactShareTiles : transport::kShareTiles;
        wide.arena_bytes = wide.arena_size_bytes(wide.ring_slots);
        if (wide.arena_bytes <= capacity_bytes) {
            // Bit i selects logical column i, counting from the low bit.
            plan->transport_mask = folded ? transport::kFolded : transport::kRectangular;
            // Each rectangular owner can start when its final packet arrives.
            // Folded streams amortize one flushed increment across two owners.
            plan->landed_group_columns = folded ? 2 : 1;
            uint32_t first = 0;
            for (uint32_t column = 0; column < engine_columns; ++column) {
                const uint32_t width = ((plan->transport_mask >> column) & 1) ? wide.max_share_tiles : 0;
                wide.share_k_ranges[column] = {first, first + width};
                first += width;
            }
            TT_FATAL(
                first == wide.k_half_tiles && wide.share_k_ranges[transport::kPanelColumns - 1].second == first / 2,
                "moe_tail: transport columns must cover both K panels");
            plan->geometry = std::move(wide);
        }
    }
    if (plan->transport_mask == transport::kFolded) {
        std::vector<CoreCoord> allowed;
        for (uint32_t x = 0; x < grid.x; x++) {
            // Reserve x=4,5 for projection and x=6..10 for the five output workers.
            if (x < transport::kDisplacedX || x == transport::kColumns) {
                allowed.emplace_back(x, 0);
            }
        }
        plan->port_cores = place_row_ports(resources, plan->chip_ports, allowed);
        plan->engine_cores = CoreRangeSet(std::vector<CoreRange>{
            CoreRange(CoreCoord(0, 1), CoreCoord(transport::kColumns, transport::kEdgeCores)),
            CoreRange(CoreCoord(transport::kDisplacedX, 0), CoreCoord(transport::kFinishX - 1, 0))});
    } else {
        // Split the rectangular senders between the two edges. Each K half
        // keeps contiguous row and weight multicasts. F1 moves one row closer
        // to the middle on the eight-step schedule. Order is F0, F1, B0, B1.
        const uint32_t half_rows = engine_rows / 2;
        const std::array<uint32_t, 4> edge_rows = {0, short_rows ? 9u : 8u, 5, 2};
        const std::array<uint32_t, 4> port_rows =
            plan->shift_lower_half()
                ? edge_rows
                : std::array<uint32_t, 4>{
                      engine_rows / 10, 3 * engine_rows / 10, 6 * engine_rows / 10, 8 * engine_rows / 10};
        std::vector<CoreRange> ranges;
        for (uint32_t direction_index = 0; direction_index < 2; ++direction_index) {
            for (uint32_t link = 0; link < 2; ++link) {
                const uint32_t row = port_rows[2 * direction_index + link];
                const CoreCoord core(
                    plan->shift_lower_half() ? (row < half_rows ? engine_columns : 0) : engine_columns, row);
                plan->ports[{direction_index == 0 ? TailDirection::Forward : TailDirection::Backward, link}] = core;
                ranges.emplace_back(core, core);
            }
        }
        plan->port_cores = CoreRangeSet(ranges);
        if (plan->shift_lower_half()) {
            plan->engine_cores = CoreRangeSet(std::vector<CoreRange>{
                CoreRange(CoreCoord(0, 0), CoreCoord(engine_columns - 1, half_rows - 1)),
                CoreRange(CoreCoord(1, half_rows), CoreCoord(engine_columns, engine_rows - 1))});
        } else {
            plan->engine_cores =
                CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(engine_columns - 1, engine_rows - 1)));
        }
    }
    // Ports share the landing windows and have their own packet ring and polling scratch.
    const uint32_t window_bytes =
        transport::step_words_bytes(g.max_steps, engine_columns) + g.max_steps * g.max_share_tiles * kBf16TileBytes;
    const uint32_t port_bytes =
        plan->staging_pages() * kBf16TileBytes + transport::kPacketCountBytes + plan->poll_bytes();
    // Trade a projection ring slot for a second eight-step window or two extra four-step windows.
    const bool two_long = blocks == 2 && g.max_steps == 8 && long_rows;
    const bool three_short = blocks == 3 && g.max_steps == 4 && short_rows && plan->shift_lower_half();
    const uint32_t slot_bytes = g.k_half_tiles * kBf16TileBytes + engine_columns * kFp32TileBytes;
    if ((two_long || three_short) && g.ring_slots >= 4 && engine_columns == transport::kColumns &&
        g.k_half_tiles == transport::kHalfTiles && topology.C == 4 && plan->ring &&
        (blocks - 1) * window_bytes <= slot_bytes && blocks * window_bytes + port_bytes <= g.arena_bytes) {
        plan->resident_blocks = blocks;
    }
    TT_FATAL(!plan->has_folded_workers() || plan->resident_blocks == 2, "moe_tail: folded workers need both windows");
    const uint32_t total = plan->resident_blocks * window_bytes + port_bytes;
    TT_FATAL(
        total <= capacity_bytes,
        "moe_tail (engine): a port core's L1 {} KB > {} KB",
        total >> 10,
        capacity_bytes >> 10);
    return plan;
}

std::map<std::pair<ChipCoord, TailDirection>, std::vector<uint32_t>> row_links(const MeshPlan& plan) {
    std::map<std::pair<ChipCoord, TailDirection>, std::vector<uint32_t>> out;
    for (const auto& [chip, ports] : plan.chips) {
        for (TailDirection direction : {TailDirection::Forward, TailDirection::Backward}) {
            if (const auto& port = ports[static_cast<size_t>(mesh_direction(direction))]) {
                out[{chip, direction}] = port->links;
            }
        }
    }
    return out;
}

}  // namespace ttnn::operations::experimental::moe_block::moe_tail
