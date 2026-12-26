// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_tail's host plans: everything about a tail call that depends only on the model's dims, the mesh and the fabric,
// computed once per MoEBlockResources and reused by every call (moe_tail.cpp caches them with resources.plan()).
//
// What a plan decides - the important output is WHO MOVES WHICH TILES WHERE:
//  * all-to-all (no latent - GLM-5.3, K2.7, DSv4.1-Flash, ...): each chip holds its owned rows of the full hidden dim
//    and must end with every row of its TP column block. The plan cuts the rows into tile blocks per destination chip
//    (TailAllToAllGeometry: worker cores and their tile columns, the fabric run size), and TailSchedule decides which
//    port (direction, link) of which chip carries which destination's block, in runs of DRAM-bank-contiguous pages,
//    and how many arrival increments / readies each port must see (the fence the kernels wait on).
//  * latent engine (Kimi-K3): the latent rows are all-gathered over TP straight into an engine of
//    engine_columns x engine_rows cores, then rmsnorm + the up projection. TailEngineGeometry splits the latent's K
//    into two halves (a core pair per row tile, one half each), the output columns over the engine columns, the call's
//    row tiles into steps round-robin over the pairs, and sizes the L1 rings (ring_slots: the most that fit the free
//    L1). gather_schedule / chunk_order / engine_watchers decide which blocks each gather port sends and which core
//    counts a landed step for its column group.
//
// Main functions: make_tail_all_to_all_plan and make_tail_engine_plan (the per-resources plans, with the port and
// worker cores placed on the device's grid); TailAllToAllGeometry::make and TailEngineGeometry::make (pure sizing);
// TailSchedule (the all-to-all's routing and fence counts); gather_schedule, chunk_order, engine_watchers (the engine's
// all-gather). The program factory (moe_tail_program_factory.cpp) turns a plan into kernels' args.
//
// A tail's TP group is a mesh row (cluster_axis 1): position p = the chip's column, tp_size = the mesh's columns.
// Forward sends toward p + 1 (X+), Backward toward p - 1 (X-); a ring when the row wraps (torus X and tp_size > 2).

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/operations/experimental/moe_block/common/mesh_routing.hpp"
#include "kernels/all_to_all/config.hpp"
#include "kernels/latent_engine/transport.hpp"

namespace ttnn::operations::experimental::moe_block {
class MoEBlockResources;
}

namespace ttnn::operations::experimental::moe_block::moe_tail {

enum class TailDirection : uint8_t { Forward = 0, Backward = 1 };
inline TailDirection opposite(TailDirection direction) {
    return direction == TailDirection::Forward ? TailDirection::Backward : TailDirection::Forward;
}
inline Dir mesh_direction(TailDirection direction) {
    return direction == TailDirection::Forward ? Dir::XPlus : Dir::XMinus;
}
// The TP position next to `position` toward `direction` (nullopt at a line's end).
std::optional<uint32_t> row_neighbor(uint32_t position, uint32_t tp_size, bool ring, TailDirection direction);

// A block of the gather: the TP position it is from and its part (0 whole; 1 / 2 the first / second half of the
// columns - a ring's opposite block split between the two directions).
struct Unit {
    uint32_t position = 0;
    uint32_t part = 0;
    auto operator<=>(const Unit&) const = default;
};

// The gather's schedule: (units sent toward position + 1, units sent toward position - 1), own first.
std::pair<std::vector<Unit>, std::vector<Unit>> gather_schedule(uint32_t position, uint32_t tp_size, bool ring);
// The chunk positions of the chip at `position` -> TP positions (own first, then by hop distance).
std::vector<uint32_t> chunk_order(uint32_t position, uint32_t tp_size, bool ring);
// `count` into `parts` contiguous ranges, as even as possible.
std::vector<std::pair<uint32_t, uint32_t>> even_split(uint32_t count, uint32_t parts);
// ---- all-to-all ----
// Shapes of an all-to-all call.
struct TailAllToAllGeometry {
    uint32_t tp_size = 0;          // the TP group's chips
    uint32_t rows = 0;             // a mesh row's tokens (S / SP)
    uint32_t hidden_dim = 0;       // emb_dim
    uint32_t owned_rows = 0;       // rows a chip owns (rows / tp_size)
    uint32_t owned_row_tiles = 0;  // owned_rows / TILE_HEIGHT
    uint32_t hidden_tiles = 0;     // hidden_dim / TILE_WIDTH
    uint32_t block_tiles = 0;      // a destination block's tile columns (hidden_tiles / tp_size)
    uint32_t worker_columns = 0;   // tile columns per worker, at most eight
    uint32_t num_dram_banks = 0;
    uint32_t pages_per_run = 0;  // tiles a fabric packet (the fabric's max payload / a tile)

    static TailAllToAllGeometry make(
        uint32_t tp_size,
        uint32_t rows,
        uint32_t hidden_dim,
        uint32_t num_dram_banks,
        size_t max_payload_bytes,
        uint32_t free_cores);
};

// Who sends what to whom. Ports are (position, direction, link).
class TailSchedule {
public:
    using Port = std::tuple<uint32_t, TailDirection, uint32_t>;
    TailSchedule() = default;
    struct Peer {
        uint32_t position;
        TailDirection ready_direction;  // The peer's route back can break a ring tie differently.
    };
    TailSchedule(
        const TailAllToAllGeometry& geometry, const MeshTopology& topology, uint32_t num_links, const FirstHops& hops);
    std::span<const Peer> destinations(uint32_t source, TailDirection toward) const {
        return destinations_[source][static_cast<size_t>(toward)];
    }
    // Local workers start after the last remote destination in either direction.
    std::vector<uint32_t> start_groups(uint32_t source) const;
    uint32_t runs_per_block(uint32_t link) const { return runs_per_block_[link]; }
    uint32_t expected_arrivals(const Port& port) const;

private:
    uint32_t tp_size = 0;
    std::vector<std::array<std::vector<Peer>, 2>> destinations_;
    std::vector<uint32_t> runs_per_block_;
    std::map<Port, uint32_t> expected_arrivals_;
};

using RowPorts = std::map<std::pair<TailDirection, uint32_t>, tt::tt_metal::CoreCoord>;

// Everything an all-to-all program needs that does not change between calls (built once per resources).
struct TailAllToAllPlan {
    TailAllToAllGeometry geometry;
    MeshTopology topology;  // the block's (SP rows x TP columns; transposed: SP on mesh axis 1)
    uint32_t num_links = 0;
    TailSchedule schedule;
    uint32_t slots = 0;
    uint32_t ready_words() const { return (geometry.tp_size + 3u) / 4u * 4u; }
    uint32_t staging_pages() const {
        return moe_tail_all_to_all::kPacketSlots * (geometry.pages_per_run + moe_tail_all_to_all::kHeaderPages);
    }

    // port core of (chip, direction, link); only directions with a neighbour
    std::map<ChipCoord, RowPorts> chip_ports;
    tt::tt_metal::CoreRangeSet port_union;  // every chip's port cores (the persistent words live there)
    std::vector<tt::tt_metal::CoreCoord> workers;
    std::map<std::pair<ChipCoord, TailDirection>, std::vector<uint32_t>> links;  // fabric link ids to each neighbour
};

std::shared_ptr<const TailAllToAllPlan> make_tail_all_to_all_plan(
    MoEBlockResources& resources, uint32_t rows, uint32_t row_blocks);

// ---- latent engine ----
inline constexpr uint32_t kExchangeTiles = 4;  // a step's exchange: up to 3 partial tiles + the half's sum of squares
inline constexpr uint32_t kOutputFenceBytes = 16 * 16;  // one aligned word for up to 16 DRAM banks
inline constexpr uint32_t kMaxArenaBytes = 1400 * 1024;
inline constexpr uint32_t kLandedGroupColumns = 3;  // one fused landed increment a 3 columns' shares

// The engine's geometry: rows of a mesh row, latent_dim, output_dim = H / TP, num_chunks = TP, an
// engine_columns x engine_rows engine.
struct TailEngineGeometry {
    uint32_t rows = 0, latent_dim = 0, output_dim = 0, num_chunks = 0, engine_columns = 0, engine_rows = 0;
    uint32_t w_tile_bytes = 0;               // W' tiles: bfloat8_b or bfloat16
    uint32_t latent_tiles = 0;               // latent_dim / 32
    uint32_t output_tiles = 0;               // output_dim / 32
    uint32_t row_tiles_per_chunk = 0;        // rows / 32 / num_chunks
    uint32_t num_pairs = 0;                  // engine_rows / 2: a pair = two cores, one a K half
    uint32_t max_steps = 0;                  // the most row tiles (steps) a pair has
    uint32_t max_own_steps = 0;              // the most of them from this chip's own rows
    uint32_t k_half_tiles = 0;               // latent_tiles / 2
    uint32_t max_column_tiles = 0;           // the most output tiles an engine column has
    uint32_t finished_ring_pages = 0;        // the finished columns' FIFOs: a multiple of every core's finished count
    uint32_t max_share_tiles = 0;            // the most K tiles a column's share has
    uint32_t ring_slots = 0;                 // the z ring's and the squares' slots
    std::vector<uint32_t> steps, own_steps;  // per pair
    std::vector<uint32_t> finished_counts;
    std::vector<std::pair<uint32_t, uint32_t>> column_ranges, w_k_ranges, share_k_ranges;
    uint32_t arena_bytes = 0;

    // capacity_bytes: the L1 the engine's CBs may take; ring_slots is the most that fit (>= min(2, max_steps)).
    static TailEngineGeometry make(
        uint32_t rows,
        uint32_t latent_dim,
        uint32_t output_dim,
        uint32_t num_chunks,
        uint32_t engine_columns,
        uint32_t engine_rows,
        uint32_t w_tile_bytes,
        uint32_t capacity_bytes);
    uint32_t arena_size_bytes(uint32_t slots) const;
    // Tiles in one W' region (a half column's K range, padded to the largest).
    uint32_t region_tiles() const;
};

// The watchers of the chip at `position`: {(column, row): [step | first column << 8 | end column << 16]} (sorted).
std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> engine_watchers(
    uint32_t position, uint32_t tp_size, bool ring, const TailEngineGeometry& geometry, uint32_t group_columns);

struct TailEnginePlan {
    TailEngineGeometry geometry;
    MeshTopology topology;  // the block's (SP rows x TP columns; transposed: SP on mesh axis 1)
    bool ring = false;
    uint32_t num_dram_banks = 0;    // DRAM banks the W' regions are spread over (dram_grid_size().x)
    uint32_t tiles_per_packet = 0;  // tiles a gather packet
    float norm_eps = 0;             // the latent rmsnorm's eps
    std::map<std::pair<ChipCoord, TailDirection>, std::vector<uint32_t>> links;  // fabric link ids to each neighbour
    // Nonzero only when eight columns transport equal shares. The physical
    // packet still has the model's payload limit. Staging rounds up to whole pages.
    uint32_t transport_mask = 0;
    uint32_t landed_group_columns = kLandedGroupColumns;
    uint32_t poll_bytes() const { return (1 + geometry.engine_columns) * moe_tail_transport::kStepWordBytes; }
    uint32_t staging_pages() const {
        return moe_tail_transport::kStagingPackets *
               moe_tail_transport::packet_pages(transport_mask, geometry.max_share_tiles, tiles_per_packet);
    }
    uint32_t resident_blocks = 1;  // independent landing windows on both engine and ports

    // Keep every row contiguous but move the lower K half one worker right
    // to provide a second column for fabric ports.
    bool shift_lower_half() const { return transport_mask == moe_tail_transport::kRectangular; }
    // Rectangular calls use one port layout across all chips. The folded
    // two-block engine selects first-row workers separately for each chip.
    RowPorts ports;
    std::map<ChipCoord, RowPorts> chip_ports;
    bool has_folded_workers() const { return transport_mask == moe_tail_transport::kFolded; }
    const RowPorts& ports_for(ChipCoord chip) const { return has_folded_workers() ? chip_ports.at(chip) : ports; }
    tt::tt_metal::CoreRangeSet engine_cores;
    tt::tt_metal::CoreRangeSet port_cores;
};

// capacity_bytes: L1 the engine may use (at most kMaxArenaBytes).
std::shared_ptr<const TailEnginePlan> make_tail_engine_plan(
    MoEBlockResources& resources,
    uint32_t rows,
    uint32_t latent_dim,
    uint32_t output_dim,
    uint32_t w_tile_bytes,
    uint32_t capacity_bytes);

// The fabric link ids toward each row neighbour (MeshPlan's X+ / X- ports).
std::map<std::pair<ChipCoord, TailDirection>, std::vector<uint32_t>> row_links(const MeshPlan& plan);

}  // namespace ttnn::operations::experimental::moe_block::moe_tail
