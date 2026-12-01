// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The planner of indexer_fused (the Python Plan, discover_links, Exchange offsets): geometry of one call shape,
// every block extent and core assignment. Memoized: the solve runs once per distinct input and the factory, the
// hit hook and the entry read it by const&.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental::indexer_fused::planner {

// ---- Blocking-model constants (the single values the Python knobs select) ----
constexpr uint32_t kHeadDim = 128;  // D
constexpr uint32_t kQGridX = 8;     // Q_GRID: Q rectangle at logical (0, 1)
constexpr uint32_t kQGridYMax = 8;
constexpr uint32_t kKbQMax = 4;
constexpr uint32_t kKbAMax = 14;
constexpr uint32_t kDepthQ = 2;
constexpr uint32_t kDepthWqb = 1;  // q writer's wq_b depth ct arg (WQB_ON_WRITER is off, so unused by it)
constexpr uint32_t kDepthA = 2;
constexpr uint32_t kDepthWpMax = 4;
constexpr uint32_t kDepthPort = 8;
constexpr bool kEarlyKRelay = true;  // kernel ct arg EARLY_K_RELAY; solve_blocking deepens cb_wp_block
constexpr bool kWqbOnWriter = false;
constexpr uint32_t kWqbReadAhead = 1;
constexpr uint32_t kWqbNoc1Bank = 4;  // WQB_NOC1_BANKS = (4,), bank_stride map only
constexpr uint32_t kRopeRowsMax = 2;
constexpr uint32_t kDepthRope = 2;
constexpr uint32_t kRopeK = 6;
constexpr uint32_t kTileRowTiles = kHeadDim / tt::constants::TILE_WIDTH;  // tiles of one 128-wide row
constexpr uint32_t kRopeTiles = kTileRowTiles * kTileRowTiles;            // rotation: 4 x 4 tiles
constexpr uint32_t kRopeExtTiles = kRopeK * kTileRowTiles;                // [T@Rot rows 0..1 ; Rot]: ROPE_K x 4 tiles
constexpr uint32_t kMailboxSlotBytes = 16;
constexpr uint32_t kMetaStride = 64;
constexpr uint32_t kDescBytes = 32;
constexpr uint32_t kL1Reserve = 64 * 1024;
// Exchange entries travel as bf16 (EXCHANGE_DTYPE); qr and [wk | wp] multicasts and their senders on NoC1.
constexpr tt::tt_metal::DataType kExchangeDtype = tt::tt_metal::DataType::BFLOAT16;
constexpr tt::tt_metal::NOC kQrMcastNoc = tt::tt_metal::NOC::NOC_1;
constexpr tt::tt_metal::NOC kKwMcastNoc = tt::tt_metal::NOC::NOC_1;

constexpr uint32_t FWD = 0;
constexpr uint32_t BWD = 1;

// Dtypes the CB sizes read (call_dtypes).
struct CallDtypes {
    tt::tt_metal::DataType act;
    tt::tt_metal::DataType qr;
    tt::tt_metal::DataType weight;
    tt::tt_metal::DataType wp;
    tt::tt_metal::DataType affine;
};

// Inputs of the geometry: everything Plan.__init__ reads except free L1.
struct PlanInputs {
    uint32_t mesh_rows, mesh_cols;
    uint32_t grid_x, grid_y;  // compute_with_storage_grid_size()
    uint32_t dram_banks;      // allocator()->get_num_banks(BufferType::DRAM)
    uint32_t S, Hs, Q, H;
    uint32_t sp_axis;
    bool ring;
    uint32_t num_links;
    CallDtypes dtypes;
    bool rope;
};

// The values solved against free L1 (kb_q, rope_rows, depth_wp); they go into the attributes and the key.
struct Blocking {
    uint32_t kb_q;
    uint32_t rope_rows;
    uint32_t depth_wp;
};

// One Q reader / writer pair per NoC group (q_noc_groups): reader NoC `noc`, writer the other NoC.
struct QNocGroup {
    std::vector<tt::tt_metal::CoreCoord> cores;  // in Q-core order
    tt::tt_metal::CoreRangeSet crs;              // merged rectangles
    tt::tt_metal::NOC noc;
};

struct Plan {
    PlanInputs in;
    Blocking blocking;
    uint32_t sp, G;
    bool ring;  // in.ring && G >= 3
    uint32_t L;
    uint32_t S_t, Rb, Kt_a, Kt_q, Nq_t, Hw, E;
    uint32_t gx, gy;
    uint32_t num_q, C, col_stride;
    std::vector<tt::tt_metal::CoreCoord> q_cores;
    std::vector<uint32_t> q_n0;  // per Q core
    tt::tt_metal::CoreRangeSet q_crs;
    std::vector<QNocGroup> q_noc_groups;  // 1 or 2
    uint32_t kb_a;
    uint32_t R;
    std::vector<tt::tt_metal::CoreCoord> cells;  // A cells, column-major
    tt::tt_metal::CoreRangeSet cells_crs;
    uint32_t num_cells;
    std::vector<tt::tt_metal::CoreCoord> qr_senders;
    std::vector<tt::tt_metal::CoreCoord> kw_senders;
    std::vector<tt::tt_metal::CoreCoord> ports;  // index port_index(d, l) = 2 * l + d
    tt::tt_metal::CoreRangeSet ports_crs;
    uint32_t mailbox_slots, slot_tiles;
    uint32_t scratch_tiles;  // 3 * R * E exchange tiles per cell
    // (rows per chunk, chunks in flight) of cb_q_out / the cos-sin stream (q_out_chunks)
    uint32_t q_out_rows, q_out_depth;

    // (first tile-row, rows) of A cell c.
    std::array<uint32_t, 2> rows_of(uint32_t c) const;
};

constexpr uint32_t port_index(uint32_t dir, uint32_t link) { return (2 * link) + dir; }

// One locally allocated CB of a group: id, dtype, pages and page size (0: one tile of dtype). The single source of
// the CB sizes, read by the L1 budget (solve_blocking) and by the program factory (_q_cbs / _a_cbs).
struct CbSpec {
    uint32_t id;
    tt::tt_metal::DataType dtype;
    uint32_t pages;
    uint32_t page_size;
};

// Every Q-group CB at (kb_q, rope_rows); rope_rows is read under rope_hadamard only.
std::vector<CbSpec> q_cbs(const Plan& plan, uint32_t kb_q, uint32_t rope_rows);

// Every locally allocated A-group CB at depth_wp (the exchange CBs live in the scratch).
std::vector<CbSpec> a_cbs(const Plan& plan, uint32_t depth_wp);

// Blocking solved against `free_l1` (largest contiguous free L1 bytes per bank, after the per-mesh resources are
// allocated): throws std::invalid_argument with the Python's message when the Q block or the A band does not fit.
Blocking solve_blocking(const PlanInputs& inputs, uint64_t free_l1);

// The memoized plan of (inputs, blocking); TT_FATALs where Plan.__init__ asserts.
const Plan& plan_for(const PlanInputs& inputs, const Blocking& blocking);

// The largest divisor of n at most cap (1 when none larger); TT_FATALs on a zero argument.
uint32_t largest_divisor_le(uint32_t n, uint32_t cap);

// The cores as merged rectangles.
tt::tt_metal::CoreRangeSet merged(const std::vector<tt::tt_metal::CoreCoord>& cores);

// Links usable on every hop of every TP group (discover_links), memoized per (mesh id, shape,
// sp_axis, ring). Throws std::invalid_argument when a needed hop has no route or no link.
uint32_t discover_links(const tt::tt_metal::distributed::MeshDevice& mesh, uint32_t sp_axis, bool ring);

// (s, t) of a mesh coordinate (row, col) for this sp_axis.
std::array<uint32_t, 2> st_of(uint32_t row, uint32_t col, uint32_t sp_axis);

// Exchange scratch: L1 height-sharded on cells_crs, shard (scratch_tiles * 32, 32), bf16 TILE, shape
// [num_cells * scratch_tiles * 32, 32].
tt::tt_metal::TensorSpec exchange_scratch_spec(const Plan& plan);

// Tile offsets inside a cell's scratch shard (Exchange.off_send / off_land).
constexpr uint32_t kSendOffsetTiles = 0;
// part 0 = k, 1 = w; dir FWD / BWD.
uint32_t landing_offset_tiles(const Plan& plan, uint32_t part, uint32_t dir);

}  // namespace ttnn::operations::experimental::indexer_fused::planner
