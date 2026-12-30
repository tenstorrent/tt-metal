// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>

#include "matmul_reduce_scatter_device_operation_types.hpp"

// The C++ form of the Python planners (matmul_reduce_scatter_program_descriptor.py: make_plan and its helpers, and
// strip_descriptor.py: plan). Integers in, a plan out; memoized on every input, so the entry, the program hash, the
// factory and the cache-hit hook read the same plan by shared_ptr<const ...> without solving again.
namespace ttnn::operations::matmul_reduce_scatter::planner {

// ------------------------------------------------------------------------------------------- piece path

// Everything make_plan reads, as scalars (the device queries resolved by the caller, once per mesh).
struct PlanInputs {
    uint32_t mesh_rows = 0, mesh_cols = 0;  // mesh shape
    uint32_t cluster_axis = 1;
    uint32_t Mt = 0, Kt = 0, Nt = 0;  // A (M, K), W (K, N) in tiles
    tt::tt_metal::DataType a_dtype{}, w_dtype{};
    int32_t scatter_dim = -2;
    bool ring = false;
    uint32_t num_links = 0;
    tt::tt_metal::MathFidelity fidelity{};
    bool half_ok = true;
    uint32_t grid_x = 0, grid_y = 0;  // compute_with_storage_grid_size
    uint32_t l1_bank_bytes = 0;       // allocator L1 statistics total_allocatable_size_bytes (per bank)
    uint32_t l1_out_bytes = 0;        // l1_out_share of the L1-interleaved outputs
    uint32_t max_payload_bytes = 0;   // tt::tt_fabric::get_tt_fabric_max_payload_size_bytes()
    PlanOverrides overrides;
    bool operator==(const PlanInputs&) const = default;
};

struct Half {
    uint32_t r0 = 0, nr = 0, c0 = 0, nc = 0;
    std::vector<std::pair<uint32_t, uint32_t>> rows, cols;  // chunk rows / cols: (block-relative offset, size)
    uint32_t n_row = 0, n_col = 0;
    uint32_t x0 = 0, y0 = 0, w = 0, h = 0;  // used rectangle (logical)
    bool rows_on_y = true;
    bool empty() const { return nr == 0 || nc == 0; }
};

struct Arrival {
    uint32_t d = 0, thr = 0, slot = 0;
};

struct Piece {
    uint32_t o = 0, cm = 0, cn = 0, act = 0, fill = 0, rot = 0;  // act: 0 East, 1 West, 2 store
    std::vector<Arrival> arrs;
};

// One matmul core of a half (_core_lists): logical cell, piece-grid index, link, global index.
struct MatmulCore {
    uint32_t x = 0, y = 0, i_r = 0, i_c = 0, link = 0, k = 0;
};

struct PortCell {
    tt::tt_metal::CoreCoord cell;
    tt::tt_metal::NOC noc = tt::tt_metal::NOC::NOC_1;
};

struct Plan {
    uint32_t G = 0;
    int32_t sd = -2;
    bool ring = false;
    uint32_t L = 0, Mt = 0, Kt = 0, Nt = 0;
    // geometry (make_geometry)
    uint32_t blk_rows = 0, blk_cols = 0, chunks_m = 1, chunks_n = 1, CM = 1, CN = 1, P = 1;
    bool stack_y = false, stream_rows = false, region_outer = false;
    uint32_t res_regions = 1;
    std::array<Half, 2> halves;
    // blocking and depths
    uint32_t kb = 1, nkb = 1, res_kt = 0;
    bool land_dram = false;
    uint32_t n_land_slots = 0, pkt_tiles = 1, port_batch = 4, feed_ahead = 0, d_stream = 2;
    bool stagger = false, half_sync = false;
    uint32_t sb_h = 1, sb_w = 1, rem_h = 1, rem_w = 0;
    std::array<uint32_t, 4> rect{};  // x0, y0, w, h
    std::vector<tt::tt_metal::CoreCoord> strip_cells;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> groups;  // mesh coords (row, col) per group
    // chips[pos][half]: the pieces in transport order, fills marked (mark_fills), rotations set
    std::vector<std::array<std::vector<Piece>, 2>> chips;
    uint32_t budget = 0, footprint = 0;
    uint32_t finish_lag = 0, push_depth = 0, push_order = 2, push_async = 1;
    bool res_spread = false;
    uint32_t sh_ahead = 0, st_ahead = 0;
    bool sh_last = false, sh_stagger = false;
    uint32_t d_shared = 2, d_land = 2, d_fin = 2, dest_res = 0;
    bool row_mop = false;
    uint32_t ms = 1, dr_spill = 0, bal = 0, vw = 0, narrow = 0, compact = 0;
    uint32_t fs = 0, fs_n = 1, fs_d = 2, ff = 1, ff_ahead = 0, fold = 0, merge = 0;
    // derived tables the descriptor reads (computed once with the plan)
    std::array<std::vector<MatmulCore>, 2> cores;       // per half (_core_lists)
    std::array<std::array<PortCell, 2>, 2> ports{};     // [d][l] (port_layout), L == 2
    uint32_t pack_bits = 0, pk_tiles = 1, pk_look = 1;  // pack_packets
    bool span_shared = false;                           // _shared_lines_match on two live halves
    // what the per-mesh state of the piece path depends on besides the mesh id: mesh shape, sorted port cells, rect
    std::vector<uint64_t> resource_key;
    uint32_t partial_slots() const { return std::max(finish_lag + 1, merge != 0 ? 2u : 1u); }
};

// make_plan (with _full_packets and the fold rule). Throws std::runtime_error where the Python raised RuntimeError
// ("no blocking fits L1") and std::invalid_argument where it raised ValueError.
std::shared_ptr<const Plan> plan_for(const PlanInputs& inputs);

// push_entries: staging ring entries per port, from the summed CB bytes of the program.
uint32_t push_entries(uint32_t cb_bytes, uint32_t P, uint32_t depth);

// l1_out_share: bytes per L1 bank taken by L1-interleaved outputs of these shapes ([..., rows, cols] in elements).
uint32_t l1_out_share(uint32_t num_l1_banks, const std::vector<ttnn::Shape>& out_shapes);

// ------------------------------------------------------------------------------------------- strip path

struct StripInputs {
    uint32_t mesh_rows = 0, mesh_cols = 0, cluster_axis = 1, num_links = 0;
    uint32_t M = 0, K = 0, N = 0;  // elements
    uint32_t grid_x = 0, grid_y = 0, max_payload_bytes = 0;
    bool operator==(const StripInputs&) const = default;
};

struct StripPlan {
    uint32_t G = 0, mm_rows = 0, mm_cols = 0, m_band = 0, Mt = 0, Kt = 0, Nt = 0, KB = 1, Ht = 0, Bt = 0;
    uint32_t max_rounds = 0, rows_per_link = 0, strip_tiles = 0, packet_tiles = 1, packets_per_strip = 1;
    uint32_t num_links = 0, gy = 0, land_pages_per_port = 0, land_tiles = 0, inc_every = 1, spare_x = 0;
    bool land_l1 = false;
    std::vector<uint32_t> mm_logical_x;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> groups;
    // per group position (flattened mesh coord index row * mesh_cols + col): ports[(d, l)] and finals[(d, l)]
    std::vector<std::array<std::array<tt::tt_metal::CoreCoord, 2>, 2>> ports, finals;
    // per mesh coord and direction: the forwarding link indices in use (num_links of them)
    std::vector<std::array<std::vector<uint32_t>, 2>> links;
};

// strip_descriptor.plan: needs the mesh (fabric links, Ethernet channels, physical columns), so it is solved once per
// (mesh id, shape, inputs) and memoized. Returns nullptr where the Python raised NotImplementedError or ValueError
// (the caller then runs the piece path).
std::shared_ptr<const StripPlan> strip_plan_for(tt::tt_metal::distributed::MeshDevice& mesh, const StripInputs& inputs);

// _strip_call's eligibility rule, before the strip plan is solved (ring, sd -1, no split, axis 1, 2 links, bf16 A,
// bf8 W, DRAM output, A leading dims 1, Mt * Kt * Nt <= STRIP_MAX_WORK).
bool strip_eligible(const MatmulReduceScatterParams& attrs, const Tensor& input_tensor, const Tensor& weight);

}  // namespace ttnn::operations::matmul_reduce_scatter::planner
