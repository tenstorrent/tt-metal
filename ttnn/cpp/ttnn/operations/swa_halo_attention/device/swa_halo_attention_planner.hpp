// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include <tt-metalium/core_coord.hpp>

// Core roles of one chip, the C++ form of build_mesh_program_descriptor's core section (the same plan on every chip:
// it depends only on the worker grid, num_links and the head / row geometry). Logical coordinates only; the factory
// translates to NoC coordinates with worker_core_from_logical_core.
namespace ttnn::operations::swa_halo_attention::planner {

struct PlanInputs {
    CoreCoord grid;  // device->compute_with_storage_grid_size()
    uint32_t num_links = 0;
    uint32_t num_q_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t q_rows_t = 0;  // rows / TILE_HEIGHT
};

// (all_cores - (num_links + 1)) // num_streams, as the Python's signed floor division. The plan exists only when it
// is >= 1; otherwise the Python raised ValueError("swa_halo_attention: grid {x}x{y} too small").
int64_t raw_cores_per_stream(const PlanInputs& in);

struct Worker {
    CoreCoord core;                        // logical
    uint32_t stream;                       // kv group * halves + head half
    uint32_t qt0;                          // first query tile of the band
    uint32_t band;                         // query tiles (> 0: empty bands get no core)
    CoreCoord partner;                     // logical core of the other head half of the same band
    bool is_leader;                        // head half 0
    uint32_t kv_group;                     // stream / halves
    uint32_t head0;                        // kv_group * heads_per_group + half * HEADS_PER_CORE
    uint32_t defer_wait;                   // shorter band: long-band leaders of its kv group to wait for
    std::vector<CoreCoord> defer_targets;  // long-band leader: the group's shorter-band cores (logical), in order
};

struct Plan {
    uint32_t heads_per_group = 0;
    uint32_t halves = 0;
    uint32_t num_streams = 0;
    uint32_t cores_per_stream = 0;  // min(raw_cores_per_stream, q_rows_t)
    uint32_t band_max = 0;
    uint32_t r_max = 0;                   // band_max + 2 * HALO_ROWS
    std::vector<Worker> workers;          // stream-major, then band index (the Python's order)
    CoreCoord ring_core;                  // all_cores[-num_links - 1], all_cores row-major (y outer, x inner)
    std::vector<CoreCoord> fabric_cores;  // all_cores[-num_links:], link order
};

// Requires raw_cores_per_stream(in) >= 1 (TT_FATAL otherwise). Bands follow _split_bands: the LAST
// q_rows_t % cores_per_stream cores get one more tile.
Plan solve_plan(const PlanInputs& in);

}  // namespace ttnn::operations::swa_halo_attention::planner
