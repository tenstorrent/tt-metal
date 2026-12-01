// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "groupnorm_sc_N_1_HW_C_b_device_operation_types.hpp"

// The blocking plan of the Python planner (plan_or_raise / _plan_interleaved / _plan_sharded / _distribute), in
// integers. solve_plan is the cheap scalar solve the program key holds; distribute_work builds the per-core work
// list and runs on a cache miss only.
namespace ttnn::operations::groupnorm_sc_N_1_HW_C_b::planner {

// Planner constants (the Python module's tunables; the source selects exactly these values).
constexpr uint32_t CHUNK_TILES_TARGET = 32;  // streaming quantum target (tiles per chunk)
constexpr uint32_t D_IN = 2;                 // TILE input stream depth (chunks)
constexpr uint32_t D_RM = 2;                 // RM stick CB depth (chunks)
constexpr uint32_t D_OUT = 2;                // output chunks at minimum (writer's share 1 + reader's share 1)
constexpr uint32_t OUT_READER_CHUNKS = 1;
constexpr uint32_t OUT_SEQ_PAGES = 8;
constexpr uint32_t OUT_SEQ_PAGE_BYTES = 16;
constexpr uint32_t MAX_GROUP_LANES = 32;
constexpr uint32_t CHUNK_ZONE_MAX_STEPS = 16;
constexpr uint32_t BF16_TILE_BYTES = 2048;
constexpr uint32_t F32_TILE_BYTES = 4096;
constexpr uint32_t FACE_ROW0_READ_BYTES = 64;
constexpr uint32_t PILOT_SLOT_BYTES = 16;
constexpr uint32_t L1_BANK_ALIGN = 64;  // l1_interleaved_bank_bytes / out shard alignment

// Page formats (Python Formats), resolved once.
struct Formats {
    tt::tt_metal::DataType in_dtype = tt::tt_metal::DataType::BFLOAT16;
    tt::tt_metal::DataType aff_dtype = tt::tt_metal::DataType::BFLOAT16;  // bf16 when there is no affine
    bool aff_tile = false;
    bool in_bfp8 = false;
    bool aff_bfp8 = false;
    uint32_t in_tile = 0;  // tt::tt_metal::tile_size(in_dtype)
    uint32_t in_elem = 0;  // bf16 2 / f32 4 (0 for bfloat8_b: TILE interleaved only)
    tt::tt_metal::DataType amap_dtype = tt::tt_metal::DataType::BFLOAT16;  // bf16 for bfloat8_b gamma / beta
    uint32_t amap_tile = 0;                                                // tile_size(amap_dtype)
    uint32_t aff_elem = 0;                                                 // element bytes of amap_dtype
    uint32_t pilot_tile_stage = 0;                                         // (in_bfp8 ? 3 : 2) * FACE_ROW0_READ_BYTES
    uint32_t aff_tile_stage = 0;                                           // (aff_bfp8 ? 3 : 2) * FACE_ROW0_READ_BYTES
    bool operator==(const Formats&) const = default;
};

// Everything the solve reads: the tensors' geometry and formats, the caller's choices, the tuning and the device's
// L1 budget. Integers only, so equal inputs memoize to one plan.
struct PlanInputs {
    uint32_t N = 0, HW = 0, C = 0, G = 0;
    bool is_rm = false;
    bool has_gamma = false, has_beta = false;
    bool in_place = false;
    bool out_l1 = false;
    Formats fmt;
    uint32_t grid_x = 0, grid_y = 0;  // device->compute_with_storage_grid_size()
    // l1_cb_budget() measured as the Python measured it, before the output existed: by the entry, before the prim
    // allocates the output (a caller's L1 output_tensor, when it is not the input, is excluded from the scan).
    uint64_t l1_budget = 0;
    uint32_t l1_num_banks = 0;  // out_l1: the L1 interleaved output's bank count
    // Sharded input (shard spec of the input's memory config).
    bool sharded = false;
    bool height_sharded = false;
    bool col_major = false;
    bool shard_in_l1 = false;
    uint32_t shard_h = 0, shard_w = 0;
    uint32_t shard_x0 = 0, shard_y0 = 0, shard_bw = 0, shard_bh = 0;  // bounding box of the shard grid
    uint32_t shard_num_cores = 0;                                     // spec.grid.num_cores()
    TuningOverrides tuning;
    bool operator==(const PlanInputs&) const = default;
};

// The scalar plan (Python GroupNormPlan without the work list). Every field below except l1_budget, footprint and
// K_max fixes the compiled program and is part of the program key.
struct Plan {
    uint32_t N = 0, HW = 0, C = 0, G = 0, Ht = 0, Wt = 0, Cg = 0;
    uint32_t span_tiles = 0, gps = 0, S = 0, gx = 0, W = 0, G_core = 0, U = 0, P = 0, cpi = 0;
    uint32_t h = 0, T = 0, R = 0, rows_core_max = 0, B_max = 0, K_max = 0, K_alloc = 0;
    bool stream = false;
    bool is_rm = false, has_gamma = false, has_beta = false;
    uint32_t grid_x = 0, grid_y = 0;
    uint64_t l1_budget = 0;
    uint64_t footprint = 0;
    uint32_t out_writer_chunks = 1;
    bool out_l1 = false;
    bool sharded = false;
    bool in_place = false;
    uint32_t map_period = 0;
    uint32_t vc_last = 0;
    uint32_t NU = 1, NSEG = 1;
    bool ops_path = false;
    uint32_t stage_pages = 0;
    bool col_mask = false;
    bool mcast_row_major = false;
    uint32_t ring_pages = 0;
    uint32_t pilot_cols = 1;
    uint32_t gather_rows = 1;
    bool exact_moments = false;
    bool chunk_zones = false;  // the reader / writer / compute CHUNK_ZONES arg
    Formats fmt;
    // Kernel counts of the descriptor (args header: kernel order), so the mesh workload factory finds each role's
    // kernels without the work list.
    uint32_t n_reader_kernels = 0;
    uint32_t n_writer_kernels = 0;
    uint32_t n_compute_kernels = 0;
};

// Python CoreWork, one per used core, in the Python's order.
struct CoreWork {
    tt::tt_metal::CoreCoord core;
    uint32_t unit_start = 0;
    uint32_t num_blocks = 0;
    uint32_t row_start = 0;
    uint32_t rows_core = 0;
    bool is_root = false;
    uint32_t slot = 0;
    tt::tt_metal::CoreCoord root;  // logical
    uint32_t xs = 0, vc = 0, l0 = 0, off0 = 0, g_unit = 0;
    uint32_t n_img = 1, n_seg = 1, seg_img0 = 0;
    std::vector<uint32_t> ops;                    // op words (args header OP_*)
    std::vector<std::array<uint32_t, 3>> staged;  // (shard stick, position, sticks)
    uint32_t rm_credit_pages = 0;
    std::vector<tt::tt_metal::CoreCoord> pilot_cores;  // logical
    uint32_t w_valid = 0;
};

// Bytes available to the program's static CBs on every worker core (Python l1_cb_budget): from the allocator base
// to the lowest live L1 buffer, ignoring the buffer at `exclude` (nullptr: none). From
// device->lowest_occupied_compute_l1_address(); the memory view's block table only when `exclude` is that buffer.
uint64_t l1_cb_budget(const tt::tt_metal::IDevice* device, const tt::tt_metal::Buffer* exclude);

// Formats of the input / gamma / beta (Python formats_of).
Formats formats_of(const Tensor& input, const std::optional<Tensor>& gamma, const std::optional<Tensor>& beta);

// plan_or_raise: memoized on the inputs, returned by reference (stable for the process). Throws PlanNotImplemented
// exactly where the Python raised NotImplementedError; TT_FATAL where it asserted.
const Plan& solve_plan(const PlanInputs& inputs);

// _distribute / the sharded per-core loop: the per-core work list (cache miss only).
std::vector<CoreWork> distribute_work(const Plan& plan, const PlanInputs& inputs);

// The used cores (Python `cores`): the shard grid when sharded, else the first len(work) cores row-major, merged.
tt::tt_metal::CoreRangeSet used_cores(const Plan& plan, const PlanInputs& inputs, size_t num_work);

// CB sizes the factory needs (Python staging_bytes(...) for this plan, and the input ring's pages).
uint32_t staging_bytes(const Plan& plan);
uint32_t input_ring_pages(const Plan& plan);

}  // namespace ttnn::operations::groupnorm_sc_N_1_HW_C_b::planner
