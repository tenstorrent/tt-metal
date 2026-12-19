// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "groupnorm_v2_device_operation_types.hpp"
#include "kernels/groupnorm_args.hpp"

// The blocking plan, in integers. solve_plan is the cheap scalar solve the program key holds; distribute_work
// builds the per-core work list and runs on a cache miss only.
namespace ttnn::operations::normalization::group_norm::planner {

// Planner constants (the tunables).
constexpr uint32_t CHUNK_TILES_TARGET = 32;  // streaming quantum target (tiles per chunk)
constexpr uint32_t D_IN = 2;                 // TILE input stream depth (chunks)
constexpr uint32_t D_IN_MIN = 1;             // last-resort TILE stream depth when D_IN chunks leave no L1 plan
constexpr uint32_t D_RM = 2;                 // RM stick CB depth (chunks)
constexpr uint32_t D_OUT = 2;                // output chunks at minimum (writer's share 1 + reader's share 1)
constexpr uint32_t OUT_READER_CHUNKS = 1;
constexpr uint32_t OUT_SEQ_PAGES = 8;
constexpr uint32_t OUT_SEQ_PAGE_BYTES = 16;
constexpr uint32_t L1_BANK_ALIGN = 64;  // out shard alignment

// The byte layout the kernels use, from the args header they include.
using ::groupnorm_kernel_args::BF16_TILE_BYTES;
using ::groupnorm_kernel_args::F32_TILE_BYTES;
using ::groupnorm_kernel_args::MAX_GROUP_LANES;
using ::groupnorm_kernel_args::PILOT_SLOT_BYTES;

// Page formats, resolved once.
struct Formats {
    tt::tt_metal::DataType in_dtype = tt::tt_metal::DataType::BFLOAT16;
    tt::tt_metal::DataType aff_dtype = tt::tt_metal::DataType::BFLOAT16;  // bf16 when there is no affine
    bool aff_tile = false;
    bool in_bfp8 = false;
    bool aff_bfp8 = false;
    uint32_t in_tile = 0;  // tt::tt_metal::tile_size(in_dtype)
    // bf16 2 / f32 4; 0 for bfloat8_b, which is TILE interleaved only, so the sharded and RM sizes that read this
    // never see 0 (the solve refuses a sharded bfloat8_b input).
    uint32_t in_elem = 0;
    tt::tt_metal::DataType amap_dtype = tt::tt_metal::DataType::BFLOAT16;  // bf16 for bfloat8_b gamma / beta
    uint32_t amap_tile = 0;                                                // tile_size(amap_dtype)
    uint32_t aff_elem = 0;                                                 // element bytes of amap_dtype
    uint32_t pilot_tile_stage = 0;                                         // args header tile_stage_bytes(in_bfp8)
    uint32_t aff_tile_stage = 0;                                           // args header tile_stage_bytes(aff_bfp8)
    bool operator==(const Formats&) const = default;
};

// cb_pilot_rows page: bf16, or Float32 under the SFPU shift (Plan::sfpu_shift), whose compute copies a Float32 -k to
// DEST.
inline uint32_t pilot_tile_bytes(bool sfpu_shift) { return sfpu_shift ? F32_TILE_BYTES : BF16_TILE_BYTES; }

// Everything the solve reads: the tensors' geometry and formats, the caller's choices and the device's L1 budget.
// Integers only, so equal inputs memoize to one plan.
struct PlanInputs {
    uint32_t N = 0, HW = 0, C = 0, G = 0;
    bool is_rm = false;
    // has_gamma: compute expands against a gamma map. gamma_one: beta without gamma, so that map is all ones (the
    // reader's GAMMA_ONES) and the gamma + beta program runs unchanged.
    bool has_gamma = false, has_beta = false, gamma_one = false;
    bool in_place = false;
    bool out_l1 = false;
    // The caller passed output_tensor: the output is already allocated and l1_budget is below it, so the solve does
    // not take the output's bytes off the budget.
    bool output_allocated = false;
    Formats fmt;
    uint32_t grid_x = 0, grid_y = 0;  // device->compute_with_storage_grid_size()
    // l1_cb_budget(), measured by the caller over every live L1 buffer: before the prim allocates the output, or with
    // the caller's output_tensor in place (output_allocated).
    uint64_t l1_budget = 0;
    uint32_t l1_num_banks = 0;  // out_l1: the L1 interleaved output's bank count
    uint32_t l1_alignment = 0;  // out_l1: allocator()->get_alignment(L1), the L1 page alignment
    // Sharded input (shard spec of the input's memory config).
    bool sharded = false;
    bool height_sharded = false;
    bool col_major = false;
    bool shard_in_l1 = false;
    uint32_t shard_h = 0, shard_w = 0;
    uint32_t shard_x0 = 0, shard_y0 = 0, shard_bw = 0, shard_bh = 0;  // bounding box of the shard grid
    uint32_t shard_num_cores = 0;                                     // spec.grid.num_cores()
    // mean / rstd requested (interleaved only): the roots export them through STATS_EXPORT, in the input's dtype.
    bool stats = false;
    bool operator==(const PlanInputs&) const = default;
};

// The scalar plan (without the work list). Every field below except l1_budget, footprint and
// K_max fixes the compiled program and is part of the program key.
//
// Glossary (counts; "tiles" are 32x32 tiles, "rows" tile rows):
//   N, HW, C, G   images, positions per image (H * W), channels, groups; Cg = C / G channels per group
//   Ht, Wt        tile rows per image, tile columns (interleaved: ceil(HW / 32), ceil(C / 32))
//   span_tiles    interleaved: tiles in the narrowest column span holding whole groups and whole tiles
//                 (lcm(Cg, 32) / 32); gps the groups in that span; S the spans across C
//   gx            column slices C is cut into (interleaved: whole spans; sharded: shard columns)
//   W             tile columns of one slice; G_core the groups in it (group lanes, at most MAX_GROUP_LANES)
//   U             statistic units, one per (image, slice) = N * gx: each has its own mean and variance
//   P             cores available (sharded: the shard grid); cpi cores per unit (a unit's rows split across cpi
//                 cores, whose partial moments are gathered on the unit's root core); interleaved, 1 when U >= P (a
//                 core takes whole units)
//   rows_core_max most tile rows one core holds; h tile rows per chunk; T = h * W tiles per chunk
//   B_max         chunks per core (ceil(rows_core_max / h)); K_max chunks the budget could keep in L1;
//                 K_alloc chunks kept resident; stream = K_alloc < B_max (the rest re-read through the ring)
//   R             tile rows of gathered partials per unit (ceil(gather_rows * cpi / 32))
//   NU, NSEG      sharded: most images one band of shard rows spans, most image segments on one core (1 and 1
//                 interleaved)
//   map_period    channels per period of the group map (W * 32 interleaved, the shard width sharded)
//   vc_last       valid channels of the last slice (col_mask when it is short of W * 32)
struct Plan {
    uint32_t N = 0, HW = 0, C = 0, G = 0, Ht = 0, Wt = 0, Cg = 0;
    uint32_t span_tiles = 0, gps = 0, S = 0, gx = 0, W = 0, G_core = 0, U = 0, P = 0, cpi = 0;
    uint32_t h = 0, T = 0, R = 0, rows_core_max = 0, B_max = 0, K_max = 0, K_alloc = 0;
    bool stream = false;
    bool is_rm = false, has_gamma = false, has_beta = false, gamma_one = false;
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
    // Float32 input: x - k in fp32 on the SFPU, k the full Float32 sample (accurate at any mean). Off on an
    // interleaved input where its Float32 pilot rows push the shape off every L1 plan: the FPU shifts x as tf32 by a
    // bf16 k there. Always on for a sharded Float32 input.
    bool sfpu_shift = false;
    uint32_t in_depth = D_IN;  // TILE interleaved: ring chunks behind the resident ones while streaming
    // TILE sharded with H*W % 32 != 0: the valid rows of an image's last tile row (compute GN_PAD_HR), else 0. The
    // shard geometry walks the padded rows ceil(HW / 32) * 32; HW stays the logical count the statistics divide by.
    uint32_t pad_hr = 0;
    // Sharded, with gamma or beta, one image segment per core: the group map shares the first W bf16 tiles of
    // cb_gamma_rows. Compute reads the map at its one collapse and pops it; the reader then clears the map's ones and
    // builds the gamma / beta maps there. Only planned when no plan with a separate group map fits L1.
    bool map_aliased = false;
    // PlanInputs::stats.
    bool stats = false;
    Formats fmt;
    bool operator==(const Plan&) const = default;
};

// One per used core, in distribute_work's order.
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

// Bytes available to the program's static CBs on every worker core: from the allocator base
// to the lowest live L1 buffer, ignoring the buffer at `exclude` (nullptr: none). From
// device->lowest_occupied_compute_l1_address(); the memory view's block table only when `exclude` is that buffer.
uint64_t l1_cb_budget(const tt::tt_metal::IDevice* device, const tt::tt_metal::Buffer* exclude);

// Free L1 for the plan, held steady while a trace is captured. A trace replays the programs the capture hit in the
// program cache, and the plan a call gets depends on the free L1 the planner was given: a capture that sees less or
// more free L1 than the warm-up could land on a plan nothing compiled.
//
// The store holds the budgets programs were compiled under (record_budget, on a program-cache miss) and the free L1
// each plan occupies. Outside capture stable_budget returns `live` unchanged. Inside capture it returns the budget of
// the rank-th largest recorded sample whose plan fits `live` (rank 0: the largest), flagged `warmed`; the caller
// must check that the program for that budget is still in the program cache, since the store outlives a cleared
// cache, and ask for the next rank when it is not. When no sample of that rank fits or is left, or nothing was
// recorded for the signature (the op never compiled for it, or it was evicted), `exhausted` is set, `budget` is
// `live` and `refusal` holds the error text: the caller may still try the live budget (a program cached for it is a
// hit, as without the store) and refuses with `refusal` only if that fails too.
// The signature is `live` without the budget, the output placement (out_l1, in_place) and the shard geometry, so a
// rerouted or fallen-back run finds the samples of its siblings: the program-cache check is what makes one valid.
struct StableBudget {
    uint64_t budget = 0;
    bool warmed = false;
    bool exhausted = false;
    std::string refusal;
};
StableBudget stable_budget(const PlanInputs& live, bool capturing, uint64_t device_id, uint32_t rank = 0);

// Bytes of free L1 the plan occupies on every worker core: its circular buffers plus the L1 output the solve took off
// the budget first. A budget at least this large reproduces the plan.
uint64_t plan_need(uint64_t budget, const Plan& plan);

// Records that `plan` was compiled for `solved` (its l1_budget is the budget it was solved under). A no-op while
// capturing: a capture must not teach the store a budget the warm-up did not see.
void record_budget(const PlanInputs& solved, uint64_t device_id, const Plan& plan, bool capturing);

// Empties the store (tests).
void reset_budget_store();

// Formats of the input / gamma / beta.
Formats formats_of(const Tensor& input, const std::optional<Tensor>& gamma, const std::optional<Tensor>& beta);

// Memoized on the inputs (a bounded LRU), returned by value. Throws PlanNotImplemented when no feasible plan exists;
// TT_FATAL on a broken invariant.
Plan solve_plan(const PlanInputs& inputs);

// solve_plan, or nullopt where it throws PlanNotImplemented (a refusal is not memoized, so it is solved again).
std::optional<Plan> try_solve_plan(const PlanInputs& inputs);

// Whether a sharded input's statistic unit holds more than MAX_GROUP_LANES groups (one tile row of group lanes), which
// the sharded solve refuses. Throws the sharded refusals the solve raises before that check.
bool sharded_lanes_exceed(const PlanInputs& inputs);

// The per-core work list, interleaved or sharded (cache miss only).
std::vector<CoreWork> distribute_work(const Plan& plan, const PlanInputs& inputs);

// The used cores: the shard grid when sharded, else the first len(work) cores row-major, merged.
tt::tt_metal::CoreRangeSet used_cores(const Plan& plan, const PlanInputs& inputs, size_t num_work);

// CB sizes the factory needs (the staging bytes for this plan, and the input ring's pages).
uint32_t staging_bytes(const Plan& plan);
uint32_t input_ring_pages(const Plan& plan);

}  // namespace ttnn::operations::normalization::group_norm::planner
