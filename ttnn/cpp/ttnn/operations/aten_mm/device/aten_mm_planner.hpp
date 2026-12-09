// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/base_types.hpp>

// The aten_mm planner: aten_mm_program_descriptor.py's create_program_descriptor up to the CB list (regime, output
// blocking, fp32 split-K / stream-K / row slabs, bf16 split-K, 2D multicast maps, K windows, A delivery), plus the
// per-unit helpers the factory needs to fill per-core args. Integers in, integers out; no device, no tensors.
// The Python's knobs that only ever take one value are constants of planner.cpp; the ones the factory also reads
// are below.
namespace ttnn::operations::aten_mm::planner {

// ---- Constants shared with the factory (values of aten_mm_program_descriptor.py) ----
constexpr uint32_t A_CHUNK_DEPTH = 2;
constexpr uint32_t B_CHUNK_DEPTH = 3;
constexpr uint32_t OUT_BLOCK_DEPTH = 1;
constexpr uint32_t B_NOC1_PERIOD = 3;
constexpr uint32_t B_NOC1_MIN_TILES = 16;
constexpr uint32_t A_MCAST_SLICES_MAX = 4;  // also SEM_PARTIAL_GATHER's id: above the 1D A channels' semaphores
constexpr uint32_t A_READ_AHEAD_SLICES_2D = 2;
constexpr uint32_t OUT_STREAM_DEPTH_SLICES = 3;
constexpr uint32_t BIAS_DEPTH_BLOCKS = 2;
constexpr uint32_t CB_TOKEN_PAGE_BYTES = 64;  // cb_a_token / cb_a_landed page: a token carries no payload
constexpr uint32_t SPLAT_WORDS_TILE_BYTES = 8192;
constexpr uint32_t FP32_SPLAT_WORDS_A_CHUNK_DEPTH = 3;
constexpr uint32_t NUM_PROGRAM_SEMAPHORES = 16;

enum class Regime : uint32_t { Bf16Out2dDram, Bf16SplitKCombine, Fp32SfpuRank1 };
// 2D multicast placement: block (m, n) on core (x = n, y = m) ("nm") or (x = m, y = n) ("mn").
enum class Orientation : uint32_t { None, NM, MN };

// Everything the solve reads. tile_* are the page bytes (a.buffer_page_size() etc.; tile_fp32 = float32 tile).
struct PlanInputs {
    bool fp32 = false;  // a.dtype == float32
    uint32_t batch = 1;
    uint32_t m_tiles_per_image = 0;
    uint32_t tensor_k_tiles = 0;
    uint32_t k_pad_valid = 0;
    uint32_t tensor_n_tiles = 0;
    bool fold_batch = true;
    uint32_t m_rows_last = 32;
    bool transpose_a = false;
    bool transpose_b = false;
    bool has_bias = false;
    uint32_t tile_a = 0;
    uint32_t tile_b = 0;
    uint32_t tile_out = 0;
    uint32_t tile_fp32 = 0;
    uint32_t bias_page_bytes = 0;  // 0 without a bias
    uint32_t grid_x = 0;
    uint32_t grid_y = 0;
    uint32_t num_dram_banks = 0;  // device dram_grid_size x * y
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi4;
    bool dst_full_sync_en = false;
    // The 1D A multicast was refused by the factory (its cores are not in block-row order, or the Mcast helper threw):
    // re-solve with every core reading its own A (the Python's plan_a_mcast returning None).
    bool a_mcast_refused = false;

    bool operator<(const PlanInputs& o) const;  // memo key order (field-wise)

    // MatmulGeometry's derived extents.
    uint32_t batch_groups() const { return fold_batch ? 1 : batch; }
    uint32_t group_m_tiles() const { return fold_batch ? batch * m_tiles_per_image : m_tiles_per_image; }
    uint32_t a_batch_stride_tiles() const { return group_m_tiles() * tensor_k_tiles; }
    uint32_t b_batch_stride_tiles() const { return fold_batch ? 0 : tensor_k_tiles * tensor_n_tiles; }
    uint32_t c_batch_stride_tiles() const { return group_m_tiles() * tensor_n_tiles; }
};

// One A / B multicast channel set, as the Python builds its ttnn.Mcast list (one channel per slice / ring slot).
struct McastPlan {
    uint32_t count = 0;           // channels (0: absent)
    bool noc1 = false;            // NOC_1 (else NOC_0)
    bool handshake = false;       // ring slots: readiness handshake
    uint32_t group_size = 0;      // receivers per group
    bool row_major = true;        // McastCoreOrder
    bool staggered = false;       // McastSenderPlacement::Staggered (2D diagonal) else Uniform
    uint32_t first_sender = 0;    // sender_index of channel 0
    bool multi_injector = false;  // channel s's sender_index = (s + first_sender) % group_size
};

// The solved plan: every scalar create_descriptor needs before it walks the cores.
struct Plan {
    Regime regime = Regime::Bf16Out2dDram;
    bool full_sync = false;
    uint32_t dest_tiles = 0;
    uint32_t bm = 0, bn = 0;
    uint32_t num_k_slices = 1, k_slice_tiles = 0, fan_in = 1;
    bool stream_k = false;
    // Row slabs (fp32_row_split): slab bounds per m-block (padded rows), empty unless num_row_slabs > 1.
    std::vector<std::vector<uint32_t>> slab_bounds_by_m_block;
    uint32_t num_row_slabs = 1;
    uint32_t num_blocks_m = 0, num_blocks_n = 0, num_blocks = 0, num_units = 0;
    uint32_t max_children = 1;
    // 2D map
    Orientation mcast_2d = Orientation::None;
    uint32_t a_stream_slice_rows = 0, a_stream_depth = 0, b_stream_depth = 0, n_subblocks = 1;
    uint32_t core_cols = 0;  // num_blocks_n / n_subblocks
    // K windows (the largest K slice)
    uint32_t k_chunk_tiles = 0, num_k_chunks = 0, last_k_chunk_tiles = 0;
    // A / B delivery
    uint32_t num_a_slices = 0, num_b_slices = 0, num_a_read_slices = 0, a_read_split = 0;
    uint32_t a_slice_unit_rows = 0;
    bool a_multi_injector = false;
    bool a_mcast_candidate = false;  // a_mcast_applies (the factory still checks the block-row order of its cores)
    McastPlan a_mcast, b_mcast, a_stream_mcast;
    bool a_read_after_b = false;
    uint32_t stream_ahead = 0;
    uint32_t out_subblock_h = 1, out_subblock_w = 1;
    bool splat_words = false;
    bool transpose_a_in_l1 = false;
    // CB pages (tiles of each CB's own page size)
    uint32_t a_chunk_tiles = 0, b_chunk_tiles = 0, out_block_tiles = 0, partial_tiles = 0, bias_depth = 0;
};

// Memoized on the inputs: create_descriptor, validation and the hit path take the plan by const&.
const Plan& solve_plan(const PlanInputs& in);

// Units -> cores: contiguous runs of unit ids over the grid (split_work_to_cores, row_wise) — (core x, y, unit_start,
// num_units_this_core), the Python's _block_assignment.
struct Assignment {
    uint32_t x, y, unit_start, num_units;
};

// Per-unit helpers (create_descriptor's core loop).
std::pair<uint32_t, uint32_t> k_windows(uint32_t core_k_tiles, uint32_t k_chunk_tiles);  // (num_k_chunks, last)
uint32_t k_rotation_period(
    uint32_t core_k_chunks,
    uint32_t k_chunk_tiles,
    std::optional<uint32_t> first_slice_windows,
    uint32_t num_dram_banks);
std::pair<uint32_t, uint32_t> split_k_unit(
    uint32_t unit, uint32_t num_blocks_n, uint32_t num_k_slices);  // (block, slice)
uint32_t split_k_unit_id(uint32_t block_id, uint32_t k_slice, uint32_t num_blocks_n, uint32_t num_k_slices);
uint32_t mcast_2d_a_sender(uint32_t slice_index, uint32_t m_block, uint32_t num_blocks_n, bool multi_injector);

// combine_tree(Gk, fan_in): parent per slice (nullopt: root), slot in its parent, children per slice.
struct CombineTree {
    std::vector<std::optional<uint32_t>> parent;
    std::vector<uint32_t> slot;
    std::vector<std::vector<uint32_t>> children;
};
const CombineTree& combine_tree(uint32_t num_k_slices, uint32_t fan_in);

// Stream-K: runs (unit_start, num_units) per rank; a run's segments (block, k0, k1); per block its pieces
// (k0, k1, rank, ...) in K order as stream_k_pieces returns them (k0, k1, rank, segment index).
std::vector<std::pair<uint32_t, uint32_t>> stream_k_runs(uint32_t num_units, uint32_t num_grid_cores);
std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> stream_k_segments(
    uint32_t unit_start, uint32_t num_units, uint32_t kt);
std::map<uint32_t, std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>>> stream_k_pieces(
    const std::vector<std::pair<uint32_t, uint32_t>>& runs, uint32_t kt);

}  // namespace ttnn::operations::aten_mm::planner
