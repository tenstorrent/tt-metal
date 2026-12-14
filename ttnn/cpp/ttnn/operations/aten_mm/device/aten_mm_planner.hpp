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
constexpr uint32_t A_MCAST_SLICES_MAX = 4;
constexpr uint32_t A_READ_AHEAD_SLICES_2D = 2;
constexpr uint32_t OUT_STREAM_DEPTH_SLICES = 3;
// The smallest K-streamed block that packs its output in its last K window (the factory's last_window_epilogue).
constexpr uint32_t LAST_WINDOW_EPILOGUE_MIN_TILES = 20;
constexpr uint32_t BIAS_DEPTH_BLOCKS = 2;
constexpr uint32_t CB_TOKEN_PAGE_BYTES = 64;  // cb_a_token / cb_a_landed page: a token carries no payload
constexpr uint32_t SPLAT_WORDS_TILE_BYTES = 8192;
constexpr uint32_t FP32_SPLAT_WORDS_A_CHUNK_DEPTH = 3;
constexpr uint32_t NUM_PROGRAM_SEMAPHORES = 16;
constexpr uint32_t A_RING_1D_DEPTH = 4;                           // 1D A ring slots
constexpr uint32_t A_RING_1D_MIN_GROUP = 4;                       // cores sharing a block-row's A
constexpr uint32_t A_RING_1D_MULTI_INJECTOR_BYTES = 1280 * 1024;  // larger A panels: one injector per ring slot
// The 1D A ring's windows: A_RING_1D_DEPTH A slots and A_RING_1D_B_SLOTS B slots (the pipelined stream's 3 windows in
// flight + 1) within A_RING_1D_L1_BYTES, and at most A_RING_1D_WINDOW_READS reads per window (one transaction id each,
// whose counter holds at most 255).
constexpr uint32_t A_RING_1D_B_SLOTS = 4;
constexpr uint32_t A_RING_1D_L1_BYTES = 640 * 1024;
constexpr uint32_t A_RING_1D_WINDOW_READS = 200;
constexpr uint32_t A_RING_1D_LONG_K_TILES = 256;       // K tiles above which the ring's windows may be wider
constexpr uint32_t A_RING_1D_LONG_K_CHUNK_TILES = 16;  // their K window cap
// The ring's narrowest useful K window: tall blocks whose A slots leave L1 for fewer K tiles take the other maps
// (17408x5120 at 1024 rows: a 2-tile ring 1642 us, the 2D map 591).
constexpr uint32_t A_RING_1D_MIN_K_CHUNK_TILES = 4;
// B NoC balance: one in B_NOC1_PERIOD B tiles on NoC1 (bfloat16 / float32 B); a block-float B's smaller pages are
// bound by the request rate per NoC, so its reads split evenly (measured, bfloat4_b decode 340 -> 398 GB/s).
constexpr uint32_t B_NOC1_PERIOD_BLOCK_FLOAT = 2;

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
    bool has_residual = false;  // the epilogue adds a residual (the K-streamed B ring stays on the reader)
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

    bool operator<(const PlanInputs& o) const;  // memo key order (field-wise)

    // MatmulGeometry's derived extents.
    uint32_t batch_groups() const { return fold_batch ? 1 : batch; }
    uint32_t group_m_tiles() const { return fold_batch ? batch * m_tiles_per_image : m_tiles_per_image; }
    uint32_t a_batch_stride_tiles() const { return group_m_tiles() * tensor_k_tiles; }
    uint32_t b_batch_stride_tiles() const { return fold_batch ? 0 : tensor_k_tiles * tensor_n_tiles; }
    uint32_t c_batch_stride_tiles() const { return group_m_tiles() * tensor_n_tiles; }
};

// One A / B multicast channel set, as the Python builds its ttnn.Mcast list (one channel per slice / ring slot).
// A_MCAST_MULTI_INJECTOR / A_MCAST_2D_MULTI_INJECTOR are off: every channel of a set has the same sender.
struct McastPlan {
    uint32_t count = 0;          // channels (0: absent)
    bool noc1 = false;           // NOC_1 (else NOC_0)
    bool handshake = false;      // ring slots: readiness handshake
    uint32_t group_size = 0;     // receivers per group
    bool row_major = true;       // McastCoreOrder
    bool staggered = false;      // McastSenderPlacement::Staggered (2D diagonal) else Uniform
    uint32_t first_sender = 0;   // sender_index of every channel
    uint32_t sender_stride = 0;  // channel s's fixed sender: first_sender + s * sender_stride (one injector per slot)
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
    // K-streamed map: each core runs a rectangle of m_subblocks x n_subblocks blocks (m-blocks [y * m_subblocks, ..),
    // n-blocks [x * n_subblocks, ..) of its block-row y / block-column x, in block-row order); the used grid is core_rows
    // x core_cols block-rows / block-columns, and a ragged edge's trailing blocks are empty (nothing read or stored).
    uint32_t m_subblocks = 1;
    // K-streamed map: its B ring runs on the writer (NoC1: reads, multicast, receives) next to the reader's A ring
    // (block-float B: its small pages read well on NoC1; bfloat16 B keeps the reader's NoC0, whose DRAM reads are
    // faster).
    bool kstream_b_on_writer = false;
    uint32_t core_cols = 0;  // ceil(num_blocks_n / n_subblocks)
    uint32_t core_rows = 0;  // ceil(num_blocks_m / m_subblocks)
    // K windows (the largest K slice)
    uint32_t k_chunk_tiles = 0, num_k_chunks = 0, last_k_chunk_tiles = 0;
    // A / B delivery
    uint32_t num_a_slices = 0, num_b_slices = 0, num_a_read_slices = 0, a_read_split = 0;
    uint32_t a_slice_unit_rows = 0;
    bool a_mcast_candidate = false;  // a_mcast_applies (the factory still checks the block-row order of its cores)
    McastPlan a_mcast, b_mcast, a_stream_mcast;
    // 1D A ring (bfloat16 engine, one unit per core, the A K-panel too large to be resident): the block-row's A travels
    // in K windows through a ring of a_stream_mcast.count slots, slot s injected by its own member of the block-row
    // (the reader's stream_a_ring_1d); the factory still checks the block-row order of its cores. a_stream_depth stays
    // 0 (the 2D maps' ring).
    bool a_ring_1d = false;
    // Bank-strided B columns (with the 1D A ring; 0: contiguous): n-block j owns columns r + S * (q0 + c), c < bn, of
    // the residue r = j % S, q0 = (j / S) * bn, S = the DRAM bank count (nt % S == 0). A DRAM-interleaved B's pages
    // round-robin over the S banks, so those columns' tiles of one K row are consecutive pages of one bank: one read of
    // up to bn tiles per K row instead of one per tile (the reader's load_b_window_strided).
    uint32_t b_stride_banks = 0;
    bool a_read_after_b = false;
    uint32_t out_subblock_h = 1, out_subblock_w = 1;
    bool splat_words = false;
    bool transpose_a_in_l1 = false;
    // CB pages (tiles of each CB's own page size)
    uint32_t a_chunk_tiles = 0, b_chunk_tiles = 0, out_block_tiles = 0, partial_tiles = 0, bias_depth = 0;
};

// Memoized on the inputs: create_descriptor, validation and the hit path take the plan by const&.
const Plan& solve_plan(const PlanInputs& in);

// Trimmed A (decode): when every image's M fits one tile row (bfloat16, A not stored transposed), each A tile holds
// only rows [0, M % 32) and the reader's own 1D A reads fetch just those (the rest of its slots stays zero); returns
// that row count, else 0 (whole tiles). a_trim_tile_bytes: the bytes one trimmed tile read moves.
uint32_t a_trim_rows(const PlanInputs& in);
uint32_t a_trim_tile_bytes(uint32_t tile_a, uint32_t rows);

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
uint32_t mcast_2d_a_sender(uint32_t m_block, uint32_t num_blocks_n);  // a block-row's A injector (diagonal)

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
