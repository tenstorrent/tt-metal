// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The planner of aten_scatter (the Python aten_scatter_program_descriptor.py's knobs and solves): which variant a
// call runs, its core rectangle and work split, its block extents and every circular-buffer size. Pure integer
// arithmetic on the shapes, the dtype geometry and the worker grid: no device state that changes at run time, so the
// default cache key (attributes + tensor specs) already fixes the plan and only a miss calls it.

#pragma once

#include <array>
#include <cstdint>
#include <variant>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "aten_scatter_device_operation_types.hpp"
#include "kernels/aten_scatter_args.hpp"

namespace ttnn::operations::aten_scatter::planner {

// --- knobs: the Python module constants (no test sets them), each with its unit and reason ------------------------
// Knobs the Python carried at a single parked value are folded into the plan and the kernels: the rows reader takes
// half the writes in the single-block regime only (ROWS_SPLIT_WRITES = 1, ROWS_SPLIT_STREAMED = 0); writes are
// non-posted (ROWS_POSTED_WRITES = 0) and partial tiles are read as one span (ROWS_TIGHT_SPAN_MAX_ROWS,
// SCATTER_TIGHT_MAX_ROWS, SCATTER_INDEX_TIGHT_MAX_ROWS = 0: small DRAM reads are request-bound); a TRISC slice's
// index reads land in one group (SCATTER_TRISC_LAND_GROUPS = 1) read by the data-movement router of its parity,
// NCRISC first, on every row of the rectangle (SCATTER_ISSUER_FLIP_ROWS = 0).

// rows / outer with a src tensor: src tiles per core (the grid lamp)
constexpr uint32_t MIN_SRC_TILES_PER_CORE = 4;
// value_src on rows / outer: no reads, so a core's time is its write issue; the grid fills sooner. Measured on
// kv_evict_fill (32 region tiles, 32 random slots): 1 / 2 / 4 / 8 tiles per core = 5.8 / 7.6 / 11.1 / 19.6 us.
constexpr uint32_t MIN_VALUE_TILES_PER_CORE = 1;
// L1 cap in bytes on one source block (rows / outer: the block's src tiles; cols: its src and x piece slots)
constexpr uint32_t MAX_BLOCK_BYTES = 256 * 1024;
// index_copy rows write path (Refinement 6): a block's writes are split between both data-movement RISCs iff its
// estimated writes reach this (decided on device by both RISCs from the entries: an aligned band counts one write per
// tile, a contiguous range two per run, a scattered band two per row). The host launches the split-capable kernels
// only when a core's upper bound (two per valid row per tile) reaches it.
constexpr uint32_t ROWS_SPLIT_MIN_WRITES = 32;
// source CB depth in blocks when a core has more than one block step (the overlap lamp's knob)
constexpr uint32_t STREAMED_SRC_BLOCK_DEPTH = 2;
// cols: x rows per ownership unit (1, 2, 4, 8 or 16): the core split's granularity; a core's consecutive units inside
// one face-row half merge into one step. Measured on kt_cache_cols: 16 (64 cores, one step each) 8.8 us; 1 (110 cores,
// ~9 rows, half of them two steps at ~1.2 us fixed cost each) 10.9 us.
constexpr uint32_t COLS_UNIT_ROWS = 16;
// cols: the grid lamp, units per core (each unit already carries R rows x every entry of placement)
constexpr uint32_t MIN_COLS_UNITS_PER_CORE = 1;
// scatter_route (R2): every core of the rectangle is a sender (index tiles) and an owner (x tiles).
// grid lamp: index elements per sender core (RISC-V routing work per element)
constexpr uint32_t SCATTER_MIN_ELEMS_PER_CORE = 256;
// L1 cap in bytes on one owner's x image (tile_bytes per x tile): Q's cap
constexpr uint32_t SCATTER_OWNER_IMAGE_BYTES = 256 * 1024;
// L1 cap in bytes on one sender read block (index + src tile slots)
constexpr uint32_t SCATTER_SENDER_BLOCK_BYTES = 128 * 1024;
// owner receive buffer in bytes (pulled records per flush), split between the owner RISCs
constexpr uint32_t SCATTER_RECV_BYTES = 32 * 1024;
// sender read pipeline: index tiles per transaction-id group (routed as soon as it lands)
constexpr uint32_t SCATTER_READ_GROUP_TILES = 4;
// sender read pipeline: groups in flight (1..15; group >= block with 1 ahead = one batch)
constexpr uint32_t SCATTER_READ_GROUPS_AHEAD = 2;
// R8: TRISCs that join the sender's counting sort as extra routers (0..3; 0 = the two data-movement RISCs alone, as
// R3). scatter_route_router.cpp; scatter_route_route.hpp
constexpr uint32_t SCATTER_ROUTER_TRISCS = 3;
// R8: TRISC routers only when the fullest sender core routes >= this many index elements (below it the extra kernel's
// launch and the semaphore rounds outweigh the shared routing)
constexpr uint32_t SCATTER_TRISC_MIN_ELEMS_PER_CORE = 512;
// R8: TRISC routers that then apply part of each dense owner flush (<= the router TRISCs; 0 = the owner RISCs apply
// alone, as R3). scatter_route_apply.hpp
constexpr uint32_t SCATTER_APPLY_TRISCS = 3;
// R8: an owner RISC's weight in its flush's split (each TRISC helper weighs 1): the owner RISCs also issue the pulls,
// the image reads and the write-back
constexpr uint32_t SCATTER_APPLY_DM_PARTS = 2;
// dense owner regime (read every x tile up front) iff index elements >= this times x's tiles; else touched-only (read
// and write back only the face rows records hit)
constexpr uint32_t SCATTER_DENSE_MIN_ELEMS_PER_X_TILE = 1;
// reduce (R4) grid lamp: owners own units of 2^k elements, k the largest (<= 10, a whole tile) with x's units >= this
// x cores, down to 2 face rows (k = 5): a small x still spreads over the grid
constexpr uint32_t SCATTER_REDUCE_UNITS_PER_CORE = 4;
// Fixed regions (kernels/scatter_route_args.hpp, ct::fixed): one region of C record slots per owner on every sender,
// its count in a 16-B header, pulled in one read (no table). C covers an owner's records from one sender when every
// element spreads uniformly over the owners its entry can reach (Poisson), up to SCATTER_FIXED_TAIL expected spilled
// regions per launch; a region over C spills to a variable bucket (a second read). Off (the table) when C would exceed
// SCATTER_FIXED_MAX_RECORDS or the regions SCATTER_FIXED_MAX_BYTES: a scatter that concentrates each sender's records
// on a few owners (unsort_cols forced onto regions: C = 304, 84.1 vs 46.1 us, every owner pulling mostly empty
// regions).
// expected spilled (sender, owner) regions per launch under a uniform spread
constexpr double SCATTER_FIXED_TAIL = 1e-3;
// C cap (records per region)
constexpr uint32_t SCATTER_FIXED_MAX_RECORDS = 64;
// L1 cap in bytes on the regions of a sender core
constexpr uint32_t SCATTER_FIXED_MAX_BYTES = 192 * 1024;
// touched-only owners: the spill chunk in bytes before the regions in the receive part
constexpr uint32_t SCATTER_SPILL_BYTES = 2 * 1024;
// index_copy reductions (R4, index_reduce.cpp): a unit is R rows of one x face (R = 16, 8, 4, 2 or 1).
// grid lamp: the largest R whose units number >= this x the grid's RISCs (else R = 1); more units per RISC even out a
// data-dependent load at the price of more, smaller transfers
constexpr uint32_t REDUCE_UNITS_PER_RISC = 4;
// core split: units per core (one per data-movement RISC)
constexpr uint32_t REDUCE_MIN_UNITS_PER_CORE = 2;
// entries loaded and counting-sorted at once (multiple of 32); beyond it the index is processed in entry blocks per
// unit block
constexpr uint32_t REDUCE_ENTRY_BLOCK_ENTRIES = 8192;
// per RISC: L1 in bytes for the resident units (face copy + float32 accumulator + counts)
constexpr uint32_t REDUCE_UNIT_BLOCK_BYTES = 96 * 1024;
// src pieces per staging buffer
constexpr uint32_t REDUCE_STAGE_PIECES = 32;
// Perf 1: staging buffers per data-movement RISC (2..8; one NoC read transaction id each): the TRISC helpers may lag
// this many - 1 chunks behind the reads (measured: 2 -> 4 buffers -7% on moe_combine, 8 flat)
constexpr uint32_t REDUCE_STAGE_BUFS = 4;
// bucket count cap; past it a bucket holds 2^key_shift bands (filtered per unit)
constexpr uint32_t REDUCE_MAX_KEYS = 4096;
// Perf 1 (trisc_combine): the owner sequence of each data-movement RISC's (unit, lane) tasks — task q = unit * lanes +
// lane is combined by (0 the data-movement RISC, 1 + h TRISC helper h) = digit q % len. The DM RISC also sorts, issues
// the reads and writes back, so it owns 2 of 9 lanes; BRISC's sequence mirrors the TRISCs so their load evens out.
// REDUCE_OWNER_SEQ ("012301230", "032103210"): role 0 (NCRISC) and role 1 (BRISC); the helpers take role 0's.
constexpr uint32_t REDUCE_OWNER_SEQ_LEN = 9;
constexpr std::array<uint32_t, 2> REDUCE_OWNER_SEQ_WORD = {
    // 2 bits per task, task 0 lowest
    (0u << 0) | (1u << 2) | (2u << 4) | (3u << 6) | (0u << 8) | (1u << 10) | (2u << 12) | (3u << 14) | (0u << 16),
    (0u << 0) | (3u << 2) | (2u << 4) | (1u << 6) | (0u << 8) | (3u << 10) | (2u << 12) | (1u << 14) | (0u << 16)};

// --- which kernel set a call runs -----------------------------------------------------------------------------------
enum class Variant : uint32_t { ROWS, OUTER, COLS, INDEX_REDUCE, SCATTER };
// The dim kind a reduce / scatter kernel takes (kernels' DimKind: ROWS 0, COLS 1, OUTER 2). A 1-D x is cols.
enum class DimKind : uint32_t { ROWS = 0, COLS = 1, OUTER = 2 };

// The Python create_program_descriptor's dispatch: scatter; else a reduce; else by d (rank - 1 cols, rank - 2 rows,
// else outer).
Variant variant_of(const AtenScatterParams& attrs, uint32_t rank);

// x's and the index's tile geometry (Python _dtype_geometry: tile_bytes = buffer_page_size).
struct DtypeGeometry {
    uint32_t tile_bytes;
    uint32_t face_bytes;
    uint32_t face_row_bytes;
    uint32_t index_tile_bytes;
    uint32_t index_face_bytes;
    uint32_t index_face_row_bytes;
    uint32_t index_slot_bytes;  // 2 * index_face_row_bytes: one band's 32 entries
};

struct PlanInputs {
    Variant variant;
    AtenScatterReduce reduce;
    bool src_is_value;
    uint32_t dim;                       // canonical
    std::vector<uint32_t> x_shape;      // logical
    std::vector<uint32_t> index_shape;  // logical
    std::vector<uint32_t> src_shape;    // logical; a number src: empty
    DtypeGeometry geo;
    CoreCoord grid;  // device->compute_with_storage_grid_size()
};

// One row-major w x h rectangle from (0, 0); core i = (i % w, i / w) owns units [begin, begin + count) with
// Python _split semantics (q + (i < r) units from i * q + min(i, r)).
struct GridSplit {
    uint32_t w;
    uint32_t h;
    uint32_t total_units;
    uint32_t max_units_per_core;  // ceil(total / (w * h))
    uint32_t num_cores() const { return w * h; }
};
struct CoreUnits {
    uint32_t begin;
    uint32_t count;
};
CoreUnits core_units(const GridSplit& split, uint32_t core_index);

// index_copy rows / outer: the src-tile split (Python _src_tile_program).
struct SrcTilePlan {
    GridSplit split;
    uint32_t block_src_tiles;
    uint32_t src_block_depth;
    uint32_t index_pages;
    uint32_t src_cb_bytes;
    bool split_writes;
    bool partial;
    bool whole_tiles;  // outer
    // reader common args
    uint32_t src_rows;
    uint32_t src_tile_rows;
    uint32_t src_tile_cols;
    uint32_t src_cols_valid;
    // rows writer common args
    uint32_t n;
    uint32_t H;
    uint32_t Ht_x;
    uint32_t Ht_s;
    uint32_t Wt;
    uint32_t Wv;
    // outer writer common args (also n, Wt, Wv above)
    uint32_t D;
    uint32_t slice_tiles;
    uint32_t Ht;
    uint32_t Hv;
};

// index_copy cols (Python _cols_descriptor).
struct ColsPlan {
    GridSplit split;
    uint32_t slot_bytes;
    uint32_t W;
    uint32_t H;
    uint32_t Ht;
    uint32_t Wt_x;
    uint32_t Nt;
    uint32_t n;
    uint32_t unit_rows;
    uint32_t units_per_matrix;
    uint32_t row_units;
    uint32_t group_cols;
    uint32_t block_src_cols;
    uint32_t x_slots;
    uint32_t plan_bytes;
    uint32_t src_cb_bytes;
};

// index_copy with a reduce (Python _index_reduce_descriptor).
struct IndexReducePlan {
    GridSplit split;
    DimKind kind;
    uint32_t rlog;
    uint32_t n;
    uint32_t D;
    uint32_t H;
    uint32_t Ht;
    uint32_t Wt;
    uint32_t inner;
    uint32_t src_Ht;
    uint32_t src_Wt;
    uint32_t key_shift;
    uint32_t num_keys;
    uint32_t entry_block;  // E
    uint32_t unit_block;   // U
    uint32_t stage_pieces;
    uint32_t stage_bufs;
    uint32_t Wv;
    bool partial_cols;
    bool index_mcast;  // n <= E: core 0's reader multicasts the index
    // one RISC's region of each scratch CB, by CB id (kernels/aten_scatter_args.hpp::cb::IR_*); the CB is twice it
    std::array<uint32_t, ::aten_scatter::cb::IR_SYNC + 1> region_bytes;
};

// scatter (Python _scatter_descriptor).
constexpr uint32_t SC_MAX_LEAD = ::scatter_route::MAX_LEAD;
struct ScatterPlan {
    uint32_t w;
    uint32_t h;
    uint32_t num_cores;
    uint32_t index_tiles;  // the senders' split: core_units over (index_tiles, num_cores)
    DimKind kind;
    uint32_t unit_log2;
    uint32_t H_i, Ht_i, Wt_i, Ht_s, Wt_s, H_x, Ht_x, Wt_x, D, dstride_tiles, Wv_i;
    uint32_t x_units;
    uint32_t owner_tiles;
    uint32_t owner_magic;
    uint32_t num_owners;
    uint32_t rounds;
    uint32_t num_senders;
    uint32_t block_tiles;
    uint32_t idx_slot_bytes;
    uint32_t src_slot_bytes;
    uint32_t recv_records;
    uint32_t n_lead;
    std::array<uint32_t, 3 * SC_MAX_LEAD> lead;  // {extent, x stride, src stride} per walk dim, zero-padded
    uint32_t slice_unit_rows;
    uint32_t read_groups_ahead;
    uint32_t region_records;  // 0 unless fixed
    uint32_t recv_regions;
    uint32_t spill_records;
    uint32_t routers;
    uint32_t triscs;  // 0: no router (compute) kernel
    uint32_t appliers;
    bool dense;
    bool compact;
    bool fixed;
    bool partial_cols;
    // CB sizes by CB id (kernels/aten_scatter_args.hpp::cb::SC_*, ids 0..11), scratch-rounded as the Python
    std::array<uint32_t, ::aten_scatter::cb::SC_BITMAP + 1> cb_bytes;
};

using Plan = std::variant<SrcTilePlan, ColsPlan, IndexReducePlan, ScatterPlan>;

// Every Python assert becomes a TT_FATAL here.
Plan plan_aten_scatter(const PlanInputs& inputs);

// A number src's bits in x's dtype, as torch converts it (bfloat16: double -> float -> bfloat16 round to nearest
// even, low 16 bits; float32: double -> float; int32: truncation toward zero; a bool is 0 / 1).
uint32_t value_bits_of(tt::tt_metal::DataType dtype, const AtenScatterSource& value);

}  // namespace ttnn::operations::aten_scatter::planner
