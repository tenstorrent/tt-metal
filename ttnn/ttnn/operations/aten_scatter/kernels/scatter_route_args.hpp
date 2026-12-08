// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant scatter (regime scatter_route): the argument layout, the record format and the geometry both
// kernels share. Single source of truth on the device side; the host list that fills the common args is
// aten_scatter_program_descriptor.py::SCATTER_ARGS (same order) — keep the two in step.
//
// x[i_0, ..., clamp(index[i]), ..., i_{r-1}] = src[i] for every element i of the index (x's coordinates are i's with
// the one at dim d replaced). Every core of the rectangle is both
//   - a sender: a contiguous range of the index's tiles (index page order) and the matching elements of src's
//     index-shaped corner (src addressed with its own geometry). It turns every element into a record (its element
//     offset in its owner's image and its value bits; RecordFormat) and groups them per owner (a counting sort: a
//     count pass, then a place pass) into buckets in its own L1, with a table {bucket address, count} per owner;
//   - an owner: virtual owners vo = round * num_cores + core_index, each a contiguous range of `owner_tiles` x tiles
//     (x page order), held as an L1 image (tile_bytes per tile, natural offsets). After one global barrier (every
//     sender's buckets are built) it pulls its table entry from every sender, then the buckets (chunked through a
//     receive buffer), applies the records to the image with RISC-V stores, and writes back what it read.
// The pull model needs one barrier only: buckets are never rewritten after it, so no "consumed" round exists.
//
// Fixed regions (CT ct::fixed, perf experiment sc_fixed_buckets; the host picks them when a scatter spreads every
// sender's records over the owners): cb_buckets starts with one fixed-capacity region per owner, at the same address on
// every core: a 16-B header, then room for `region_records` records. The sender's place pass writes an owner's records
// into its region when they fit (header {count}); an owner over capacity spills them to a variable bucket after the
// regions (header {SPILL_BIT | count, bucket address}). An owner pulls region vo from each sender in one read (header
// and records together: no table round trip), then any spilled bucket as before. There is no table.

#pragma once

#include <cstdint>

// Per-phase device zones, compiled out unless the host sets the SCATTER_ZONES define (env ATEN_SCATTER_ZONES=1,
// aten_scatter_program_descriptor.py). Phase-level only: the per-RISC marker budget is ~125 zone executions.
#if defined(SCATTER_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define SCATTER_ZONE(name) DeviceZoneScopedN(name)
#else
#define SCATTER_ZONE(name)
#endif

namespace scatter_route {

constexpr uint32_t MAX_LEAD = 6;              // leading dims (all but the last two), after the host collapses them
constexpr uint32_t ELEM_OFFSET_BITS = 20;     // element offset in an owner image < 2^20: owner_tiles <= 1024
constexpr uint32_t COMPACT_OFFSET_BITS = 16;  // compact record: element offset < 2^16 (owner_tiles <= 64), 16-bit value
constexpr uint32_t TILE_ELEMS_LOG2 = 10;      // 1024 elements per tile; an element's global id is page << 10 | in-tile
// position. Owners own units of 2^owner_unit_log2 consecutive ids (CT; 10 = whole tiles, < 10 under a reduce on a
// small x: face-row groups); element offset in an owner = id - first id of the owner
constexpr uint32_t FACE_ROW_ELEMS_LOG2 = 4;   // 16 elements per face row
constexpr uint32_t TABLE_ENTRY_WORDS = 4;     // {bucket L1 address, record count, -, -}: the 16-B L1-to-L1 read granule
constexpr uint32_t TABLE_ENTRY_BYTES = 4 * TABLE_ENTRY_WORDS;
constexpr uint32_t L1_GRANULE_BYTES = 16;  // L1-to-L1 NoC reads: 16-B aligned source and destination
// Fixed regions: a region's header is one table entry's 16 B, word 0 its record count, or SPILL_BIT | count with word 1
// the address of the spilled bucket. Region stride: REGION_HDR_BYTES + region_records record slots (whole granules).
constexpr uint32_t REGION_HDR_BYTES = TABLE_ENTRY_BYTES;
constexpr uint32_t SPILL_BIT = 1u << 31;

// The record format (CT `compact`):
//   compact (2-byte elements, owner image <= 2^16 elements): one word, element offset << 16 | value bits;
//   wide: two words, {element offset, value bits}.
// A bucket starts on a 16-B granule (its record count is padded to whole granules), so owners pull whole granules.
template <bool compact>
struct RecordFormat {
    static constexpr uint32_t words = compact ? 1 : 2;
    static constexpr uint32_t bytes = 4 * words;
    static constexpr uint32_t granule = L1_GRANULE_BYTES / bytes;  // records per 16-B granule
    static uint32_t round_up(uint32_t n) { return (n + granule - 1) & ~(granule - 1); }
    static uint32_t round_down(uint32_t n) { return n & ~(granule - 1); }
    static inline __attribute__((always_inline)) void put(
        tt_l1_ptr uint32_t* __restrict__ b, uint32_t at, uint32_t offset, uint32_t value) {
        if constexpr (compact) {
            b[at] = (offset << COMPACT_OFFSET_BITS) | value;
        } else {
            b[2 * at] = offset;
            b[2 * at + 1] = value;
        }
    }
    static inline __attribute__((always_inline)) uint32_t offset(const tt_l1_ptr uint32_t* __restrict__ r, uint32_t i) {
        if constexpr (compact) {
            return r[i] >> COMPACT_OFFSET_BITS;
        } else {
            return r[2 * i];
        }
    }
};

enum DimKind : uint32_t { ROWS = 0, COLS = 1, OUTER = 2 };

namespace common_arg {
constexpr uint32_t index_addr = 0;                 // index buffer (int32, TILE)
constexpr uint32_t src_addr = 1;                   // src buffer (x.dtype, TILE); 0 for a number src
constexpr uint32_t x_addr = 2;                     // x buffer, written in place
constexpr uint32_t value_bits = 3;                 // value_src: the number's bits in x's dtype
constexpr uint32_t H_i = 4;                        // index rows (index.shape[-2]; 1 for a 1-D index)
constexpr uint32_t Ht_i = 5;                       // ceil(H_i / 32)
constexpr uint32_t Wt_i = 6;                       // index tile columns (ceil(index.shape[-1] / 32))
constexpr uint32_t Ht_s = 7;                       // src tile rows per matrix
constexpr uint32_t Wt_s = 8;                       // src tile columns
constexpr uint32_t H_x = 9;                        // x rows per matrix
constexpr uint32_t Ht_x = 10;                      // ceil(H_x / 32)
constexpr uint32_t Wt_x = 11;                      // x tile columns
constexpr uint32_t D = 12;                         // x.size(d): entries are clamped to [0, D - 1]
constexpr uint32_t dstride_tiles = 13;             // outer: x tiles per unit step along d
constexpr uint32_t x_units = 14;                   // x owner units in total (x tiles << (10 - owner_unit_log2))
constexpr uint32_t owner_tiles = 15;               // Q: x tiles per virtual owner (>= 2)
constexpr uint32_t owner_magic = 16;               // ceil(2^32 / Q): floor(g / Q) = mulhu(g, magic) for g < 2^20
constexpr uint32_t num_owners = 17;                // M: virtual owners = ceil(x_units / Q)
constexpr uint32_t rounds = 18;                    // R = ceil(M / num_cores)
constexpr uint32_t num_cores = 19;                 // N: cores of the rectangle (row-major)
constexpr uint32_t num_senders = 20;               // S: cores with index tiles (the first S)
constexpr uint32_t block_tiles = 21;               // sender block extent: index tiles per read block
constexpr uint32_t idx_slot_bytes = 22;            // L1 bytes per index tile slot (multiple of 64)
constexpr uint32_t src_slot_bytes = 23;            // L1 bytes per src tile slot (multiple of 64)
constexpr uint32_t recv_records = 24;  // receive buffer capacity per owner RISC in records (whole 16-B granules)
constexpr uint32_t rect_w = 25;        // rectangle width: core i is (i % rect_w, i / rect_w)
constexpr uint32_t n_lead = 26;        // leading dims of the walk (<= MAX_LEAD), innermost last
constexpr uint32_t Wv_i = 27;          // valid columns of the index's last tile column (1..32; < 32: partial_tiles)
constexpr uint32_t lead = 28;          // MAX_LEAD x {index extent, x stride, src stride} (in matrices)
constexpr uint32_t tight_rows = lead + 3 * MAX_LEAD;  // tiles with <= this many valid rows move as exact face rows
constexpr uint32_t read_group_tiles = tight_rows + 1;   // sender read pipeline: index tiles per transaction-id group
constexpr uint32_t read_groups_ahead = tight_rows + 2;  // groups in flight (the trid ring, 1..15)
constexpr uint32_t slice_unit_rows = tight_rows + 3;  // router slices (R8, scatter_route_route.hpp::slice_of): 0 whole
                                                      // tiles; else tile rows, this many per tile (fewer tiles than
                                                      // routers on a core: every router still routes)
constexpr uint32_t index_tight_rows = tight_rows + 4;  // R8: tight_rows of the sender's index reads alone (its tile is
                                                       // int32: a span moves 8x the useful bytes of a 1-row tile)
constexpr uint32_t trisc_land_groups =
    tight_rows + 5;                           // R8: a TRISC slice's index reads land in this many groups (each
                                              // its own transaction id; the TRISC counts group by group)
// fixed regions (ct::fixed; 0 otherwise)
constexpr uint32_t region_records = tight_rows + 6;  // a region's record capacity (whole 16-B granules)
constexpr uint32_t recv_regions = tight_rows + 7;    // regions pulled per flush into an owner RISC's receive part
constexpr uint32_t spill_records = tight_rows + 8;   // touched-only: the spill chunk, before the regions in the part
constexpr uint32_t core_xy = tight_rows + 9;         // rect_w NoC x coords, then the rectangle's NoC y coords
}  // namespace common_arg

namespace core_arg {
constexpr uint32_t core_index = 0;  // row-major index of this core in the rectangle
constexpr uint32_t s_begin = 1;     // first index tile of this sender
constexpr uint32_t s_count = 2;     // index tiles of this sender (0: no records)
constexpr uint32_t issuer_flip = 3;  // R8: 1 swaps which data-movement router reads which TRISC slices (issuer_of)
}  // namespace core_arg

// floor(g / Q) for g < 2^20, Q < 2^10 (op_design.md: exact since g * (magic * Q - 2^32) < 2^32).
inline uint32_t owner_of(uint32_t g, uint32_t magic) {
    return static_cast<uint32_t>((static_cast<uint64_t>(g) * magic) >> 32);
}

// The valid-row span of a tile with v valid rows, from tile offset 0 (rows past v inside faces 0 / 2 ride along).
template <uint32_t face_bytes, uint32_t face_row_bytes>
inline uint32_t span_bytes(uint32_t v) {
    constexpr uint32_t face_rows = face_bytes / face_row_bytes;
    if (v >= 2 * face_rows) {
        return 4 * face_bytes;
    }
    return v <= face_rows ? face_bytes + v * face_row_bytes : 3 * face_bytes + (v - face_rows) * face_row_bytes;
}

// The transfers that move the valid rows (< v) of a tile, each as xfer(offset, bytes) at the same offset in the tile
// and in its L1 slot (natural offsets: L1 = DRAM mod 64). A tile with v <= tight_rows moves exactly its rows' face-row
// runs (2 transfers, 3 past 16 rows); otherwise one span from offset 0 (span_bytes: fewer requests, padding bytes ride
// along). 16 rows (faces 0 and 1 whole) are one exact span whatever tight_rows says.
template <uint32_t face_bytes, uint32_t face_row_bytes, typename Xfer>
inline void for_each_rows_transfer(uint32_t v, uint32_t tight_rows, Xfer&& xfer) {
    constexpr uint32_t face_rows = face_bytes / face_row_bytes;
    if (v > tight_rows || v >= 2 * face_rows || v == face_rows) {
        xfer(0u, span_bytes<face_bytes, face_row_bytes>(v));
    } else if (v <= face_rows) {
        xfer(0u, v * face_row_bytes);
        xfer(face_bytes, v * face_row_bytes);
    } else {
        xfer(0u, 2 * face_bytes);
        xfer(2 * face_bytes, (v - face_rows) * face_row_bytes);
        xfer(3 * face_bytes, (v - face_rows) * face_row_bytes);
    }
}

// The transfers that move rows [r0, r1) (< v) of a tile: all of rows < v (for_each_rows_transfer) when the range
// covers them, else exact face-row runs (two per face-row half the range meets: faces 2h and 2h + 1).
template <uint32_t face_bytes, uint32_t face_row_bytes, typename Xfer>
inline void for_each_rows_range_transfer(uint32_t r0, uint32_t r1, uint32_t v, uint32_t tight_rows, Xfer&& xfer) {
    constexpr uint32_t face_rows = face_bytes / face_row_bytes;
    if (r0 == 0 && r1 >= v) {
        for_each_rows_transfer<face_bytes, face_row_bytes>(v, tight_rows, xfer);
        return;
    }
    const uint32_t r_end = r1 < v ? r1 : v;
    for (uint32_t hf = 0; hf < 2; ++hf) {
        const uint32_t lo = r0 > hf * face_rows ? r0 : hf * face_rows;
        const uint32_t hi = r_end < (hf + 1) * face_rows ? r_end : (hf + 1) * face_rows;
        if (lo < hi) {
            const uint32_t offset = (lo - hf * face_rows) * face_row_bytes;
            xfer(2 * hf * face_bytes + offset, (hi - lo) * face_row_bytes);
            xfer((2 * hf + 1) * face_bytes + offset, (hi - lo) * face_row_bytes);
        }
    }
}

// Valid rows of tile row `ht` of a matrix with `rows` rows.
inline uint32_t tile_valid_rows(uint32_t rows, uint32_t ht) {
    const uint32_t rest = rows - 32 * ht;
    return rest < 32 ? rest : 32;
}

// The odometer over the index's leading dims (row-major, innermost last): the current matrix's flat offsets in x's
// and src's leading dims. x's stride of an outer dim d is 0 here (its coordinate is the entry, added per element).
struct LeadWalk {
    uint32_t n;
    uint32_t ext[MAX_LEAD];
    uint32_t xs[MAX_LEAD];
    uint32_t ss[MAX_LEAD];
    uint32_t c[MAX_LEAD];
    uint32_t lb_x;
    uint32_t lb_s;

    void load() {
        n = get_common_arg_val<uint32_t>(common_arg::n_lead);
        for (uint32_t k = 0; k < n; ++k) {
            ext[k] = get_common_arg_val<uint32_t>(common_arg::lead + 3 * k);
            xs[k] = get_common_arg_val<uint32_t>(common_arg::lead + 3 * k + 1);
            ss[k] = get_common_arg_val<uint32_t>(common_arg::lead + 3 * k + 2);
        }
    }
    // Position at the index's flat matrix lb_i.
    void seek(uint32_t lb_i) {
        lb_x = 0;
        lb_s = 0;
        for (uint32_t k = n; k-- > 0;) {
            c[k] = lb_i % ext[k];
            lb_i /= ext[k];
            lb_x += c[k] * xs[k];
            lb_s += c[k] * ss[k];
        }
    }
    // The next matrix of the index.
    void step() {
        for (uint32_t k = n; k-- > 0;) {
            if (++c[k] < ext[k]) {
                lb_x += xs[k];
                lb_s += ss[k];
                return;
            }
            lb_x -= (ext[k] - 1) * xs[k];
            lb_s -= (ext[k] - 1) * ss[k];
            c[k] = 0;
        }
    }
};

// The index tile walk of a sender: tile page -> (matrix, tile row ht, tile column wt), and the matrix's offsets.
struct TileWalk {
    LeadWalk lead;
    uint32_t Ht_i;
    uint32_t Wt_i;
    uint32_t page;
    uint32_t ht;
    uint32_t wt;

    void seek(uint32_t first_page) {
        page = first_page;
        wt = first_page % Wt_i;
        const uint32_t row = first_page / Wt_i;
        ht = row % Ht_i;
        lead.seek(row / Ht_i);
    }
    void step() {
        ++page;
        if (++wt == Wt_i) {
            wt = 0;
            if (++ht == Ht_i) {
                ht = 0;
                lead.step();
            }
        }
    }
};

// Sender block partition of one sender half's tiles.
inline uint32_t num_blocks(uint32_t tiles, uint32_t block) { return (tiles + block - 1) / block; }
inline uint32_t block_extent(uint32_t tiles, uint32_t block, uint32_t i) {
    const uint32_t rest = tiles - i * block;
    return rest < block ? rest : block;
}

}  // namespace scatter_route
