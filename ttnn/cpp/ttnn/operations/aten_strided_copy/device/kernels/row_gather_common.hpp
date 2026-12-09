// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy, regime `row_gather`: the uniform-rows band plan and the row gather that both data-movement
// RISCs run on it (reader: NCRISC / NoC0, writer: BRISC / NoC1).
//
// A block's band plan (built by the reader from the row-0 pieces of its tiles, published to the writer through
// cb_gather_plan) lists bands: runs of consecutive block tiles whose row-r pieces are consecutive rows of one source
// tile, inside one face pair. Row r of band b reads source tile band_tile + r * row_tile_step, rows
// [row0, row0 + size). Each row's bands are staged in their own staging set (row r's set starts at r * set_stride
// inside cb_src_staging), each band at an address congruent to its in-tile source offset mod the DRAM read alignment
// (Blackhole: 64 B), so the DRAM read is legal; the pieces then move into their slot rows by local L1 -> L1 NoC reads,
// which only need the 16-B L1 rule.
//
// gather_rows() stages and moves the rows row_begin, row_begin + 2^row_shift, ... of the plan. The reader runs the even
// rows and the writer the odd ones when the plan is split, so the DRAM requests and the piece moves of a block go out
// on both NoCs at once (catalog `split_reader`). Each RISC pipelines its rows in chunks of `chunk_rows` rows: every
// chunk's DRAM reads are issued up front under its own transaction id (at most MAX_TRIDS in flight), and the piece
// moves of chunk k start once that id has drained, while later chunks are still on the wire.
//
// gather_rows_shared() is the cooperative variant (host knob GATHER_SHARE_STAGING): the cores of a share group hold
// consecutive tiles of one gather group, so every row's band of the group is the same source rows for all of them.
// The plan then covers the whole gather group (this core's slots are plan tiles [tile_lo, tile_hi)), the group's rows
// are split into n owner ranges, and core m stages rows [m * q, (m + 1) * q) of every group band ONCE, as whole bands
// (no per-core re-read of the band, no face gap per core), in its own cb_src_staging (owner-relative row sets). After
// a group handshake on one semaphore (every staging RISC bumps it on every group core), each RISC moves its own tiles'
// pieces of its rows from the owners' staging by remote L1 reads (same 32-B face-row pieces, the owner's NoC
// coordinates in the read state). share_done() after the moves have landed releases the owners' staging; the writer
// waits for every release before it exits, so no core's staging is reused while a peer still reads it. Every signal is
// a non-posted NoC atomic: each signalling RISC waits for their acks (share_signals_acked) before it returns.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "api/tile_constants.h"
#include "aten_strided_copy_args.hpp"

namespace row_gather {

constexpr uint32_t TILE_DIM = tt::constants::TILE_HEIGHT;
constexpr uint32_t FACE_DIM = tt::constants::FACE_HEIGHT;
constexpr uint32_t NUM_FACES = tt::constants::TILE_HW / tt::constants::FACE_HW;
constexpr uint32_t DRAM_ALIGN = NOC_DRAM_READ_ALIGNMENT_BYTES;
constexpr uint32_t MAX_TRIDS = NOC_MAX_TRANSACTION_ID;                       // ids 1..15 (0 = untagged)
constexpr uint32_t READS_PER_TRID = (NOC_MAX_TRANSACTION_ID_COUNT + 1) / 2;  // outstanding reads per id, with margin

// band flags
constexpr uint32_t BAND_COL_PARTIAL = 1;  // the band's tiles are column-partial: move valid bytes only, never direct
constexpr uint32_t BAND_MERGED = 2;       // both face columns staged by one DRAM read (right half at +face_bytes)

template <uint32_t tile_bytes>
struct Geometry {
    static constexpr uint32_t face_bytes = tile_bytes / NUM_FACES;
    static constexpr uint32_t face_row_bytes = face_bytes / FACE_DIM;
    static constexpr uint32_t elem_bytes = face_row_bytes / FACE_DIM;
    static constexpr uint32_t face_pair_bytes = 2 * face_bytes;  // one 16-row band of a tile: faces (0, 1) or (2, 3)
    static_assert(face_pair_bytes % DRAM_ALIGN == 0, "face pairs must keep the DRAM alignment class");

    // in-tile byte offset of face column 0 of tile row `r`
    static FORCE_INLINE uint32_t row_offset(uint32_t r) {
        return (r / FACE_DIM) * face_pair_bytes + (r % FACE_DIM) * face_row_bytes;
    }
};

// One block's band plan: written by the reader into a cb_gather_plan page, read by the writer after cb_wait_front.
template <uint32_t block_tiles>
struct GatherPlan {
    uint32_t block_base;               // L1 address of the block's first cb_tile_block slot
    uint32_t num_bands;                // 0: nothing for the writer to do (general path, or no bands)
    uint32_t max_rows;                 // rows to move: the block's largest valid row count
    uint32_t staged_rows;              // row sets staged (1 when every row repeats row 0)
    uint32_t set_stride;               // bytes between consecutive rows' staging sets (0 when rows repeat)
    uint32_t row_tile_step;            // source tiles between consecutive output rows of a band
    uint32_t split;                    // 1: the writer stages and moves the odd rows
    uint32_t tile_lo;                  // this core's slots: plan tiles [tile_lo, tile_hi) (shared staging: a sub-range
    uint32_t tile_hi;                  // of the gather group; block_base is then the address of plan tile 0's slot)
    uint32_t band_tile[block_tiles];   // source tile of the band's row-0 pieces
    uint32_t band_stage[block_tiles];  // offset of the band's face-column-0 rows inside a row set
    uint32_t band_right[block_tiles];  // offset of its face-column-1 rows inside a row set
    uint32_t band_info[block_tiles];   // row0 | first tile << 8 | size << 16 | valid rows << 24
    uint32_t band_flags[block_tiles];  // BAND_*
};

FORCE_INLINE uint32_t band_row0(uint32_t info) { return info & 0xFF; }
FORCE_INLINE uint32_t band_t0(uint32_t info) { return (info >> 8) & 0xFF; }
FORCE_INLINE uint32_t band_size(uint32_t info) { return (info >> 16) & 0xFF; }
FORCE_INLINE uint32_t band_rows(uint32_t info) { return info >> 24; }

// Stage and move rows row_begin, row_begin + (1 << row_shift), ... (< plan.max_rows) of a block. Ends with every one of
// this RISC's piece moves issued, not landed: the caller barriers. col_left_bytes / col_right_bytes: valid bytes of
// face column 0 / 1 in a column-partial tile's rows.
template <uint32_t tile_bytes, uint32_t block_tiles, uint32_t chunk_rows_knob, typename Accessor>
FORCE_INLINE void gather_rows(
    const GatherPlan<block_tiles>& plan,
    const Accessor& src_accessor,
    uint32_t stage_base,
    uint32_t row_begin,
    uint32_t row_shift,
    uint32_t col_left_bytes,
    uint32_t col_right_bytes) {
    using G = Geometry<tile_bytes>;
    static_assert((chunk_rows_knob & (chunk_rows_knob - 1)) == 0 && chunk_rows_knob != 0, "chunk rows: a power of two");
    const uint32_t row_step = 1u << row_shift;
    const uint32_t num_bands = plan.num_bands;
    const uint32_t max_rows = plan.max_rows;
    if (num_bands == 0 || row_begin >= max_rows) {
        return;
    }
    const uint32_t set_stride = plan.set_stride;
    const uint32_t row_tile_step = plan.row_tile_step;
    const uint32_t staged_rows = plan.staged_rows;
    const bool repeat_rows = staged_rows < max_rows;  // every row reads row 0's staged set

    // The plan lives in L1 (the reader's cb_gather_plan page): hoist each band's fields once per call.
    struct Band {
        uint32_t tile;        // source tile of the row-0 pieces
        uint32_t src_off;     // in-tile offset of the band's face-column-0 rows
        uint32_t stage;       // offset of face column 0 inside a row set
        uint32_t right;       // face column 1 minus face column 0, in staging
        uint32_t slot;        // L1 address of the band's first slot
        uint32_t n_bytes;     // size * face_row_bytes
        uint32_t size;        // tiles in the band
        uint32_t rows;        // valid rows
        uint32_t flags;       // BAND_*
        uint32_t direct_mod;  // slot rows in this DRAM alignment class get the piece straight from DRAM; NEVER = none
    };
    constexpr uint32_t NEVER = 0xFFFFFFFF;
    Band bands[block_tiles];
    bool any_col = false;
    for (uint32_t b = 0; b < num_bands; ++b) {
        const uint32_t info = plan.band_info[b];
        Band& d = bands[b];
        d.tile = plan.band_tile[b];
        d.src_off = G::row_offset(band_row0(info));
        d.stage = plan.band_stage[b];
        d.right = plan.band_right[b] - d.stage;
        d.slot = plan.block_base + band_t0(info) * tile_bytes;
        d.size = band_size(info);
        d.n_bytes = d.size * G::face_row_bytes;
        d.rows = band_rows(info);
        d.flags = plan.band_flags[b];
        // A lone piece whose in-tile source offset already sits in its slot row's DRAM alignment class is read
        // straight into the slot. Never for repeated rows (one staged set serves every row), nor for column-partial
        // tiles (the reader zeroes their padding columns while the other RISC may still be landing such a row).
        d.direct_mod =
            (!repeat_rows && d.size == 1 && (d.flags & BAND_COL_PARTIAL) == 0) ? (d.src_off & (DRAM_ALIGN - 1)) : NEVER;
        any_col |= (d.flags & BAND_COL_PARTIAL) != 0;
    }

    // ---- staging: this RISC's staged rows, in chunks under transaction ids ----
    const uint32_t my_staged = staged_rows > row_begin ? (staged_rows - row_begin + row_step - 1) >> row_shift : 0;
    // a chunk issues at most 2 reads per band per row and must stay within READS_PER_TRID (powers of two: no division)
    uint32_t chunk_shift = 0;
    while ((1u << (chunk_shift + 1)) <= chunk_rows_knob && (2u << (chunk_shift + 1)) * num_bands <= READS_PER_TRID) {
        ++chunk_shift;
    }
    const uint32_t chunk_rows = 1u << chunk_shift;
    const uint32_t num_chunks = (my_staged + chunk_rows - 1) >> chunk_shift;

    auto issue_chunk = [&](uint32_t c) {
        noc_async_read_set_trid(1 + c % MAX_TRIDS);
        const uint32_t k_end = (c + 1) * chunk_rows < my_staged ? (c + 1) * chunk_rows : my_staged;
        for (uint32_t k = c * chunk_rows; k < k_end; ++k) {
            const uint32_t r = row_begin + k * row_step;
            const uint32_t dst_off = G::row_offset(r);
            const uint32_t dst_mod = dst_off & (DRAM_ALIGN - 1);
            const uint32_t set_base = stage_base + r * set_stride;
            const uint32_t tile_shift = r * row_tile_step;
            for (uint32_t b = 0; b < num_bands; ++b) {
                const Band& d = bands[b];
                if (r >= d.rows) {
                    continue;
                }
                const uint64_t src_noc_addr = src_accessor.get_noc_addr(d.tile + tile_shift, d.src_off);
                if (d.direct_mod == dst_mod) {
                    const uint32_t dst = d.slot + dst_off;
                    noc_async_read<G::face_bytes>(src_noc_addr, dst, G::face_row_bytes);
                    noc_async_read<G::face_bytes>(src_noc_addr + G::face_bytes, dst + G::face_bytes, G::face_row_bytes);
                } else if (d.flags & BAND_MERGED) {  // both face columns and the rows between them: one request
                    noc_async_read<tile_bytes>(src_noc_addr, set_base + d.stage, G::face_bytes + d.n_bytes);
                } else {
                    noc_async_read<G::face_bytes>(src_noc_addr, set_base + d.stage, d.n_bytes);
                    noc_async_read<G::face_bytes>(
                        src_noc_addr + G::face_bytes, set_base + d.stage + d.right, d.n_bytes);
                }
            }
        }
        noc_async_read_set_trid(0);  // piece moves stay untagged
    };

    // ---- moves: the pieces of rows [r_first, r_end) step row_step, full-width tiles only ----
    Noc noc;
    auto move_rows = [&](uint32_t r_first, uint32_t r_end) {
        dataflow_kernel_lib::set_read_state<G::face_row_bytes>(noc, stage_base);  // DRAM issues clobber the state
        for (uint32_t r = r_first; r < r_end; r += row_step) {
            const uint32_t dst_off = G::row_offset(r);
            const uint32_t dst_mod = dst_off & (DRAM_ALIGN - 1);
            const uint32_t set_base = stage_base + r * set_stride;
            for (uint32_t b = 0; b < num_bands; ++b) {
                const Band& d = bands[b];
                if (r >= d.rows || (d.flags & BAND_COL_PARTIAL) || d.direct_mod == dst_mod) {
                    continue;
                }
                uint32_t src = set_base + d.stage;
                uint32_t dst = d.slot + dst_off;
                for (uint32_t i = d.size; i != 0; --i, src += G::face_row_bytes, dst += tile_bytes) {
                    dataflow_kernel_lib::read_with_state<G::face_row_bytes>(noc, dst, src);
                    dataflow_kernel_lib::read_with_state<G::face_row_bytes>(noc, dst + G::face_bytes, src + d.right);
                }
            }
        }
    };

    uint32_t issued = 0;
    {
        MaybeDeviceZoneScope("gr_stage_issue");  // the first MAX_TRIDS chunks' DRAM band reads issued
        for (; issued < num_chunks && issued < MAX_TRIDS; ++issued) {
            issue_chunk(issued);
        }
    }
    MaybeDeviceZoneScope("gr_chunks");  // per chunk: its barrier, the next chunk's issue, its moves; then col bands
    for (uint32_t c = 0; c < num_chunks; ++c) {
        noc_async_read_barrier_with_trid(1 + c % MAX_TRIDS);
        if (issued < num_chunks) {
            issue_chunk(issued++);
        }
        if (!repeat_rows) {
            const uint32_t k_end = (c + 1) * chunk_rows < my_staged ? (c + 1) * chunk_rows : my_staged;
            move_rows(row_begin + c * chunk_rows * row_step, row_begin + k_end * row_step);
        }
    }
    if (repeat_rows) {  // row 0's set has landed: it serves every row
        move_rows(row_begin, max_rows);
    }

    // ---- column-partial bands: valid bytes only (per-view sizes: raw stateful reads) ----
    if (any_col) {
        noc_async_read_set_state(get_noc_addr(stage_base));
        for (uint32_t r = row_begin; r < max_rows; r += row_step) {
            const uint32_t dst_off = G::row_offset(r);
            const uint32_t set_base = stage_base + r * set_stride;
            for (uint32_t b = 0; b < num_bands; ++b) {
                const Band& d = bands[b];
                if (r >= d.rows || (d.flags & BAND_COL_PARTIAL) == 0) {
                    continue;
                }
                uint32_t src = set_base + d.stage;
                uint32_t dst = d.slot + dst_off;
                for (uint32_t i = d.size; i != 0; --i, src += G::face_row_bytes, dst += tile_bytes) {
                    noc_async_read_with_state(src, dst, col_left_bytes);
                    if (col_right_bytes != 0) {
                        noc_async_read_with_state(src + d.right, dst + G::face_bytes, col_right_bytes);
                    }
                }
            }
        }
    }
}

// ---- shared staging (gather_rows_shared) ----

struct ShareGroup {
    uint32_t n;                        // cores of the share group
    uint32_t member;                   // this core's index in it
    uint32_t stagers;                  // RISCs per core that stage owner rows (and signal once staged)
    uint32_t movers;                   // RISCs per core that move pieces (and signal once their moves landed)
    uint32_t sem_addr;                 // the group semaphore (same L1 address on every core)
    const tt_l1_ptr uint32_t* coords;  // the n group cores' virtual NoC coordinates, x | y << 16
};

FORCE_INLINE uint32_t share_owner_rows(uint32_t max_rows, uint32_t n) { return (max_rows + n - 1) / n; }

// first row >= lo in the row class row_begin mod row_step (a power of two)
FORCE_INLINE uint32_t first_row_of_class(uint32_t lo, uint32_t row_begin, uint32_t row_step) {
    return lo + ((row_begin - lo) & (row_step - 1));
}

// bump the group semaphore on every core of the group (this one included)
FORCE_INLINE void share_signal(const ShareGroup& group) {
    for (uint32_t m = 0; m < group.n; ++m) {
        const uint32_t xy = group.coords[m];
        noc_semaphore_inc(
            get_noc_addr(xy & aten_strided_copy::NOC_X_MASK, xy >> aten_strided_copy::NOC_Y_SHIFT, group.sem_addr), 1);
    }
}

// after this RISC's moves have landed: the owners may release their staging
FORCE_INLINE void share_done(const ShareGroup& group) { share_signal(group); }

// the writer, last on every core: every release of the group has arrived (no peer still reads this core's staging);
// leave the semaphore at its initial value for the next launch
FORCE_INLINE void share_wait_released(const ShareGroup& group) {
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(group.sem_addr);
    noc_semaphore_wait_min(sem, group.n * (group.stagers + group.movers));
    *sem = 0;
}

// last NoC action of every RISC that signalled (share_signal / share_done): each increment is a non-posted atomic
// (Blackhole forces atomics non-posted), acked asynchronously by its target. The firmware checks after kernel_main
// that this RISC's NoC has no atomic outstanding (ncrisc_noc_nonposted_atomics_flushed; under --dev a failed check
// halts the core: a device hang), and the next kernel inherits the NoC counters, so wait for every ack before
// returning. Refinement 9: the reader returned right after share_done, before its peers' acks arrived.
FORCE_INLINE void share_signals_acked() { noc_async_atomic_barrier(); }

// When `stage` is set, stage this RISC's owned rows (stage_begin, stage_begin + 2^stage_shift, ... inside this core's
// owner range) of every group band and signal the group. Then wait until every staging RISC of the group has
// signalled, and move this core's pieces of the rows row_begin, row_begin + 2^row_shift, ... (< plan.max_rows) from
// their owners. Ends with the moves issued, not landed: the caller barriers, then calls share_done().
template <uint32_t tile_bytes, uint32_t plan_tiles, typename Accessor>
FORCE_INLINE void gather_rows_shared(
    const GatherPlan<plan_tiles>& plan,
    const Accessor& src_accessor,
    uint32_t stage_base,
    bool stage,
    uint32_t stage_begin,
    uint32_t stage_shift,
    uint32_t row_begin,
    uint32_t row_shift,
    uint32_t col_left_bytes,
    uint32_t col_right_bytes,
    const ShareGroup& group) {
    using G = Geometry<tile_bytes>;
    const uint32_t row_step = 1u << row_shift;
    const uint32_t num_bands = plan.num_bands;
    const uint32_t max_rows = plan.max_rows;
    const uint32_t set_stride = plan.set_stride;
    const uint32_t row_tile_step = plan.row_tile_step;
    const uint32_t q = share_owner_rows(max_rows, group.n);
    const uint32_t tile_lo = plan.tile_lo;
    const uint32_t tile_hi = plan.tile_hi;

    // The plan lives in L1 (the reader's cb_gather_plan page): hoist each band's fields once per call.
    struct Band {
        uint32_t tile;      // source tile of the row-0 pieces
        uint32_t src_off;   // in-tile offset of the band's face-column-0 rows
        uint32_t stage;     // offset of face column 0 inside a row set
        uint32_t right;     // face column 1 minus face column 0, in staging
        uint32_t n_bytes;   // whole band: size * face_row_bytes
        uint32_t rows;      // valid rows
        uint32_t flags;     // BAND_*
        uint32_t own_off;   // staging offset of this core's first piece in the band (from stage)
        uint32_t own_slot;  // L1 address of that piece's slot
        uint32_t own_n;     // this core's pieces in the band (0: none)
    };
    Band bands[plan_tiles];
    bool any_col = false;
    for (uint32_t b = 0; b < num_bands; ++b) {
        const uint32_t info = plan.band_info[b];
        Band& d = bands[b];
        d.tile = plan.band_tile[b];
        d.src_off = G::row_offset(band_row0(info));
        d.stage = plan.band_stage[b];
        d.right = plan.band_right[b] - d.stage;
        const uint32_t t0 = band_t0(info);
        const uint32_t t1 = t0 + band_size(info);
        d.n_bytes = band_size(info) * G::face_row_bytes;
        d.rows = band_rows(info);
        d.flags = plan.band_flags[b];
        const uint32_t lo = t0 > tile_lo ? t0 : tile_lo;
        const uint32_t hi = t1 < tile_hi ? t1 : tile_hi;
        d.own_n = hi > lo ? hi - lo : 0;
        d.own_off = (lo - t0) * G::face_row_bytes;
        d.own_slot = plan.block_base + lo * tile_bytes;
        any_col |= d.own_n != 0 && (d.flags & BAND_COL_PARTIAL) != 0;
    }

    // ---- staging: this RISC's rows of this core's owner range, every group band, one barrier ----
    const uint32_t own_lo = group.member * q;
    const uint32_t own_hi = own_lo + q < max_rows ? own_lo + q : max_rows;
    const uint32_t stage_step = 1u << stage_shift;
    {
        MaybeDeviceZoneScope("sh_stage_issue");  // this core's owner rows of every group band: DRAM reads issued
        for (uint32_t r = first_row_of_class(own_lo, stage_begin, stage_step); stage && r < own_hi; r += stage_step) {
            const uint32_t set_base = stage_base + (r - own_lo) * set_stride;
            const uint32_t tile_shift = r * row_tile_step;
            for (uint32_t b = 0; b < num_bands; ++b) {
                const Band& d = bands[b];
                if (r >= d.rows) {
                    continue;
                }
                const uint64_t src_noc_addr = src_accessor.get_noc_addr(d.tile + tile_shift, d.src_off);
                if (d.flags & BAND_MERGED) {  // both face columns and the rows between them: one request
                    noc_async_read<tile_bytes>(src_noc_addr, set_base + d.stage, G::face_bytes + d.n_bytes);
                } else {
                    noc_async_read<G::face_bytes>(src_noc_addr, set_base + d.stage, d.n_bytes);
                    noc_async_read<G::face_bytes>(
                        src_noc_addr + G::face_bytes, set_base + d.stage + d.right, d.n_bytes);
                }
            }
        }
    }
    if (stage) {
        MaybeDeviceZoneScope("sh_stage_barrier");  // the owner rows have landed; signal the group
        noc_async_read_barrier();
        share_signal(group);
    }
    {
        MaybeDeviceZoneScope("sh_peer_wait");  // every staging RISC of the group has signalled
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(group.sem_addr), group.n * group.stagers);
    }

    // ---- moves: this core's pieces of this RISC's rows, owner by owner (remote L1 reads, the owner in the state) ----
    MaybeDeviceZoneScope("sh_move_issue");  // this core's pieces of this RISC's rows: remote L1 reads issued
    Noc noc;
    UnicastEndpoint owner_ep;
    for (uint32_t o = 0; o < group.n; ++o) {
        const uint32_t o_lo = o * q;
        if (o_lo >= max_rows) {
            break;
        }
        const uint32_t o_hi = o_lo + q < max_rows ? o_lo + q : max_rows;
        const uint32_t r_first = first_row_of_class(o_lo, row_begin, row_step);
        if (r_first >= o_hi) {
            continue;
        }
        const uint32_t xy = group.coords[o];
        const uint32_t ox = xy & aten_strided_copy::NOC_X_MASK;
        const uint32_t oy = xy >> aten_strided_copy::NOC_Y_SHIFT;
        noc.set_async_read_state<NocOptions::DEFAULT, G::face_row_bytes>(
            owner_ep, G::face_row_bytes, {.noc_x = ox, .noc_y = oy, .addr = stage_base});
        for (uint32_t r = r_first; r < o_hi; r += row_step) {
            const uint32_t dst_off = G::row_offset(r);
            const uint32_t set_base = stage_base + (r - o_lo) * set_stride;
            for (uint32_t b = 0; b < num_bands; ++b) {
                const Band& d = bands[b];
                if (r >= d.rows || (d.flags & BAND_COL_PARTIAL)) {
                    continue;
                }
                uint32_t src = set_base + d.stage + d.own_off;
                uint32_t dst = d.own_slot + dst_off;
                for (uint32_t i = d.own_n; i != 0; --i, src += G::face_row_bytes, dst += tile_bytes) {
                    noc.async_read_with_state<NocOptions::DEFAULT, G::face_row_bytes>(
                        owner_ep,
                        CoreLocalMem<uint32_t>(dst),
                        G::face_row_bytes,
                        {.noc_x = ox, .noc_y = oy, .addr = src},
                        {});
                    noc.async_read_with_state<NocOptions::DEFAULT, G::face_row_bytes>(
                        owner_ep,
                        CoreLocalMem<uint32_t>(dst + G::face_bytes),
                        G::face_row_bytes,
                        {.noc_x = ox, .noc_y = oy, .addr = src + d.right},
                        {});
                }
            }
        }
        // column-partial bands: valid bytes only (per-view sizes: raw stateful reads from the owner)
        if (any_col) {
            noc_async_read_set_state(get_noc_addr(ox, oy, stage_base));
            for (uint32_t r = r_first; r < o_hi; r += row_step) {
                const uint32_t dst_off = G::row_offset(r);
                const uint32_t set_base = stage_base + (r - o_lo) * set_stride;
                for (uint32_t b = 0; b < num_bands; ++b) {
                    const Band& d = bands[b];
                    if (r >= d.rows || (d.flags & BAND_COL_PARTIAL) == 0) {
                        continue;
                    }
                    uint32_t src = set_base + d.stage + d.own_off;
                    uint32_t dst = d.own_slot + dst_off;
                    for (uint32_t i = d.own_n; i != 0; --i, src += G::face_row_bytes, dst += tile_bytes) {
                        noc_async_read_with_state(src, dst, col_left_bytes);
                        if (col_right_bytes != 0) {
                            noc_async_read_with_state(src + d.right, dst + G::face_bytes, col_right_bytes);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace row_gather
