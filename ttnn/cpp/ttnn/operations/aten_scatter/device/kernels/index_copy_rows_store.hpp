// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant index_copy_rows: the block operations load_index_block / plan_band_writes / store_rows_block
// (op_design.md, "Block schedule"), shared by the two RISCs that issue a block's writes.
//
// Refinement 6 (writer issue rate, catalog `split_reader`): a block's writes are issued by one RISC (Share::all: the
// writer, BRISC / NoC1) or split between both data-movement RISCs (Share::first: the writer; Share::second: the
// src-tile reader, NCRISC / NoC0, after its reads). The split is by tile columns of each band segment — the first RISC
// takes the first ceil(seg / 2) columns, the second the rest — and a one-tile segment goes whole to the RISC of its
// parity inside the block. Each RISC loads the index slots of the block's bands itself (its own scratch CB, its own
// NoC) and plans only the segments it stores, so both the write issue and the per-run planning (clamp, run scan, x
// addresses) halve. The two shares are disjoint tiles of the block: no x byte is written by both.
//
// The split pays only when the block's writes outweigh its fixed cost (the second RISC's index read, its NoC0 writes
// and their acks; a DRAM-bound whole-tile block gains nothing). So it is decided per block, on device, from the data:
// both RISCs compute the same estimate from the same entries (`split_block`, two or three entry loads per band segment:
// an aligned band counts one write per tile, a contiguous ascending range two per run (<= 4 runs) per tile, anything
// else two per row per tile), and the block splits iff the estimate reaches the common arg `split_min_writes` (host
// knob ROWS_SPLIT_MIN_WRITES). Identical inputs give identical answers, so the two RISCs need no handshake. An exact
// run count was measured to cost as much as the planning it would save (~18 ns per entry on this RISC).
//
// Per band segment (plan_band_writes, inline): entries are clamped to [0, H - 1] (signed) as they are read, the
// whole-tile test, then maximal runs (consecutive positions inside one src half and one x half). A run of 16 rows is a
// whole face-row half on both sides, so its two faces (f, f + 1) are adjacent in L1 and in x: one 2 * face_bytes write
// (full-half merge). Every write is a single NoC packet (sizes <= tile_bytes <= NOC_MAX_BURST_SIZE).
//
// Posted writes (CT `posted`, host knob ROWS_POSTED_WRITES): data writes go out posted (no ack). Completion before the
// program ends is still guaranteed: the first 16 B of the last posted write to each DRAM bank are re-issued non-posted
// at the end of the block (`flush_block`, identical bytes, same NoC / VC / destination: delivered after every earlier
// write of this RISC to that bank), and the kernel's final noc_async_write_barrier waits for those acks.
//
// Helper note: no kernel_lib helper applies — raw byte moves of face rows into DRAM tiles in place; any unpack/pack
// path would rewrite NaN payloads / subnormals / -0.0 (op_design.md, "Helpers considered and rejected").

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "index_copy_rows_args.hpp"

namespace index_copy_rows {

// Which of a block's tiles a RISC stores.
enum class Share : uint32_t { all = 0, first = 1, second = 2 };

template <
    uint32_t tile_bytes,
    uint32_t face_bytes,
    uint32_t face_row_bytes,
    uint32_t index_face_bytes,
    uint32_t index_face_row_bytes,
    bool src_is_value,
    bool partial_cols,
    bool posted,
    Share share>
struct RowsStore {
    static constexpr uint32_t face_rows = face_bytes / face_row_bytes;                        // 16
    static constexpr uint32_t tile_rows = 2 * face_rows;                                      // 32
    static constexpr uint32_t entries_per_face_row = index_face_row_bytes / sizeof(int32_t);  // 16
    static constexpr uint32_t slot_entries = 2 * entries_per_face_row;                        // 32: one band's entries
    static constexpr uint32_t slot_bytes = 2 * index_face_row_bytes;                          // 128
    static constexpr uint32_t src_stride = src_is_value ? 0 : tile_bytes;  // source bytes of consecutive tiles
    static_assert(slot_entries == tile_rows, "one index slot holds one band of src rows");
    static_assert(tile_bytes <= NOC_MAX_BURST_SIZE, "every write is one NoC packet");
    // A contiguous ascending range of <= 32 positions breaks into runs at the src half boundary and at <= 2 x half
    // boundaries: at most 4 runs.
    static constexpr uint32_t max_contiguous_runs = 4;
    static constexpr uint32_t fence_bytes = 16;  // posted: the completion fence's rewrite (the DRAM write granule)

    // Runtime geometry (common args at `base`, index_copy_rows::common_arg layout; per-core args). Set by `init`, which
    // the reader defers until its block's src reads are in flight.
    uint32_t g_begin, core_src_tiles;
    uint32_t n, Ht_x, Ht_s, Wt, block_src_tiles, Wv, split_min_writes;
    int32_t h_last;
    bool right_faces;     // the last tile column's right faces hold a valid column (Wv > 16)
    bool slot_is_t;       // every band of a matrix has its own slot (index_pages == Ht_s)
    uint32_t entries_l1;  // this RISC's index scratch (raw: one kernel owns both ends)
    uint32_t value_last_l1;
    uint32_t core_first_band;
    uint32_t next_unloaded_band;
    uint32_t load_lo = 0, load_hi = 0;  // [load_lo, load_hi): the bands the block in flight loads

    // posted: the last posted write to each DRAM bank of the current block (re-issued non-posted by `flush_block`).
    uint32_t fence_l1[NUM_DRAM_BANKS];
    uint32_t fence_size[NUM_DRAM_BANKS];
    uint64_t fence_dst[NUM_DRAM_BANKS];

    void init(uint32_t base, uint32_t entries_l1_, uint32_t value_last_l1_) {
        entries_l1 = entries_l1_;
        value_last_l1 = value_last_l1_;
        core_src_tiles = get_arg_val<uint32_t>(core_arg::core_src_tiles);
        g_begin = get_arg_val<uint32_t>(core_arg::g_begin);
        n = get_common_arg_val<uint32_t>(base + common_arg::n);
        h_last = static_cast<int32_t>(get_common_arg_val<uint32_t>(base + common_arg::H)) - 1;
        Ht_x = get_common_arg_val<uint32_t>(base + common_arg::Ht_x);
        Ht_s = get_common_arg_val<uint32_t>(base + common_arg::Ht_s);
        Wt = get_common_arg_val<uint32_t>(base + common_arg::Wt);
        block_src_tiles = get_common_arg_val<uint32_t>(base + common_arg::block_src_tiles);
        Wv = get_common_arg_val<uint32_t>(base + common_arg::Wv);
        split_min_writes = get_common_arg_val<uint32_t>(base + common_arg::split_min_writes);
        right_faces = Wv > face_rows;
        slot_is_t = get_common_arg_val<uint32_t>(base + common_arg::index_pages) == Ht_s;
        core_first_band = g_begin / Wt;  // band = b * Ht_s + t, global over the matrices
        next_unloaded_band = core_first_band;
        if constexpr (posted) {
            for (uint32_t bank = 0; bank < NUM_DRAM_BANKS; ++bank) {
                fence_size[bank] = 0;
            }
        }
    }

    uint32_t blocks() const { return num_blocks(core_src_tiles, block_src_tiles); }
    uint32_t extent_of(uint32_t block) const { return block_extent(core_src_tiles, block_src_tiles, block); }
    uint32_t valid_rows(uint32_t t) const { return band_valid_rows(n, t, tile_rows); }
    int32_t clamp(int32_t v) const { return v < 0 ? 0 : (v > h_last ? h_last : v); }
    volatile tt_l1_ptr int32_t* slot_entries_of(uint32_t slot) const {
        return reinterpret_cast<volatile tt_l1_ptr int32_t*>(entries_l1) + slot * slot_entries;
    }

    // The band segments of a block, in order: f(i, seg, c, t, slot, x_page0, ordinal) per segment — the block's tiles
    // [i, i + seg) at tile columns c .. c + seg - 1 of band t, entries in `slot` (slot = t when every band has its own,
    // else the segment's ordinal = band - first band of the block), x_page0 = x's page of (matrix, tile row 0, column
    // c). Divisions once per block; (matrix, t) advance incrementally. f returns false to stop.
    template <typename F>
    void for_each_segment(uint32_t block, F&& f) const {
        const uint32_t first = g_begin + block * block_src_tiles;
        const uint32_t extent = extent_of(block);
        const uint32_t first_band = first / Wt;
        const uint32_t b = first_band / Ht_s;
        const uint32_t x_matrix = Ht_x * Wt;  // x pages per matrix
        uint32_t c = first - first_band * Wt;
        uint32_t t = first_band - b * Ht_s;
        uint32_t x_row0 = b * x_matrix;  // x page of (matrix, tile row 0, column 0)
        for (uint32_t i = 0, ordinal = 0; i < extent; ++ordinal) {
            const uint32_t seg = (Wt - c) < (extent - i) ? (Wt - c) : (extent - i);
            if (!f(i, seg, c, t, slot_is_t ? t : ordinal, x_row0 + c, ordinal)) {
                return;
            }
            i += seg;
            c = 0;
            if (++t == Ht_s) {
                t = 0;
                x_row0 += x_matrix;
            }
        }
    }

    // Both RISCs' split decision for a block (identical inputs, identical answer): a Share::first / Share::second pair,
    // a block of >= 2 tiles (else the second share is empty), and an estimated write count >= split_min_writes. The
    // estimate stops counting once it reaches the threshold.
    bool split_block(uint32_t block) const {
        if constexpr (share == Share::all) {
            return false;
        }
        if (extent_of(block) < 2) {
            return false;
        }
        uint32_t writes = 0;
        for_each_segment(block, [&](uint32_t, uint32_t seg, uint32_t, uint32_t t, uint32_t slot, uint32_t, uint32_t) {
            const uint32_t v = valid_rows(t);
            volatile tt_l1_ptr int32_t* p = slot_entries_of(slot);
            const int32_t p0 = clamp(p[0]);
            const int32_t span = clamp(p[v - 1]) - p0;  // v - 1 for a contiguous ascending range
            if (v == tile_rows && p0 % tile_rows == 0 && span == static_cast<int32_t>(tile_rows - 1)) {
                writes += seg;  // looks like an aligned band: one whole-tile write per tile
            } else if (span == static_cast<int32_t>(v - 1)) {
                writes += 2 * (v < max_contiguous_runs ? v : max_contiguous_runs) * seg;  // a few runs
            } else {
                writes += 2 * v * seg;  // scattered: up to one run per row
            }
            return writes < split_min_writes;
        });
        return writes >= split_min_writes;
    }

    // load_index_block (issue half): the index face rows of every band the block touches (slot = t: except the bands
    // already resident). Face 0 row 0 always, face 1 row 0 iff the band has > 16 entries. Both land at the same offset
    // mod 64 as their DRAM source (slot bases are multiples of 128 in a 64-B aligned CB). The caller barriers.
    template <typename IndexAccessor>
    void issue_index_block(const IndexAccessor& index, uint32_t block) {
        const uint32_t first = g_begin + block * block_src_tiles;
        const uint32_t first_band = first / Wt;
        const uint32_t end_band = (first + extent_of(block) - 1) / Wt + 1;
        load_lo = first_band;
        load_hi = end_band;
        if (slot_is_t) {
            const uint32_t resident_end = core_first_band + Ht_s;  // every t is resident past this band
            load_lo = first_band > next_unloaded_band ? first_band : next_unloaded_band;
            load_hi = end_band < resident_end ? end_band : resident_end;
            next_unloaded_band = end_band;
        }
        uint32_t t = load_lo % Ht_s;
        for (uint32_t band = load_lo; band < load_hi; ++band) {
            const uint32_t slot_l1 = entries_l1 + (slot_is_t ? t : band - first_band) * slot_bytes;
            noc_async_read(index.get_noc_addr(t), slot_l1, index_face_row_bytes);
            if (valid_rows(t) > entries_per_face_row) {
                noc_async_read(
                    index.get_noc_addr(t, index_face_bytes), slot_l1 + index_face_row_bytes, index_face_row_bytes);
            }
            if (++t == Ht_s) {
                t = 0;
            }
        }
    }

    // One write to x page `page` (single packet). posted: remembered as its bank's fence candidate.
    FORCE_INLINE void write(uint32_t l1, uint64_t dst, uint32_t size, uint32_t page) {
        if constexpr (posted) {
            noc_async_write<NOC_MAX_BURST_SIZE, true, true>(l1, dst, size);
            const uint32_t bank = page % NUM_DRAM_BANKS;
            fence_l1[bank] = l1;
            fence_dst[bank] = dst;
            fence_size[bank] = size;
        } else {
            noc_async_write<NOC_MAX_BURST_SIZE>(l1, dst, size);
        }
    }

    // posted: re-issue the first 16 B of each bank's last write of the block non-posted (identical bytes, still
    // resident; 16 B is the DRAM write granule). Its ack (noc_async_write_barrier) follows every earlier write of this
    // RISC to that bank: same NoC, VC and endpoint. Then wait until every write has left L1 (the block's pages may be
    // refilled / the kernel may end).
    void flush_block() {
        if constexpr (posted) {
            for (uint32_t bank = 0; bank < NUM_DRAM_BANKS; ++bank) {
                if (fence_size[bank] != 0) {
                    noc_async_write<NOC_MAX_BURST_SIZE>(fence_l1[bank], fence_dst[bank], fence_bytes);
                    fence_size[bank] = 0;
                }
            }
            noc_async_posted_writes_flushed();
        }
        noc_async_writes_flushed();
    }

    // plan_band_writes + store for tiles [k_lo, k_hi) of one band segment (one (matrix, band), tile columns c0 ..):
    // the segment's src bytes sit at seg_l1 (src_stride apart), x_page0 = x's page of (matrix b, tile row 0,
    // column c0). `last_partial`: tile k_hi - 1 is the partial last tile column (its source tile is the value's masked
    // tile for a number src; its right faces are written only when they hold a valid column).
    template <typename XAccessor>
    void store_band_segment(
        const XAccessor& x,
        volatile tt_l1_ptr int32_t* p,
        uint32_t v,
        uint32_t seg_l1,
        uint32_t x_page0,
        uint32_t k_lo,
        uint32_t k_hi,
        bool last_partial) {
        last_partial = partial_cols && last_partial;  // compiled out for an aligned width
        const uint32_t k_full = k_hi - (last_partial ? 1u : 0u);
        const uint32_t last_l1 = src_is_value ? value_last_l1 : seg_l1 + k_full * tile_bytes;
        const uint32_t p0 = static_cast<uint32_t>(clamp(p[0]));
        // Whole-tile test: 32 valid rows, an aligned start, p_j = p_0 + j for every j.
        bool whole = v == tile_rows && p0 % tile_rows == 0;
        for (uint32_t j = 1; whole && j < tile_rows; ++j) {
            whole = static_cast<uint32_t>(clamp(p[j])) == p0 + j;
        }
        if (whole) {
            const uint32_t page = x_page0 + (p0 / tile_rows) * Wt;
            for (uint32_t k = k_lo; k < k_full; ++k) {
                write(seg_l1 + k * src_stride, x.get_noc_addr(page + k), tile_bytes, page + k);
            }
            if (last_partial) {
                const uint32_t pl = page + k_full;
                if (right_faces) {
                    write(last_l1, x.get_noc_addr(pl), tile_bytes, pl);
                } else {  // faces 0 and 2 only
                    write(last_l1, x.get_noc_addr(pl), face_bytes, pl);
                    write(last_l1 + 2 * face_bytes, x.get_noc_addr(pl, 2 * face_bytes), face_bytes, pl);
                }
            }
            return;
        }
        // Runs: maximal j0..j1 with consecutive positions that stay inside one src half (j / 16) and one x half
        // ((p % 32) / 16, which implies one x tile). Two writes per tile column (faces f, f + 1); one for a whole half.
        uint32_t j = 0;
        while (j < v) {
            const uint32_t j0 = j;
            const uint32_t q0 = static_cast<uint32_t>(clamp(p[j]));
            uint32_t q = q0;
            while (j + 1 < v) {
                const uint32_t q_next = static_cast<uint32_t>(clamp(p[j + 1]));
                if (q_next != q + 1 || (j + 1) % face_rows == 0 || q_next % face_rows == 0) {
                    break;
                }
                ++j;
                q = q_next;
            }
            ++j;
            const uint32_t rows = j - j0;
            const uint32_t run_bytes = rows * face_row_bytes;
            const uint32_t src_off = 2 * (j0 / face_rows) * face_bytes + (j0 % face_rows) * face_row_bytes;
            const uint32_t dst_off =
                2 * ((q0 % tile_rows) / face_rows) * face_bytes + (q0 % face_rows) * face_row_bytes;
            const uint32_t page = x_page0 + (q0 / tile_rows) * Wt;
            if (rows == face_rows) {  // full-half merge: faces f and f + 1 are adjacent on both sides
                for (uint32_t k = k_lo; k < k_full; ++k) {
                    write(
                        seg_l1 + k * src_stride + src_off, x.get_noc_addr(page + k, dst_off), 2 * face_bytes, page + k);
                }
            } else {
                for (uint32_t k = k_lo; k < k_full; ++k) {
                    const uint32_t l1 = seg_l1 + k * src_stride + src_off;
                    const uint64_t dst = x.get_noc_addr(page + k, dst_off);
                    write(l1, dst, run_bytes, page + k);
                    write(l1 + face_bytes, dst + face_bytes, run_bytes, page + k);
                }
            }
            if (last_partial) {
                const uint32_t pl = page + k_full;
                const uint32_t l1 = last_l1 + src_off;
                const uint64_t dst = x.get_noc_addr(pl, dst_off);
                if (rows == face_rows && right_faces) {
                    write(l1, dst, 2 * face_bytes, pl);
                } else {
                    write(l1, dst, run_bytes, pl);
                    if (right_faces) {
                        write(l1 + face_bytes, dst + face_bytes, run_bytes, pl);
                    }
                }
            }
        }
    }

    // store_rows_block: walk the block's band segments and store this RISC's share of each (`split`: this block's
    // split_block answer; unsplit, Share::second stores nothing and Share::first everything).
    template <typename XAccessor>
    void store_rows_block(const XAccessor& x, uint32_t block, uint32_t block_l1, bool split) {
        if (share == Share::second && !split) {
            return;
        }
        for_each_segment(
            block,
            [&](uint32_t i, uint32_t seg, uint32_t c, uint32_t t, uint32_t slot, uint32_t x_page0, uint32_t ordinal) {
                uint32_t k_lo = 0, k_hi = seg;
                if (share != Share::all && split) {
                    if (seg >= 2) {
                        const uint32_t half = (seg + 1) / 2;
                        k_lo = share == Share::first ? 0 : half;
                        k_hi = share == Share::first ? half : seg;
                    } else if ((ordinal & 1) != (share == Share::first ? 0u : 1u)) {
                        k_hi = 0;  // the other RISC's one-tile segment
                    }
                }
                if (k_lo < k_hi) {
                    store_band_segment(
                        x,
                        slot_entries_of(slot),
                        valid_rows(t),
                        block_l1 + i * src_stride,
                        x_page0,
                        k_lo,
                        k_hi,
                        c + seg == Wt && k_hi == seg);
                }
                return true;
            });
    }
};

}  // namespace index_copy_rows
