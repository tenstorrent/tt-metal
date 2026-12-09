// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy, element gather SEGMENT mechanism (element_gather_tile at a shift that is not a multiple of 16;
// element_gather_general always): the gather as a struct, so BOTH data-movement RISCs run it on disjoint row ranges of
// every output tile (halves = 2: the reader, aten_strided_copy_element_segment_reader.cpp, rows [0, split); the writer,
// aten_strided_copy_element_segment_writer.cpp, rows [split, rows)). halves = 1 where the writer cannot take part (a
// transpose stage drains the reader's CB; a repeat walk writes each slot to several pages): the reader gathers alone.
//
// An output tile is 64 output face rows (32 rows x 2 face columns of 16 elements). Output element (r, c) of a tile is
// storage element e0 + r * t_h + c * t_w, a source position (matrix, row, col) in the element-space walk
// (element_walk_common.hpp). An output face row is cut into SEGMENTS: maximal runs of its elements whose staged
// addresses step by a constant (no source face, row or matrix boundary crossed inside), found with host-built in-face
// step tables (no division on face-aligned sources).
//
// Per block (both RISCs walk the same block; each gathers its own rows):
//   walk_block   the block's tiles: start positions + classes (the reader's odometer, replayed identically)
//   gather       this half's column tails, issued first (they write padding bytes no copy touches, and the first
//                barrier lands them before any copy: no RISC store and NoC write meet unordered); then epochs: walk
//                this half's face rows, per segment make its source FACE resident in a tile-keyed cache slot (one DRAM
//                read of the face's valid rows on the face's first touch, a per-slot face mask) and record {staged src,
//                dst, n}; one read barrier; replay the plan as RISC copies (word copies + funnel shift for bfloat16
//                runs). Slots persist across epochs and blocks (round robin over slots not used by this epoch).
//
// Measured (Perf 1, perf_experiments/segment_staging, Blackhole p150b): nhwc_to_nchw int32 9.8 -> 4.2 us, bfloat16
// 7.2 -> 3.8 us; cols_from_3 / step_cols_512 28 -> 13-14 us. The face-granular lazy staging moves 512 B per source tile
// of a column gather instead of 4 KiB (int32); recording the segments once removes the second walk; the second RISC
// halves the per-face-row bookkeeping; the lean start skips the divisions of zero walk digits. Measured and rejected:
// staging whole valid-row bands (17-57 % slower on column gathers), fewer cores with more tiles each, shared /
// multicast staging (<= 0.28 us of headroom with the reads stubbed), -Os.
//
// Common runtime args: the element gather reader's layout (aten_strided_copy_program_descriptor.py), read from index
// arg0 (0 in the reader; the writer gets them appended after its own). halves = 2 requires CORE_START_FROM_INDEX (both
// RISCs derive the start state from the core index).

// Perf 2 (perf_experiments/segment_bookkeeping, Blackhole p150b): the mechanism's no-payload floor (2.5 us on
// nhwc_to_nchw int32, of 4.2) was RISC instruction count, not misses: setup ~500 ns per RISC, ~170 ns per output row.
// Cut, kernel-only (nhwc_to_nchw int32 4126 -> 3322 ns, bfloat16 3813 -> 3302; 1-29 % on every other SEGMENT view, none
// slower beyond noise):
//   - the in-face step tables are copied as 8 words (the host's packing is the byte arrays' memory image), not unpacked
//     byte by byte;
//   - no divide when a segment is clipped at a W / H edge with a unit step;
//   - the column tails go out after the first epoch's staging reads, before its barrier (under the DRAM latency);
//   - short tiles split their rows evenly between the RISCs; 1- and 2-row tiles stay on the reader;
//   - RISC copies issue 4 loads before 4 stores;
//   - the staged-tile cache is a chained hash index (O(1) lookups) instead of a scan of the used slots;
//   - gather() takes a pre-barrier hook: the writer issues its zero fill there (and, on a one-tile core, the page's
//     all-zero suffix straight to the output page from MEM_ZEROS), so both land under the staging latency.
// Option not taken: the view geometry as compile-time args (3156 / 2941 ns) — one kernel build per view geometry, while
// the op keeps geometry in runtime args so every view of a dtype shares one binary.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "element_walk_common.hpp"
#include "partial_tile_common.hpp"
#include "work_split_common.hpp"
#include "api/tile_constants.h"
#include "aten_strided_copy_args.hpp"

namespace element_segment {

// the element reader's common runtime-arg slots, relative to the copy's first arg (Gather::init<arg0>)
namespace common_rt = aten_strided_copy::element_reader_common;

using element_walk::Pos;
constexpr uint32_t TILE_DIM = tt::constants::TILE_HEIGHT;
constexpr uint32_t FACE_DIM = tt::constants::FACE_HEIGHT;
constexpr uint32_t NUM_FACES = tt::constants::TILE_HW / tt::constants::FACE_HW;
constexpr uint32_t NO_KEY = 0xFFFFFFFF;
constexpr uint32_t NO_SLOT = 0xFFFFFFFF;

FORCE_INLINE void l1_fence() {
    asm volatile("" ::: "memory");
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
}

// element_walk::start_levels, minus the divisions of levels whose digit is 0 (they equal the level above: a one-tile
// view's walk has digits [0, 0, i, ...])
FORCE_INLINE void start_levels_lean(
    uint32_t base,
    const tt_l1_ptr Pos* delta,
    const uint32_t* idx,
    uint32_t live_rank,
    uint32_t W,
    uint32_t H,
    Pos* level) {
    const uint32_t matrix_elems = W * H;
    uint32_t e = base;
    bool have = false;
    for (uint32_t d = live_rank; d-- > 0;) {
        if (have && idx[d] == 0) {
            level[d] = level[d + 1];
            continue;
        }
        const Pos& step = delta[d];
        e += idx[d] * (step.m * matrix_elems + step.row * W + step.col);
        const uint32_t m = e / matrix_elems;
        const uint32_t in_matrix = e - m * matrix_elems;
        const uint32_t row = in_matrix / W;
        level[d] = Pos{m, row, in_matrix - row * W};
        have = true;
    }
}

template <uint32_t elem_bytes>
FORCE_INLINE void copy_segment(uint32_t src, uint32_t src_step, uint32_t dst, uint32_t n) {
    if constexpr (elem_bytes == 2) {
        if (src_step == elem_bytes && n >= 2) {
            if (dst & 2) {
                *reinterpret_cast<tt_l1_ptr uint16_t*>(dst) = *reinterpret_cast<tt_l1_ptr uint16_t*>(src);
                src += 2;
                dst += 2;
                --n;
            }
            if ((src & 2) == 0) {
                for (; n >= 8; n -= 8, src += 16, dst += 16) {
                    const tt_l1_ptr uint32_t* i = reinterpret_cast<const tt_l1_ptr uint32_t*>(src);
                    const uint32_t a = i[0], b = i[1], c = i[2], d = i[3];
                    tt_l1_ptr uint32_t* o = reinterpret_cast<tt_l1_ptr uint32_t*>(dst);
                    o[0] = a;
                    o[1] = b;
                    o[2] = c;
                    o[3] = d;
                }
                for (; n >= 2; n -= 2, src += 4, dst += 4) {
                    *reinterpret_cast<tt_l1_ptr uint32_t*>(dst) = *reinterpret_cast<tt_l1_ptr uint32_t*>(src);
                }
                if (n != 0) {
                    *reinterpret_cast<tt_l1_ptr uint16_t*>(dst) = *reinterpret_cast<tt_l1_ptr uint16_t*>(src);
                }
                return;
            }
            const tt_l1_ptr uint32_t* word = reinterpret_cast<const tt_l1_ptr uint32_t*>(src - 2);
            uint32_t lo = *word++;
            for (; n >= 2; n -= 2, dst += 4) {
                const uint32_t hi = *word++;
                *reinterpret_cast<tt_l1_ptr uint32_t*>(dst) = (lo >> 16) | (hi << 16);
                lo = hi;
            }
            if (n != 0) {
                *reinterpret_cast<tt_l1_ptr uint16_t*>(dst) = static_cast<uint16_t>(lo >> 16);
            }
            return;
        }
        for (; n >= 4; n -= 4, src += 4 * src_step, dst += 8) {
            const uint16_t a = *reinterpret_cast<tt_l1_ptr uint16_t*>(src);
            const uint16_t b = *reinterpret_cast<tt_l1_ptr uint16_t*>(src + src_step);
            const uint16_t c = *reinterpret_cast<tt_l1_ptr uint16_t*>(src + 2 * src_step);
            const uint16_t d = *reinterpret_cast<tt_l1_ptr uint16_t*>(src + 3 * src_step);
            tt_l1_ptr uint16_t* o = reinterpret_cast<tt_l1_ptr uint16_t*>(dst);
            o[0] = a;
            o[1] = b;
            o[2] = c;
            o[3] = d;
        }
        for (; n != 0; --n, src += src_step, dst += 2) {
            *reinterpret_cast<tt_l1_ptr uint16_t*>(dst) = *reinterpret_cast<tt_l1_ptr uint16_t*>(src);
        }
    } else {
        for (; n >= 4; n -= 4, src += 4 * src_step, dst += 16) {
            const uint32_t a = *reinterpret_cast<tt_l1_ptr uint32_t*>(src);
            const uint32_t b = *reinterpret_cast<tt_l1_ptr uint32_t*>(src + src_step);
            const uint32_t c = *reinterpret_cast<tt_l1_ptr uint32_t*>(src + 2 * src_step);
            const uint32_t d = *reinterpret_cast<tt_l1_ptr uint32_t*>(src + 3 * src_step);
            tt_l1_ptr uint32_t* o = reinterpret_cast<tt_l1_ptr uint32_t*>(dst);
            o[0] = a;
            o[1] = b;
            o[2] = c;
            o[3] = d;
        }
        for (; n != 0; --n, src += src_step, dst += 4) {
            *reinterpret_cast<tt_l1_ptr uint32_t*>(dst) = *reinterpret_cast<tt_l1_ptr uint32_t*>(src);
        }
    }
}

// Cfg: static constexpr tile_bytes, block_tiles, MAX_WALK_RANK, MAX_DATA_RUNS, MAX_ZERO_RUNS, ROW_PARTIAL,
// COL_PARTIAL, start_from_core_index, num_slots (staged-tile cache slots), plan_cap (segments per epoch), halves
template <typename Cfg, typename Accessor>
struct Gather {
    static constexpr uint32_t tile_bytes = Cfg::tile_bytes;
    static constexpr uint32_t block_tiles = Cfg::block_tiles;
    static constexpr uint32_t R = Cfg::MAX_WALK_RANK;
    static constexpr uint32_t face_bytes = tile_bytes / NUM_FACES;
    static constexpr uint32_t face_row_bytes = face_bytes / FACE_DIM;
    static constexpr uint32_t elem_bytes = face_row_bytes / FACE_DIM;
    static constexpr uint32_t num_slots = Cfg::num_slots;
    static constexpr uint32_t plan_cap = Cfg::plan_cap;
    using ClassRuns = partial_tile::ClassRuns<Cfg::MAX_DATA_RUNS, Cfg::MAX_ZERO_RUNS>;
    static_assert(elem_bytes == 2 || elem_bytes == 4);
    static_assert(num_slots >= FACE_DIM, "an output face row may need one staged tile per element");
    static_assert(plan_cap >= FACE_DIM, "one face row always fits an empty plan");
    static_assert(Cfg::halves == 1 || Cfg::start_from_core_index, "the writer half derives its start on the core");
    // the common-arg offsets (common_rt, aten_strided_copy_args.hpp) count the full walk slots and class-table words
    static_assert(R == aten_strided_copy::MAX_WALK_RANK);
    static_assert(aten_strided_copy::NUM_PARTIAL_CLASSES * ClassRuns::WORDS == aten_strided_copy::CLASS_TABLES_WORDS);

    // ---- geometry (common args) ----
    uint32_t last_tile_valid_rows, last_tile_valid_cols, W, H, src_tile_cols, src_tiles_per_matrix;
    Pos row_step, col_step, face_row_step, face_col_step;
    alignas(4) uint8_t steps_in_face_col[FACE_DIM];
    alignas(4) uint8_t steps_in_face_row[FACE_DIM];
    const tt_l1_ptr uint32_t* walk_extent;
    const tt_l1_ptr Pos* walk_delta;
    const tt_l1_ptr ClassRuns* class_runs;
    uint32_t segment_src_step, H_last, H_tile_rows;
    // ---- this core's walk ----
    uint32_t num_tiles, tiles_walked, first_tile;
    uint32_t walk_idx[R];
    Pos level[R];
    uint32_t last_col_idx, last_row_idx, col_partial_flag, row_partial_flag;
    partial_tile::ColumnTails<tile_bytes> tails;
    // ---- the current block ----
    Pos cur[block_tiles];
    uint8_t tile_class[block_tiles];
    uint32_t partial_tiles, tail_tiles;
    // ---- the staged-tile cache ----
    const Accessor* acc;
    uint32_t stage_base;
    uint32_t cache_key[num_slots];
    uint32_t cache_epoch[num_slots];
    uint8_t cache_faces[num_slots];
    uint32_t n_used, epoch, victim, mru_key, mru_slot;
    static constexpr uint32_t HASH_BITS = num_slots <= 16 ? 5 : (num_slots <= 32 ? 6 : 7);  // buckets = 2x slots
    static constexpr uint32_t NUM_BUCKETS = 1u << HASH_BITS;
    static_assert(num_slots <= 64 && NUM_BUCKETS >= 2 * num_slots / 1);
    alignas(4) uint8_t bucket_head[NUM_BUCKETS];  // slot + 1 of the bucket's first entry, 0 = empty
    uint8_t chain_next[num_slots];                // slot + 1 of the next entry in the slot's chain, 0 = end
    FORCE_INLINE static uint32_t bucket_of(uint32_t key) { return (key * 0x9E3779B1u) >> (32 - HASH_BITS); }
    // ---- the plan ----
    uint32_t plan_src[plan_cap];
    uint32_t plan_dst[plan_cap];
    uint8_t plan_n[plan_cap];

    struct Unit {
        uint32_t t, r, q, r_end;
        Pos row_pos;
    };

    FORCE_INLINE void advance(Pos& p, const Pos& d) const { element_walk::advance(p, d, W, H); }

    FORCE_INLINE static uint32_t in_tile_offset(uint32_t r, uint32_t c) {
        return (r / FACE_DIM) * 2 * face_bytes + (c / FACE_DIM) * face_bytes + (r % FACE_DIM) * face_row_bytes +
               (c % FACE_DIM) * elem_bytes;
    }

    template <uint32_t arg0>
    FORCE_INLINE void init(const Accessor* accessor, uint32_t staging) {
        acc = accessor;
        stage_base = staging;
        constexpr uint32_t step_arg = arg0 + common_rt::STEPS;
        constexpr uint32_t segment_table_arg = arg0 + common_rt::SEGMENT_TABLES;
        static_assert(common_rt::WALK_EXTENT - common_rt::SEGMENT_TABLES == 2 * FACE_DIM / 4);
        last_tile_valid_rows = get_common_arg_val<uint32_t>(arg0 + common_rt::VALID_ROWS);
        last_tile_valid_cols = get_common_arg_val<uint32_t>(arg0 + common_rt::VALID_COLS);
        W = get_common_arg_val<uint32_t>(arg0 + common_rt::W);
        H = get_common_arg_val<uint32_t>(arg0 + common_rt::H);
        src_tile_cols = get_common_arg_val<uint32_t>(arg0 + common_rt::SRC_TILE_COLS);
        src_tiles_per_matrix = get_common_arg_val<uint32_t>(arg0 + common_rt::SRC_TILES_PER_MATRIX);
        const tt_l1_ptr Pos* steps = reinterpret_cast<const tt_l1_ptr Pos*>(get_common_arg_addr(step_arg));
        row_step = steps[0];
        col_step = steps[1];
        face_row_step = steps[2];
        face_col_step = steps[3];
        const tt_l1_ptr uint32_t* table =
            reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(segment_table_arg));
        // the host packs 4 table bytes per word little-endian: the words ARE the byte arrays' memory image
        for (uint32_t w = 0; w < FACE_DIM / 4; ++w) {
            reinterpret_cast<uint32_t*>(steps_in_face_col)[w] = table[w];
            reinterpret_cast<uint32_t*>(steps_in_face_row)[w] = table[FACE_DIM / 4 + w];
        }
        constexpr uint32_t walk_extent_arg = arg0 + common_rt::WALK_EXTENT;
        constexpr uint32_t walk_delta_arg = arg0 + common_rt::WALK_DELTA;
        constexpr uint32_t class_table_arg = arg0 + common_rt::CLASS_TABLES;
        constexpr uint32_t start_arg = arg0 + common_rt::START;
        walk_extent = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(walk_extent_arg));
        walk_delta = reinterpret_cast<const tt_l1_ptr Pos*>(get_common_arg_addr(walk_delta_arg));
        class_runs = reinterpret_cast<const tt_l1_ptr ClassRuns*>(get_common_arg_addr(class_table_arg));
        if constexpr (Cfg::start_from_core_index) {
            // Perf 2: the host's per-core start table (_reader_start_table, after the reader's start args; both
            // gathering RISCs read it): entry (8 words) [slots, first output tile, digit 0, digit 1, level 0 (m, row,
            // col), first walk position]; a one-slot core runs no division. Digits >= 2 stay 0, levels >= 1 unset:
            // never read.
            constexpr uint32_t ENT = aten_strided_copy::SEGMENT_START_ENTRY;
            constexpr uint32_t table_arg = arg0 + common_rt::START_TABLE;
            const tt_l1_ptr uint32_t* tab = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(table_arg));
            const tt_l1_ptr uint32_t* ent =
                tab + 1 + (get_relative_logical_y() * tab[0] + get_relative_logical_x()) * ENT;
            // the one-slot prefix first, unconditionally (independent loads issue back to back, not behind ent[0])
            num_tiles = ent[0];
            first_tile = ent[1];
            walk_idx[0] = ent[2];
            walk_idx[1] = ent[3];
            for (uint32_t d = 2; d < R; ++d) {
                walk_idx[d] = 0;
            }
            level[0] = Pos{ent[4], ent[5], ent[6]};
            if (num_tiles > 1) {
                const tt_l1_ptr uint32_t* start =
                    reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(start_arg));
                const uint32_t live = start[common_rt::LIVE_RANK - common_rt::START];
                work_split::walk_digits<R>(ent[7], walk_extent, live, walk_idx);
                start_levels_lean(start[0], walk_delta, walk_idx, live, W, H, level);
            }
        } else {
            num_tiles = get_arg_val<uint32_t>(0);
            for (uint32_t d = 0; d < R; ++d) {
                walk_idx[d] = get_arg_val<uint32_t>(1 + d);
                const uint32_t a = 1 + R + 3 * d;
                level[d] = Pos{get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2)};
            }
        }
        last_col_idx = walk_extent[0] - 1;
        last_row_idx = walk_extent[1] - 1;
        col_partial_flag = last_tile_valid_cols < TILE_DIM ? Cfg::COL_PARTIAL : 0;
        row_partial_flag = last_tile_valid_rows < TILE_DIM ? Cfg::ROW_PARTIAL : 0;
        tails.init(last_tile_valid_cols);
        segment_src_step = col_step.row * face_row_bytes + col_step.col * elem_bytes;
        H_last = H - (H - 1) / TILE_DIM * TILE_DIM;
        H_tile_rows = (H + TILE_DIM - 1) / TILE_DIM;
        tiles_walked = 0;
        n_used = 0;
        epoch = 0;
        victim = 0;
        mru_key = NO_KEY;
        mru_slot = 0;
        for (uint32_t i = 0; i < NUM_BUCKETS / 4; ++i) {
            reinterpret_cast<uint32_t*>(bucket_head)[i] = 0;
        }
    }

    FORCE_INLINE uint32_t rows_of(uint32_t t) const {
        return (tile_class[t] & Cfg::ROW_PARTIAL) ? last_tile_valid_rows : TILE_DIM;
    }
    FORCE_INLINE uint32_t cols_of(uint32_t t) const {
        return (tile_class[t] & Cfg::COL_PARTIAL) ? last_tile_valid_cols : TILE_DIM;
    }
    // this half's rows of tile t: [row_begin, row_end). Whole tiles split at the face pair (16 / 16); shorter tiles
    // give the reader one row more than half (the writer also fills the padding and derives the walk a second time).
    // Measured against 16 / 16 + ceil(rows * 5 / 8): within noise; the clamp keeps 1- and 2-row tiles in range.
    FORCE_INLINE uint32_t split_row(uint32_t rows) const {
        // 1- and 2-row tiles stay on the reader (the writer carries the tile's padding); else an even split
        return rows == TILE_DIM ? FACE_DIM : (rows <= 2 ? rows : (rows + 1) / 2);
    }
    FORCE_INLINE uint32_t row_begin(uint32_t t, uint32_t half) const {
        if constexpr (Cfg::halves == 1) {
            return 0;
        }
        return half == 0 ? 0 : split_row(rows_of(t));
    }
    FORCE_INLINE uint32_t row_end(uint32_t t, uint32_t half) const {
        if constexpr (Cfg::halves == 1) {
            return rows_of(t);
        }
        return half == 0 ? split_row(rows_of(t)) : rows_of(t);
    }

    FORCE_INLINE void walk_block(uint32_t block_extent) {
        partial_tiles = 0;
        tail_tiles = 0;
        for (uint32_t t = 0; t < block_extent; ++t) {
            cur[t] = level[0];
            const uint32_t cls = ((walk_idx[0] == last_col_idx) ? col_partial_flag : 0) |
                                 ((walk_idx[1] == last_row_idx) ? row_partial_flag : 0);
            tile_class[t] = cls;
            partial_tiles += cls != 0 ? 1 : 0;
            tail_tiles += (cls & Cfg::COL_PARTIAL) ? 1 : 0;
            if (++tiles_walked == num_tiles) {
                break;  // the core's last tile: its successor is never used
            }
            element_walk::step<R>(walk_idx, level, walk_extent, walk_delta, W, H);
        }
    }

    FORCE_INLINE uint32_t src_tile(const Pos& p) const {
        return p.m * src_tiles_per_matrix + (p.row / TILE_DIM) * src_tile_cols + p.col / TILE_DIM;
    }

    FORCE_INLINE void read_face(uint32_t tile, uint32_t face, const Pos& p, uint32_t dst) {
        const uint32_t valid = p.row / TILE_DIM + 1 == H_tile_rows ? H_last : TILE_DIM;
        const uint32_t first_row = (face / 2) * FACE_DIM;
        const uint32_t rows = valid - first_row < FACE_DIM ? valid - first_row : FACE_DIM;
        noc_async_read<tile_bytes>(acc->get_noc_addr(tile, face * face_bytes), dst, rows * face_row_bytes);
    }
    // make the source data at p resident for this epoch; NO_SLOT when every slot is held by this epoch
    FORCE_INLINE uint32_t stage(const Pos& p) {
        const uint32_t key = src_tile(p);
        uint32_t s = NO_SLOT;
        if (key == mru_key) {
            s = mru_slot;
        } else {
            // chained hash index over the slots: O(1) lookups whatever the occupancy (the scan below is O(n_used))
            const uint32_t b = bucket_of(key);
            for (uint32_t c = bucket_head[b]; c != 0; c = chain_next[c - 1]) {
                if (cache_key[c - 1] == key) {
                    s = c - 1;
                    break;
                }
            }
            if (s == NO_SLOT) {
                if (n_used < num_slots) {
                    s = n_used++;
                } else {
                    for (uint32_t i = 0; i < num_slots; ++i) {
                        const uint32_t v = victim;
                        victim = victim + 1 == num_slots ? 0 : victim + 1;
                        if (cache_epoch[v] != epoch) {
                            s = v;
                            break;
                        }
                    }
                    if (s == NO_SLOT) {
                        return NO_SLOT;
                    }
                    // unlink the evicted slot from its old key's chain
                    uint8_t* link = &bucket_head[bucket_of(cache_key[s])];
                    while (*link != s + 1) {
                        link = &chain_next[*link - 1];
                    }
                    *link = chain_next[s];
                }
                cache_key[s] = key;
                cache_faces[s] = 0;
                chain_next[s] = bucket_head[b];
                bucket_head[b] = s + 1;
            }
            mru_key = key;
            mru_slot = s;
        }
        // lazy faces: a face's valid rows are read on its first touch (a column gather reads one face of a tile)
        const uint32_t face = ((p.row / FACE_DIM) & 1) * 2 + ((p.col / FACE_DIM) & 1);
        if (!(cache_faces[s] & (1u << face))) {
            cache_faces[s] |= 1u << face;
            read_face(key, face, p, stage_base + s * tile_bytes + face * face_bytes);
        }
        cache_epoch[s] = epoch;
        return s;
    }

    // segments of `count` elements from p along the column step (the op's iterator); f returns false to stop
    template <typename F>
    FORCE_INLINE bool for_each_segment(Pos p, uint32_t count, F&& f) const {
        uint32_t done = 0;
        while (true) {
            uint32_t n = count - done;
            if (col_step.col != 0) {
                const uint32_t k = steps_in_face_col[p.col % FACE_DIM];
                n = k < n ? k : n;
                if (p.col + (n - 1) * col_step.col >= W) {
                    n = col_step.col == 1 ? W - p.col : (W - 1 - p.col) / col_step.col + 1;
                }
            }
            if (col_step.row != 0) {
                const uint32_t k = steps_in_face_row[p.row % FACE_DIM];
                n = k < n ? k : n;
                if (p.row + (n - 1) * col_step.row >= H) {
                    n = col_step.row == 1 ? H - p.row : (H - 1 - p.row) / col_step.row + 1;
                }
            }
            if (col_step.m != 0) {
                n = 1;
            }
            if (!f(p, done, n)) {
                return false;
            }
            done += n;
            if (done >= count) {
                return true;
            }
            p.col += n * col_step.col;
            p.row += n * col_step.row;
            p.m += n * col_step.m;
            if (p.col >= W) {
                p.col -= W;
                ++p.row;
            }
            if (p.row >= H) {
                p.row -= H;
                ++p.m;
            }
        }
    }

    // position this half's first unit of tile t (t == block_extent: past the block)
    FORCE_INLINE void unit_at_tile(Unit& u, uint32_t t, uint32_t block_extent, uint32_t half) const {
        for (; t < block_extent; ++t) {
            const uint32_t r0 = row_begin(t, half);
            const uint32_t r1 = row_end(t, half);
            if (r0 == r1) {
                continue;
            }
            u.t = t;
            u.r = r0;
            u.q = 0;
            u.r_end = r1;
            u.row_pos = cur[t];
            if (r0 == FACE_DIM) {
                advance(u.row_pos, face_row_step);
            } else {
                for (uint32_t r = 0; r < r0; ++r) {
                    advance(u.row_pos, row_step);
                }
            }
            return;
        }
        u.t = block_extent;
    }
    FORCE_INLINE void next(Unit& u, uint32_t block_extent, uint32_t half) const {
        if (u.q == 0 && cols_of(u.t) > FACE_DIM) {
            u.q = 1;
            return;
        }
        u.q = 0;
        if (++u.r < u.r_end) {
            advance(u.row_pos, row_step);
            return;
        }
        unit_at_tile(u, u.t + 1, block_extent, half);
    }

    struct NoHook {
        FORCE_INLINE void operator()() const {}
    };
    // gather this half's face rows of the block into its slots (block_base): epochs of plan / barrier / replay. The
    // first epoch's staging reads go out first; then this half's column tails and pre_barrier() (the caller's NoC
    // reads, e.g. the writer's zero fill) are issued, so they ride under the staging latency, and the first barrier
    // lands them all before any copy. Returns true when this half has no epoch: pre_barrier() then ran at the end and
    // the caller must barrier.
    template <typename PreBarrier = NoHook>
    FORCE_INLINE bool gather(uint32_t block_base, uint32_t block_extent, uint32_t half, PreBarrier&& pre_barrier = {}) {
        bool first_epoch = true;
        Unit u;
        unit_at_tile(u, 0, block_extent, half);
        const bool any_epoch = u.t < block_extent;
        while (u.t < block_extent) {
            ++epoch;
            uint32_t np = 0;
            while (u.t < block_extent) {
                const uint32_t np0 = np;
                const uint32_t dst = block_base + u.t * tile_bytes + in_tile_offset(u.r, u.q * FACE_DIM);
                Pos p = u.row_pos;
                if (u.q != 0) {
                    advance(p, face_col_step);
                }
                const uint32_t cols = cols_of(u.t);
                const uint32_t count = u.q != 0 ? cols - FACE_DIM : (cols < FACE_DIM ? cols : FACE_DIM);
                auto rec = [&](const Pos& sp, uint32_t first, uint32_t n) {
                    if (np == plan_cap) {
                        return false;
                    }
                    const uint32_t s = stage(sp);
                    if (s == NO_SLOT) {
                        return false;
                    }
                    plan_src[np] = stage_base + s * tile_bytes + in_tile_offset(sp.row % TILE_DIM, sp.col % TILE_DIM);
                    plan_dst[np] = dst + first * elem_bytes;
                    plan_n[np] = n;
                    ++np;
                    return true;
                };
                const bool fits = for_each_segment(p, count, rec);
                if (!fits) {
                    np = np0;
                    break;
                }
                next(u, block_extent, half);
            }
            ASSERT(np != 0);
            if (first_epoch) {
                // this half's column tails and the caller's hook, after the first staging reads (under their DRAM
                // latency) and before the first barrier, which lands them before any copy: tails write padding bytes
                // no copy touches, so no RISC store and NoC write meet unordered
                first_epoch = false;
                noc_async_read_set_state(get_noc_addr(MEM_ZEROS_BASE));
                zero_tails(block_base, block_extent, half);
                pre_barrier();
            }
            noc_async_read_barrier();
            l1_fence();
            for (uint32_t i = 0; i < np; ++i) {
                copy_segment<elem_bytes>(plan_src[i], segment_src_step, plan_dst[i], plan_n[i]);
            }
        }
        l1_fence();
        if (!any_epoch) {
            pre_barrier();
            return true;  // no epoch on this half (so no tails either): the hook's reads, if any, have not landed
        }
        return false;
    }

    // the start of class cls's page-suffix zero run (its last zero run, when that run ends the page); tile_bytes if
    // none
    FORCE_INLINE uint32_t pad_suffix(uint32_t cls) const {
        const tt_l1_ptr ClassRuns& runs = class_runs[cls - 1];
        if (runs.n_zero == 0) {
            return tile_bytes;
        }
        const uint32_t last = runs.zero[runs.n_zero - 1];
        const uint32_t start = partial_tile::run_start(last);
        return start + partial_tile::run_length(last) == tile_bytes ? start : tile_bytes;
    }
    // write bytes [sfx, tile_bytes) of the output page at page_noc from MEM_ZEROS, MEM_ZEROS_SIZE at a time
    FORCE_INLINE static void write_pad_suffix(uint64_t page_noc, uint32_t sfx) {
        for (uint32_t off = sfx; off < tile_bytes; off += MEM_ZEROS_SIZE) {
            const uint32_t n = tile_bytes - off < MEM_ZEROS_SIZE ? tile_bytes - off : MEM_ZEROS_SIZE;
            noc_async_write<MEM_ZEROS_SIZE>(MEM_ZEROS_BASE, page_noc + off, n);
        }
    }

    // column tails of this half's rows (the raw read state must point at MEM_ZEROS); returns whether any was issued
    FORCE_INLINE bool zero_tails(uint32_t block_base, uint32_t block_extent, uint32_t half) const {
        if (!tails.any || tail_tiles == 0) {
            return false;
        }
        bool issued = false;
        for (uint32_t t = 0; t < block_extent; ++t) {
            if (!(tile_class[t] & Cfg::COL_PARTIAL)) {
                continue;
            }
            const uint32_t row0 = block_base + t * tile_bytes + tails.in_row_offset;
            const uint32_t r1 = row_end(t, half);
            for (uint32_t r = row_begin(t, half); r < r1; ++r) {
                const uint32_t dst = row0 + (r / FACE_DIM) * 2 * face_bytes + (r & (FACE_DIM - 1)) * face_row_bytes;
                noc_async_read_with_state(MEM_ZEROS_BASE + (dst & (NOC_L1_READ_ALIGNMENT_BYTES - 1)), dst, tails.bytes);
                issued = true;
            }
        }
        return issued;
    }
};

}  // namespace element_segment
