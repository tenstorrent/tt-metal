// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm — the ONE shared definition of every rule the three kernels must agree on
// (op_design.md, "The channel-window rule" and "Mechanism caps"):
//   - the CB slots (mirrored by aten_batch_norm_program_descriptor.py),
//   - the tile cursor over a core's contiguous run of flattened x tiles (plane, channel, mask class),
//   - the channel-window rule (which parameter pages a window stages, when a window opens),
//   - the slot layout of a staged parameter row and of the fp32 table / save-value pages,
//   - the save windows of a save-owner core,
//   - the valid face-row read runs of an edge tile (reader) and the class extents.
// Reader, compute and writer include this header, so every push/wait count derives from the same
// function of the same CT/RT args.

#pragma once

#include <cstdint>

#include "aten_batch_norm_args.hpp"

namespace bn {

// ---- CB slots (semantic names; op_design.md "Circular Buffers"; ids from aten_batch_norm_args.hpp) ----
namespace abn_cb = ::aten_batch_norm::cb;
constexpr uint32_t cb_x_tiles = abn_cb::X_TILES;                        // reader -> compute: x tiles
constexpr uint32_t cb_out_tiles = abn_cb::OUT_TILES;                    // compute -> writer: out tiles
constexpr uint32_t cb_param_rows = abn_cb::PARAM_ROWS;                  // reader -> compute: parameter row-0 chunks
constexpr uint32_t cb_channel_scale = abn_cb::CHANNEL_SCALE;            // compute -> compute: fp32 table, scale[c]
constexpr uint32_t cb_channel_shift = abn_cb::CHANNEL_SHIFT;            // compute -> compute: fp32 table, shift[c]
constexpr uint32_t cb_save_rows = abn_cb::SAVE_ROWS;                    // reader -> compute (eval): rm / rv save rows
constexpr uint32_t cb_save_mean_values = abn_cb::SAVE_MEAN_VALUES;      // compute -> writer: float32(running_mean[c])
constexpr uint32_t cb_save_invstd_values = abn_cb::SAVE_INVSTD_VALUES;  // compute -> writer: rsqrt(rv[c]+eps)
constexpr uint32_t cb_save_tiles = abn_cb::SAVE_TILES;                  // writer scratch: save_mean + save_invstd tile
// Training regimes only:
constexpr uint32_t cb_stat_partials = abn_cb::STAT_PARTIALS;      // per-lane fp32 sums S1, S2
constexpr uint32_t cb_moments_raw = abn_cb::MOMENTS_RAW;          // S1 / n, S2 / n
constexpr uint32_t cb_moments = abn_cb::MOMENTS;                  // mean, biased var
constexpr uint32_t cb_channel_scalars = abn_cb::CHANNEL_SCALARS;  // scale, shift of one channel
constexpr uint32_t cb_gather_values = abn_cb::GATHER_VALUES;      // compute -> writer: mean, invstd[, rm, rv]
constexpr uint32_t cb_stat_gather = abn_cb::STAT_GATHER;          // writer L1 region, written remotely
constexpr uint32_t cb_stat_rows = abn_cb::STAT_ROWS;              // writer scratch: record + running-stat chunks
// BatchNorm1d layouts only:
constexpr uint32_t cb_operand_scale = abn_cb::OPERAND_SCALE;  // block scale replicated over the tile
constexpr uint32_t cb_operand_shift = abn_cb::OPERAND_SHIFT;  // block shift replicated over the tile
constexpr uint32_t cb_sample_shift = abn_cb::SAMPLE_SHIFT;    // (train) a sample of each channel, replicated
// train_split_combine only:
constexpr uint32_t cb_moments_inbox = abn_cb::MOMENTS_INBOX;  // root's inbox of slice moments
constexpr uint32_t cb_scalars_inbox = abn_cb::SCALARS_INBOX;  // slice core's inbox of (scale, shift)
constexpr uint32_t cb_moments_sum = abn_cb::MOMENTS_SUM;      // writer -> compute: summed slice moments
constexpr uint32_t cb_part_scalars = abn_cb::PART_SCALARS;    // writer -> compute: per-slice (scale, shift)
constexpr uint32_t cb_samples = abn_cb::SAMPLES;              // reader -> compute: per-slice shift samples
// eval_rowcol multicast only: the injector's landing slots.
constexpr uint32_t cb_param_landing = abn_cb::PARAM_LANDING;
constexpr uint32_t SPLIT_RECORD_BYTES = ::aten_batch_norm::sizes::SPLIT_RECORD_BYTES;  // one inbox record

// ---- x layouts (op_design.md regimes; mirrored by the host as LAYOUT_*) ----
// outer       — channel_dim outer (rank >= 4): every tile holds one channel; plane = one (n, c) image of
//               plane_tiles tiles, its channel = plane % C.
// last        — (N, C): a channel is a tile column. The work unit is a 32-channel block = one tile column;
//               "plane" = the block's whole tile column (plane_tiles = Nt, one image), the tile inside it = tile
//               row nt. The walk is column-major, so a core's run stays on few blocks (operand tiles reused down
//               the column); x's page of (unit c, tile l) is l * units + c.
// second_last — (N, C, L): a channel is a tile row. "plane" = one tile row of Lt tiles (plane_tiles = Lt), its
//               unit = tile row ct, the tile inside the plane = tile column lt.
// In every layout the kernels' "channel" axis is the unit axis (C for outer, Ct = ceil(C / 32) blocks for
// last / second_last); x's page of (image n, unit c, tile l) is (n * units + c) * plane_tiles + l except for last
// (x_page).
constexpr uint32_t LAYOUT_OUTER = 0;
constexpr uint32_t LAYOUT_LAST = 1;
constexpr uint32_t LAYOUT_SECOND_LAST = 2;

// ---- tile geometry ----
constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_ELEMS = FACE_DIM * FACE_DIM;  // 256
constexpr uint32_t TILE_ELEMS = TILE_DIM * TILE_DIM;  // 1024 (also uint32s per fp32 page)
// Training (channels outer): bn::ChannelDerive writes a channel's six scalars as lane 0 of the first six SFPU vectors
// of one fp32 DEST tile (vector k = face rows 4 (k / 2) .., columns of parity k % 2), packed whole into
// cb_channel_scalars and cb_gather_values: value k is word derive_word(k) of the packed page. The first four are the
// group writer's record, in record order.
constexpr uint32_t DERIVE_MEAN = 0;
constexpr uint32_t DERIVE_INVSTD = 1;
constexpr uint32_t DERIVE_RMEAN = 2;  // running_mean + m (mean - running_mean)   (train)
constexpr uint32_t DERIVE_RVAR = 3;   // running_var + m (var n / (n - 1) - running_var)
constexpr uint32_t DERIVE_SCALE = 4;  // [weight *] invstd
constexpr uint32_t DERIVE_SHIFT = 5;  // [bias -] mean * scale
constexpr uint32_t DERIVE_VALUES = 6;
constexpr uint32_t derive_word(uint32_t k) { return (k / 2) * 4 * FACE_DIM + k % 2; }
constexpr uint32_t CHANNELS_PER_PAGE = TILE_DIM;  // a (C,) tensor holds 32 channels in row 0 of a page
constexpr uint32_t CHANNELS_PER_SLOT = FACE_DIM;  // one staged slot = one face row = 16 channels
// cb_save_tiles: page 0 save_mean, page 1 save_invstd.
constexpr uint32_t SAVE_SCRATCH_PAGES = ::aten_batch_norm::sizes::SAVE_SCRATCH_PAGES;
// cb_save_rows (eval): the staging areas of a save window, table_tiles pages each: running_mean, then running_var.
constexpr uint32_t SAVE_ROWS_PARAMS = ::aten_batch_norm::sizes::SAVE_ROWS_PARAMS;
constexpr uint32_t SAVE_ROWS_RMEAN = 0;
constexpr uint32_t SAVE_ROWS_RVAR = 1;
// Training: the per-channel statistics travel to the 32-channel group writer (the owner of channel 32g)
// as one 16-B record per channel: fp32 {mean, invstd, running_mean_new, running_var_new}.
// (SAVE_SCRATCH_PAGES, SAVE_ROWS_PARAMS, STAT_PARTIAL_PAGES, GROUP_CHANNELS, the record sizes and SPLIT_RECORD_BYTES
// come from aten_batch_norm_args.hpp, which the program factory sizes the circular buffers by.)
constexpr uint32_t STAT_PARTIAL_PAGES = ::aten_batch_norm::sizes::STAT_PARTIAL_PAGES;
constexpr uint32_t GROUP_CHANNELS = ::aten_batch_norm::sizes::GROUP_CHANNELS;
constexpr uint32_t RECORD_WORDS = ::aten_batch_norm::sizes::RECORD_WORDS;
constexpr uint32_t RECORD_BYTES = ::aten_batch_norm::sizes::RECORD_BYTES;
constexpr uint32_t GROUP_RECORD_BYTES = ::aten_batch_norm::sizes::GROUP_RECORD_BYTES;  // one cb_stat_gather page

// Mask class of a tile: 0 interior, 1 last tile column of a plane with column padding,
// 2 last tile row with row padding, 3 both.
constexpr uint32_t CLASS_COL_BIT = 1;
constexpr uint32_t CLASS_ROW_BIT = 2;

// ---- the channel window ----
struct ChannelWindow {
    uint32_t lo;        // first channel (inclusive)
    uint32_t hi;        // last channel (inclusive)
    uint32_t pt_lo;     // first parameter page staged
    uint32_t pt_count;  // parameter pages staged (2 slots each)
};

// Window opened at a plane of channel `c` with `planes_remaining` planes left in the core's run
// (that plane included). Full table when the rest of the run covers every channel and fits;
// otherwise [c, min(C-1, c + planes_remaining - 1, page_start(c) + window_channels_max - 1)].
inline ChannelWindow open_channel_window(
    uint32_t c, uint32_t planes_remaining, uint32_t num_channels, uint32_t window_channels_max) {
    ChannelWindow w;
    if (planes_remaining >= num_channels && num_channels <= window_channels_max) {
        w.lo = 0;
        w.hi = num_channels - 1;
    } else {
        uint32_t hi = num_channels - 1;
        const uint32_t run_hi = c + planes_remaining - 1;
        if (run_hi < hi) {
            hi = run_hi;
        }
        const uint32_t cap_hi = CHANNELS_PER_PAGE * (c / CHANNELS_PER_PAGE) + window_channels_max - 1;
        if (cap_hi < hi) {
            hi = cap_hi;
        }
        w.lo = c;
        w.hi = hi;
    }
    w.pt_lo = w.lo / CHANNELS_PER_PAGE;
    w.pt_count = w.hi / CHANNELS_PER_PAGE - w.pt_lo + 1;
    return w;
}

inline bool window_contains(const ChannelWindow& w, uint32_t c) { return c >= w.lo && c <= w.hi; }

// Staged slot of channel c relative to a window whose first staged page is `pt_lo`:
// slot 2j holds face-0 row 0 (channels 32j..32j+15) of staged page j, slot 2j+1 face-1 row 0.
inline uint32_t staged_slot(uint32_t pt_lo, uint32_t c) { return (c - CHANNELS_PER_PAGE * pt_lo) / CHANNELS_PER_SLOT; }

// Element index of channel c in the staging pages and (elementwise, same index) in the fp32
// table / save-value pages: page e / TILE_ELEMS, uint32 offset e % TILE_ELEMS of an fp32 page.
inline uint32_t window_element(uint32_t pt_lo, uint32_t c, uint32_t slot_elems) {
    return staged_slot(pt_lo, c) * slot_elems + c % CHANNELS_PER_SLOT;
}

// Staging pages a window of `pt_count` parameter pages actually fills (2 slots per page). The CBs are
// still pushed / popped in their nominal table_tiles quantum (ring-wrap rule); only these pages are
// computed and read.
inline uint32_t staged_tiles(uint32_t pt_count, uint32_t slots_per_stage_tile) {
    return (2 * pt_count + slots_per_stage_tile - 1) / slots_per_stage_tile;
}

// ---- save windows (owner cores only) ----
inline uint32_t num_save_windows(uint32_t save_count, uint32_t window_param_tiles_max) {
    return (save_count + window_param_tiles_max - 1) / window_param_tiles_max;
}
inline uint32_t save_window_pt_lo(uint32_t save_lo, uint32_t sw, uint32_t window_param_tiles_max) {
    return save_lo + sw * window_param_tiles_max;
}
inline uint32_t save_window_pt_count(uint32_t save_count, uint32_t sw, uint32_t window_param_tiles_max) {
    const uint32_t left = save_count - sw * window_param_tiles_max;
    return left < window_param_tiles_max ? left : window_param_tiles_max;
}

// ---- cursor over a core's contiguous run of flattened x tiles ----
// x pages are row-major over (n, c, d, ht, wt): plane p = t / plane_tiles has channel p % C, and a
// plane holds D (ht, wt) grids of Ht x Wt tiles.
struct TileCursor {
    uint32_t plane_tiles;
    uint32_t num_channels;
    uint32_t ht_tiles;
    uint32_t wt_tiles;
    bool row_pad;
    bool col_pad;
    uint32_t p;   // plane index
    uint32_t c;   // channel of the plane
    uint32_t l;   // tile index inside the plane
    uint32_t ht;  // tile row inside the (H, W) grid
    uint32_t wt;  // tile column inside the (H, W) grid

    inline void init(
        uint32_t plane_tiles_,
        uint32_t num_channels_,
        uint32_t ht_tiles_,
        uint32_t wt_tiles_,
        bool row_pad_,
        bool col_pad_,
        uint32_t t) {
        plane_tiles = plane_tiles_;
        num_channels = num_channels_;
        ht_tiles = ht_tiles_;
        wt_tiles = wt_tiles_;
        row_pad = row_pad_;
        col_pad = col_pad_;
        p = t / plane_tiles;
        l = t - p * plane_tiles;
        c = p % num_channels;
        const uint32_t hw = l % (ht_tiles * wt_tiles);
        ht = hw / wt_tiles;
        wt = hw - ht * wt_tiles;
    }

    inline uint32_t tile_class() const {
        return ((row_pad && ht == ht_tiles - 1) ? CLASS_ROW_BIT : 0u) |
               ((col_pad && wt == wt_tiles - 1) ? CLASS_COL_BIT : 0u);
    }

    inline bool at_plane_start() const { return l == 0; }

    inline void advance() {
        ++l;
        if (l == plane_tiles) {
            l = 0;
            ++p;
            ++c;
            if (c == num_channels) {
                c = 0;
            }
            ht = 0;
            wt = 0;
            return;
        }
        ++wt;
        if (wt == wt_tiles) {
            wt = 0;
            ++ht;
            if (ht == ht_tiles) {
                ht = 0;
            }
        }
    }
};

// A window opens at the run's first tile and at every plane start whose channel lies outside the
// current window (op_design.md "The channel-window rule").
inline bool window_opens_here(const TileCursor& cur, bool run_first, bool have_window, const ChannelWindow& w) {
    return (run_first || cur.at_plane_start()) && (!have_window || !window_contains(w, cur.c));
}

// Mask class of a tile in `layout`. outer: its position in the (H, W) tile grid (the cursor's own rule).
// last: rows = the plane's tiles (the last tile row padded when N % 32 != 0), columns = units (the last tile
// column padded when C % 32 != 0). second_last: rows = units (the last tile row padded when C % 32 != 0),
// columns = the plane's tiles (the last tile column padded when L % 32 != 0). unit: the tile's unit (a flattened
// cursor's cur.c; for a one-unit cursor the caller's unit).
template <uint32_t layout>
inline uint32_t layout_tile_class(const TileCursor& cur, uint32_t unit, uint32_t num_units) {
    if constexpr (layout == LAYOUT_OUTER) {
        return cur.tile_class();
    } else if constexpr (layout == LAYOUT_LAST) {
        return ((cur.row_pad && cur.l == cur.plane_tiles - 1) ? CLASS_ROW_BIT : 0u) |
               ((cur.col_pad && unit == num_units - 1) ? CLASS_COL_BIT : 0u);
    } else {
        return ((cur.row_pad && unit == num_units - 1) ? CLASS_ROW_BIT : 0u) |
               ((cur.col_pad && cur.l == cur.plane_tiles - 1) ? CLASS_COL_BIT : 0u);
    }
}

// x's page of (image img, unit, tile l): the planes are contiguous runs of pages except for last, whose plane
// (a block's tile column) is strided by the number of blocks.
template <uint32_t layout>
inline uint32_t x_page(uint32_t img, uint32_t unit, uint32_t l, uint32_t num_units, uint32_t plane_tiles) {
    if constexpr (layout == LAYOUT_LAST) {
        return l * num_units + unit;
    } else {
        return (img * num_units + unit) * plane_tiles + l;
    }
}

// last / second_last: the window of 32-channel blocks resident on a core (one staging page, one table page and
// one operand tile pair per block: block b is parameter page b). Full table when the rest of the run covers every
// block and they fit; otherwise [b, min(units - 1, b + planes_remaining - 1, b + window_units_max - 1)].
inline ChannelWindow open_block_window(
    uint32_t b, uint32_t planes_remaining, uint32_t num_units, uint32_t window_units_max) {
    ChannelWindow w;
    if (planes_remaining >= num_units && num_units <= window_units_max) {
        w.lo = 0;
        w.hi = num_units - 1;
    } else {
        uint32_t hi = num_units - 1;
        if (b + planes_remaining - 1 < hi) {
            hi = b + planes_remaining - 1;
        }
        if (b + window_units_max - 1 < hi) {
            hi = b + window_units_max - 1;
        }
        w.lo = b;
        w.hi = hi;
    }
    w.pt_lo = w.lo;
    w.pt_count = w.hi - w.lo + 1;
    return w;
}

// The window rule of a layout: channels (slot layout) for outer, 32-channel blocks for last / second_last.
template <uint32_t layout>
inline ChannelWindow open_window(uint32_t c, uint32_t planes_remaining, uint32_t num_units, uint32_t window_max) {
    if constexpr (layout == LAYOUT_OUTER) {
        return open_channel_window(c, planes_remaining, num_units, window_max);
    } else {
        return open_block_window(c, planes_remaining, num_units, window_max);
    }
}

// Staging / table pages a window fills: two 16-channel slots per parameter page (outer), one page per block
// (last / second_last).
template <uint32_t layout>
inline uint32_t window_tiles(uint32_t pt_count, uint32_t slots_per_stage_tile) {
    if constexpr (layout == LAYOUT_OUTER) {
        return staged_tiles(pt_count, slots_per_stage_tile);
    } else {
        return pt_count;
    }
}

// last / second_last: uint32 index, inside an fp32 tile, of lane k (channel 32 b + k) of a block's vector — row 0
// (last: face 0 row 0 lanes 0..15, face 1 row 0 lanes 16..31) or column 0 (second_last: face 0 rows 0..15, face 2
// rows 0..15).
template <uint32_t layout>
inline uint32_t vec_lane_word(uint32_t k) {
    if constexpr (layout == LAYOUT_LAST) {
        return k < FACE_DIM ? k : FACE_ELEMS + (k - FACE_DIM);
    } else {
        return k < FACE_DIM ? k * FACE_DIM : 2 * FACE_ELEMS + (k - FACE_DIM) * FACE_DIM;
    }
}

// ---- valid region of a tile class ----
inline uint32_t class_valid_rows(uint32_t cls, uint32_t h_valid_last) {
    return (cls & CLASS_ROW_BIT) ? h_valid_last : TILE_DIM;
}
inline uint32_t class_valid_cols(uint32_t cls, uint32_t w_valid_last) {
    return (cls & CLASS_COL_BIT) ? w_valid_last : TILE_DIM;
}

// ---- face-row read runs of one tile (reader) ----
// Every run starts at a face boundary (0, 1, 2, 3 face_bytes: multiples of 64 B), so the local and
// DRAM addresses agree modulo the 64-B Blackhole DRAM read alignment. Unread bytes of the slot are
// padding positions only, removed by the compute-side positional select.
struct ReadRuns {
    uint32_t count;
    uint32_t offset[4];
    uint32_t size[4];
};

inline ReadRuns tile_read_runs(
    uint32_t cls, uint32_t h_valid_last, uint32_t w_valid_last, uint32_t elem_bytes, bool read_valid_rows) {
    ReadRuns runs{};
    const uint32_t face_row_bytes = FACE_DIM * elem_bytes;
    const uint32_t face_bytes = FACE_ELEMS * elem_bytes;
    if (cls == 0 || !read_valid_rows) {
        runs.count = 1;
        runs.offset[0] = 0;
        runs.size[0] = 4 * face_bytes;
        return runs;
    }
    const uint32_t hv = class_valid_rows(cls, h_valid_last);
    const uint32_t wv = class_valid_cols(cls, w_valid_last);
    const uint32_t rows_top = hv < FACE_DIM ? hv : FACE_DIM;
    const uint32_t rows_bottom = hv > FACE_DIM ? hv - FACE_DIM : 0;
    const bool right = wv > FACE_DIM;
    // Candidate segments in address order: face 0, face 1, face 2, face 3.
    uint32_t seg_off[4];
    uint32_t seg_size[4];
    uint32_t n = 0;
    seg_off[n] = 0;
    seg_size[n++] = rows_top * face_row_bytes;
    if (right) {
        seg_off[n] = face_bytes;
        seg_size[n++] = rows_top * face_row_bytes;
    }
    if (rows_bottom > 0) {
        seg_off[n] = 2 * face_bytes;
        seg_size[n++] = rows_bottom * face_row_bytes;
        if (right) {
            seg_off[n] = 3 * face_bytes;
            seg_size[n++] = rows_bottom * face_row_bytes;
        }
    }
    // Merge contiguous segments (a full face followed by the next face).
    runs.count = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (runs.count > 0 && runs.offset[runs.count - 1] + runs.size[runs.count - 1] == seg_off[i]) {
            runs.size[runs.count - 1] += seg_size[i];
        } else {
            runs.offset[runs.count] = seg_off[i];
            runs.size[runs.count] = seg_size[i];
            ++runs.count;
        }
    }
    return runs;
}

}  // namespace bn
