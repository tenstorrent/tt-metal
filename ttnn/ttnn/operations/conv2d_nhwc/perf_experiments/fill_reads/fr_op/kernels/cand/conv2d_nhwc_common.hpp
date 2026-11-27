// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d_nhwc — block-schedule arithmetic shared by the reader and the compute kernel.
//
// Single source for the m-block decode and the R1 window-fill extent. With TILE-layout input
// (design regime R12) the compute kernel untilizes exactly the input tile-blocks the reader
// fetches for a window fill, so both sides must derive that count from the same function.

#pragma once

#include <cstdint>

#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

// Stage zones (permanent, Perf 1). Per-unit / per-fill zones are always on (MaybeDeviceZoneScope).
// Per-K-block zones sit in a loop that runs up to hundreds of times per core and, under the device
// profiler, each execution costs markers + cycles (measured: conv2d-031 6.93 -> 7.64 us, conv2d-012
// 20.3 -> 24.7 us with them always on), so they are opt-in: the host defines CONV2D_NHWC_KB_ZONES when
// TT_CONV2D_NHWC_KB_ZONES=1 is set. Free either way when the profiler is off.
#ifdef CONV2D_NHWC_KB_ZONES
#define ConvKBlockZone(name) MaybeDeviceZoneScope(name)
#else
#define ConvKBlockZone(name)
#endif

namespace conv2d_nhwc {

constexpr uint32_t c_img_h = get_named_compile_time_arg_val("img_h");
constexpr uint32_t c_img_w = get_named_compile_time_arg_val("img_w");
constexpr uint32_t c_out_h = get_named_compile_time_arg_val("out_h");
constexpr uint32_t c_out_w = get_named_compile_time_arg_val("out_w");
constexpr uint32_t c_k_h = get_named_compile_time_arg_val("k_h");
constexpr uint32_t c_k_w = get_named_compile_time_arg_val("k_w");
constexpr uint32_t c_s_h = get_named_compile_time_arg_val("s_h");
constexpr uint32_t c_s_w = get_named_compile_time_arg_val("s_w");
constexpr int32_t c_pad_t = get_named_compile_time_arg_val("pad_t");
constexpr int32_t c_pad_l = get_named_compile_time_arg_val("pad_l");
constexpr uint32_t c_d_h = get_named_compile_time_arg_val("d_h");
constexpr uint32_t c_d_w = get_named_compile_time_arg_val("d_w");
constexpr uint32_t c_block_h_out = get_named_compile_time_arg_val("block_h_out");
constexpr uint32_t c_block_w_out = get_named_compile_time_arg_val("block_w_out");
constexpr uint32_t c_num_h_blks = get_named_compile_time_arg_val("num_h_blks");
constexpr uint32_t c_num_w_blks = get_named_compile_time_arg_val("num_w_blks");
constexpr uint32_t c_num_bands = get_named_compile_time_arg_val("num_bands");
constexpr uint32_t c_num_n_blocks = get_named_compile_time_arg_val("num_n_blocks");
// Padding mode (op padding_mode): 0 zeros, 1 reflect, 2 replicate, 3 circular. Non-zero modes read
// the mapped in-bounds coordinate instead of a zero copy, in every gather path.
constexpr uint32_t PAD_ZEROS = 0, PAD_REFLECT = 1, PAD_REPLICATE = 2, PAD_CIRCULAR = 3;
constexpr uint32_t c_pad_mode = get_named_compile_time_arg_val("pad_mode");

// Out-of-bounds image coordinate x (in [-pad, dim + pad)) -> the in-bounds coordinate it reads
// under c_pad_mode (torch semantics: reflect excludes the edge, circular wraps once). Identity for
// in-bounds x; never called with PAD_ZEROS for an out-of-bounds x.
// Bank-run pointwise gather (host knob BANK_RUN_GATHER, CT bank_run). For a 1x1 / stride-1 / unpadded
// conv over a DRAM-interleaved RM tensor, an m-block's pixels are consecutive pages P0 .. P0+valid_px-1,
// and pages P0+g, P0+g+B, P0+g+2B, ... (B = DRAM banks) are contiguous in one bank. The block's matmul
// rows are therefore laid out bank-major: group g (local pixels j = g + k*B) occupies rows
// [row0, row0 + count) in k order. The reader fetches each group with ONE DRAM read and the writer
// stores each group's output rows with one write per tile-row segment. Rows are independent in the
// matmul, so the permutation is invisible to compute; reader and writer share this one map.
constexpr bool c_bank_run = get_named_compile_time_arg_val("bank_run") != 0;

struct BankGroup {
    uint32_t row0, count;
};

template <uint32_t banks>
inline BankGroup bank_group(uint32_t valid_px, uint32_t g) {
    const uint32_t full = valid_px / banks;
    const uint32_t rem = valid_px - full * banks;
    return {g * full + (g < rem ? g : rem), full + (g < rem ? 1u : 0u)};
}

inline uint32_t map_coord(int32_t x, uint32_t dim) {
    const int32_t d = static_cast<int32_t>(dim);
    if (x >= 0 && x < d) {
        return static_cast<uint32_t>(x);
    }
    if constexpr (c_pad_mode == PAD_REFLECT) {
        return static_cast<uint32_t>(x < 0 ? -x : 2 * (d - 1) - x);
    } else if constexpr (c_pad_mode == PAD_CIRCULAR) {
        return static_cast<uint32_t>(x < 0 ? x + d : x - d);
    } else {  // replicate (clamp)
        return x < 0 ? 0u : static_cast<uint32_t>(d - 1);
    }
}

struct MBlock {
    uint32_t n, h0, w0, valid_h, valid_w;
};

// fill_reads bench: mb_wfast orders m-blocks (n, h_blk, w_blk) -- raster order of the input, so a
// core's units read the height shards around its own (the shard order is the input's raster order).
constexpr bool c_mb_wfast = get_named_compile_time_arg_val("mb_wfast") != 0;

struct HW {
    uint32_t n, h_blk, w_blk;
};
inline HW split_m_block(uint32_t m_block) {
    HW r;
    if constexpr (c_mb_wfast) {
        r.w_blk = m_block % c_num_w_blks;
        const uint32_t rest = m_block / c_num_w_blks;
        r.h_blk = rest % c_num_h_blks;
        r.n = rest / c_num_h_blks;
    } else {
        r.h_blk = m_block % c_num_h_blks;
        const uint32_t rest = m_block / c_num_h_blks;
        r.w_blk = rest % c_num_w_blks;
        r.n = rest / c_num_w_blks;
    }
    return r;
}

inline MBlock decode_m_block(uint32_t m_block) {
    const HW hw = split_m_block(m_block);
    const uint32_t h_blk = hw.h_blk;
    const uint32_t w_blk = hw.w_blk;
    MBlock mb;
    mb.n = hw.n;
    mb.h0 = h_blk * c_block_h_out;
    mb.w0 = w_blk * c_block_w_out;
    mb.valid_h = (c_out_h - mb.h0) < c_block_h_out ? (c_out_h - mb.h0) : c_block_h_out;
    mb.valid_w = (c_out_w - mb.w0) < c_block_w_out ? (c_out_w - mb.w0) : c_block_w_out;
    return mb;
}

inline uint32_t unit_m_block(uint32_t unit) { return unit / c_num_n_blocks / c_num_bands; }

// fill_reads bench: TILE-input window fills (untilize_into_window only) visit their window rows rotated
// by (m_block * fill_rot) % need_rows, so cores filling at the same time hit different source shards.
// Writer (read order) and compute (untilize order) share this map.
constexpr uint32_t c_fill_rot = get_named_compile_time_arg_val("fill_rot");
constexpr bool c_fill_rot_on = c_fill_rot != 0 && get_named_compile_time_arg_val("untilize_into_window") != 0;
inline uint32_t fill_row(uint32_t r, uint32_t unit, uint32_t need_rows) {
    if constexpr (c_fill_rot_on) {
        const uint32_t rot = (unit_m_block(unit) * c_fill_rot) % need_rows;
        const uint32_t x = r + rot;
        return x >= need_rows ? x - need_rows : x;
    }
    return r;
}

// A unit refills the window iff its (m_block, band) differs from the previous unit's on this
// core: the first unit, or whenever n_block wraps to 0 (units are n-block fastest).
inline bool unit_fills_window(uint32_t unit, uint32_t local_index) {
    return local_index == 0 || (unit % c_num_n_blocks) == 0;
}

// R1 window extent of an m-block: window rows [0, need_rows) map to image rows ih_base + r, of
// which [r_a, r_b) are inside the image; window cols [c_a, c_b) are the in-image columns.
struct FillExtent {
    int32_t ih_base, iw_base;
    uint32_t need_rows, need_cols;
    uint32_t r_a, r_b, c_a, c_b;
};

inline FillExtent fill_extent(const MBlock& mb) {
    FillExtent f;
    f.ih_base = static_cast<int32_t>(mb.h0 * c_s_h) - c_pad_t;
    f.iw_base = static_cast<int32_t>(mb.w0 * c_s_w) - c_pad_l;
    f.need_rows = (mb.valid_h - 1) * c_s_h + (c_k_h - 1) * c_d_h + 1;
    f.need_cols = (mb.valid_w - 1) * c_s_w + (c_k_w - 1) * c_d_w + 1;
    f.c_a = f.iw_base < 0 ? static_cast<uint32_t>(-f.iw_base) : 0;
    const int32_t c_b_s = static_cast<int32_t>(c_img_w) - f.iw_base;
    f.c_b = c_b_s < 0 ? 0 : static_cast<uint32_t>(c_b_s);
    if (f.c_b > f.need_cols) {
        f.c_b = f.need_cols;
    }
    f.r_a = f.ih_base < 0 ? static_cast<uint32_t>(-f.ih_base) : 0;
    const int32_t r_b_s = static_cast<int32_t>(c_img_h) - f.ih_base;
    f.r_b = r_b_s < 0 ? 0 : static_cast<uint32_t>(r_b_s);
    if (f.r_b > f.need_rows) {
        f.r_b = f.need_rows;
    }
    if (f.r_a > f.r_b) {
        f.r_a = f.r_b;
    }
    return f;
}

// TILE input (R12): the window fill fetches, per in-image window row, the input tile-rows (32
// image columns each) overlapping the in-image columns: [wt_lo, wt_hi].
struct FillTiles {
    uint32_t wt_lo, wt_hi;    // inclusive; empty when count == 0
    uint32_t count;           // untilize blocks of this fill
    uint32_t col_lo, col_hi;  // fill_reads bench: image columns the fill actually needs (inclusive)
};

// With a non-zero padding mode every window row and column reads a (mapped) image pixel: all
// need_rows rows are fetched, and the tile range also covers the mapped out-of-bounds columns.
inline FillTiles fill_tiles(const FillExtent& f) {
    FillTiles t{0, 0, 0, 0, 0};
    if constexpr (c_pad_mode == PAD_ZEROS) {
        if (f.c_a < f.c_b && f.r_a < f.r_b) {
            t.wt_lo = static_cast<uint32_t>(f.iw_base + static_cast<int32_t>(f.c_a)) / 32;
            t.wt_hi = static_cast<uint32_t>(f.iw_base + static_cast<int32_t>(f.c_b) - 1) / 32;
            t.count = (f.r_b - f.r_a) * (t.wt_hi - t.wt_lo + 1);
            t.col_lo = static_cast<uint32_t>(f.iw_base + static_cast<int32_t>(f.c_a));
            t.col_hi = static_cast<uint32_t>(f.iw_base + static_cast<int32_t>(f.c_b) - 1);
        }
    } else {
        uint32_t lo = 0xFFFFFFFFu, hi = 0;
        for (uint32_t c = 0; c < f.need_cols; ++c) {
            if (c == f.c_a && f.c_a < f.c_b) {
                c = f.c_b - 1;  // in-image run: only its ends matter
                const uint32_t a = static_cast<uint32_t>(f.iw_base + static_cast<int32_t>(f.c_a));
                lo = a < lo ? a : lo;
                hi = (a + f.c_b - f.c_a - 1) > hi ? (a + f.c_b - f.c_a - 1) : hi;
                continue;
            }
            const uint32_t m = map_coord(f.iw_base + static_cast<int32_t>(c), c_img_w);
            lo = m < lo ? m : lo;
            hi = m > hi ? m : hi;
        }
        t.wt_lo = lo / 32;
        t.wt_hi = hi / 32;
        t.count = f.need_rows * (t.wt_hi - t.wt_lo + 1);
        t.col_lo = lo;
        t.col_hi = hi;
    }
    return t;
}

// fill_reads bench: the FIRST fill of a core is split across both data-movement RISCs (two NoCs): the
// writer reads blocks [0, half), the reader [half, count) into the same ring slots and hands each of its
// batches to the writer (the sole cb_input_tiles producer) through a token CB. half is a multiple of the
// writer batch so both sides cut batches at the same block indices. Only when the fill fits the ring.
constexpr bool c_fill_split = get_named_compile_time_arg_val("fill_split") != 0;
inline uint32_t split_half(uint32_t count, uint32_t wfb) { return (count / 2 / wfb) * wfb; }

}  // namespace conv2d_nhwc
