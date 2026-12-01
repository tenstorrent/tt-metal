// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_conv2d — block-schedule arithmetic shared by the reader and the compute kernel.
//
// Single source for the m-block decode and the R1 window-fill extent. With TILE-layout input
// (design regime R12) the compute kernel untilizes exactly the input tile-blocks the reader
// fetches for a window fill, so both sides must derive that count from the same function.

#pragma once

#include <cstdint>

#include "ttnn/ttnn/operations/gen_conv2d/perf_experiments/shard_local/kernels/gen_conv2d_zones.hpp"

// Stage zones (permanent, Perf 1). Per-unit / per-fill zones are always on (MaybeDeviceZoneScope).
// Per-K-block zones sit in a loop that runs up to hundreds of times per core and, under the device
// profiler, each execution costs markers + cycles (measured: conv2d-031 6.93 -> 7.64 us, conv2d-012
// 20.3 -> 24.7 us with them always on), so they are opt-in: the host defines GEN_CONV2D_KB_ZONES when
// TT_GEN_CONV2D_KB_ZONES=1 is set. Free either way when the profiler is off.
#ifdef GEN_CONV2D_KB_ZONES
#define ConvKBlockZone(name) MaybeDeviceZoneScope(name)
#else
#define ConvKBlockZone(name)
#endif

namespace gen_conv2d {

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

// shard_local: CT unit_order_w = 1 orders m-blocks w-fastest (row-major over the output), so a core's
// consecutive units are horizontally adjacent and follow the row-major HEIGHT shard order.
constexpr bool c_unit_order_w = get_named_compile_time_arg_val("unit_order_w") != 0;

inline MBlock decode_m_block(uint32_t m_block) {
    uint32_t h_blk, w_blk, n;
    if constexpr (c_unit_order_w) {
        w_blk = m_block % c_num_w_blks;
        const uint32_t rest = m_block / c_num_w_blks;
        h_blk = rest % c_num_h_blks;
        n = rest / c_num_h_blks;
    } else {
        h_blk = m_block % c_num_h_blks;
        const uint32_t rest = m_block / c_num_h_blks;
        w_blk = rest % c_num_w_blks;
        n = rest / c_num_w_blks;
    }
    MBlock mb;
    mb.n = n;
    mb.h0 = h_blk * c_block_h_out;
    mb.w0 = w_blk * c_block_w_out;
    mb.valid_h = (c_out_h - mb.h0) < c_block_h_out ? (c_out_h - mb.h0) : c_block_h_out;
    mb.valid_w = (c_out_w - mb.w0) < c_block_w_out ? (c_out_w - mb.w0) : c_block_w_out;
    return mb;
}

inline uint32_t unit_m_block(uint32_t unit) { return unit / c_num_n_blocks / c_num_bands; }

// A unit refills the window iff its (m_block, band) differs from the previous unit's on this
// core: the first unit, or whenever n_block wraps to 0 (units are n-block fastest).
inline bool unit_fills_window(uint32_t unit, uint32_t local_index) {
    return local_index == 0 || (unit % c_num_n_blocks) == 0;
}

// Dilation-compact window (Refinement 10a, CT win_compact; host _compact_widths): for blocks whose taps share
// no pixels (span = (block - 1) * stride + 1 <= dilation, per axis) the window holds only the pixels the
// taps read: kernel tap i's span rows / columns sit at window offset i * span (window dilation = span) and
// map to image offset i * dilation. Window row r <-> image row ih_base + win_row_off(r), column c <->
// iw_base + win_col_off(c); both maps are monotone, so the in-image columns are still the one window range
// [c_a, c_b), made of runs (win_run_end) that are contiguous in the image. Off: the identity maps.
constexpr bool c_win_compact = get_named_compile_time_arg_val("win_compact") != 0;
constexpr uint32_t c_span_h = (c_block_h_out - 1) * c_s_h + 1;
constexpr uint32_t c_span_w = (c_block_w_out - 1) * c_s_w + 1;
static_assert(!c_win_compact || (c_span_h <= c_d_h && c_span_w <= c_d_w), "compact window: taps share no pixels");
constexpr uint32_t c_wd_h = c_win_compact ? c_span_h : c_d_h;  // window dilation the gather walks
constexpr uint32_t c_wd_w = c_win_compact ? c_span_w : c_d_w;

inline uint32_t win_row_off(uint32_t r) {
    if constexpr (c_win_compact) {
        return (r / c_span_h) * c_d_h + r % c_span_h;
    } else {
        return r;
    }
}

inline uint32_t win_col_off(uint32_t c) {
    if constexpr (c_win_compact) {
        return (c / c_span_w) * c_d_w + c % c_span_w;
    } else {
        return c;
    }
}

// End (exclusive, <= c_end) of the image-contiguous run of window columns starting at c.
inline uint32_t win_run_end(uint32_t c, uint32_t c_end) {
    if constexpr (c_win_compact) {
        const uint32_t e = (c / c_span_w + 1) * c_span_w;
        return e < c_end ? e : c_end;
    } else {
        return c_end;
    }
}

// R1 window extent of an m-block: window rows [0, need_rows) map to image rows ih_base + win_row_off(r), of
// which [r_a, r_b) are inside the image; window cols [c_a, c_b) are the in-image columns.
struct FillExtent {
    int32_t ih_base, iw_base;
    uint32_t need_rows, need_cols;
    uint32_t r_a, r_b, c_a, c_b;
};

inline int32_t win_ih(const FillExtent& f, uint32_t r) { return f.ih_base + static_cast<int32_t>(win_row_off(r)); }
inline int32_t win_iw(const FillExtent& f, uint32_t c) { return f.iw_base + static_cast<int32_t>(win_col_off(c)); }

inline FillExtent fill_extent(const MBlock& mb) {
    FillExtent f;
    f.ih_base = static_cast<int32_t>(mb.h0 * c_s_h) - c_pad_t;
    f.iw_base = static_cast<int32_t>(mb.w0 * c_s_w) - c_pad_l;
    if constexpr (c_win_compact) {
        // Nominal extent (the window layout); the first / last in-image row and column by search.
        f.need_rows = c_k_h * c_span_h;
        f.need_cols = c_k_w * c_span_w;
        f.r_a = f.need_rows;
        f.r_b = 0;
        for (uint32_t r = 0; r < f.need_rows; ++r) {
            const int32_t ih = win_ih(f, r);
            if (ih >= 0 && ih < static_cast<int32_t>(c_img_h)) {
                f.r_a = r < f.r_a ? r : f.r_a;
                f.r_b = r + 1;
            }
        }
        f.c_a = f.need_cols;
        f.c_b = 0;
        for (uint32_t c = 0; c < f.need_cols; ++c) {
            const int32_t iw = win_iw(f, c);
            if (iw >= 0 && iw < static_cast<int32_t>(c_img_w)) {
                f.c_a = c < f.c_a ? c : f.c_a;
                f.c_b = c + 1;
            }
        }
        if (f.r_a > f.r_b) {
            f.r_a = f.r_b;
        }
        if (f.c_a > f.c_b) {
            f.c_a = f.c_b;
        }
        return f;
    }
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

// TILE input (R12): the window fill fetches, per in-image window row, the input tile-rows overlapping
// the image columns [col_lo, col_hi] it reads. Per-image-row tiles (4-D input): tile-row wt covers image
// columns [32 wt, 32 wt + 32), the same span [wt_lo, wt_hi] for every row. Flat tiles (CT in_flat, the
// native [1, 1, N*H*W, C] TILE form with W % 32 != 0): pixel (n, h, w) is flat pixel p = (n*H + h)*W + w,
// tile-row p / 32, row p % 32, so a row's span (and its tile count) depends on the row.
constexpr bool c_in_flat = get_named_compile_time_arg_val("in_flat") != 0;
constexpr uint32_t c_in_wt = get_named_compile_time_arg_val("in_wt");

struct FillTiles {
    uint32_t wt_lo, wt_hi;    // per-image-row tiles: inclusive tile-column span; empty when count == 0
    uint32_t col_lo, col_hi;  // inclusive image-column span read from every fetched row
    uint32_t count;           // untilize blocks of this fill
};

// One fetched image row's input tile-rows: tile-rows [tr0, tr0 + cnt); tile-row tr0 + j holds image
// columns [t0 + 32 j, t0 + 32 j + 32) of the row (t0 < 0 / > 0: it starts in the previous row / mid-row).
struct RowSpan {
    uint32_t tr0, cnt;
    int32_t t0;
};

inline RowSpan row_span(const FillTiles& t, uint32_t n, uint32_t ih_src) {
    if constexpr (c_in_flat) {
        const uint32_t base = (n * c_img_h + ih_src) * c_img_w;
        const uint32_t lo = (base + t.col_lo) / 32;
        const uint32_t hi = (base + t.col_hi) / 32;
        return {lo, hi - lo + 1, static_cast<int32_t>(lo * 32) - static_cast<int32_t>(base)};
    } else {
        return {(n * c_img_h + ih_src) * c_in_wt + t.wt_lo, t.wt_hi - t.wt_lo + 1, static_cast<int32_t>(t.wt_lo * 32)};
    }
}

// With a non-zero padding mode every window row and column reads a (mapped) image pixel: all
// need_rows rows are fetched, and the tile range also covers the mapped out-of-bounds columns.
inline FillTiles fill_tiles(const FillExtent& f, uint32_t n) {
    FillTiles t{0, 0, 0, 0, 0};
    uint32_t rows = 0;
    if constexpr (c_pad_mode == PAD_ZEROS) {
        if (f.c_a < f.c_b && f.r_a < f.r_b) {
            t.col_lo = static_cast<uint32_t>(win_iw(f, f.c_a));
            t.col_hi = static_cast<uint32_t>(win_iw(f, f.c_b - 1));
            rows = f.r_b - f.r_a;
        }
    } else {
        uint32_t lo = 0xFFFFFFFFu, hi = 0;
        for (uint32_t c = 0; c < f.need_cols; ++c) {
            if (c == f.c_a && f.c_a < f.c_b) {
                c = f.c_b - 1;  // in-image range: only its ends matter (the column map is monotone)
                const uint32_t a = static_cast<uint32_t>(win_iw(f, f.c_a));
                const uint32_t b = static_cast<uint32_t>(win_iw(f, f.c_b - 1));
                lo = a < lo ? a : lo;
                hi = b > hi ? b : hi;
                continue;
            }
            const uint32_t m = map_coord(win_iw(f, c), c_img_w);
            lo = m < lo ? m : lo;
            hi = m > hi ? m : hi;
        }
        t.col_lo = lo;
        t.col_hi = hi;
        rows = f.need_rows;
    }
    if (rows == 0) {
        return t;
    }
    t.wt_lo = t.col_lo / 32;
    t.wt_hi = t.col_hi / 32;
    if constexpr (c_in_flat) {
        // Same rows, in the same order, as every walker (writer fill_tiles_of, reader placement).
        for (uint32_t r = 0; r < rows; ++r) {
            const int32_t ih = win_ih(f, c_pad_mode == PAD_ZEROS ? f.r_a + r : r);
            t.count += row_span(t, n, map_coord(ih, c_img_h)).cnt;
        }
    } else {
        t.count = rows * (t.wt_hi - t.wt_lo + 1);
    }
    return t;
}

// First-fill split (TILE-input window fills, host _fill_split_applies): a core's FIRST fill is read by
// both data-movement RISCs, each on its own NoC. The writer reads blocks [0, half) and the reader -- idle
// until compute untilizes that fill -- reads [half, count) into the same cb_input_tiles slots and hands
// each batch to the writer (still the sole cb_input_tiles producer) through a token page in
// cb_split_token. half is a multiple of the writer batch, so both sides cut batches at the same block
// indices. Only when the fill fits the ring (it then starts at slot 0 with no wrap).
constexpr bool c_fill_split = get_named_compile_time_arg_val("fill_split") != 0;
inline uint32_t split_half(uint32_t count, uint32_t batch) { return (count / 2 / batch) * batch; }

}  // namespace gen_conv2d
