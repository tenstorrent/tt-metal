// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d_nhwc — block-schedule arithmetic shared by the reader and the compute kernel.
//
// Single source for the m-block decode and the R1 window-fill extent. With TILE-layout input
// (design regime R12) the compute kernel untilizes exactly the input tile-blocks the reader
// fetches for a window fill, so both sides must derive that count from the same function.

#pragma once

#include <cstdint>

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

struct MBlock {
    uint32_t n, h0, w0, valid_h, valid_w;
};

inline MBlock decode_m_block(uint32_t m_block) {
    const uint32_t h_blk = m_block % c_num_h_blks;
    const uint32_t rest = m_block / c_num_h_blks;
    const uint32_t w_blk = rest % c_num_w_blks;
    MBlock mb;
    mb.n = rest / c_num_w_blks;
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
    uint32_t wt_lo, wt_hi;  // inclusive; empty when count == 0
    uint32_t count;         // untilize blocks of this fill
};

inline FillTiles fill_tiles(const FillExtent& f) {
    FillTiles t{0, 0, 0};
    if (f.c_a < f.c_b && f.r_a < f.r_b) {
        t.wt_lo = static_cast<uint32_t>(f.iw_base + static_cast<int32_t>(f.c_a)) / 32;
        t.wt_hi = static_cast<uint32_t>(f.iw_base + static_cast<int32_t>(f.c_b) - 1) / 32;
        t.count = (f.r_b - f.r_a) * (t.wt_hi - t.wt_lo + 1);
    }
    return t;
}

}  // namespace conv2d_nhwc
