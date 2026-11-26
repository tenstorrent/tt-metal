// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d_nhwc — writer kernel (BRISC / NoC1).
//
// store_output_block: per unit, block_m_tiles tile-rows of block_n_tiles untilized tiles arrive in
// cb_output_rows (nominal count, also for ragged blocks). Valid pixels are the prefix
// [0, valid_h*valid_w) in block order (r, c); each writes the n-block's valid channel bytes at byte
// offset co0*e_out of its output pixel page.
//
// When the block's pixels are consecutive output pages (block_w_out == W_out) and the n-block is
// full-width, `write_sticks_after_untilize` does the store directly. Otherwise (block narrower
// than the image -> pixel runs per output row, or a ragged n-block whose valid bytes are narrower
// than the CB row stride) the helper's consecutive-page / derived-width contract does not hold and
// the run writer below is used (op_design.md "Helpers considered and rejected").

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp"

namespace {

constexpr uint32_t cb_output_rows = get_named_compile_time_arg_val("cb_output_rows");
constexpr uint32_t out_h = get_named_compile_time_arg_val("out_h");
constexpr uint32_t out_w = get_named_compile_time_arg_val("out_w");
constexpr uint32_t c_out = get_named_compile_time_arg_val("c_out");
constexpr uint32_t band_cout = get_named_compile_time_arg_val("band_cout");
constexpr uint32_t e_out = get_named_compile_time_arg_val("e_out");
constexpr uint32_t block_h_out = get_named_compile_time_arg_val("block_h_out");
constexpr uint32_t block_w_out = get_named_compile_time_arg_val("block_w_out");
constexpr uint32_t block_m_tiles = get_named_compile_time_arg_val("block_m_tiles");
constexpr uint32_t block_n_tiles = get_named_compile_time_arg_val("block_n_tiles");
constexpr uint32_t num_h_blks = get_named_compile_time_arg_val("num_h_blks");
constexpr uint32_t num_w_blks = get_named_compile_time_arg_val("num_w_blks");
constexpr uint32_t num_bands = get_named_compile_time_arg_val("num_bands");
constexpr uint32_t num_n_blocks = get_named_compile_time_arg_val("num_n_blocks");

constexpr uint32_t row_stride_bytes = block_n_tiles * 32 * e_out;  // one untilized pixel row in the CB
constexpr bool contiguous_pixels = block_w_out == out_w;

}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_unit = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out_acc = TensorAccessor(out_args, out_addr);

    for (uint32_t u = 0; u < num_units; ++u) {
        const uint32_t unit = first_unit + u;
        const uint32_t n_block = unit % num_n_blocks;
        const uint32_t mb_band = unit / num_n_blocks;
        const uint32_t band = mb_band % num_bands;
        const uint32_t m_block = mb_band / num_bands;
        const uint32_t h_blk = m_block % num_h_blks;
        const uint32_t rest = m_block / num_h_blks;
        const uint32_t w_blk = rest % num_w_blks;
        const uint32_t n = rest / num_w_blks;
        const uint32_t h0 = h_blk * block_h_out;
        const uint32_t w0 = w_blk * block_w_out;
        const uint32_t valid_h = (out_h - h0) < block_h_out ? (out_h - h0) : block_h_out;
        const uint32_t valid_w = (out_w - w0) < block_w_out ? (out_w - w0) : block_w_out;
        const uint32_t valid_px = valid_h * valid_w;

        // n-block channel slice
        const uint32_t co_band = n_block * block_n_tiles * 32;  // within the band
        const uint32_t co0 = band * band_cout + co_band;
        uint32_t valid_ch = block_n_tiles * 32;
        if (band_cout - co_band < valid_ch) {
            valid_ch = band_cout - co_band;
        }
        if (c_out - co0 < valid_ch) {
            valid_ch = c_out - co0;
        }
        const uint32_t valid_bytes = valid_ch * e_out;
        const uint32_t pix_page0 = (n * out_h + h0) * out_w + w0;

        uint32_t written_tile_rows = 0;
        if (contiguous_pixels && valid_ch == block_n_tiles * 32) {
            dataflow_kernel_lib::write_sticks_after_untilize<cb_output_rows>(
                out_acc, valid_px, valid_bytes, pix_page0, co0 * e_out);
            written_tile_rows = (valid_px + 31) / 32;
        }
        for (uint32_t mt = written_tile_rows; mt < block_m_tiles; ++mt) {
            cb_wait_front(cb_output_rows, block_n_tiles);
            uint32_t l1 = get_read_ptr(cb_output_rows);
            const uint32_t q0 = mt * 32;
            const uint32_t q1 = (q0 + 32) < valid_px ? (q0 + 32) : valid_px;
            uint32_t r = q0 / valid_w;
            uint32_t c = q0 - r * valid_w;
            for (uint32_t q = q0; q < q1; ++q) {
                const uint32_t page = pix_page0 + r * out_w + c;
                noc_async_write(l1, out_acc.get_noc_addr(page, co0 * e_out), valid_bytes);
                l1 += row_stride_bytes;
                if (++c == valid_w) {
                    c = 0;
                    ++r;
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_output_rows, block_n_tiles);
        }
    }
    noc_async_write_barrier();
}
