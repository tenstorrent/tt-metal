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
//
// TILE output (out_tiled): compute packs the block TileRowMajor in the output format. With the
// row-pitch map (row_pitch = tiles_per_row * 32 matmul rows per block row) matmul tile-row mt is
// output tile-row (n, h0 + mt / tiles_per_row, w0 / 32 + mt % tiles_per_row); its block_n_tiles
// tiles are the output tiles of channel tiles co0 / 32 + nl (bands are 32-channel aligned whenever
// there is more than one). Padding tile-rows / channel tiles are popped unwritten.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp"
#include "ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/fill_ahead/fa_op/kernels/conv2d_nhwc_common.hpp"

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

constexpr bool out_tiled = get_named_compile_time_arg_val("out_tiled") != 0;
constexpr uint32_t row_pitch = get_named_compile_time_arg_val("row_pitch");
constexpr uint32_t out_wt = get_named_compile_time_arg_val("out_wt");
constexpr uint32_t out_ct = get_named_compile_time_arg_val("out_ct");
constexpr uint32_t n_band_tiles = get_named_compile_time_arg_val("n_band_tiles");
constexpr uint32_t out_tile_bytes = get_named_compile_time_arg_val("out_tile_bytes");
constexpr uint32_t tiles_per_row = row_pitch / 32;
static_assert(!out_tiled || (row_pitch % 32 == 0 && row_pitch > 0), "TILE output needs the row-pitch map");

constexpr uint32_t row_stride_bytes = block_n_tiles * 32 * e_out;  // one untilized pixel row in the CB
constexpr bool contiguous_pixels = block_w_out == out_w;
// Bank-run writes (conv2d_nhwc_common.hpp bank_group): block rows are bank-major. When a block row is
// exactly one output page (one full-width n-block, CT bank_run_coalesced) a group's rows inside one
// write batch are one contiguous run of pages in one DRAM bank -> one write; otherwise each row is
// written to its permuted pixel page.
constexpr bool bank_run = conv2d_nhwc::c_bank_run;
constexpr bool bank_run_coalesced = get_named_compile_time_arg_val("bank_run_coalesced") != 0;
static_assert(!bank_run || (!out_tiled && num_bands == 1), "bank run: RM output, one band");
static_assert(!bank_run_coalesced || (bank_run && num_n_blocks == 1), "coalesced bank-run writes: one n-block");
constexpr uint32_t out_write_batch = get_named_compile_time_arg_val("out_write_batch");  // tile-rows per flush
static_assert(block_m_tiles % out_write_batch == 0, "a write batch never straddles the CB end");

// fill_ahead (FA_WRITER): the writer RISC — idle while compute works a unit — reads every TILE-input
// window fill's band tiles into cb_input_tiles (sole producer), on its own NoC, a whole unit ahead:
// fill(0) at kernel start, then fill(u + 1) before waiting on unit u's output. The reader only places
// the untilized rows. Same block order / batching / ring indexing as the reader's fill.
#ifdef FA_WRITER
constexpr bool fa_writer =
    get_named_compile_time_arg_val("in_tiled") != 0 && get_named_compile_time_arg_val("is_window") != 0;
#else
constexpr bool fa_writer = false;
#endif
constexpr uint32_t fa_cb_input_tiles = get_named_compile_time_arg_val("cb_input_tiles");
constexpr uint32_t fa_img_h = get_named_compile_time_arg_val("img_h");
constexpr uint32_t fa_in_wt = get_named_compile_time_arg_val("in_wt");
constexpr uint32_t fa_in_ct = get_named_compile_time_arg_val("in_ct");
constexpr uint32_t fa_in_ct_block = get_named_compile_time_arg_val("in_ct_block");
constexpr uint32_t fa_in_tile_bytes = get_named_compile_time_arg_val("in_tile_bytes");
constexpr uint32_t fa_band_cin = get_named_compile_time_arg_val("band_cin");
constexpr uint32_t fa_fill_batch = get_named_compile_time_arg_val("fill_batch");
constexpr uint32_t fa_fill_tiles_ring = get_named_compile_time_arg_val("fill_tiles_ring");
constexpr bool fa_is_sharded = get_named_compile_time_arg_val("is_sharded") != 0;
constexpr uint32_t fa_shard_px = get_named_compile_time_arg_val("shard_px");
constexpr uint32_t fa_shard_ch = get_named_compile_time_arg_val("shard_ch");
constexpr uint32_t fa_num_slices = get_named_compile_time_arg_val("num_slices");
constexpr uint32_t fa_cb_input_shard = get_named_compile_time_arg_val("cb_input_shard");
constexpr uint32_t fa_tiles_block_bytes = fa_in_ct_block * fa_in_tile_bytes;

}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_unit = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out_acc = TensorAccessor(out_args, out_addr);
    constexpr uint32_t out_page_bytes = out_tiled ? out_tile_bytes : 0;

    [[maybe_unused]] uint32_t fa_wr = 0;  // cb_input_tiles ring block index (locally tracked, as the reader did)
    [[maybe_unused]] uint32_t fa_tiles_base = 0, fa_shard_base = 0, fa_own_row = 0, fa_own_slice = 0, fa_in_addr = 0;
    [[maybe_unused]] uint64_t run_src = 0;
    [[maybe_unused]] uint32_t run_dst = 0, run_bytes = 0, run_shard = 0, run_next = 0;
    constexpr auto in_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    if constexpr (fa_writer) {
        fa_in_addr = get_arg_val<uint32_t>(3);
        fa_own_row = get_arg_val<uint32_t>(4);
        fa_own_slice = get_arg_val<uint32_t>(5);
        fa_tiles_base = get_write_ptr(fa_cb_input_tiles);
        if constexpr (fa_is_sharded) {
            if (fa_own_row != 0xFFFFFFFFu) {
                fa_shard_base = get_read_ptr(fa_cb_input_shard);
            }
        }
    }
    const auto in_acc = TensorAccessor(in_args, fa_in_addr);
    auto flush_tile_run = [&]() {
        if (run_bytes != 0) {
            noc_async_read(run_src, run_dst, run_bytes);
            run_bytes = 0;
        }
    };
    // Consecutive tiles of one shard with consecutive destinations merge into one read.
    auto read_fill_tile = [&](uint32_t tr, uint32_t ct, uint32_t dst) {
        if constexpr (fa_is_sharded) {
            const uint32_t sh_row = tr / fa_shard_px;
            const uint32_t sh_col = ct / fa_shard_ch;
            const uint32_t local = (tr - sh_row * fa_shard_px) * fa_shard_ch + (ct - sh_col * fa_shard_ch);
            const uint32_t shard = sh_row * fa_num_slices + sh_col;
            if (run_bytes != 0 && shard == run_shard && local == run_next && dst == run_dst + run_bytes) {
                run_bytes += fa_in_tile_bytes;
                ++run_next;
                return;
            }
            flush_tile_run();
            run_src = (sh_row == fa_own_row && sh_col == fa_own_slice)
                          ? get_noc_addr(fa_shard_base + local * fa_in_tile_bytes)
                          : in_acc.get_noc_addr(tr * fa_in_ct + ct);
            run_dst = dst;
            run_bytes = fa_in_tile_bytes;
            run_shard = shard;
            run_next = local + 1;
        } else {
            noc_async_read(in_acc.get_noc_addr(tr * fa_in_ct + ct), dst, fa_in_tile_bytes);
        }
    };
    // Read + push every input tile-block of local unit `local`'s window fill (batches of fill_batch
    // blocks: one reservation / barrier each; a reservation waits only on compute's untilize).
    auto fill_tiles_of = [&](uint32_t local) {
        if constexpr (fa_writer) {
            if (local >= num_units || !conv2d_nhwc::unit_fills_window(first_unit + local, local)) {
                return;
            }
            MaybeDeviceZoneScope("writer_fill_reads");
            const uint32_t unit = first_unit + local;
            const uint32_t band = (unit / num_n_blocks) % num_bands;
            const conv2d_nhwc::MBlock mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(unit));
            const conv2d_nhwc::FillExtent fx = conv2d_nhwc::fill_extent(mb);
            const conv2d_nhwc::FillTiles ft = conv2d_nhwc::fill_tiles(fx);
            const uint32_t ct0 = band * fa_band_cin / 32;
            uint32_t left = ft.count, cur = 0, batch = 0;
            for (uint32_t r = 0; r < fx.need_rows && left > 0; ++r) {
                const int32_t ih = fx.ih_base + static_cast<int32_t>(r);
                const bool row_in = conv2d_nhwc::c_pad_mode == conv2d_nhwc::PAD_ZEROS
                                        ? (ih >= 0 && ih < static_cast<int32_t>(fa_img_h) && fx.c_a < fx.c_b)
                                        : true;
                if (!row_in) {
                    continue;
                }
                const uint32_t tr_row = (mb.n * fa_img_h + conv2d_nhwc::map_coord(ih, fa_img_h)) * fa_in_wt;
                for (uint32_t wt = ft.wt_lo; wt <= ft.wt_hi && left > 0; ++wt) {
                    if (cur == 0) {
                        batch = left < fa_fill_batch ? left : fa_fill_batch;
                        cb_reserve_back(fa_cb_input_tiles, batch * fa_in_ct_block);
                    }
                    const uint32_t dst = fa_tiles_base + fa_wr * fa_tiles_block_bytes;
                    fa_wr = fa_wr + 1 == fa_fill_tiles_ring ? 0 : fa_wr + 1;
                    for (uint32_t i = 0; i < fa_in_ct_block; ++i) {
                        const uint32_t ct = (ct0 + i) < fa_in_ct ? (ct0 + i) : (fa_in_ct - 1);
                        read_fill_tile(tr_row + wt, ct, dst + i * fa_in_tile_bytes);
                    }
                    --left;
                    if (++cur == batch) {
                        flush_tile_run();
                        noc_async_read_barrier();
                        for (uint32_t i = 0; i < cur; ++i) {
                            cb_push_back(fa_cb_input_tiles, fa_in_ct_block);
                        }
                        cur = 0;
                    }
                }
            }
        }
    };
    fill_tiles_of(0);

    for (uint32_t u = 0; u < num_units; ++u) {
        MaybeDeviceZoneScope("writer_unit");  // includes the waits on compute's output tiles
        fill_tiles_of(u + 1);
        {
            MaybeDeviceZoneScope("writer_first_wait");  // starved until compute packs this unit's first tile-row
            cb_wait_front(cb_output_rows, block_n_tiles);
        }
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
        if constexpr (out_tiled) {
            const uint32_t ct_base = co0 / 32;
            const uint32_t nt_base = n_block * block_n_tiles;
            for (uint32_t mt = 0; mt < block_m_tiles; ++mt) {
                cb_wait_front(cb_output_rows, block_n_tiles);
                const uint32_t r = mt / tiles_per_row;
                const uint32_t wl = mt - r * tiles_per_row;
                if (r < valid_h && wl * 32 < valid_w) {
                    const uint32_t tr = (n * out_h + h0 + r) * out_wt + w0 / 32 + wl;
                    const uint32_t l1 = get_read_ptr(cb_output_rows);
                    for (uint32_t nl = 0; nl < block_n_tiles; ++nl) {
                        const uint32_t ct = ct_base + nl;
                        if (ct >= out_ct || nt_base + nl >= n_band_tiles) {
                            break;
                        }
#ifndef ABL_WRITE  // TEMP-ABLATE
                        noc_async_write(
                            l1 + nl * out_page_bytes, out_acc.get_noc_addr(tr * out_ct + ct), out_page_bytes);
#endif
                    }
                    noc_async_writes_flushed();
                }
                cb_pop_front(cb_output_rows, block_n_tiles);
            }
            continue;
        }
        const uint32_t valid_bytes = valid_ch * e_out;
        const uint32_t pix_page0 = (n * out_h + h0) * out_w + w0;

        uint32_t written_tile_rows = 0;
        if constexpr (bank_run) {
            for (uint32_t mt = 0; mt < block_m_tiles; mt += out_write_batch) {
                cb_wait_front(cb_output_rows, out_write_batch * block_n_tiles);
                const uint32_t l1 = get_read_ptr(cb_output_rows);
                const uint32_t q0 = mt * 32;
                const uint32_t q1 = (q0 + out_write_batch * 32) < valid_px ? (q0 + out_write_batch * 32) : valid_px;
                for (uint32_t g = 0; g < NUM_DRAM_BANKS && q0 < q1; ++g) {
                    const conv2d_nhwc::BankGroup bg = conv2d_nhwc::bank_group<NUM_DRAM_BANKS>(valid_px, g);
                    const uint32_t a = bg.row0 > q0 ? bg.row0 : q0;
                    const uint32_t b = (bg.row0 + bg.count) < q1 ? (bg.row0 + bg.count) : q1;
                    if constexpr (bank_run_coalesced) {
                        if (a < b) {
                            noc_async_write(
                                l1 + (a - q0) * row_stride_bytes,
                                out_acc.get_noc_addr(pix_page0 + g + (a - bg.row0) * NUM_DRAM_BANKS),
                                (b - a) * row_stride_bytes);
                        }
                    } else {
                        for (uint32_t q = a; q < b; ++q) {
                            noc_async_write(
                                l1 + (q - q0) * row_stride_bytes,
                                out_acc.get_noc_addr(pix_page0 + g + (q - bg.row0) * NUM_DRAM_BANKS, co0 * e_out),
                                valid_ch * e_out);
                        }
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_output_rows, out_write_batch * block_n_tiles);
            }
            continue;
        }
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
    {
        MaybeDeviceZoneScope("writer_final_barrier");
        noc_async_write_barrier();
    }
}
