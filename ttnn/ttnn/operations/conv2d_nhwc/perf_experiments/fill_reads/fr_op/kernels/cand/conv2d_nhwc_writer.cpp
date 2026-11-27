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
//
// TILE-input window fill reads (in_tiled && is_window): this RISC — otherwise idle while compute works a
// unit — is the sole producer of cb_input_tiles. It reads every window fill's band tiles (fill_tiles_of)
// on its own NoC a whole unit ahead: fill 0 at kernel start, then the next unit's fill before waiting on
// this unit's output. Compute untilizes them (unchanged); the reader only places the untilized rows.
// Moving these remote-shard reads off the reader's NoC / RISC and ahead of their use removes them from
// the unit boundary (the reader's gathers and placement no longer queue behind them).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp"
#include "ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/fill_reads/fr_op/kernels/cand/conv2d_nhwc_common.hpp"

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

constexpr bool fill_reads =
    get_named_compile_time_arg_val("in_tiled") != 0 && get_named_compile_time_arg_val("is_window") != 0;
constexpr uint32_t cb_input_tiles = get_named_compile_time_arg_val("cb_input_tiles");
constexpr uint32_t img_h = get_named_compile_time_arg_val("img_h");
constexpr uint32_t in_wt = get_named_compile_time_arg_val("in_wt");
constexpr uint32_t in_ct = get_named_compile_time_arg_val("in_ct");
constexpr uint32_t in_ct_block = get_named_compile_time_arg_val("in_ct_block");
constexpr uint32_t in_tile_bytes = get_named_compile_time_arg_val("in_tile_bytes");
constexpr uint32_t band_cin = get_named_compile_time_arg_val("band_cin");
constexpr uint32_t fill_batch = get_named_compile_time_arg_val("fill_batch");
constexpr uint32_t fill_tiles_ring = get_named_compile_time_arg_val("fill_tiles_ring");
constexpr bool is_sharded = get_named_compile_time_arg_val("is_sharded") != 0;
constexpr uint32_t shard_px = get_named_compile_time_arg_val("shard_px");
constexpr uint32_t shard_ch = get_named_compile_time_arg_val("shard_ch");
constexpr uint32_t cb_input_shard = get_named_compile_time_arg_val("cb_input_shard");
constexpr uint32_t num_slices = get_named_compile_time_arg_val("num_slices");
constexpr uint32_t tiles_block_bytes = in_ct_block * in_tile_bytes;

}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_unit = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out_acc = TensorAccessor(out_args, out_addr);
    constexpr uint32_t out_page_bytes = out_tiled ? out_tile_bytes : 0;

    // TILE-input window fill reads (see the header). The tiles ring is written at a locally tracked
    // block index so a batch may wrap the CB end; pushes stay per block.
    constexpr auto in_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    [[maybe_unused]] uint32_t in_addr = 0, own_shard_row = 0, own_slice = 0, shard_base = 0, tiles_base = 0;
    if constexpr (fill_reads) {
        in_addr = get_arg_val<uint32_t>(3);
        own_shard_row = get_arg_val<uint32_t>(4);  // 0xFFFFFFFF: no shard
        own_slice = get_arg_val<uint32_t>(5);
        tiles_base = get_write_ptr(cb_input_tiles);
        if constexpr (is_sharded) {
            if (own_shard_row != 0xFFFFFFFFu) {
                shard_base = get_read_ptr(cb_input_shard);
            }
        }
    }
    [[maybe_unused]] const auto in_acc = TensorAccessor(in_args, in_addr);
    [[maybe_unused]] uint32_t tiles_wr = 0;
    // fill_reads bench (candidate). Reads are issued as byte PIECES (tile, offset, bytes); consecutive
    // pieces contiguous in one source shard and in the ring merge into one read. Knobs (named CT args):
    //  writer_fill_batch: blocks per reservation / push (HEAD: fill_batch).
    //  fill_lookahead:    0 = HEAD (barrier per batch). L > 0: batch b is read under transaction id
    //                     1 + b % 15 and only waited for (trid barrier) + pushed once L newer batches are
    //                     in flight, so the NoC never drains between batches.
    //  half_side:         a partial edge tile-column whose needed rows all lie in rows 0-15 (16-31) reads
    //                     only faces 0,1 (2,3) (+ the block-float exponent section). The unread half
    //                     untilizes into window slots the window never reads (the inter-row gap).
    [[maybe_unused]] uint64_t run_src = 0;
    [[maybe_unused]] uint32_t run_dst = 0, run_bytes = 0, run_shard = 0xFFFFFFFFu, run_off = 0;
    auto flush_run = [&]() {
        if (run_bytes != 0) {
            noc_async_read(run_src, run_dst, run_bytes);
            run_bytes = 0;
        }
    };
    // Source of a shard's byte 0, cached per shard (the accessor lookup runs once per shard change).
    [[maybe_unused]] uint32_t src_shard = 0xFFFFFFFFu;
    [[maybe_unused]] uint64_t src_noc0 = 0;
    // piece [soff, soff + bytes) of shard (sh_row, sh_col) -> L1 dst; merges with the open run.
    auto read_shard_piece = [&](uint32_t sh_row, uint32_t sh_col, uint32_t soff, uint32_t bytes, uint32_t dst) {
        const uint32_t shard = sh_row * num_slices + sh_col;
        if (run_bytes != 0 && shard == run_shard && soff == run_off + run_bytes && dst == run_dst + run_bytes) {
            run_bytes += bytes;
            return;
        }
        flush_run();
        if (shard != src_shard) {
            src_shard = shard;
            src_noc0 = (sh_row == own_shard_row && sh_col == own_slice)
                           ? get_noc_addr(shard_base)
                           : in_acc.get_noc_addr(sh_row * shard_px * in_ct + sh_col * shard_ch);
        }
        run_src = src_noc0 + soff;
        run_dst = dst;
        run_bytes = bytes;
        run_shard = shard;
        run_off = soff;
    };
    // piece [off, off + bytes) of input tile (tr, ct) -> L1 dst
    auto read_piece = [&](uint32_t tr, uint32_t ct, uint32_t off, uint32_t bytes, uint32_t dst) {
        if constexpr (is_sharded) {
            const uint32_t sh_row = tr / shard_px;
            const uint32_t sh_col = ct / shard_ch;
            const uint32_t local = (tr - sh_row * shard_px) * shard_ch + (ct - sh_col * shard_ch);
            read_shard_piece(sh_row, sh_col, local * in_tile_bytes + off, bytes, dst);
        } else {
            noc_async_read(in_acc.get_noc_addr(tr * in_ct + ct, off), dst, bytes);
        }
    };
    constexpr uint32_t exp_bytes = (in_tile_bytes % 512 == 0) ? 0 : 64;  // block-float exponent section
    constexpr uint32_t half_mant = (in_tile_bytes - exp_bytes) / 2;      // faces 0,1 (or 2,3) data
    constexpr uint32_t wfb_raw = get_named_compile_time_arg_val("writer_fill_batch");
    constexpr uint32_t wfb = wfb_raw < fill_tiles_ring ? wfb_raw : fill_tiles_ring;
    constexpr uint32_t lookahead = get_named_compile_time_arg_val("fill_lookahead");
    constexpr bool half_side = get_named_compile_time_arg_val("half_side") != 0;
    static_assert(lookahead < 15, "trids 1..15");
    auto fill_tiles_of = [&](uint32_t local) {
        if constexpr (fill_reads) {
            if (local >= num_units || !conv2d_nhwc::unit_fills_window(first_unit + local, local)) {
                return;
            }
            MaybeDeviceZoneScope("writer_fill_reads");
            const uint32_t unit = first_unit + local;
            const uint32_t ct0 = ((unit / num_n_blocks) % num_bands) * band_cin / 32;
            const conv2d_nhwc::MBlock mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(unit));
            const conv2d_nhwc::FillExtent fx = conv2d_nhwc::fill_extent(mb);
            const conv2d_nhwc::FillTiles ft = conv2d_nhwc::fill_tiles(fx);
            // per tile-column read mode: 0 whole, 1 rows 0-15 only, 2 rows 16-31 only
            auto col_mode = [&](uint32_t wt) -> uint32_t {
                if constexpr (half_side) {
                    const uint32_t a = ft.col_lo > wt * 32 ? ft.col_lo - wt * 32 : 0;
                    const uint32_t z = ft.col_hi < wt * 32 + 31 ? ft.col_hi - wt * 32 : 31;
                    if (z < 16) {
                        return 1;
                    }
                    if (a >= 16) {
                        return 2;
                    }
                }
                return 0;
            };
            uint32_t left = ft.count, cur = 0, batch = 0;
            uint32_t issued = 0, done = 0;  // batches issued / completed (pushed) in this fill
            uint32_t pend_blocks = 0;       // blocks reserved but not pushed
            uint32_t bsz[16];
            bool brd[16];  // batch read by the reader (first-fill split): wait its token, not a barrier
            constexpr uint32_t cb_tok = get_named_compile_time_arg_val("cb_split_token");
            const bool split = conv2d_nhwc::c_fill_split && local == 0 && ft.count <= fill_tiles_ring;
            const uint32_t half = split ? conv2d_nhwc::split_half(ft.count, wfb) : 0xFFFFFFFFu;
            uint32_t blk = 0;
            auto complete_oldest = [&]() {
                if (brd[done % 16]) {
                    cb_wait_front(cb_tok, 1);
                    cb_pop_front(cb_tok, 1);
                } else if constexpr (lookahead > 0) {
                    noc_async_read_barrier_with_trid(1 + done % 15);
                } else {
                    noc_async_read_barrier();
                }
                const uint32_t n = bsz[done % 16];
                for (uint32_t i = 0; i < n; ++i) {
                    cb_push_back(cb_input_tiles, in_ct_block);
                }
                pend_blocks -= n;
                ++done;
            };
            for (uint32_t r0 = 0; r0 < fx.need_rows && left > 0; ++r0) {
                const uint32_t r = conv2d_nhwc::fill_row(r0, unit, fx.need_rows);
                const int32_t ih = fx.ih_base + static_cast<int32_t>(r);
                const bool row_in = conv2d_nhwc::c_pad_mode == conv2d_nhwc::PAD_ZEROS
                                        ? (ih >= 0 && ih < static_cast<int32_t>(img_h) && fx.c_a < fx.c_b)
                                        : true;
                if (!row_in) {
                    continue;
                }
                const uint32_t tr_row = (mb.n * img_h + conv2d_nhwc::map_coord(ih, img_h)) * in_wt;
                for (uint32_t wt = ft.wt_lo; wt <= ft.wt_hi; ++wt) {
                    const uint32_t tr = tr_row + wt;
                    if (cur == 0) {
                        batch = left < wfb ? left : wfb;
                        cb_reserve_back(cb_input_tiles, (pend_blocks + batch) * in_ct_block);
                        pend_blocks += batch;
                        if constexpr (lookahead > 0) {
                            noc_async_read_set_trid(1 + issued % 15);
                        }
                    }
                    const uint32_t dst = tiles_base + tiles_wr * tiles_block_bytes;
                    tiles_wr = tiles_wr + 1 == fill_tiles_ring ? 0 : tiles_wr + 1;
                    if (blk++ >= half) {
                        goto block_done;  // the reader reads this block (first-fill split)
                    }
                    {
                        const uint32_t mode = col_mode(wt);
                        if constexpr (is_sharded) {
                            // whole block of one shard: one piece (the per-tile lookups dominated the issue time)
                            const uint32_t sh_col = ct0 / shard_ch;
                            if (mode == 0 && ct0 + in_ct_block <= in_ct &&
                                (ct0 + in_ct_block - 1) / shard_ch == sh_col) {
                                const uint32_t sh_row = tr / shard_px;
                                const uint32_t local = (tr - sh_row * shard_px) * shard_ch + (ct0 - sh_col * shard_ch);
                                read_shard_piece(sh_row, sh_col, local * in_tile_bytes, tiles_block_bytes, dst);
                                goto block_done;
                            }
                        }
                        for (uint32_t i = 0; i < in_ct_block; ++i) {
                            const uint32_t ct = (ct0 + i) < in_ct ? (ct0 + i) : (in_ct - 1);
                            const uint32_t d = dst + i * in_tile_bytes;
                            if (mode == 0) {
                                read_piece(tr, ct, 0, in_tile_bytes, d);
                            } else if (mode == 1) {
                                read_piece(tr, ct, 0, exp_bytes + half_mant, d);
                            } else {
                                if constexpr (exp_bytes != 0) {
                                    read_piece(tr, ct, 0, exp_bytes, d);
                                }
                                read_piece(tr, ct, exp_bytes + half_mant, half_mant, d + exp_bytes + half_mant);
                            }
                        }
                    }
                block_done:
                    --left;
                    if (++cur == batch) {
                        flush_run();
                        bsz[issued % 16] = cur;
                        brd[issued % 16] = blk > half;
                        ++issued;
                        cur = 0;
                        if (issued - done > lookahead) {
                            complete_oldest();
                        }
                    }
                }
            }
            while (done < issued) {
                complete_oldest();
            }
            if constexpr (lookahead > 0) {
                noc_async_read_set_trid(0);
            }
        }
    };
    fill_tiles_of(0);

    for (uint32_t u = 0; u < num_units; ++u) {
        MaybeDeviceZoneScope("writer_unit");  // includes the waits on compute's output tiles
        fill_tiles_of(u + 1);                 // the next unit's fill, while compute works this unit
        {
            MaybeDeviceZoneScope("writer_first_wait");  // starved until compute packs this unit's first tile-row
            cb_wait_front(cb_output_rows, block_n_tiles);
        }
        const uint32_t unit = first_unit + u;
        const uint32_t n_block = unit % num_n_blocks;
        const uint32_t mb_band = unit / num_n_blocks;
        const uint32_t band = mb_band % num_bands;
        const uint32_t m_block = mb_band / num_bands;
        const conv2d_nhwc::HW hw = conv2d_nhwc::split_m_block(m_block);
        const uint32_t h_blk = hw.h_blk;
        const uint32_t w_blk = hw.w_blk;
        const uint32_t n = hw.n;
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
                        noc_async_write(
                            l1 + nl * out_page_bytes, out_acc.get_noc_addr(tr * out_ct + ct), out_page_bytes);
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
