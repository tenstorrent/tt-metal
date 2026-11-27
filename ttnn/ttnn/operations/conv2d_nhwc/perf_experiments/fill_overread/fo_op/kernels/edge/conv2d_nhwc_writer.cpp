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
#include "ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/fill_overread/fo_op/kernels/edge/conv2d_nhwc_common.hpp"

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
// Edge split (conv2d_nhwc_common.hpp FillTiles): an edge pixel = one row of each of its tiles, i.e. one
// face row in each of two faces (faces 0/1 for tile rows 0-15, 2/3 for 16-31) plus, for block-float
// tiles (exponent section first, one exponent byte per face row), the two exponent bytes. Face rows are
// moved tile-to-tile by NoC reads (>= 16 B, same 16 B alignment on both sides); the exponent bytes go
// through cb_fill_exp: each edge tile's 32 B half of its exponent section (faces 2p, 2p+1) is read there
// and this RISC copies the bytes into the edge block after the barrier.
constexpr uint32_t edge_exp_bytes = in_tile_bytes % 512 == 0 ? 0 : 64;
constexpr uint32_t edge_face_row = (in_tile_bytes - edge_exp_bytes) / 64;
constexpr uint32_t edge_face_bytes = 16 * edge_face_row;
constexpr uint32_t cb_fill_exp = get_named_compile_time_arg_val("cb_fill_exp");
static_assert(
    !conv2d_nhwc::c_edge_split || (edge_face_row >= 16 && edge_face_row % 16 == 0), "edge split: >= 16 B face rows");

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
    // Sharded input: a shard stores its tiles (tile-row, channel tile) row-major, so a fill's consecutive
    // tiles of one shard (a window row's band tiles across its input tile-columns) whose ring slots are
    // consecutive too merge into ONE read, its source resolved once (measured on conv2d-009: per-tile
    // reads from this RISC cost ~6 us of the win). Interleaved pages sit in different banks: one read each.
    [[maybe_unused]] uint64_t run_src = 0;
    [[maybe_unused]] uint32_t run_dst = 0, run_bytes = 0, run_shard = 0, run_next = 0;
    auto flush_run = [&]() {
        if (run_bytes != 0) {
            noc_async_read(run_src, run_dst, run_bytes);
            run_bytes = 0;
        }
    };
    auto read_tile = [&](uint32_t tr, uint32_t ct, uint32_t dst) {
        if constexpr (is_sharded) {
            const uint32_t sh_row = tr / shard_px;
            const uint32_t sh_col = ct / shard_ch;
            const uint32_t local = (tr - sh_row * shard_px) * shard_ch + (ct - sh_col * shard_ch);
            const uint32_t shard = sh_row * num_slices + sh_col;
            if (run_bytes != 0 && shard == run_shard && local == run_next && dst == run_dst + run_bytes) {
                run_bytes += in_tile_bytes;
                ++run_next;
                return;
            }
            flush_run();
            run_src = (sh_row == own_shard_row && sh_col == own_slice)
                          ? get_noc_addr(shard_base + local * in_tile_bytes)
                          : in_acc.get_noc_addr(tr * in_ct + ct);
            run_dst = dst;
            run_bytes = in_tile_bytes;
            run_shard = shard;
            run_next = local + 1;
        } else {
            noc_async_read(in_acc.get_noc_addr(tr * in_ct + ct), dst, in_tile_bytes);
        }
    };
    // Edge split: gather the edge pixels of the fill into its packed edge blocks (one reserve / barrier /
    // push per edge block). Sources are always L1 shard tiles (host gate).
    [[maybe_unused]] uint32_t src_shard = 0xFFFFFFFFu;
    [[maybe_unused]] uint64_t src_shard_base = 0;
    [[maybe_unused]] auto tile_src = [&](uint32_t tr, uint32_t ct) -> uint64_t {
        if constexpr (!is_sharded) {
            return in_acc.get_noc_addr(tr * in_ct + ct);
        }
        const uint32_t sh_row = tr / shard_px;
        const uint32_t sh_col = ct / shard_ch;
        const uint32_t local = (tr - sh_row * shard_px) * shard_ch + (ct - sh_col * shard_ch);
        const uint32_t shard = sh_row * num_slices + sh_col;
        if (shard != src_shard) {  // the accessor walk once per shard: a shard's tiles are contiguous in L1
            src_shard = shard;
            src_shard_base = (sh_row == own_shard_row && sh_col == own_slice)
                                 ? get_noc_addr(shard_base)
                                 : in_acc.get_noc_addr(sh_row * shard_px * in_ct + sh_col * shard_ch);
        }
        return src_shard_base + local * in_tile_bytes;
    };
    // n consecutive source tile rows [s0, s0 + n) (all in one face half) of the tile at local address src
    // on the core set by noc_async_read_set_state -> edge-block rows [k0, k0 + n) of the tile at dst.
    [[maybe_unused]] auto edge_rows_read = [&](uint32_t src, uint32_t dst, uint32_t s0, uint32_t k0, uint32_t n) {
        for (uint32_t h = 0; h < 2; ++h) {  // left / right face of the row
            uint32_t k = k0, s = s0, left = n;
            while (left > 0) {
                const uint32_t run_k = 16 - k % 16;  // rows to the end of the destination face
                const uint32_t run = run_k < left ? run_k : left;
                const uint32_t so = edge_exp_bytes + ((s / 16) * 2 + h) * edge_face_bytes + (s % 16) * edge_face_row;
                const uint32_t dof = edge_exp_bytes + ((k / 16) * 2 + h) * edge_face_bytes + (k % 16) * edge_face_row;
                noc_async_read_with_state(src + so, dst + dof, run * edge_face_row);
                k += run;
                s += run;
                left -= run;
            }
        }
    };
    [[maybe_unused]] auto edge_blocks_of = [&](const conv2d_nhwc::MBlock& mb,
                                               const conv2d_nhwc::FillExtent& fx,
                                               const conv2d_nhwc::FillTiles& ft,
                                               uint32_t ct0) {
        const uint32_t e = ft.n_left + ft.n_right;
        const uint32_t wl = ft.wt_lo - 1;  // left edge tile-column (when n_left != 0)
        const uint32_t wr = ft.wt_hi + 1;  // right edge tile-column (when n_right != 0)
        const uint32_t exp_base = get_write_ptr(cb_fill_exp);
        // The band's channel tiles of one tile-row are consecutive tiles of one shard (height sharding,
        // or a band inside one channel slice): one source core / base per (row, side).
        const bool contig =
            is_sharded && (ct0 % (shard_ch ? shard_ch : 1)) + in_ct_block <= shard_ch && ct0 + in_ct_block <= in_ct;
        for (uint32_t j = 0; j < ft.edge_blocks; ++j) {
            const uint32_t t0 = j * ft.edge_rows;
            const uint32_t t1 = (t0 + ft.edge_rows) < ft.rows ? (t0 + ft.edge_rows) : ft.rows;
            cb_reserve_back(cb_input_tiles, in_ct_block);
            const uint32_t dst = tiles_base + tiles_wr * tiles_block_bytes;
            tiles_wr = tiles_wr + 1 == fill_tiles_ring ? 0 : tiles_wr + 1;
            uint32_t stg = exp_base;
            for (uint32_t t = t0; t < t1; ++t) {
                const uint32_t ih = static_cast<uint32_t>(fx.ih_base + static_cast<int32_t>(fx.r_a + t));
                const uint32_t tr_row = (mb.n * img_h + ih) * in_wt;
                const uint32_t k0 = (t - t0) * e;
                for (uint32_t side = 0; side < 2; ++side) {
                    const uint32_t n = side == 0 ? ft.n_left : ft.n_right;
                    if (n == 0) {
                        continue;
                    }
                    const uint32_t tr = tr_row + (side == 0 ? wl : wr);
                    const uint32_t s0 = side == 0 ? 32 - n : 0;
                    const uint32_t kb = side == 0 ? k0 : k0 + ft.n_left;
                    uint64_t base = tile_src(tr, ct0 < in_ct ? ct0 : in_ct - 1);
                    for (uint32_t i = 0; i < in_ct_block; ++i) {
                        if (i == 0 || !contig) {
                            if (i != 0) {
                                base = tile_src(tr, (ct0 + i) < in_ct ? (ct0 + i) : (in_ct - 1));
                            }
                            noc_async_read_set_state(base);
                        }
                        const uint32_t src = static_cast<uint32_t>(base) + (contig ? i * in_tile_bytes : 0);
                        const uint32_t d = dst + i * in_tile_bytes;
                        if constexpr (edge_exp_bytes != 0) {
                            noc_async_read_with_state(src + (side == 0 ? 32 : 0), stg, 32);  // faces 2,3 / 0,1
                            stg += 32;
                        }
                        edge_rows_read(src, d, s0, kb, n);
                    }
                }
            }
            noc_async_read_barrier();
            if constexpr (edge_exp_bytes != 0) {
                invalidate_l1_cache();
                volatile uint8_t* x = reinterpret_cast<volatile uint8_t*>(exp_base);
                for (uint32_t t = t0; t < t1; ++t) {
                    const uint32_t k0 = (t - t0) * e;
                    for (uint32_t side = 0; side < 2; ++side) {
                        const uint32_t n = side == 0 ? ft.n_left : ft.n_right;
                        if (n == 0) {
                            continue;
                        }
                        const uint32_t s0 = side == 0 ? 32 - n : 0;
                        const uint32_t kb = side == 0 ? k0 : k0 + ft.n_left;
                        for (uint32_t i = 0; i < in_ct_block; ++i) {
                            volatile uint8_t* d = reinterpret_cast<volatile uint8_t*>(dst + i * in_tile_bytes);
                            for (uint32_t q = 0; q < n; ++q) {
                                const uint32_t k = kb + q;
                                const uint32_t sr = (s0 + q) % 16;
                                d[(k / 16) * 32 + k % 16] = x[sr];
                                d[(k / 16) * 32 + 16 + k % 16] = x[16 + sr];
                            }
                            x += 32;
                        }
                    }
                }
                asm volatile("fence" ::: "memory");
            }
            cb_push_back(cb_input_tiles, in_ct_block);
        }
    };
    // Read + push every input tile-block of local unit `local`'s window fill, in the reader's placement
    // order (in-image window rows, then input tile-columns), fill_batch blocks per reservation / barrier.
    // A reservation waits only on compute's untilize of the previous fill.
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
            uint32_t left = ft.count - ft.edge_blocks, cur = 0, batch = 0;
            for (uint32_t r = 0; r < fx.need_rows && left > 0; ++r) {
                const int32_t ih = fx.ih_base + static_cast<int32_t>(r);
                // zeros: out-of-image rows are zero slots (no tiles). Other modes: every row is mapped.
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
                        batch = left < fill_batch ? left : fill_batch;
                        cb_reserve_back(cb_input_tiles, batch * in_ct_block);
                    }
                    const uint32_t dst = tiles_base + tiles_wr * tiles_block_bytes;
                    tiles_wr = tiles_wr + 1 == fill_tiles_ring ? 0 : tiles_wr + 1;
                    for (uint32_t i = 0; i < in_ct_block; ++i) {
                        read_tile(tr, (ct0 + i) < in_ct ? (ct0 + i) : (in_ct - 1), dst + i * in_tile_bytes);
                    }
                    --left;
                    if (++cur == batch) {
                        flush_run();
                        noc_async_read_barrier();
                        for (uint32_t i = 0; i < cur; ++i) {
                            cb_push_back(cb_input_tiles, in_ct_block);
                        }
                        cur = 0;
                    }
                }
            }
            if constexpr (conv2d_nhwc::c_edge_split) {
                if (ft.edge_blocks != 0) {
                    MaybeDeviceZoneScope("writer_edge_reads");
                    edge_blocks_of(mb, fx, ft, ct0);
                }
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
