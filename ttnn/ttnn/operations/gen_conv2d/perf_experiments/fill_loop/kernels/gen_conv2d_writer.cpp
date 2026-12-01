// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_conv2d — writer kernel (BRISC / NoC1).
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
#include "ttnn/ttnn/operations/gen_conv2d/perf_experiments/fill_loop/kernels/gen_conv2d_zones.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp"
#include "ttnn/ttnn/operations/gen_conv2d/perf_experiments/fill_loop/kernels/gen_conv2d_common.hpp"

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
constexpr uint32_t tiles_per_row = row_pitch / 32 > 0 ? row_pitch / 32 : 1;
// Flat TILE output (CT out_flat, the native [1, 1, N*H_out*W_out, C_out] form with W_out % 32 != 0): the
// flat output-pixel map (row_pitch 0). The host makes every block whole output rows (block_w_out == W_out)
// starting at a 32-aligned flat pixel, so matmul tile-row mt is output tile-row q0 / 32 + mt and no two
// blocks (cores) share an output tile.
constexpr bool out_flat = get_named_compile_time_arg_val("out_flat") != 0;
// Narrow blocks (host L1 fallback): ONE output row, part of its width -- still one contiguous flat range,
// stored through the lead map.
static_assert(
    !out_tiled || (out_flat ? (row_pitch == 0 && (block_w_out == out_w || block_h_out == 1))
                            : (row_pitch % 32 == 0 && row_pitch > 0)),
    "TILE output: the row-pitch map, or the flat map over whole output rows (or one-row blocks)");

// Flat TILE output whose images start mid-tile (CT out_lead, Refinement 8b): the reader places the block at
// matmul row m_lead = q_start % 32 (q_start: the block's flat start), so matmul tile-row mt is still output
// tile-row q_start / 32 + mt. A block's first / last tile is shared with the neighbouring block (often on
// another core): each block writes only ITS rows of it (store_tile_rows), so the two writes touch disjoint
// bytes of the tile and no merge or hand-off is needed. Rows past the tensor's last pixel go with the last tile.
constexpr bool out_lead = get_named_compile_time_arg_val("out_lead") != 0;
constexpr uint32_t out_total_px = get_named_compile_time_arg_val("out_total_px");
static_assert(!out_lead || out_flat, "lead map: flat TILE output");
static_assert(!out_flat || block_w_out == out_w || out_lead, "narrow flat blocks: lead map");
// Tile byte layout for a row range: four 16x16 faces (rows 0-15: faces 0 / 1, rows 16-31: faces 2 / 3).
// bfloat8_b (1088 B): 64 B of exponents (one per face row, face-major), then 4 x 256 B of mantissas
// (16 B per face row). 16 / 32-bit: 16 x e B per face row.
constexpr bool out_bfp8 = out_tile_bytes == 1088;
static_assert(
    !out_lead || out_bfp8 || out_tile_bytes == 2048 || out_tile_bytes == 4096, "lead map: bf8 / 16 / 32-bit tiles");
constexpr uint32_t face_row_bytes = out_bfp8 ? 16 : out_tile_bytes / 64;
constexpr uint32_t face_bytes = 16 * face_row_bytes;
constexpr uint32_t face_data0 = out_bfp8 ? 64 : 0;

// ROW_MAJOR output sharded along channels (BLOCK / WIDTH, CT out_page_ch < c_out): a page is one row of ONE
// shard (out_page_ch channels), so an output pixel's C_out spans out_pages_per_row pages on different cores;
// a pixel's channel run is stored as its per-page pieces (store_px).
constexpr uint32_t out_page_ch = get_named_compile_time_arg_val("out_page_ch");
constexpr uint32_t out_pages_per_row = (c_out + out_page_ch - 1) / out_page_ch;
constexpr bool out_ch_paged = out_pages_per_row > 1;
static_assert(!out_ch_paged || (!out_tiled && !gen_conv2d::c_bank_run), "channel-paged: RM sharded output");
constexpr uint32_t row_stride_bytes = block_n_tiles * 32 * e_out;  // one untilized pixel row in the CB
constexpr bool contiguous_pixels = block_w_out == out_w;
// Bank-run writes (gen_conv2d_common.hpp bank_group): block rows are bank-major. When a block row is
// exactly one output page (one full-width n-block, CT bank_run_coalesced) a group's rows inside one
// write batch are one contiguous run of pages in one DRAM bank -> one write; otherwise each row is
// written to its permuted pixel page.
constexpr bool bank_run = gen_conv2d::c_bank_run;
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
constexpr uint32_t cb_split_token = get_named_compile_time_arg_val("cb_split_token");

// Weight pipeline (CT weight_wl, Perf 1 tournament 3): on the multicast injector, THIS RISC (BRISC, NoC1) reads every
// weight step from DRAM into its own slot (every step has its own slot: total steps <= weight_depth) and hands each to
// the reader with a 16 B token on cb_wl_token; the reader (NCRISC, NoC0) only multicasts. The DRAM read of
// step s+1 then runs while step s is multicast, instead of read -> multicast -> read -> ... on one RISC.
constexpr bool weight_wl = get_named_compile_time_arg_val("weight_wl") != 0;
constexpr uint32_t cb_wl_token = get_named_compile_time_arg_val("cb_wl_token");
constexpr uint32_t cb_weight_tiles = get_named_compile_time_arg_val("cb_weight_tiles");
constexpr uint32_t wl_num_k_blocks = get_named_compile_time_arg_val("num_k_blocks");
constexpr uint32_t wl_mcast_units = get_named_compile_time_arg_val("mcast_units");
constexpr uint32_t wl_weight_depth = get_named_compile_time_arg_val("weight_depth");
constexpr uint32_t wl_block_k_tiles = get_named_compile_time_arg_val("block_k_tiles");
constexpr uint32_t wl_k_block_taps = get_named_compile_time_arg_val("k_block_taps");
constexpr uint32_t wl_chunk_tiles = get_named_compile_time_arg_val("k_block_chunk_tiles");
constexpr uint32_t wl_num_taps = get_named_compile_time_arg_val("num_taps");
constexpr uint32_t wl_tap_tiles = get_named_compile_time_arg_val("tap_tiles");
constexpr uint32_t wl_chunks_per_tap = get_named_compile_time_arg_val("chunks_per_tap");
constexpr uint32_t wl_num_tap_groups = get_named_compile_time_arg_val("num_tap_groups");
constexpr uint32_t wl_k_band_tiles = get_named_compile_time_arg_val("k_band_tiles");
constexpr uint32_t wl_w_tile_bytes = get_named_compile_time_arg_val("w_tile_bytes");
constexpr bool wl_has_bias = get_named_compile_time_arg_val("has_bias") != 0;
constexpr uint32_t wl_total_steps = wl_mcast_units * wl_num_k_blocks;
static_assert(!weight_wl || wl_total_steps <= wl_weight_depth, "wl: every weight step has its own slot");
static_assert(!weight_wl || !wl_has_bias, "wl: no bias K-block (the host never selects it with a bias)");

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
    // Read + push every input tile-block of local unit `local`'s window fill, in the reader's placement
    // order (in-image window rows, then input tile-columns), fill_batch blocks per reservation / barrier.
    // A reservation waits only on compute's untilize of the previous fill.
    auto fill_tiles_of = [&](uint32_t local) {
        if constexpr (fill_reads) {
            if (local >= num_units || !gen_conv2d::unit_fills_window(first_unit + local, local)) {
                return;
            }
#ifdef FL_DRY
            {
                // Diagnostic: the walk's pure RISC cost (address math + run merge, no CB ops, no NoC).
                MaybeDeviceZoneScope("writer_fill_dry");
                const uint32_t unit = first_unit + local;
                const uint32_t ct0 = ((unit / num_n_blocks) % num_bands) * band_cin / 32;
                const gen_conv2d::MBlock mb = gen_conv2d::decode_m_block(gen_conv2d::unit_m_block(unit));
                const gen_conv2d::FillExtent fx = gen_conv2d::fill_extent(mb);
                const gen_conv2d::FillTiles ft = gen_conv2d::fill_tiles(fx, mb.n);
                volatile uint32_t sink = 0;
                uint32_t left = ft.count, wr = tiles_wr, nruns = 0;
                uint64_t src = 0;
                uint32_t rdst = 0, rbytes = 0, rshard = 0, rnext = 0;
                for (uint32_t r = 0; r < fx.need_rows && left > 0; ++r) {
                    const int32_t ih = gen_conv2d::win_ih(fx, r);
                    const bool row_in = gen_conv2d::c_pad_mode == gen_conv2d::PAD_ZEROS
                                            ? (ih >= 0 && ih < static_cast<int32_t>(img_h) && fx.c_a < fx.c_b)
                                            : true;
                    if (!row_in) {
                        continue;
                    }
                    const gen_conv2d::RowSpan rs = gen_conv2d::row_span(ft, mb.n, gen_conv2d::map_coord(ih, img_h));
                    for (uint32_t j = 0; j < rs.cnt; ++j) {
                        const uint32_t tr = rs.tr0 + j;
                        const uint32_t dst = tiles_base + wr * tiles_block_bytes;
                        wr = wr + 1 == fill_tiles_ring ? 0 : wr + 1;
                        for (uint32_t i = 0; i < in_ct_block; ++i) {
                            const uint32_t ct = (ct0 + i) < in_ct ? (ct0 + i) : (in_ct - 1);
                            const uint32_t d = dst + i * in_tile_bytes;
                            const uint32_t sh_row = tr / shard_px;
                            const uint32_t sh_col = ct / shard_ch;
                            const uint32_t loc = (tr - sh_row * shard_px) * shard_ch + (ct - sh_col * shard_ch);
                            const uint32_t shard = sh_row * num_slices + sh_col;
                            if (rbytes != 0 && shard == rshard && loc == rnext && d == rdst + rbytes) {
                                rbytes += in_tile_bytes;
                                ++rnext;
                                continue;
                            }
                            sink = static_cast<uint32_t>(src) + rbytes;
                            ++nruns;
                            src = (sh_row == own_shard_row && sh_col == own_slice)
                                      ? get_noc_addr(shard_base + loc * in_tile_bytes)
                                      : in_acc.get_noc_addr(tr * in_ct + ct);
                            rdst = d;
                            rbytes = in_tile_bytes;
                            rshard = shard;
                            rnext = loc + 1;
                        }
                        --left;
                    }
                }
                sink = static_cast<uint32_t>(src) + nruns;
            }
#endif
            MaybeDeviceZoneScope("writer_fill_reads");
            const uint32_t unit = first_unit + local;
            const uint32_t ct0 = ((unit / num_n_blocks) % num_bands) * band_cin / 32;
            const gen_conv2d::MBlock mb = gen_conv2d::decode_m_block(gen_conv2d::unit_m_block(unit));
            const gen_conv2d::FillExtent fx = gen_conv2d::fill_extent(mb);
            const gen_conv2d::FillTiles ft = gen_conv2d::fill_tiles(fx, mb.n);
            uint32_t left = ft.count, cur = 0, batch = 0;
            // First-fill split (gen_conv2d_common.hpp): blocks >= half are the reader's; their batch is
            // complete when its token arrives (instead of this RISC's read barrier).
            const bool split = gen_conv2d::c_fill_split && local == 0 && ft.count <= fill_tiles_ring;
            const uint32_t half = split ? gen_conv2d::split_half(ft.count, fill_batch) : 0xFFFFFFFFu;
#ifdef FL_WALK
            // fill_loop (perf experiment): segment walk. A sharded fill whose band block lies in one shard slice
            // resolves its source once per (window row, shard) segment instead of per tile: a segment's blocks
            // are consecutive tile-rows of one shard, so with a whole-slice block (in_ct_block == shard_ch) they
            // are one contiguous run -> one read (merged across rows when the next row continues it, as the
            // per-tile merge did); otherwise one read per block at a fixed shard stride. Segments end at batch
            // ends and the ring end, so the NoC transactions are exactly the per-tile merge's. One push per
            // batch (split at the ring end; compute waits per block, so push grouping is invisible).
            // FL_TRID: the batch barrier is pipelined -- batch b is issued under read trid (b & 1) + 1, then
            // batch b-1 is waited (by trid) and pushed, so a batch's round trip overlaps the next batch's issue.
            if constexpr (is_sharded) {
                const bool whole_block =
                    ct0 + in_ct_block <= in_ct && ct0 / shard_ch == (ct0 + in_ct_block - 1) / shard_ch;
#if defined(FL_WALK0)
                const bool walk_on = local == 0;
#elif defined(FL_WALK1)
                const bool walk_on = local != 0;
#else
                const bool walk_on = true;
#endif
                if (!split && whole_block && walk_on) {
                    constexpr bool row_contig = in_ct_block == shard_ch;
                    constexpr uint32_t sh_stride = shard_ch * in_tile_bytes;  // one tile-row in a shard
#ifdef FL_TRID
                    constexpr bool pipe = fill_tiles_ring >= 2 * fill_batch;
#else
                    constexpr bool pipe = false;
#endif
                    const uint32_t sh_col = ct0 / shard_ch;
                    const uint32_t ct_in = ct0 - sh_col * shard_ch;
                    const bool own_col = sh_col == own_slice;
                    [[maybe_unused]] uint32_t push_wr = tiles_wr, bleft = 0, batch = 0, prev = 0, trid = 1;
                    auto push = [&](uint32_t n) {
                        const uint32_t to_end = fill_tiles_ring - push_wr;
                        if (n >= to_end) {
                            cb_push_back(cb_input_tiles, to_end * in_ct_block);
                            n -= to_end;
                            push_wr = 0;
                        }
                        if (n != 0) {
                            cb_push_back(cb_input_tiles, n * in_ct_block);
                            push_wr += n;
                        }
                    };
                    uint64_t rsrc = 0;
                    uint32_t rdst = 0, rbytes = 0, rnext_tr = 0;
                    uint32_t left = ft.count;
                    for (uint32_t r = 0; r < fx.need_rows && left > 0; ++r) {
                        const int32_t ih = gen_conv2d::win_ih(fx, r);
                        const bool row_in = gen_conv2d::c_pad_mode == gen_conv2d::PAD_ZEROS
                                                ? (ih >= 0 && ih < static_cast<int32_t>(img_h) && fx.c_a < fx.c_b)
                                                : true;
                        if (!row_in) {
                            continue;
                        }
                        const gen_conv2d::RowSpan rs = gen_conv2d::row_span(ft, mb.n, gen_conv2d::map_coord(ih, img_h));
                        uint32_t j = 0;
                        while (j < rs.cnt) {
                            if (bleft == 0) {
#ifdef FL_GB
                                // later fills (background, off this core's critical path): smaller batches
                                const uint32_t fb = local == 0 ? fill_batch : FL_GB;
#else
                                const uint32_t fb = fill_batch;
#endif
                                batch = left < fb ? left : fb;
                                cb_reserve_back(cb_input_tiles, (prev + batch) * in_ct_block);
                                if constexpr (pipe) {
                                    noc_async_read_set_trid(trid);
                                }
                                bleft = batch;
                            }
                            const uint32_t tr = rs.tr0 + j;
                            const uint32_t sh_row = tr / shard_px;
                            const uint32_t tr_in = tr - sh_row * shard_px;
                            uint32_t n = rs.cnt - j;
                            n = n < bleft ? n : bleft;
                            n = n < fill_tiles_ring - tiles_wr ? n : fill_tiles_ring - tiles_wr;
                            n = n < shard_px - tr_in ? n : shard_px - tr_in;
                            const uint32_t dst = tiles_base + tiles_wr * tiles_block_bytes;
                            if (row_contig && rbytes != 0 && tr == rnext_tr && tr_in != 0 && dst == rdst + rbytes) {
                                rbytes += n * tiles_block_bytes;  // continues the previous row's run
                            } else {
                                const uint32_t local = tr_in * shard_ch + ct_in;
                                const uint64_t src = (sh_row == own_shard_row && own_col)
                                                         ? get_noc_addr(shard_base + local * in_tile_bytes)
                                                         : in_acc.get_noc_addr(tr * in_ct + ct0);
                                if constexpr (row_contig) {
                                    if (rbytes != 0) {
                                        noc_async_read(rsrc, rdst, rbytes);
                                    }
                                    rsrc = src;
                                    rdst = dst;
                                    rbytes = n * tiles_block_bytes;
                                } else {
                                    for (uint32_t k = 0; k < n; ++k) {
                                        noc_async_read(
                                            src + k * sh_stride, dst + k * tiles_block_bytes, tiles_block_bytes);
                                    }
                                }
                            }
                            rnext_tr = tr + n;
                            tiles_wr += n;
                            if (tiles_wr == fill_tiles_ring) {
                                tiles_wr = 0;
                            }
                            j += n;
                            left -= n;
                            bleft -= n;
                            if (bleft == 0) {
                                if (rbytes != 0) {
                                    noc_async_read(rsrc, rdst, rbytes);
                                    rbytes = 0;
                                }
                                if constexpr (pipe) {
                                    if (prev != 0) {
                                        noc_async_read_barrier_with_trid(trid ^ 3);
                                        push(prev);
                                    }
                                    prev = batch;
                                    trid ^= 3;
                                } else {
                                    noc_async_read_barrier();
                                    push(batch);
                                }
                            }
                        }
                    }
                    if constexpr (pipe) {
                        if (prev != 0) {
                            noc_async_read_barrier_with_trid(trid ^ 3);
                            push(prev);
                        }
                        noc_async_read_set_trid(0);
                    }
                    return;
                }
            }
#endif
            uint32_t blk = 0;
            for (uint32_t r = 0; r < fx.need_rows && left > 0; ++r) {
                const int32_t ih = gen_conv2d::win_ih(fx, r);
                // zeros: out-of-image rows are zero slots (no tiles). Other modes: every row is mapped.
                const bool row_in = gen_conv2d::c_pad_mode == gen_conv2d::PAD_ZEROS
                                        ? (ih >= 0 && ih < static_cast<int32_t>(img_h) && fx.c_a < fx.c_b)
                                        : true;
                if (!row_in) {
                    continue;
                }
                const gen_conv2d::RowSpan rs = gen_conv2d::row_span(ft, mb.n, gen_conv2d::map_coord(ih, img_h));
                for (uint32_t j = 0; j < rs.cnt; ++j) {
                    const uint32_t tr = rs.tr0 + j;
                    if (cur == 0) {
                        batch = left < fill_batch ? left : fill_batch;
                        cb_reserve_back(cb_input_tiles, batch * in_ct_block);
                    }
                    const uint32_t dst = tiles_base + tiles_wr * tiles_block_bytes;
                    tiles_wr = tiles_wr + 1 == fill_tiles_ring ? 0 : tiles_wr + 1;
                    if (blk++ < half) {
                        for (uint32_t i = 0; i < in_ct_block; ++i) {
                            read_tile(tr, (ct0 + i) < in_ct ? (ct0 + i) : (in_ct - 1), dst + i * in_tile_bytes);
                        }
                    }
                    --left;
                    if (++cur == batch) {
                        flush_run();
                        if (blk > half) {
                            cb_wait_front(cb_split_token, 1);
                            cb_pop_front(cb_split_token, 1);
                        } else {
                            noc_async_read_barrier();
                        }
                        for (uint32_t i = 0; i < cur; ++i) {
                            cb_push_back(cb_input_tiles, in_ct_block);
                        }
                        cur = 0;
                    }
                }
            }
        }
    };
    // The injector's writer reads weight step 0, then its first window fill (the reader's first K-block
    // needs both), then the remaining steps (reading every step first measured 015 38.4 vs 28.9 us).
    auto wl_reads = [&](uint32_t from_step, uint32_t to_step) {
        if constexpr (weight_wl) {
            constexpr auto w_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
            const uint32_t w_addr = get_arg_val<uint32_t>(6);
            const uint32_t wl_injector = get_arg_val<uint32_t>(7);  // 1 on the multicast injector
            if (wl_injector != 0) {
                MaybeDeviceZoneScope("writer_wl_reads");
                const auto w_acc = TensorAccessor(w_args, w_addr, wl_w_tile_bytes);
                const uint32_t w_cb_base = get_write_ptr(cb_weight_tiles);
                constexpr uint32_t block_bytes = wl_block_k_tiles * block_n_tiles * wl_w_tile_bytes;
                for (uint32_t step = from_step; step < wl_total_steps && step < to_step; ++step) {
                    const uint32_t kb = step % wl_num_k_blocks;
                    const uint32_t n_block = (step / wl_num_k_blocks) % num_n_blocks;
                    const uint32_t w_base = w_cb_base + step * block_bytes;
                    const uint32_t tap_group = kb / wl_chunks_per_tap;
                    const uint32_t chunk = kb - tap_group * wl_chunks_per_tap;
                    const uint32_t taps_left = wl_num_taps - tap_group * wl_k_block_taps;
                    const uint32_t real_taps = taps_left < wl_k_block_taps ? taps_left : wl_k_block_taps;
                    const uint32_t chunk_left = wl_tap_tiles - chunk * wl_chunk_tiles;
                    const uint32_t real_chunk = chunk_left < wl_chunk_tiles ? chunk_left : wl_chunk_tiles;
                    for (uint32_t nl = 0; nl < block_n_tiles; ++nl) {
                        const uint32_t nt = n_block * block_n_tiles + nl;
                        if (nt >= n_band_tiles) {
                            break;
                        }
                        for (uint32_t lt = 0; lt < real_taps; ++lt) {
                            const uint32_t t = tap_group * wl_k_block_taps + lt;
                            for (uint32_t c = 0; c < real_chunk; ++c) {
                                const uint32_t kt = t * wl_tap_tiles + chunk * wl_chunk_tiles + c;
                                const uint32_t local_k = lt * wl_chunk_tiles + c;
                                noc_async_read(
                                    w_acc.get_noc_addr(kt * n_band_tiles + nt),
                                    w_base + (local_k * block_n_tiles + nl) * wl_w_tile_bytes,
                                    wl_w_tile_bytes);
                            }
                        }
                    }
                    noc_async_read_barrier();
                    cb_reserve_back(cb_wl_token, 1);
                    cb_push_back(cb_wl_token, 1);
                }
            }
        }
    };
    wl_reads(0, 1);
    fill_tiles_of(0);
    wl_reads(1, wl_total_steps);
#ifdef FL_LA2
    // fill_loop (perf experiment) lookahead 2: fill u+2 is read before unit u's output is stored. Its
    // reservation waits only on compute's untilize of fill u+1 (in unit u, before unit u's pack), so it no
    // longer queues behind unit u-1's output writes.
    fill_tiles_of(1);
    constexpr uint32_t fill_ahead = 2;
#else
    constexpr uint32_t fill_ahead = 1;
#endif

    for (uint32_t u = 0; u < num_units; ++u) {
        MaybeDeviceZoneScope("writer_unit");  // includes the waits on compute's output tiles
        fill_tiles_of(u + fill_ahead);        // a later unit's fill, while compute works this unit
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
            const uint32_t q_start = (n * out_h + h0) * out_w + w0;  // flat map: the block's first pixel
            const uint32_t m_lead = out_lead ? q_start % 32 : 0;
            const uint32_t m_end = m_lead + valid_px;
            for (uint32_t mt = 0; mt < block_m_tiles; ++mt) {
                cb_wait_front(cb_output_rows, block_n_tiles);
                const uint32_t r = mt / tiles_per_row;
                const uint32_t wl = mt - r * tiles_per_row;
                if (out_flat ? mt * 32 < m_end : (r < valid_h && wl * 32 < valid_w)) {
                    const uint32_t tr = out_flat ? q_start / 32 + mt : (n * out_h + h0 + r) * out_wt + w0 / 32 + wl;
                    // This block's rows of the tile [lo, hi): all 32 unless it shares the tile (lead map).
                    uint32_t lo = 0, hi = 32;
                    if constexpr (out_lead) {
                        lo = mt == 0 ? m_lead : 0;
                        if (m_end - mt * 32 < 32 && q_start + valid_px != out_total_px) {
                            hi = m_end - mt * 32;
                        }
                    }
                    const uint32_t l1 = get_read_ptr(cb_output_rows);
                    for (uint32_t nl = 0; nl < block_n_tiles; ++nl) {
                        const uint32_t ct = ct_base + nl;
                        if (ct >= out_ct || nt_base + nl >= n_band_tiles) {
                            break;
                        }
                        const uint32_t src = l1 + nl * out_page_bytes;
                        if (lo == 0 && hi == 32) {
                            noc_async_write(src, out_acc.get_noc_addr(tr * out_ct + ct), out_page_bytes);
                            continue;
                        }
                        // store_tile_rows: per row half, its two faces' row runs (bf8: + their exponents).
                        for (uint32_t h = 0; h < 32; h += 16) {
                            const uint32_t a = (lo > h ? lo : h) - h;
                            const uint32_t b = (hi < h + 16 ? hi : h + 16);
                            if (b <= h || a >= b - h) {
                                continue;
                            }
                            const uint32_t rows = b - h - a;
                            for (uint32_t f = h / 8; f < h / 8 + 2; ++f) {
                                const uint32_t off = face_data0 + f * face_bytes + a * face_row_bytes;
                                noc_async_write(
                                    src + off, out_acc.get_noc_addr(tr * out_ct + ct, off), rows * face_row_bytes);
                                if constexpr (out_bfp8) {
                                    noc_async_write(
                                        src + f * 16 + a, out_acc.get_noc_addr(tr * out_ct + ct, f * 16 + a), rows);
                                }
                            }
                        }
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
                    const gen_conv2d::BankGroup bg = gen_conv2d::bank_group<NUM_DRAM_BANKS>(valid_px, g);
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
        if (!out_ch_paged && contiguous_pixels && valid_ch == block_n_tiles * 32) {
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
                if constexpr (out_ch_paged) {
                    uint32_t src = l1, co = co0, left = valid_ch;
                    while (left > 0) {
                        const uint32_t pg = co / out_page_ch;
                        const uint32_t off = co - pg * out_page_ch;
                        const uint32_t n = (out_page_ch - off) < left ? (out_page_ch - off) : left;
                        noc_async_write(
                            src, out_acc.get_noc_addr(page * out_pages_per_row + pg, off * e_out), n * e_out);
                        src += n * e_out;
                        co += n;
                        left -= n;
                    }
                } else {
                    noc_async_write(l1, out_acc.get_noc_addr(page, co0 * e_out), valid_bytes);
                }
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
