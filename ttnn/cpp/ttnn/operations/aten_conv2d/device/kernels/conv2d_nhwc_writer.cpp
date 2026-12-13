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

// Shared window fill (Perf 1, CT fill_share; host: n-grouped plans with TILE-input window fills). In an n-grouped plan
// the nnb cores holding one m-block (one per band, the same within-band index) read the SAME window fill. Every
// window-fill block (one window row x one input tile-column x in_ct_block channel tiles) is read from DRAM once per
// group instead of once per core: core j of the group (its band index) reads channel tiles [j*B/n, (j+1)*B/n) of the
// block into its own cb_input_tiles slot and writes them into the other n-1 cores' slot (same L1 address: every CB is
// allocated at one address over the core range) — an all-gather over this RISC's NoC.
// Protocol per block k (monotonic counters, no resets): reserve own slot -> inc every peer's READY sem -> DRAM-read own
// share (into my own, already reserved slot) -> read barrier -> wait own READY >= (n-1)(k+1) (every peer's slot free)
// -> write share to each peer -> write barrier (landed) -> inc every peer's DATA sem -> wait own DATA >= (n-1)(k+1) ->
// push. A peer's READY(k+1) needs its DATA(k) from me, which I send only after passing READY(k): the counts never mix
// blocks. Measured (perf_experiments/fill_share, chip 2, same session): unet_l2_3x3 593.2 -> 452.9 us (stage-0 fill
// done at ~100 us instead of ~197; fill DRAM 44 MB -> ~9 MB), unet_up0_cat1920_3x3 -16 %, unet_up0_cat2560_3x3 -22 %,
// unet_l1_3x3 -24 %, unet_up1_cat960_3x3 -15 %, unet_up0_shortcut_1x1 -19 %; bit-identical outputs.
// Raw NoC calls (peer noc_async_write + noc_semaphore_inc / _wait_min): dataflow_kernel_lib has no peer all-gather into
// a CB slot, and ttnn.Mcast / McastArgs multicast to one rectangle only, while a group's cores sit group_rows apart in
// one grid column, interleaved with the other groups' cores.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/operations/aten_conv2d/device/kernels/aten_conv2d_args.hpp"
#include "ttnn/cpp/ttnn/operations/aten_conv2d/device/kernels/conv2d_nhwc_common.hpp"
#include "ttnn/cpp/ttnn/operations/aten_conv2d/device/kernels/l1_alias.hpp"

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

// aten_conv2d NCHW entry (Refinement 1, conv2d_nhwc_common.hpp c_nchw): phase A this RISC writes compute's NHWC
// scratch tiles, then waits on the grid barrier before its window fill reads; phase C it writes compute's NCHW output
// tiles (zeros in the tile padding) as whole half-tiles / tiles. Units arrive as the reader's tokens (cb_phase_tok_w).
constexpr bool nchw = conv2d_nhwc::c_nchw;
constexpr uint32_t cb_phase_scratch = get_named_compile_time_arg_val("cb_phase_scratch");
constexpr uint32_t cb_phase_out = get_named_compile_time_arg_val("cb_phase_out");
constexpr uint32_t cb_phase_tok_w = get_named_compile_time_arg_val("cb_phase_tok_w");
constexpr uint32_t nchw_out_ring = get_named_compile_time_arg_val("nchw_out_ring");
// l1_alias: cb_phase_out may live inside cb_weight_tiles' allocation (alias_off_out = its byte offset there); the
// writer then hands the reader a token once the A -> B grid barrier passed (cb_phase_go: the weight CB is free).
constexpr bool phase_alias = get_named_compile_time_arg_val("phase_alias") != 0;
constexpr uint32_t cb_phase_go = get_named_compile_time_arg_val("cb_phase_go");
constexpr uint32_t alias_off_out = get_named_compile_time_arg_val("alias_off_out");
constexpr uint32_t nchw_out_group = get_named_compile_time_arg_val("nchw_out_group");
constexpr uint32_t img_n = get_named_compile_time_arg_val("img_n");
constexpr uint32_t nchw_k_in = get_named_compile_time_arg_val("nchw_k_in");
constexpr uint32_t nchw_k_out = get_named_compile_time_arg_val("nchw_k_out");
constexpr uint32_t in_ht = get_named_compile_time_arg_val("in_ht");
constexpr uint32_t out_ht = get_named_compile_time_arg_val("out_ht");
constexpr uint32_t nchw_e = get_named_compile_time_arg_val("e_act");
constexpr uint32_t face_row_bytes = 16 * nchw_e;
constexpr uint32_t face_bytes = 256 * nchw_e;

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
// Edge tile-columns read by face rows (only the pixels the window covers): the NCHW entry's scratch, and the NHWC
// entry's TILE input on the untilize_into_window walk, whose window rows keep TILE - 1 slots of lead-in (win_origin)
// so an edge tile's other rows untilize into spill slots, never into a window slot (the same walk either entry).
constexpr bool edge_rows = !is_sharded && conv2d_nhwc::c_pad_mode == conv2d_nhwc::PAD_ZEROS &&
                           (nchw || get_named_compile_time_arg_val("untilize_into_window") != 0);
constexpr uint32_t shard_px = get_named_compile_time_arg_val("shard_px");
constexpr uint32_t shard_ch = get_named_compile_time_arg_val("shard_ch");
constexpr uint32_t cb_input_shard = get_named_compile_time_arg_val("cb_input_shard");
constexpr uint32_t num_slices = get_named_compile_time_arg_val("num_slices");
constexpr uint32_t tiles_block_bytes = in_ct_block * in_tile_bytes;
constexpr uint32_t cb_split_token = get_named_compile_time_arg_val("cb_split_token");
// fill_share CT args (host _fill_share_args): group size n (= num_n_blocks), the two semaphore ids, the RT arg base.
constexpr bool fill_share = get_named_compile_time_arg_val("fill_share") != 0;
constexpr uint32_t share_n = get_named_compile_time_arg_val("share_n");
constexpr uint32_t share_ready_sem = get_named_compile_time_arg_val("share_ready_sem");
constexpr uint32_t share_data_sem = get_named_compile_time_arg_val("share_data_sem");
constexpr uint32_t share_rt_base = get_named_compile_time_arg_val("share_rt_base");
static_assert(!fill_share || share_n >= 2, "fill_share: at least two cores per m-block");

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
    // Buffer addresses: common runtime args (conv2d_nhwc_common.hpp ADDR_*). Per-core RT: 0 first unit, 1 unit count,
    // 2 / 3 own shard row / slice, 4 multicast-injector flag, 5 / 6 core index / count (NCHW entry), 7 / 8 the
    // grid-barrier core (NCHW entry).
    // ys sits ys_offset bytes into the scratch tensor (the host's ADDR_OUT is the scratch base).
    const uint32_t out_addr =
        get_common_arg_val<uint32_t>(aten_conv2d::common_arg::ADDR_OUT) + get_named_compile_time_arg_val("ys_offset");
    const uint32_t first_unit = get_arg_val<uint32_t>(aten_conv2d::writer_rt::FIRST_UNIT);
    const uint32_t num_units = get_arg_val<uint32_t>(aten_conv2d::writer_rt::NUM_UNITS);

    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out_acc = TensorAccessor(out_args, out_addr);
    constexpr uint32_t out_page_bytes = out_tiled ? out_tile_bytes : 0;

    // TILE-input window fill reads (see the header). The tiles ring is written at a locally tracked
    // block index so a batch may wrap the CB end; pushes stay per block.
    constexpr auto in_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    [[maybe_unused]] uint32_t in_addr = 0, own_shard_row = 0, own_slice = 0, shard_base = 0, tiles_base = 0;
    if constexpr (fill_reads) {
        in_addr = get_common_arg_val<uint32_t>(aten_conv2d::common_arg::ADDR_IN);
        own_shard_row = get_arg_val<uint32_t>(aten_conv2d::writer_rt::OWN_SHARD_ROW);  // NO_SHARD: no shard
        own_slice = get_arg_val<uint32_t>(aten_conv2d::writer_rt::OWN_SLICE);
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
    // fill_share state: my band index, every group member's NoC coordinates (writer RT share_rt_base..), the blocks
    // shared so far (identical on every member: one m-block sequence per within-band index).
    [[maybe_unused]] uint32_t share_me = 0, share_k = 0;
    [[maybe_unused]] uint32_t peer_x[fill_share ? share_n : 1], peer_y[fill_share ? share_n : 1];
    [[maybe_unused]] uint32_t ready_addr = 0, data_addr = 0;
    [[maybe_unused]] volatile tt_l1_ptr uint32_t* ready_ptr = nullptr;
    [[maybe_unused]] volatile tt_l1_ptr uint32_t* data_ptr = nullptr;
    if constexpr (fill_share) {
        share_me = get_arg_val<uint32_t>(share_rt_base);
        for (uint32_t p = 0; p < share_n; ++p) {
            peer_x[p] = get_arg_val<uint32_t>(share_rt_base + 1 + 2 * p);
            peer_y[p] = get_arg_val<uint32_t>(share_rt_base + 2 + 2 * p);
        }
        ready_addr = get_semaphore(share_ready_sem);
        data_addr = get_semaphore(share_data_sem);
        ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        data_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data_addr);
    }
    // Read + push every input tile-block of local unit `local`'s window fill, in the reader's placement
    // order (in-image window rows, then input tile-columns), fill_batch blocks per reservation / barrier.
    // A reservation waits only on compute's untilize of the previous fill. Chunk-major (Refinement 7): fill `chunk`
    // of the unit, its in_ct_block (= k_block_chunk_tiles) channel tiles from chunk * in_ct_block.
    auto fill_tiles_of = [&](uint32_t local, uint32_t chunk) {
        if constexpr (fill_reads && !conv2d_nhwc::c_fill_on_reader) {
            const uint32_t unit = conv2d_nhwc::unit_at(first_unit, local);
            if (local >= num_units || !conv2d_nhwc::unit_fills_window(unit, local)) {
                return;
            }
            MaybeDeviceZoneScope("writer_fill_reads");
            const uint32_t ct0 = ((unit / num_n_blocks) % num_bands) * band_cin / 32 + chunk * in_ct_block;
            const conv2d_nhwc::MBlock mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(unit));
            const conv2d_nhwc::FillExtent fx = conv2d_nhwc::fill_extent(mb);
            const conv2d_nhwc::FillTiles ft = conv2d_nhwc::fill_tiles(fx);
            if constexpr (fill_share) {
                // One block per reservation (the all-gather's unit); the first-fill split never applies (NCHW entry).
                const uint32_t lo = share_me * in_ct_block / share_n, hi = (share_me + 1) * in_ct_block / share_n;
                for (uint32_t r = 0; r < fx.need_rows; ++r) {
                    const int32_t ih = conv2d_nhwc::win_row_ih(fx, r);
                    const bool row_in = conv2d_nhwc::c_pad_mode == conv2d_nhwc::PAD_ZEROS
                                            ? (ih >= 0 && ih < static_cast<int32_t>(img_h) && fx.c_a < fx.c_b)
                                            : true;
                    if (!row_in) {
                        continue;
                    }
                    const uint32_t tr_row = (mb.n * img_h + conv2d_nhwc::map_coord(ih, img_h)) * in_wt;
                    for (uint32_t wt = ft.wt_lo; wt <= ft.wt_hi; ++wt) {
                        const uint32_t tr = tr_row + wt;
                        cb_reserve_back(cb_input_tiles, in_ct_block);
                        const uint32_t dst = tiles_base + tiles_wr * tiles_block_bytes;
                        tiles_wr = tiles_wr + 1 == fill_tiles_ring ? 0 : tiles_wr + 1;
                        ++share_k;
                        {
                            MaybeDeviceZoneScope("share_ready");
                            for (uint32_t p = 0; p < share_n; ++p) {
                                if (p != share_me) {
                                    noc_semaphore_inc(get_noc_addr(peer_x[p], peer_y[p], ready_addr), 1);
                                }
                            }
                        }
#ifndef ABL_NO_FILL_READS
                        if constexpr (edge_rows) {
                            constexpr uint32_t face_b = in_tile_bytes / 4, row_b = face_b / 16;
                            const int32_t t0 = static_cast<int32_t>(wt * 32);
                            const int32_t lo_s = fx.iw_base + static_cast<int32_t>(fx.c_a) - t0;
                            const int32_t hi_s = fx.iw_base + static_cast<int32_t>(fx.c_b) - 1 - t0;
                            const uint32_t rlo = lo_s < 0 ? 0 : static_cast<uint32_t>(lo_s);
                            const uint32_t rhi = hi_s > 31 ? 31 : static_cast<uint32_t>(hi_s);
                            for (uint32_t i = lo; i < hi; ++i) {
                                const uint32_t ct = (ct0 + i) < in_ct ? (ct0 + i) : (in_ct - 1);
                                const uint64_t src = in_acc.get_noc_addr(tr * in_ct + ct);
                                const uint32_t d = dst + i * in_tile_bytes;
                                if (rlo == 0 && rhi == 31) {
                                    noc_async_read(src, d, in_tile_bytes);
                                    continue;
                                }
                                for (uint32_t pair = rlo / 16; pair <= rhi / 16; ++pair) {
                                    const uint32_t a = (rlo > pair * 16 ? rlo : pair * 16) - pair * 16;
                                    const uint32_t b = (rhi < pair * 16 + 15 ? rhi : pair * 16 + 15) - pair * 16;
                                    const uint32_t base = pair * 2 * face_b;
                                    if (a == 0 && b == 15) {
                                        noc_async_read(src + base, d + base, 2 * face_b);
                                    } else {
                                        const uint32_t off = base + a * row_b, n = (b - a + 1) * row_b;
                                        noc_async_read(src + off, d + off, n);
                                        noc_async_read(src + off + face_b, d + off + face_b, n);
                                    }
                                }
                            }
                        } else {
                            for (uint32_t i = lo; i < hi; ++i) {
                                read_tile(tr, (ct0 + i) < in_ct ? (ct0 + i) : (in_ct - 1), dst + i * in_tile_bytes);
                            }
                            flush_run();
                        }
                        noc_async_read_barrier();
#endif
                        {
                            // The DRAM read lands in MY slot (free: reserved above), so it needs no peer: only the
                            // writes into the peers' slots wait for their READY. The round trip hides under the read.
                            MaybeDeviceZoneScope("share_ready_wait");
                            noc_semaphore_wait_min(ready_ptr, (share_n - 1) * share_k);
                        }
                        {
                            MaybeDeviceZoneScope("share_data");
                            if (hi > lo) {
                                const uint32_t src_l1 = dst + lo * in_tile_bytes;
                                for (uint32_t q = 1; q < share_n; ++q) {
                                    // Staggered destination order (me+1, me+2, ...): the n senders of a group start on
                                    // n different receivers instead of all on peer 0.
                                    const uint32_t p = share_me + q < share_n ? share_me + q : share_me + q - share_n;
                                    noc_async_write(
                                        src_l1, get_noc_addr(peer_x[p], peer_y[p], src_l1), (hi - lo) * in_tile_bytes);
                                }
                                noc_async_write_barrier();
                            }
                            for (uint32_t p = 0; p < share_n; ++p) {
                                if (p != share_me) {
                                    noc_semaphore_inc(get_noc_addr(peer_x[p], peer_y[p], data_addr), 1);
                                }
                            }
                            noc_semaphore_wait_min(data_ptr, (share_n - 1) * share_k);
                        }
                        cb_push_back(cb_input_tiles, in_ct_block);
                    }
                }
                noc_async_atomic_barrier();
                return;
            }
            uint32_t left = ft.count, cur = 0, batch = 0;
            // First-fill split (conv2d_nhwc_common.hpp): blocks >= half are the reader's; their batch is
            // complete when its token arrives (instead of this RISC's read barrier).
            const bool split = conv2d_nhwc::c_fill_split && (local == 0 || conv2d_nhwc::c_split_every) &&
                               ft.count <= fill_tiles_ring;
            const uint32_t half = split ? conv2d_nhwc::split_half(ft.count, fill_batch) : 0xFFFFFFFFu;
            uint32_t blk = 0;
            for (uint32_t r = 0; r < fx.need_rows && left > 0; ++r) {
                const int32_t ih = conv2d_nhwc::win_row_ih(fx, r);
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
#ifdef ABL_NO_FILL_READS
                    if (false) {
#else
                    if (blk++ < half) {
#endif
                        // Edge tile-columns (NCHW entry, zeros padding): a tile's rows are 32 consecutive pixels, so
                        // only the rows of the pixels the window's in-image columns cover are read: per face pair
                        // (rows 0..15: faces 0, 1; rows 16..31: faces 2, 3) one read when all 16 rows are needed
                        // (the pair is contiguous), else one read per face of just those face rows (a 3x3 block's
                        // one-pixel halo: 2 x 32 B instead of a 2 KB tile). The unread rows of the slot untilize
                        // into the window row's spill margin (host _nchw_spill), never into a window slot.
                        if constexpr (edge_rows) {
                            constexpr uint32_t face_b = in_tile_bytes / 4, row_b = face_b / 16;
                            const int32_t t0 = static_cast<int32_t>(wt * 32);
                            const int32_t lo_s = fx.iw_base + static_cast<int32_t>(fx.c_a) - t0;
                            const int32_t hi_s = fx.iw_base + static_cast<int32_t>(fx.c_b) - 1 - t0;
                            const uint32_t lo = lo_s < 0 ? 0 : static_cast<uint32_t>(lo_s);
                            const uint32_t hi = hi_s > 31 ? 31 : static_cast<uint32_t>(hi_s);
                            for (uint32_t i = 0; i < in_ct_block; ++i) {
                                const uint32_t ct = (ct0 + i) < in_ct ? (ct0 + i) : (in_ct - 1);
                                const uint64_t src = in_acc.get_noc_addr(tr * in_ct + ct);
                                const uint32_t d = dst + i * in_tile_bytes;
                                if (lo == 0 && hi == 31) {
                                    noc_async_read(src, d, in_tile_bytes);
                                    continue;
                                }
                                for (uint32_t pair = lo / 16; pair <= hi / 16; ++pair) {
                                    const uint32_t a = (lo > pair * 16 ? lo : pair * 16) - pair * 16;
                                    const uint32_t b = (hi < pair * 16 + 15 ? hi : pair * 16 + 15) - pair * 16;
                                    const uint32_t base = pair * 2 * face_b;
                                    if (a == 0 && b == 15) {
                                        noc_async_read(src + base, d + base, 2 * face_b);
                                    } else {
                                        const uint32_t off = base + a * row_b, n = (b - a + 1) * row_b;
                                        noc_async_read(src + off, d + off, n);
                                        noc_async_read(src + off + face_b, d + off + face_b, n);
                                    }
                                }
                            }
                        } else {
                            for (uint32_t i = 0; i < in_ct_block; ++i) {
                                read_tile(tr, (ct0 + i) < in_ct ? (ct0 + i) : (in_ct - 1), dst + i * in_tile_bytes);
                            }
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
            const uint32_t w_addr = get_common_arg_val<uint32_t>(aten_conv2d::common_arg::ADDR_WEIGHT);
            // 1 on the multicast injector
            const uint32_t wl_injector = get_arg_val<uint32_t>(aten_conv2d::writer_rt::WL_INJECTOR);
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
    // ---- NCHW entry, phase A: compute's NHWC scratch tiles -> xs; then the grid barrier (xs complete everywhere) ----
    if constexpr (nchw) {
        l1_alias::maybe_rebase<alias_off_out>(cb_phase_out, nchw_out_ring, in_tile_bytes);
    }
    [[maybe_unused]] uint32_t phase_rd = 0;  // cb_phase_out tiles popped (its read index, for phase C's random access)
    // Pop n tiles of cb_phase_out at ring position phase_rd in at most two pieces cut at the ring's end: cb_pop_front
    // moves the CB's read pointer linearly and wraps it only when it lands exactly on the end, so a pop that straddles
    // the end leaves it past the CB (the watcher's cb_pop_front assert). Phase A leaves the position mid-ring when a
    // core's units move a number of rows that is not a multiple of the ring (16-row units), and phase C then pops
    // 32-tile groups from there. The writer's own addresses come from phase_rd, so this only keeps the CB state valid.
    [[maybe_unused]] auto phase_out_pop = [&](uint32_t n) {
        const uint32_t first = phase_rd + n <= nchw_out_ring ? n : nchw_out_ring - phase_rd;
        cb_pop_front(cb_phase_out, first);
        if (n > first) {
            cb_pop_front(cb_phase_out, n - first);
        }
    };
    [[maybe_unused]] uint32_t nchw_core = 0, nchw_cores = 1;
    [[maybe_unused]] uint64_t master_sem = 0;
    [[maybe_unused]] const uint32_t phase_out_base = nchw ? get_read_ptr(cb_phase_out) : 0;
    [[maybe_unused]] const uint32_t phase_scratch = nchw ? get_write_ptr(cb_phase_scratch) : 0;
    // The reader's token per taken unit (its index), NCHW_UNIT_END at the end of a phase.
    [[maybe_unused]] auto next_token = [&]() -> uint32_t {
        cb_wait_front(cb_phase_tok_w, 1);
        const uint32_t k = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_phase_tok_w));
        cb_pop_front(cb_phase_tok_w, 1);
        return k;
    };
    if constexpr (nchw) {
        nchw_core = get_arg_val<uint32_t>(aten_conv2d::writer_rt::CORE_INDEX);
        nchw_cores = get_common_arg_val<uint32_t>(aten_conv2d::common_arg::NUM_CORES);
        master_sem = get_noc_addr(
            get_common_arg_val<uint32_t>(aten_conv2d::common_arg::MASTER_X),
            get_common_arg_val<uint32_t>(aten_conv2d::common_arg::MASTER_Y),
            get_semaphore(get_named_compile_time_arg_val("nchw_sem")));
        {
            // One unit's tiles (up to 16) written together, one flush per unit (cb_phase_out read at a tracked index).
            MaybeDeviceZoneScope("writer_nchw_in");
            for (uint32_t k = next_token(); k != conv2d_nhwc::NCHW_UNIT_END; k = next_token()) {
                const conv2d_nhwc::NchwUnit u = conv2d_nhwc::nchw_unit(k, in_ht, in_wt, in_ct, nchw_k_in);
                const uint32_t nr = conv2d_nhwc::nchw_unit_rows(u, img_h, nchw_k_in);
                if (nr == 0) {
                    continue;
                }
                // Popped in groups (NCHW_OUT_GROUP) so compute refills the ring while this unit's later tiles are
                // written.
                for (uint32_t h0 = 0; h0 < nr; h0 += nchw_out_group) {
                    const uint32_t n = (nr - h0) < nchw_out_group ? (nr - h0) : nchw_out_group;
                    cb_wait_front(cb_phase_out, n);
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint32_t q = phase_rd + i < nchw_out_ring ? phase_rd + i : phase_rd + i - nchw_out_ring;
                        const uint32_t h = u.th * 32 + u.hf * 16 * nchw_k_in + h0 + i;
                        noc_async_write(
                            phase_out_base + q * in_tile_bytes,
                            in_acc.get_noc_addr(((u.n * img_h + h) * in_wt + u.tw) * in_ct + u.tc),
                            in_tile_bytes);
                    }
                    noc_async_writes_flushed();
                    phase_out_pop(n);  // never across the ring's end (a CB read pointer cannot wrap inside a pop)
                    phase_rd = phase_rd + n < nchw_out_ring ? phase_rd + n : phase_rd + n - nchw_out_ring;
                }
            }
            noc_async_write_barrier();
        }
        MaybeDeviceZoneScope("writer_nchw_barrier");
        noc_semaphore_inc(master_sem, 1);
        noc_async_atomic_barrier();
        const uint32_t poll = phase_scratch + get_named_compile_time_arg_val("nchw_scratch_bytes") + 32;
        volatile tt_l1_ptr uint32_t* poll_word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(poll);
        do {
            noc_async_read(master_sem, poll, 4);
            noc_async_read_barrier();
        } while (*poll_word < nchw_cores);
        if constexpr (phase_alias) {
            cb_reserve_back(cb_phase_go, 1);  // l1_alias: every core's phase A drained, the weight CB is free
            cb_push_back(cb_phase_go, 1);
        }
    }

    wl_reads(0, 1);
    fill_tiles_of(0, 0);
    wl_reads(1, wl_total_steps);

    for (uint32_t u = 0; u < num_units; ++u) {
        MaybeDeviceZoneScope("writer_unit");  // includes the waits on compute's output tiles
        // Chunk-major (Refinement 7): this unit's later chunks first — compute untilizes fill c + 1 after chunk c's
        // last tilize, which needs nothing from this RISC's output drain, so the reads stream ahead of compute.
        for (uint32_t c = 1; c < conv2d_nhwc::c_fills_per_unit; ++c) {
            fill_tiles_of(u, c);
        }
        fill_tiles_of(u + 1, 0);  // the next unit's fill, while compute works this unit
        {
            MaybeDeviceZoneScope("writer_first_wait");  // starved until compute packs this unit's first tile-row
            cb_wait_front(cb_output_rows, block_n_tiles);
        }
        const uint32_t unit = conv2d_nhwc::unit_at(first_unit, u);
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

    // ---- NCHW entry, phase C: this core's output scratch writes are done (grid-barrier arrival; the reader waits for
    // every core before reading ys); write the NCHW output tiles of the units this core's reader takes ----
    if constexpr (nchw) {
        noc_semaphore_inc(master_sem, 1);
        noc_async_atomic_barrier();
        MaybeDeviceZoneScope("writer_nchw_out");
        constexpr auto w_args_c = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
        constexpr auto outn_args = TensorAccessorArgs<w_args_c.next_compile_time_args_offset()>();
        const auto outn_acc = TensorAccessor(
            outn_args, get_common_arg_val<uint32_t>(aten_conv2d::common_arg::ADDR_NCHW_OUT), out_tile_bytes);
        // Per unit: compute's nc output-channel tiles (rows = the unit's output rows, zeros in the tile padding) are
        // written whole: the unit's 16 * k rows of each are the tile's first k half-tiles (faces 0, 1 [, 2, 3]),
        // one transfer each. A unit wholly past H_out (the second half of the last tile row) has no tiles: its output
        // half-tiles are written from the hardware zero region.
        constexpr uint32_t half_tile = 2 * face_bytes;
        constexpr uint32_t slot = nchw_k_out * half_tile;  // one output channel's rows of the unit
        for (uint32_t k = next_token(); k != conv2d_nhwc::NCHW_UNIT_END; k = next_token()) {
            const conv2d_nhwc::NchwUnit u = conv2d_nhwc::nchw_unit(k, out_ht, out_wt, out_ct, nchw_k_out);
            const uint32_t nr = conv2d_nhwc::nchw_unit_rows(u, out_h, nchw_k_out);
            const uint32_t nc = (c_out - u.tc * 32) < 32 ? (c_out - u.tc * 32) : 32;
            auto dst_of = [&](uint32_t o) {
                return outn_acc.get_noc_addr(((u.n * c_out + u.tc * 32 + o) * out_ht + u.th) * out_wt + u.tw) +
                       u.hf * half_tile;
            };
            if (nr == 0) {
                for (uint32_t o = 0; o < nc; ++o) {
                    for (uint32_t done = 0; done < slot; done += MEM_ZEROS_SIZE) {
                        const uint32_t n = (slot - done) < MEM_ZEROS_SIZE ? (slot - done) : MEM_ZEROS_SIZE;
                        noc_async_write(MEM_ZEROS_BASE, dst_of(o) + done, n);
                    }
                }
                continue;
            }
            // Popped in groups (NCHW_OUT_GROUP) so compute refills the ring while this unit's later tiles are written.
            for (uint32_t o0 = 0; o0 < nc; o0 += nchw_out_group) {
                const uint32_t n = (nc - o0) < nchw_out_group ? (nc - o0) : nchw_out_group;
                cb_wait_front(cb_phase_out, n);
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t q = phase_rd + i < nchw_out_ring ? phase_rd + i : phase_rd + i - nchw_out_ring;
                    noc_async_write(phase_out_base + q * out_tile_bytes, dst_of(o0 + i), slot);
                }
                noc_async_writes_flushed();
                phase_out_pop(n);  // never across the ring's end (a CB read pointer cannot wrap inside a pop)
                phase_rd = phase_rd + n < nchw_out_ring ? phase_rd + n : phase_rd + n - nchw_out_ring;
            }
        }
        noc_async_write_barrier();
    }
}
