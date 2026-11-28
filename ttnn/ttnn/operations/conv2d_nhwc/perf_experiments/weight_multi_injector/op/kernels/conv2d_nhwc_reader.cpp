// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d_nhwc — reader kernel (NCRISC / NoC0).
//
// Block operations (op_design.md §Block schedule):
//   fill_window_block   (R1)  DRAM sticks -> cb_window_cache slots, once per (m_block, band) change.
//   gather_im2col_block       window (R1) / DRAM (R2) / constants -> cb_im2col_rows panels.
//   load_weight_block         DRAM weight / bias tiles -> cb_weight_tiles (one nominal K-block).
//
// Dataflow helper note: `read_sticks_for_tilize` cannot express the im2col gather (non-consecutive
// pages, zero-filled out-of-bounds taps, L1 source) — see op_design.md "Helpers considered and
// rejected". Local L1->L1 copies are issued as self-aimed NoC reads (`get_noc_addr(local_addr)`),
// the same mechanism `dataflow_kernel_lib::local_addr` wraps; copies here are frequently larger
// than one NoC burst (a 32-pixel run), which rules out the stateful set_read_state/read_with_state
// pair for the general case.
//
// Sharded input (BLOCK / WIDTH, R8 / R9 option A): the window fill assembles each pixel's band
// channels from the channel slices of the shard grid (the row gather; halo pixels in another
// grid row's shard are reached the same way). Own slice: read in place from cb_input_shard (backed
// on this core's shard). Other cores' slices: remote L1 reads through the sharded accessor.
// The input is immutable during the op, so no semaphore is needed. Slices are shard_ch*e_act
// bytes (a multiple of the 16 B L1 alignment), so (dst % 16) == (src % 16) holds by lead[b].
//
// Weight multicast (design regime R4, CT weight_mcast): when every unit streams the same weight
// K-block sequence (one band, one n-block) and every grid core holds units, ONE injector core (fixed, or rotating
// per step) reads each weight K-block from DRAM and multicasts it into the same cb_weight_tiles slot on every core
// (mcast helper, pre-handshake: each receiver acks once its slot is reserved). Cores walk the weight
// stream in lockstep — step s lands in slot s % weight_depth on every core — so a core with fewer
// units than mcast_units runs receive-only padding steps (no push) after its real units.
//
// NoC congruence (BH DRAM reads compare modulo 64): every slot / panel row is a multiple of
// 64 B and band channels sit at slot offset lead[b] (the same function as conv_geometry()), so
// (dst % 64) == (src % 64) holds as long as the CB bases are 64-B aligned (asserted under --dev).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/assert.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/ttnn/operations/conv2d_nhwc/kernels/conv2d_nhwc_common.hpp"

namespace {

constexpr uint32_t cb_window_cache = get_named_compile_time_arg_val("cb_window_cache");
constexpr uint32_t cb_fill_constants = get_named_compile_time_arg_val("cb_fill_constants");
constexpr uint32_t cb_im2col_rows = get_named_compile_time_arg_val("cb_im2col_rows");
constexpr uint32_t cb_weight_tiles = get_named_compile_time_arg_val("cb_weight_tiles");
constexpr uint32_t im2col_rows_depth = get_named_compile_time_arg_val("im2col_rows_depth");

constexpr bool is_window = get_named_compile_time_arg_val("is_window") != 0;
constexpr uint32_t img_h = get_named_compile_time_arg_val("img_h");
constexpr uint32_t img_w = get_named_compile_time_arg_val("img_w");
constexpr uint32_t out_h = get_named_compile_time_arg_val("out_h");
constexpr uint32_t out_w = get_named_compile_time_arg_val("out_w");
constexpr uint32_t k_h = get_named_compile_time_arg_val("k_h");
constexpr uint32_t k_w = get_named_compile_time_arg_val("k_w");
constexpr uint32_t s_h = get_named_compile_time_arg_val("s_h");
constexpr uint32_t s_w = get_named_compile_time_arg_val("s_w");
constexpr int32_t pad_t = get_named_compile_time_arg_val("pad_t");
constexpr int32_t pad_l = get_named_compile_time_arg_val("pad_l");
constexpr uint32_t d_h = get_named_compile_time_arg_val("d_h");
constexpr uint32_t d_w = get_named_compile_time_arg_val("d_w");
constexpr uint32_t c_in = get_named_compile_time_arg_val("c_in");
constexpr uint32_t band_cin = get_named_compile_time_arg_val("band_cin");
constexpr uint32_t e_act = get_named_compile_time_arg_val("e_act");
constexpr uint32_t gather_align = get_named_compile_time_arg_val("gather_align");
constexpr uint32_t tap_stride = get_named_compile_time_arg_val("tap_stride");
constexpr uint32_t tap_tiles = get_named_compile_time_arg_val("tap_tiles");
constexpr uint32_t num_taps = get_named_compile_time_arg_val("num_taps");
constexpr uint32_t block_h_out = get_named_compile_time_arg_val("block_h_out");
constexpr uint32_t block_w_out = get_named_compile_time_arg_val("block_w_out");
constexpr uint32_t block_m_tiles = get_named_compile_time_arg_val("block_m_tiles");
constexpr uint32_t block_n_tiles = get_named_compile_time_arg_val("block_n_tiles");
constexpr uint32_t block_k_tiles = get_named_compile_time_arg_val("block_k_tiles");
constexpr uint32_t k_block_taps = get_named_compile_time_arg_val("k_block_taps");
constexpr uint32_t k_block_chunk_tiles = get_named_compile_time_arg_val("k_block_chunk_tiles");
constexpr uint32_t num_h_blks = get_named_compile_time_arg_val("num_h_blks");
constexpr uint32_t num_w_blks = get_named_compile_time_arg_val("num_w_blks");
constexpr uint32_t num_bands = get_named_compile_time_arg_val("num_bands");
constexpr uint32_t num_n_blocks = get_named_compile_time_arg_val("num_n_blocks");
constexpr uint32_t num_tap_groups = get_named_compile_time_arg_val("num_tap_groups");
constexpr uint32_t chunks_per_tap = get_named_compile_time_arg_val("chunks_per_tap");
constexpr uint32_t num_k_blocks = get_named_compile_time_arg_val("num_k_blocks");
constexpr bool has_bias = get_named_compile_time_arg_val("has_bias") != 0;
constexpr uint32_t cache_rows = get_named_compile_time_arg_val("cache_rows");
constexpr uint32_t cache_cols = get_named_compile_time_arg_val("cache_cols");
constexpr uint32_t k_band_tiles = get_named_compile_time_arg_val("k_band_tiles");
constexpr uint32_t n_band_tiles = get_named_compile_time_arg_val("n_band_tiles");
constexpr uint32_t act_tile_bytes = get_named_compile_time_arg_val("act_tile_bytes");
constexpr uint32_t cb_window_staging = get_named_compile_time_arg_val("cb_window_staging");
constexpr uint32_t in_page_bytes = get_named_compile_time_arg_val("in_page_bytes");
constexpr uint32_t window_staging_px = get_named_compile_time_arg_val("window_staging_px");
constexpr uint32_t window_staging_depth = get_named_compile_time_arg_val("window_staging_depth");
constexpr uint32_t num_dram_banks_host = get_named_compile_time_arg_val("num_dram_banks");
constexpr uint32_t w_tile_bytes = get_named_compile_time_arg_val("w_tile_bytes");
constexpr bool weight_mcast = get_named_compile_time_arg_val("weight_mcast") != 0;
constexpr uint32_t mcast_units = get_named_compile_time_arg_val("mcast_units");
constexpr uint32_t weight_depth = get_named_compile_time_arg_val("weight_depth");
// Weight prefetch (multicast only): the injector issues the DRAM read of step s+1 into its slot right
// after step s's barrier and before multicasting step s, so the read overlaps the multicast (the mcast
// issue loop holds this RISC until the whole block is injected). Opportunistic: only when the s+1
// slot is already free (two blocks reservable), so weight_depth >= 2. Parked off (host
// WEIGHT_MCAST_PREFETCH = 0): measured flat on conv-002 and +3-4% on conv-001 / 006.
constexpr bool weight_prefetch = weight_mcast && get_named_compile_time_arg_val("weight_prefetch") != 0;
static_assert(!weight_prefetch || weight_depth >= 2, "weight prefetch needs a second weight slot");
// ---- weight_multi_injector experiment (RAW NoC; bypasses dataflow_kernel_lib::McastArgs) ----------
// wmi_groups = G > 1: every weight step's K-block is split into G contiguous page ranges; injector j
// reads range j from DRAM into its own slot and multicasts it to every other core CONCURRENTLY with the
// other G-1 injectors. Bypass reason: the mcast helper's ReceiverPipe::receive() fuses "ack" and
// "wait for data" into one call, so a core that is injector of channel j and receiver of channel i
// cannot ack every channel before it sends its own (G helper channels either deadlock or serialize).
// Protocol (monotonic counters, no resets): every core increments ack_sem on every OTHER injector once
// per step (its slot s % depth is reserved); injector waits ack >= (N-1)(s+1), multicasts its range,
// write-barriers, then multicast-increments done_sem on every other core; every core waits
// done >= (G - is_injector)(s+1).
constexpr uint32_t wmi_groups = get_named_compile_time_arg_val("wmi_groups");
// Also the resident-weight one-shot broadcast (weight_bcast): one delivery of all num_k_blocks slots.
constexpr bool wmi = (weight_mcast || get_named_compile_time_arg_val("weight_bcast") != 0) &&
                     get_named_compile_time_arg_val("wmi_on") != 0;
constexpr uint32_t wmi_num_rects = get_named_compile_time_arg_val("wmi_num_rects");
constexpr uint32_t wmi_ack_sem = get_named_compile_time_arg_val("wmi_ack_sem");
constexpr uint32_t wmi_done_sem = get_named_compile_time_arg_val("wmi_done_sem");
constexpr bool wmi_seq = get_named_compile_time_arg_val("wmi_seq") != 0;  // serialize the G multicasts
// wmi_linked: data multicasts are LINKED (path held across packets) and terminated by an unlinked 4 B
// flag multicast (flag[j] = step + 1 in cb_wmi_flags, 16 B per injector) instead of barrier + atomic inc.
constexpr bool wmi_linked = get_named_compile_time_arg_val("wmi_linked") != 0;
constexpr uint32_t cb_wmi_flags = get_named_compile_time_arg_val("cb_wmi_flags");
// wmi_gather: G readers each read 1/G of the block from DRAM in parallel; ONE multicaster (piece-0
// owner, the group's origin core) pulls pieces 1..G-1 from the readers' L1 (L1->L1) and multicasts the
// block piece by piece (pull of piece j+1 overlaps the multicast of piece j). Flag layout in
// cb_wmi_flags (16 B words): [0] done counter (receivers wait >= (s+1)G), [1] origin's flag source,
// [1+j] reader j's piece-ready counter (on the origin).
constexpr bool wmi_gather = get_named_compile_time_arg_val("wmi_gather") != 0;
// wmi_early: serialized chain, but injector j hands the turn to j+1 right after ISSUING its multicast
// (unicast inc of j+1's go word, flags slot G) instead of j+1 waiting for j's data to land.
constexpr bool wmi_early = get_named_compile_time_arg_val("wmi_early") != 0;
// wmi_hgroups = G > 1 (HELPER-expressible variant): one McastRotatingSenderConfig channel whose G
// senders are the injectors; step s is G helper rounds s*G + j, round j multicasting piece j (read from
// DRAM by its sender at the start of the step, in parallel with the other G-1 pieces).
constexpr uint32_t wmi_hg = weight_mcast ? get_named_compile_time_arg_val("wmi_hgroups") : 1;
constexpr bool wmi_hm = wmi_hg > 1;
// wmi_fgroups = G in 2..4 (HELPER-expressible): G fixed-sender helper channels wmc0..wmc{G-1}, sender j
// = injector j, every core walks them in order (channel j's acks follow channel j-1's delivery).
constexpr uint32_t wmi_fg = weight_mcast ? get_named_compile_time_arg_val("wmi_fgroups") : 1;
constexpr bool wmi_fm = wmi_fg > 1;
constexpr uint32_t wmi_G = wmi_hm ? wmi_hg : (wmi_fm ? wmi_fg : (wmi_groups ? wmi_groups : 1));
constexpr uint32_t wmi_rt = 7;  // after the reader's own 7 runtime args
constexpr uint32_t WMI_NONE = 0xFFFFFFFFu;
static_assert(!wmi || !weight_prefetch, "multi-injector: no prefetch");
constexpr uint32_t cb_input_shard = get_named_compile_time_arg_val("cb_input_shard");
constexpr bool is_sharded = get_named_compile_time_arg_val("is_sharded") != 0;
constexpr uint32_t shard_px = get_named_compile_time_arg_val("shard_px");
constexpr uint32_t shard_ch = get_named_compile_time_arg_val("shard_ch");
constexpr uint32_t num_slices = get_named_compile_time_arg_val("num_slices");
// TILE-layout input (R12): the window fill reads band tiles (in_ct_block wide) per in-image window
// row and 32-column input tile-row into cb_input_tiles; compute untilizes them into cb_input_rows
// (window format), and the fill places their pixels into the window slots. For a TILE shard,
// shard_px / shard_ch are the shard's tile rows / tile columns.
constexpr bool in_tiled = get_named_compile_time_arg_val("in_tiled") != 0;
constexpr uint32_t cb_input_tiles = get_named_compile_time_arg_val("cb_input_tiles");
constexpr uint32_t cb_input_rows = get_named_compile_time_arg_val("cb_input_rows");
constexpr uint32_t in_wt = get_named_compile_time_arg_val("in_wt");
constexpr uint32_t in_ct = get_named_compile_time_arg_val("in_ct");
constexpr uint32_t in_ct_block = get_named_compile_time_arg_val("in_ct_block");
constexpr uint32_t in_tile_bytes = get_named_compile_time_arg_val("in_tile_bytes");
// Output-pixel -> matmul-row map: 0 = flat (row pitch valid_w); else every block row starts a new
// group of row_pitch matmul rows (TILE output: one output tile-row per matmul tile-row).
constexpr uint32_t row_pitch = get_named_compile_time_arg_val("row_pitch");
constexpr uint32_t pad_mode = conv2d_nhwc::c_pad_mode;
constexpr uint32_t rows_row_bytes = in_ct_block * 32 * e_act;  // one untilized pixel row
// TILE-input fill handshake granularity (host knob FILL_BATCH_TILES): blocks of in_ct_block tiles per
// reader barrier / compute hand-off. cb_input_tiles holds fill_tiles_ring blocks (up to a whole fill),
// cb_input_rows fill_rows_ring blocks (two batches).
constexpr uint32_t fill_batch = get_named_compile_time_arg_val("fill_batch");
constexpr uint32_t fill_tiles_ring = get_named_compile_time_arg_val("fill_tiles_ring");
constexpr uint32_t fill_rows_ring = get_named_compile_time_arg_val("fill_rows_ring");
constexpr uint32_t tiles_block_bytes = in_ct_block * in_tile_bytes;
constexpr uint32_t rows_block_bytes = 32 * rows_row_bytes;  // one untilized block = 32 pixel rows
static_assert(
    !in_tiled || (fill_batch >= 1 && fill_tiles_ring >= fill_batch && fill_rows_ring >= fill_batch), "fill rings");
// One band covers every input channel tile: an untilized row is exactly one window slot.
constexpr bool whole_row_copy = in_tiled && num_bands == 1 && rows_row_bytes == tap_stride * e_act;
// Tile-direct (host regime "tiles", CT tile_direct): a 1x1 / stride-1 / unpadded conv on TILE input
// whose M-tiles are whole input tile-rows — the input tiles already ARE the matmul's A tiles, so the
// reader copies them straight into cb_im2col_tiles (no window fill, untilize, gather or tilize).
constexpr bool tile_direct = get_named_compile_time_arg_val("tile_direct") != 0;
static_assert(!is_sharded || is_window || tile_direct, "sharded input is gathered through the R1 window");
static_assert(!in_tiled || is_window || tile_direct, "TILE input is gathered through the R1 window");
static_assert(
    !tile_direct || (in_tiled && !is_window && row_pitch % 32 == 0 && row_pitch > 0 && num_taps == 1 &&
                     num_bands == 1 && !has_bias),
    "tile-direct: pointwise TILE input with the row-pitch output map");

constexpr uint32_t num_main_k_blocks = num_tap_groups * chunks_per_tap;
static_assert(!is_window || num_dram_banks_host == NUM_DRAM_BANKS, "host/device DRAM bank count mismatch");
static_assert(!is_window || window_staging_px % NUM_DRAM_BANKS == 0, "staging segment must be whole bank runs");
static_assert(!is_window || window_staging_depth == 2, "the bank-run fill alternates two staging halves");
constexpr uint32_t staging_run_pages = window_staging_px / NUM_DRAM_BANKS;
// Bank-run pointwise gather (conv2d_nhwc_common.hpp bank_group): one panel row = one whole input page,
// and a K-block's panels are one contiguous range of block rows.
constexpr bool bank_run = conv2d_nhwc::c_bank_run;
// Resident weights (host knob WEIGHT_RESIDENT, CT weight_resident): every unit streams the identical
// K-block sequence and weight_depth % num_k_blocks == 0, so slot s % weight_depth always receives K-block
// s % num_k_blocks — after the first weight_depth steps each slot already holds its block and the
// reader only re-pushes it (compute never writes cb_weight_tiles).
constexpr bool weight_resident = get_named_compile_time_arg_val("weight_resident") != 0;
static_assert(
    !weight_resident || (!weight_mcast && num_n_blocks == 1 && num_bands == 1 && weight_depth % num_k_blocks == 0),
    "resident weights need one identical K-block sequence per unit");
// Resident-weight broadcast (host WEIGHT_BCAST_RESIDENT, CT weight_bcast): with resident weights every
// core holds the SAME num_k_blocks blocks (slots 0..num_k_blocks-1) for the whole kernel, so ONE
// injector reads them from DRAM and multicasts them once (on the weight multicast channel) instead of
// every core reading the whole weight (conv2d-009: 110 cores x 78 KB = 8.6 MB of DRAM reads racing the
// first window fills), as one multicast round before the unit loop (receivers ack at kernel start, so
// the injector never waits on another core's fill; multicasting each block at its own step instead
// measured 009 133.8 us — the injector then waits on the slowest core's first fill).
// Slots num_k_blocks..weight_depth-1 (weight_depth > num_k_blocks) are local L1 copies of slot s % nkb.
constexpr bool weight_bcast = get_named_compile_time_arg_val("weight_bcast") != 0;
static_assert(!weight_bcast || weight_resident, "the weight broadcast is a resident-weight mode");
constexpr uint32_t bank_run_piece = get_named_compile_time_arg_val("bank_run_piece");  // pages per read
static_assert(
    !bank_run || (!is_window && num_taps == 1 && chunks_per_tap == 1 && num_bands == 1),
    "bank-run gather is the pointwise direct gather");
static_assert(!bank_run || num_dram_banks_host == NUM_DRAM_BANKS, "host/device DRAM bank count mismatch");
static_assert(!bank_run || in_page_bytes == k_block_chunk_tiles * 32 * e_act, "bank run: page == panel row");
constexpr uint32_t staging_buf_bytes = window_staging_px * in_page_bytes;
constexpr uint32_t slot_bytes = tap_stride * e_act;                     // one tap slot / window slot
constexpr uint32_t panel_row_bytes = k_block_chunk_tiles * 32 * e_act;  // one pixel row of a panel
constexpr uint32_t panel_pages = k_block_chunk_tiles;
constexpr uint32_t panel_bytes = panel_pages * act_tile_bytes;
constexpr uint32_t k_block_pages = block_m_tiles * block_k_tiles;  // = block_m_tiles * k_block_taps * panel_pages
static_assert(k_block_pages == block_m_tiles * k_block_taps * panel_pages, "K-block = panels x panel width");
// rowstream: one whole-K resident weight slot; with a bias its bias tile-row is appended to the
// slot (row block_k_tiles) instead of a separate bk x bn bias K-block.
constexpr uint32_t rs_bias = get_named_compile_time_arg_val("rowstream") != 0 && has_bias ? 1 : 0;
constexpr uint32_t weight_block_pages = (block_k_tiles + rs_bias) * block_n_tiles;
constexpr uint32_t weight_block_bytes = weight_block_pages * w_tile_bytes;
constexpr uint32_t ones_panel_bytes = k_block_chunk_tiles * act_tile_bytes;
// The CB the reader hands compute one A K-block in: RM panels to tilize, or (tile-direct) the tiles.
constexpr uint32_t cb_a_block = tile_direct ? get_named_compile_time_arg_val("cb_im2col_tiles") : cb_im2col_rows;
constexpr uint32_t a_tiles_per_row = row_pitch / 32 > 0 ? row_pitch / 32 : 1;
// One-time zeroing (only where a byte can be read before it is written):
//  * cb_im2col_rows: the direct gather writes only a pixel's band channels (the panel's lead / K-pad
//    columns stay as initialized), and a partly valid TILE output tile-row stores its padding rows;
//    host flag zero_im2col_ring. The window gather always copies whole slots / chunks, and rows past
//    valid_px only feed output rows nobody stores.
//  * cb_window_cache: every fill rewrites each slot it uses — out-of-bounds slots with the zero row,
//    in-image slots with the band channels at lead; only when those channels do not cover the whole
//    slot (C_in not a multiple of 32, or several bands) must the rest of the slot start at zero.
constexpr bool zero_im2col_ring = get_named_compile_time_arg_val("zero_im2col_ring") != 0;
constexpr bool window_slots_full = whole_row_copy || (num_bands == 1 && c_in * e_act == slot_bytes);

// Run copy: a run of consecutive output pixels in one output row is contiguous in the window
// when s_w == 1 and a panel carries a whole tap slot.
constexpr bool run_copy = is_window && s_w == 1 && chunks_per_tap == 1;
// Otherwise (strided / chunked window gather) every pixel is its own small local copy: issued with the
// stateful one-packet read (size + source core set once per panel) to cut the per-read issue cost.
constexpr bool packet_copy = is_window && !run_copy && k_block_chunk_tiles * 32 * e_act <= NOC_MAX_BURST_SIZE;
// tilize_from_window: compute tilizes every A panel straight out of the window (each panel is a run of
// 32 slots at slot stride, see run_copy), so the reader runs no gather and hands compute whole windows
// through cb_window_cache (two pages, one page = one window): reserve before a fill, push after it,
// compute pops once the last unit using the window has tilized its last K-block.
constexpr bool tfw = get_named_compile_time_arg_val("tilize_from_window") != 0;
constexpr bool fill_before_weight = get_named_compile_time_arg_val("fill_before_weight") != 0;
static_assert(!tfw || (is_window && slot_bytes % (32 * e_act) == 0), "tfw: tile-multiple window slots");
// untilize_into_window: compute packs the fill's untilized tile-rows straight into the window page
// (conv2d_nhwc_compute.cpp untilize_into_window); the reader only writes the zero slots (zeros padding),
// waits for compute's one-page token on cb_input_rows, then fixes the out-of-image columns — zeros:
// re-zeroes the right padding columns a partial last input tile-column overwrote (img_w % 32 != 0);
// reflect / replicate: copies each from its mapped in-window column — and pushes the window. Window rows
// sit at win_pitch slots with win_origin slots of lead-in (gather path: cache_cols / 0).
constexpr bool uiw = get_named_compile_time_arg_val("untilize_into_window") != 0;
constexpr uint32_t win_pitch = get_named_compile_time_arg_val("win_pitch");
constexpr uint32_t win_origin = get_named_compile_time_arg_val("win_origin");
static_assert(!uiw || (tfw && in_tiled && whole_row_copy && pad_mode != conv2d_nhwc::PAD_CIRCULAR), "uiw domain");
constexpr uint32_t window_bytes = (cache_rows * win_pitch + win_origin) * slot_bytes;
constexpr uint32_t window_pages = tfw ? get_named_compile_time_arg_val("tfw_window_depth") : 1;

// Zero an L1 range over the NoC (never a RISC store loop): the first MEM_ZEROS_SIZE bytes come from
// the hardware zero region, then the zeroed prefix is doubled with local copies (log2 steps, one
// barrier each) instead of one 512 B read per 512 B (the per-512 B loop cost 15-20 us at kernel start
// on the Panoptic cells). Returns with every read retired.
FORCE_INLINE void zero_l1(uint32_t dst, uint32_t bytes) {
    if (bytes == 0) {
        return;
    }
    const uint32_t first = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst, first);
    noc_async_read_barrier();
    for (uint32_t done = first; done < bytes;) {
        const uint32_t n = (bytes - done) < done ? (bytes - done) : done;
        noc_async_read(get_noc_addr(dst), dst + done, n);
        noc_async_read_barrier();
        done += n;
    }
}

// load_weight_block: issue the DRAM reads of K-block kb's weight (or bias) tiles for n_block of band
// into w_base (K-block-local tile-row-major, row stride block_n_tiles). No barrier.
template <typename WAcc, typename BAcc>
FORCE_INLINE void load_weight_block(
    const WAcc& w_acc,
    const BAcc& b_acc,
    uint32_t kb,
    uint32_t n_block,
    uint32_t band,
    uint32_t w_base,
    uint32_t p0 = 0,
    uint32_t p1 = 0xFFFFFFFFu) {
    const bool is_bias_block = has_bias && kb >= num_main_k_blocks;
    const uint32_t tap_group = is_bias_block ? 0 : kb / chunks_per_tap;
    const uint32_t chunk = is_bias_block ? 0 : kb - tap_group * chunks_per_tap;
    const uint32_t taps_left = num_taps - tap_group * k_block_taps;
    const uint32_t real_taps = taps_left < k_block_taps ? taps_left : k_block_taps;
    const uint32_t chunk_left = tap_tiles - chunk * k_block_chunk_tiles;
    const uint32_t real_chunk = chunk_left < k_block_chunk_tiles ? chunk_left : k_block_chunk_tiles;
    for (uint32_t nl = 0; nl < block_n_tiles; ++nl) {
        const uint32_t nt = n_block * block_n_tiles + nl;
        if (nt >= n_band_tiles) {
            break;  // ragged n-block: nominal pages pushed, padded columns never written out
        }
        if constexpr (rs_bias) {
            const uint32_t pg = block_k_tiles * block_n_tiles + nl;
            if (pg >= p0 && pg < p1) {
                noc_async_read(
                    b_acc.get_noc_addr(band * n_band_tiles + nt),
                    w_base + (block_k_tiles * block_n_tiles + nl) * w_tile_bytes,
                    w_tile_bytes);
            }
        }
        if (is_bias_block) {
            if constexpr (has_bias) {
                if (nl >= p0 && nl < p1) {
                    noc_async_read(
                        b_acc.get_noc_addr(band * n_band_tiles + nt), w_base + nl * w_tile_bytes, w_tile_bytes);
                }
            }
        } else {
            for (uint32_t lt = 0; lt < real_taps; ++lt) {
                const uint32_t t = tap_group * k_block_taps + lt;
                for (uint32_t c = 0; c < real_chunk; ++c) {
                    const uint32_t kt = t * tap_tiles + chunk * k_block_chunk_tiles + c;
                    const uint32_t local_k = lt * k_block_chunk_tiles + c;
                    const uint32_t pg = local_k * block_n_tiles + nl;
                    if (pg < p0 || pg >= p1) {
                        continue;
                    }
                    noc_async_read(
                        w_acc.get_noc_addr((band * k_band_tiles + kt) * n_band_tiles + nt),
                        w_base + (local_k * block_n_tiles + nl) * w_tile_bytes,
                        w_tile_bytes);
                }
            }
        }
    }
}

// load_weight_range (weight_multi_injector): pages [p0, p1) of the same K-block layout as
// load_weight_block, walked row-major (K-block-local tile-row, then column) with the DRAM page of a
// tile-row computed once per row, so a 1/G slice costs ~1/G of the issue loop.
template <typename WAcc, typename BAcc>
FORCE_INLINE void load_weight_range(
    const WAcc& w_acc,
    const BAcc& b_acc,
    uint32_t kb,
    uint32_t n_block,
    uint32_t band,
    uint32_t w_base,
    uint32_t p0,
    uint32_t p1) {
    const bool is_bias_block = has_bias && kb >= num_main_k_blocks;
    const uint32_t tap_group = is_bias_block ? 0 : kb / chunks_per_tap;
    const uint32_t chunk = is_bias_block ? 0 : kb - tap_group * chunks_per_tap;
    const uint32_t taps_left = num_taps - tap_group * k_block_taps;
    const uint32_t real_taps = taps_left < k_block_taps ? taps_left : k_block_taps;
    const uint32_t chunk_left = tap_tiles - chunk * k_block_chunk_tiles;
    const uint32_t real_chunk = chunk_left < k_block_chunk_tiles ? chunk_left : k_block_chunk_tiles;
    const uint32_t n0 = n_block * block_n_tiles;
    const uint32_t n_left = n_band_tiles - n0;
    const uint32_t n_valid = n_left < block_n_tiles ? n_left : block_n_tiles;
    uint32_t local_k = p0 / block_n_tiles;
    uint32_t nl = p0 - local_k * block_n_tiles;
    // row kind: 0 skip, 1 weight row (page row_page + nl), 2 bias row (bias page band*n_band + n0 + nl)
    uint32_t kind = 0, row_page = 0;
    auto set_row = [&]() {
        kind = 0;
        if (local_k < block_k_tiles) {
            if (is_bias_block) {
                if (local_k == 0) {
                    kind = 2;
                }
            } else {
                const uint32_t lt = local_k / k_block_chunk_tiles;
                const uint32_t c = local_k - lt * k_block_chunk_tiles;
                if (lt < real_taps && c < real_chunk) {
                    const uint32_t kt = (tap_group * k_block_taps + lt) * tap_tiles + chunk * k_block_chunk_tiles + c;
                    row_page = (band * k_band_tiles + kt) * n_band_tiles + n0;
                    kind = 1;
                }
            }
        } else if (rs_bias && local_k == block_k_tiles) {
            kind = 2;
        }
        if (kind == 2) {
            row_page = band * n_band_tiles + n0;
        }
    };
    set_row();
    uint32_t addr = w_base + p0 * w_tile_bytes;
    for (uint32_t pg = p0; pg < p1; ++pg, addr += w_tile_bytes) {
        if (nl < n_valid) {
            if (kind == 1) {
                noc_async_read(w_acc.get_noc_addr(row_page + nl), addr, w_tile_bytes);
            } else if (kind == 2) {
                if constexpr (has_bias) {
                    noc_async_read(b_acc.get_noc_addr(row_page + nl), addr, w_tile_bytes);
                }
            }
        }
        if (++nl == block_n_tiles) {
            nl = 0;
            ++local_k;
            set_row();
        }
    }
}

// load_weight_rows (weight_multi_injector): tile-rows [r0, r1) of the K-block, issued in the same
// column-major order as load_weight_block (same DRAM bank / address pattern).
template <typename WAcc, typename BAcc>
FORCE_INLINE void load_weight_rows(
    const WAcc& w_acc,
    const BAcc& b_acc,
    uint32_t kb,
    uint32_t n_block,
    uint32_t band,
    uint32_t w_base,
    uint32_t r0,
    uint32_t r1) {
    const bool is_bias_block = has_bias && kb >= num_main_k_blocks;
    const uint32_t tap_group = is_bias_block ? 0 : kb / chunks_per_tap;
    const uint32_t chunk = is_bias_block ? 0 : kb - tap_group * chunks_per_tap;
    const uint32_t taps_left = num_taps - tap_group * k_block_taps;
    const uint32_t real_taps = taps_left < k_block_taps ? taps_left : k_block_taps;
    const uint32_t chunk_left = tap_tiles - chunk * k_block_chunk_tiles;
    const uint32_t real_chunk = chunk_left < k_block_chunk_tiles ? chunk_left : k_block_chunk_tiles;
    const uint32_t real_k = is_bias_block ? 1 : (real_taps - 1) * k_block_chunk_tiles + real_chunk;
    for (uint32_t nl = 0; nl < block_n_tiles; ++nl) {
        const uint32_t nt = n_block * block_n_tiles + nl;
        if (nt >= n_band_tiles) {
            break;
        }
        if constexpr (rs_bias) {
            if (block_k_tiles >= r0 && block_k_tiles < r1) {
                noc_async_read(
                    b_acc.get_noc_addr(band * n_band_tiles + nt),
                    w_base + (block_k_tiles * block_n_tiles + nl) * w_tile_bytes,
                    w_tile_bytes);
            }
        }
        if (is_bias_block) {
            if constexpr (has_bias) {
                if (r0 == 0) {
                    noc_async_read(
                        b_acc.get_noc_addr(band * n_band_tiles + nt), w_base + nl * w_tile_bytes, w_tile_bytes);
                }
            }
        } else {
            const uint32_t hi = r1 < real_k ? r1 : real_k;
            for (uint32_t local_k = r0; local_k < hi; ++local_k) {
                const uint32_t lt = local_k / k_block_chunk_tiles;
                const uint32_t c = local_k - lt * k_block_chunk_tiles;
                if (c >= real_chunk) {
                    continue;
                }
                const uint32_t kt = (tap_group * k_block_taps + lt) * tap_tiles + chunk * k_block_chunk_tiles + c;
                noc_async_read(
                    w_acc.get_noc_addr((band * k_band_tiles + kt) * n_band_tiles + nt),
                    w_base + (local_k * block_n_tiles + nl) * w_tile_bytes,
                    w_tile_bytes);
            }
        }
    }
}

FORCE_INLINE uint32_t band_lead(uint32_t band) { return ((band * band_cin * e_act) % gather_align) / e_act; }

}  // namespace

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t b_addr = get_arg_val<uint32_t>(2);
    const uint32_t first_unit = get_arg_val<uint32_t>(3);
    const uint32_t num_units = get_arg_val<uint32_t>(4);
    [[maybe_unused]] const uint32_t own_shard_row = get_arg_val<uint32_t>(5);  // 0xFFFFFFFF: no shard
    [[maybe_unused]] const uint32_t own_slice = get_arg_val<uint32_t>(6);

    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto in_acc = TensorAccessor(in_args, in_addr);
    const auto w_acc = TensorAccessor(w_args, w_addr, w_tile_bytes);
    [[maybe_unused]] const auto b_acc = TensorAccessor(b_args, b_addr, w_tile_bytes);

    // Weight multicast channel (absent unless weight_mcast): attached after the reader's own args.
    constexpr auto w_mcast = dataflow_kernel_lib::McastArgs<
        get_named_compile_time_arg_val("weight_mcast_ct_offset"),
        get_named_compile_time_arg_val("weight_mcast_rt_offset")>();
    constexpr auto wmc0 = dataflow_kernel_lib::
        McastArgs<get_named_compile_time_arg_val("wmc0_ct_offset"), get_named_compile_time_arg_val("wmc0_rt_offset")>();
    constexpr auto wmc1 = dataflow_kernel_lib::
        McastArgs<get_named_compile_time_arg_val("wmc1_ct_offset"), get_named_compile_time_arg_val("wmc1_rt_offset")>();
    constexpr auto wmc2 = dataflow_kernel_lib::
        McastArgs<get_named_compile_time_arg_val("wmc2_ct_offset"), get_named_compile_time_arg_val("wmc2_rt_offset")>();
    constexpr auto wmc3 = dataflow_kernel_lib::
        McastArgs<get_named_compile_time_arg_val("wmc3_ct_offset"), get_named_compile_time_arg_val("wmc3_rt_offset")>();
    static_assert(
        w_mcast.active == ((weight_mcast || weight_bcast) && !wmi && !wmi_fm),
        "weight_mcast CT flag and the attached channel disagree");
    Noc noc;
    auto w_sender = w_mcast.optional_sender(noc);
    auto w_receiver = w_mcast.optional_receiver(noc);
    const uint32_t w_cb_base = get_write_ptr(cb_weight_tiles);
    [[maybe_unused]] const bool w_injector = weight_bcast && w_mcast.should_send(0);
    // Weight step s (global, identical on every core) lands in slot s % weight_depth. Its injector —
    // a fixed core, or the rotating sender whose phase is s — reads the K-block from DRAM into that
    // slot; finish_weight_step broadcasts it (every core's slot has the same address), every other
    // core acks + waits for it.
    // weight_multi_injector runtime args
    uint32_t wmi_piece = wmi ? get_arg_val<uint32_t>(wmi_rt) : WMI_NONE;
    if constexpr (wmi_fm) {
        if (wmc0.should_send(0)) {
            wmi_piece = 0;
        }
        if (wmc1.should_send(0)) {
            wmi_piece = 1;
        }
        if (wmc2.should_send(0)) {
            wmi_piece = 2;
        }
        if (wmc3.should_send(0)) {
            wmi_piece = 3;
        }
    }
    if constexpr (wmi_hm) {
        for (uint32_t j = 0; j < wmi_hg; ++j) {
            if (w_mcast.should_send(j)) {
                wmi_piece = j;
            }
        }
    }
    [[maybe_unused]] const uint32_t wmi_cores = wmi ? get_arg_val<uint32_t>(wmi_rt + 1) : 0;
    constexpr uint32_t wmi_inj_args = wmi_rt + 2;                      // G (x, y) pairs
    constexpr uint32_t wmi_rect_args = wmi_inj_args + 2 * wmi_groups;  // sx sy ex ey dests per rect
    // tile-rows of one delivery: a weight slot (per-step), or all num_k_blocks slots (weight_bcast)
    constexpr uint32_t wmi_rows = (block_k_tiles + rs_bias) * (weight_bcast ? num_k_blocks : 1);
    static_assert(wmi_G <= wmi_rows, "a piece is at least one tile-row");
    [[maybe_unused]] const uint32_t wmi_r0 = wmi_piece == WMI_NONE ? 0 : (wmi_piece * wmi_rows) / wmi_G;
    [[maybe_unused]] const uint32_t wmi_r1 = wmi_piece == WMI_NONE ? 0 : ((wmi_piece + 1) * wmi_rows) / wmi_G;
    [[maybe_unused]] const uint32_t wmi_p0 = wmi_r0 * block_n_tiles;
    [[maybe_unused]] const uint32_t wmi_p1 = wmi_r1 * block_n_tiles;
    [[maybe_unused]] uint32_t wmi_flags = 0;
    if constexpr (wmi && wmi_linked) {
        wmi_flags = get_write_ptr(cb_wmi_flags);
        for (uint32_t j = 0; j < wmi_groups + 2; ++j) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wmi_flags + 16 * j)[0] = 0;
        }
    }
    auto injects = [&](uint32_t step) -> bool {
        if constexpr (weight_bcast) {
            return false;  // the prologue broadcast already delivered every resident block
        } else if constexpr (wmi || wmi_hm || wmi_fm) {
            return wmi_piece != WMI_NONE;
        } else if constexpr (weight_mcast) {
            return w_mcast.should_send(step);
        } else if constexpr (weight_bcast) {
            return false;  // the prologue broadcast already delivered every resident block
        } else {
            return true;  // no multicast: every core reads its own weights
        }
    };
    auto piece_lo = [&](uint32_t j) { return ((j * wmi_rows) / wmi_G) * block_n_tiles; };
    auto mcast_piece = [&](uint32_t src, uint32_t bytes, uint32_t flag_src, bool flag) {
        for (uint32_t r = 0; r < wmi_num_rects; ++r) {
            const uint32_t a = wmi_rect_args + 5 * r;
            const uint32_t dests = get_arg_val<uint32_t>(a + 4);
            if (dests == 0) {
                continue;
            }
            const uint32_t sx = get_arg_val<uint32_t>(a + (noc_index ? 2 : 0));
            const uint32_t sy = get_arg_val<uint32_t>(a + (noc_index ? 3 : 1));
            const uint32_t ex = get_arg_val<uint32_t>(a + (noc_index ? 0 : 2));
            const uint32_t ey = get_arg_val<uint32_t>(a + (noc_index ? 1 : 3));
            if (bytes) {
                noc_async_write_multicast(src, get_noc_multicast_addr(sx, sy, ex, ey, src), bytes, dests, flag);
            }
            if (flag) {
                noc_semaphore_set_multicast(flag_src, get_noc_multicast_addr(sx, sy, ex, ey, wmi_flags), dests, false);
            }
        }
    };
    auto finish_weight_step = [&](uint32_t step, uint32_t w_base, bool prologue = false) {
        if constexpr (weight_bcast) {
            if (!prologue) {
                return;
            }
        }
        if constexpr (wmi && wmi_gather && weight_mcast) {
            const uint32_t ack_addr = get_semaphore(wmi_ack_sem);
            const uint32_t ox = get_arg_val<uint32_t>(wmi_inj_args), oy = get_arg_val<uint32_t>(wmi_inj_args + 1);
            if (wmi_piece != 0) {
                noc_semaphore_inc(get_noc_addr(ox, oy, ack_addr), 1);  // my slot s % depth is reserved
            }
            if (wmi_piece != WMI_NONE && wmi_piece != 0) {
                // my DRAM piece has landed in my slot (the kb barrier passed): the origin may pull it
                noc_semaphore_inc(get_noc_addr(ox, oy, wmi_flags + 16 * (1 + wmi_piece)), 1);
            }
            if (wmi_piece == 0) {
                {
                    ConvKBlockZone("wmi_ack_wait");
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ack_addr), (wmi_cores - 1) * (step + 1));
                }
                ConvKBlockZone("wmi_send");
                volatile tt_l1_ptr uint32_t* fsrc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wmi_flags + 16);
                for (uint32_t j = 0; j < wmi_groups; ++j) {
                    if (j + 1 < wmi_groups) {
                        const uint32_t k = j + 1;
                        noc_semaphore_wait_min(
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wmi_flags + 16 * (1 + k)), step + 1);
                        const uint32_t o = w_base + piece_lo(k) * w_tile_bytes;
                        noc_async_read(
                            get_noc_addr(
                                get_arg_val<uint32_t>(wmi_inj_args + 2 * k),
                                get_arg_val<uint32_t>(wmi_inj_args + 2 * k + 1),
                                o),
                            o,
                            (piece_lo(k + 1) - piece_lo(k)) * w_tile_bytes);
                    }
                    fsrc[0] = step * wmi_groups + j + 1;
                    mcast_piece(
                        w_base + piece_lo(j) * w_tile_bytes,
                        (piece_lo(j + 1) - piece_lo(j)) * w_tile_bytes,
                        wmi_flags + 16,
                        true);
                    if (j + 1 < wmi_groups) {
                        noc_async_read_barrier();
                    }
                }
            } else {
                ConvKBlockZone("wmi_done_wait");
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wmi_flags), (step + 1) * wmi_groups);
            }
        } else if constexpr (wmi) {
            const uint32_t ack_addr = get_semaphore(wmi_ack_sem);
            const uint32_t done_addr = get_semaphore(wmi_done_sem);
            for (uint32_t j = 0; j < wmi_groups; ++j) {
                if (j != wmi_piece) {
                    noc_semaphore_inc(
                        get_noc_addr(
                            get_arg_val<uint32_t>(wmi_inj_args + 2 * j),
                            get_arg_val<uint32_t>(wmi_inj_args + 2 * j + 1),
                            ack_addr),
                        1);
                }
            }
            const bool me = wmi_piece != WMI_NONE;
            if (me) {
                {
                    ConvKBlockZone("wmi_ack_wait");
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ack_addr), (wmi_cores - 1) * (step + 1));
                }
                if constexpr (wmi_early) {
                    if (wmi_piece > 0) {
                        noc_semaphore_wait_min(
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wmi_flags + 16 * wmi_groups), step + 1);
                    }
                } else if constexpr (wmi_seq && wmi_linked) {
                    for (uint32_t j = 0; j < wmi_piece; ++j) {
                        noc_semaphore_wait_min(
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wmi_flags + 16 * j), step + 1);
                    }
                } else if constexpr (wmi_seq) {
                    // injector j multicasts after injectors 0..j-1 of this step have landed here
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_addr), step * (wmi_groups - 1) + wmi_piece);
                }
                ConvKBlockZone("wmi_send");
                const uint32_t off = wmi_p0 * w_tile_bytes;
                const uint32_t bytes = (wmi_p1 - wmi_p0) * w_tile_bytes;
                for (uint32_t r = 0; r < wmi_num_rects; ++r) {
                    const uint32_t a = wmi_rect_args + 5 * r;
                    const uint32_t dests = get_arg_val<uint32_t>(a + 4);
                    if (dests == 0 || bytes == 0) {
                        continue;
                    }
                    noc_async_write_multicast(
                        w_base + off,
                        get_noc_multicast_addr(
                            get_arg_val<uint32_t>(a + (noc_index ? 2 : 0)),
                            get_arg_val<uint32_t>(a + (noc_index ? 3 : 1)),
                            get_arg_val<uint32_t>(a + (noc_index ? 0 : 2)),
                            get_arg_val<uint32_t>(a + (noc_index ? 1 : 3)),
                            w_base + off),
                        bytes,
                        dests,
                        wmi_linked);
                    if constexpr (wmi_linked) {
                        const uint32_t my_flag = wmi_flags + 16 * wmi_piece;
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_flag)[0] = step + 1;
                        noc_semaphore_set_multicast(
                            my_flag,
                            get_noc_multicast_addr(
                                get_arg_val<uint32_t>(a + (noc_index ? 2 : 0)),
                                get_arg_val<uint32_t>(a + (noc_index ? 3 : 1)),
                                get_arg_val<uint32_t>(a + (noc_index ? 0 : 2)),
                                get_arg_val<uint32_t>(a + (noc_index ? 1 : 3)),
                                my_flag),
                            dests,
                            false);
                    }
                }
                if constexpr (wmi_early) {
                    if (wmi_piece + 1 < wmi_groups) {
                        noc_semaphore_inc(
                            get_noc_addr(
                                get_arg_val<uint32_t>(wmi_inj_args + 2 * (wmi_piece + 1)),
                                get_arg_val<uint32_t>(wmi_inj_args + 2 * (wmi_piece + 1) + 1),
                                wmi_flags + 16 * wmi_groups),
                            1);
                    }
                }
                if constexpr (!wmi_linked) {
                    noc_async_write_barrier();
                    for (uint32_t r = 0; r < wmi_num_rects; ++r) {
                        const uint32_t a = wmi_rect_args + 5 * r;
                        const uint32_t dests = get_arg_val<uint32_t>(a + 4);
                        if (dests == 0) {
                            continue;
                        }
                        noc_semaphore_inc_multicast(
                            get_noc_multicast_addr(
                                get_arg_val<uint32_t>(a + (noc_index ? 2 : 0)),
                                get_arg_val<uint32_t>(a + (noc_index ? 3 : 1)),
                                get_arg_val<uint32_t>(a + (noc_index ? 0 : 2)),
                                get_arg_val<uint32_t>(a + (noc_index ? 1 : 3)),
                                done_addr),
                            1,
                            dests);
                    }
                }
            }
            {
                ConvKBlockZone("wmi_done_wait");
                if constexpr (wmi_linked) {
                    for (uint32_t j = 0; j < wmi_groups; ++j) {
                        if (j != wmi_piece) {
                            noc_semaphore_wait_min(
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wmi_flags + 16 * j), step + 1);
                        }
                    }
                } else {
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_addr),
                        (wmi_groups - (me ? 1 : 0)) * (step + 1));
                }
            }
        } else if constexpr (wmi_fm) {
            auto chan = [&](const auto& ch, uint32_t j) {
                if constexpr (std::decay_t<decltype(ch)>::active) {
                    const uint32_t a = w_base + piece_lo(j) * w_tile_bytes;
                    if (ch.should_send(step)) {
                        ch.sender(noc).send(a, a, (piece_lo(j + 1) - piece_lo(j)) * w_tile_bytes);
                    } else {
                        ch.receiver(noc).receive(step);
                    }
                }
            };
            chan(wmc0, 0);
            chan(wmc1, 1);
            chan(wmc2, 2);
            chan(wmc3, 3);
        } else if constexpr (wmi_hm) {
            for (uint32_t j = 0; j < wmi_hg; ++j) {
                const uint32_t round = step * wmi_hg + j;
                const uint32_t a = w_base + piece_lo(j) * w_tile_bytes;
                if (w_mcast.should_send(round)) {
                    w_sender->send(a, a, (piece_lo(j + 1) - piece_lo(j)) * w_tile_bytes);
                } else {
                    w_receiver->receive(round);
                }
            }
        } else if constexpr (weight_mcast) {
            if (w_mcast.should_send(step)) {
                w_sender->send(w_base, w_base, weight_block_bytes);
            } else {
                w_receiver->receive(step);
            }
        }
    };

    // Multicast lockstep: every core walks mcast_units * num_k_blocks weight steps (one band, one
    // n-block, so a step's K-block depends only on step % num_k_blocks).
    constexpr uint32_t total_w_steps = mcast_units * num_k_blocks;
    // weight_prefetch: issue the next step's DRAM read (injector only) into its own slot. The caller
    // holds a reservation covering that slot (two blocks at a real step, the whole CB at a padding step).
    auto prefetch_weight_step = [&](uint32_t next_step) {
        if constexpr (weight_prefetch) {
            if (next_step < total_w_steps && injects(next_step)) {
                const uint32_t slot = w_cb_base + (next_step % weight_depth) * weight_block_bytes;
                load_weight_block(w_acc, b_acc, next_step % num_k_blocks, 0, 0, slot);
            }
        }
    };

    // ---- one-time init: zero the private constants, the window and the panel ring ----------------
    const uint32_t fill_base = get_write_ptr(cb_fill_constants);
    const uint32_t zero_row = fill_base;                 // slot_bytes of zeros
    const uint32_t ones_panel = fill_base + slot_bytes;  // 32 rows of [1, 0, ..., 0]
    [[maybe_unused]] const uint32_t rows_base = (tile_direct || tfw) ? 0 : get_write_ptr(cb_im2col_rows);
    ASSERT(fill_base % 64 == 0);
    ASSERT(tile_direct || tfw || rows_base % 64 == 0);
    zero_l1(fill_base, slot_bytes + (has_bias ? ones_panel_bytes : 0));
    if constexpr (zero_im2col_ring && !tfw) {
        zero_l1(rows_base, im2col_rows_depth * k_block_pages * act_tile_bytes);
    }
    uint32_t win_base = 0;
    uint32_t staging_base = 0;
    uint32_t stage_sel = 0;
    [[maybe_unused]] uint32_t shard_base = 0;
    if constexpr (is_sharded) {
        if (own_shard_row != 0xFFFFFFFFu) {
            shard_base = get_read_ptr(cb_input_shard);
        }
    } else if constexpr (is_window) {
        staging_base = get_write_ptr(cb_window_staging);
        ASSERT(staging_base % 64 == 0);
    }
    // TILE-input untilized-rows ring (block = in_ct_block tiles): read at a locally tracked block index
    // so a batch may wrap the CB end; pops stay per block. (cb_input_tiles is filled by the writer.)
    [[maybe_unused]] uint32_t fill_rows_base = 0, fill_rows_rd = 0;
    if constexpr (in_tiled && is_window) {
        fill_rows_base = get_read_ptr(cb_input_rows);
    }
    if constexpr (is_window) {
        win_base = get_write_ptr(cb_window_cache);
        ASSERT(win_base % 64 == 0);
        if constexpr (!window_slots_full) {
            zero_l1(win_base, window_pages * window_bytes);
        }
    }
    noc_async_read_barrier();
    if constexpr (has_bias) {
        // The only CPU stores: one element per panel row (the ones column of the bias K-block).
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t a = ones_panel + r * panel_row_bytes;
            if constexpr (e_act == 4) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a) = 0x3F800000u;
            } else {
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(a) = 0x3F80u;
            }
        }
    }

    // Sharded row gather: per-slice source / destination offset / size of the current shard run.
    [[maybe_unused]] uint64_t sl_src[is_sharded ? num_slices : 1];
    [[maybe_unused]] uint32_t sl_dst[is_sharded ? num_slices : 1];
    [[maybe_unused]] uint32_t sl_bytes[is_sharded ? num_slices : 1];

    // First-fill split (conv2d_nhwc_common.hpp c_fill_split): this RISC is idle until compute untilizes the
    // first fill, so it reads that fill's second half on its own NoC (same walk as the writer's fill_tiles_of)
    // and pushes one cb_split_token page per writer-sized batch. Measured on conv2d-008: first fill max
    // 29.6 -> 13.8 us, 154 -> 141 us (perf_experiments/fill_reads).
    if constexpr (conv2d_nhwc::c_fill_split && in_tiled && is_window) {
        if (num_units > 0) {
            MaybeDeviceZoneScope("reader_split_reads");
            constexpr uint32_t wfb = get_named_compile_time_arg_val("fill_batch");
            constexpr uint32_t cb_tok = get_named_compile_time_arg_val("cb_split_token");
            const uint32_t unit = first_unit;
            const uint32_t ct0 = ((unit / num_n_blocks) % num_bands) * band_cin / 32;
            const conv2d_nhwc::MBlock mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(unit));
            const conv2d_nhwc::FillExtent fx = conv2d_nhwc::fill_extent(mb);
            const conv2d_nhwc::FillTiles ft = conv2d_nhwc::fill_tiles(fx);
            if (ft.count <= fill_tiles_ring) {
                const uint32_t half = conv2d_nhwc::split_half(ft.count, wfb);
                const uint32_t tiles_base = get_write_ptr(cb_input_tiles);
                const bool whole_block =
                    ct0 + in_ct_block <= in_ct && (!is_sharded || ct0 / shard_ch == (ct0 + in_ct_block - 1) / shard_ch);
                uint32_t idx = 0, cur = 0;
                for (uint32_t r = 0; r < fx.need_rows; ++r) {
                    const int32_t ih = fx.ih_base + static_cast<int32_t>(r);
                    const bool row_in = pad_mode == conv2d_nhwc::PAD_ZEROS
                                            ? (ih >= 0 && ih < static_cast<int32_t>(img_h) && fx.c_a < fx.c_b)
                                            : true;
                    if (!row_in) {
                        continue;
                    }
                    const uint32_t tr_row = (mb.n * img_h + conv2d_nhwc::map_coord(ih, img_h)) * in_wt;
                    for (uint32_t wt = ft.wt_lo; wt <= ft.wt_hi; ++wt, ++idx) {
                        if (idx < half) {
                            continue;
                        }
                        const uint32_t tr = tr_row + wt;
                        const uint32_t dst = tiles_base + idx * tiles_block_bytes;
                        auto src_of = [&](uint32_t ct) -> uint64_t {
                            if constexpr (is_sharded) {
                                const uint32_t sh_row = tr / shard_px;
                                const uint32_t sh_col = ct / shard_ch;
                                if (sh_row == own_shard_row && sh_col == own_slice) {
                                    const uint32_t local =
                                        (tr - sh_row * shard_px) * shard_ch + (ct - sh_col * shard_ch);
                                    return get_noc_addr(shard_base + local * in_tile_bytes);
                                }
                            }
                            return in_acc.get_noc_addr(tr * in_ct + ct);
                        };
                        if (is_sharded && whole_block) {
                            noc_async_read(src_of(ct0), dst, tiles_block_bytes);
                        } else {
                            for (uint32_t i = 0; i < in_ct_block; ++i) {
                                const uint32_t ct = (ct0 + i) < in_ct ? (ct0 + i) : (in_ct - 1);
                                noc_async_read(src_of(ct), dst + i * in_tile_bytes, in_tile_bytes);
                            }
                        }
                        if (++cur == wfb || idx + 1 == ft.count) {
                            noc_async_read_barrier();
                            cb_reserve_back(cb_tok, 1);
                            cb_push_back(cb_tok, 1);
                            cur = 0;
                        }
                    }
                }
            }
        }
    }

    if constexpr (weight_bcast && wmi) {
        MaybeDeviceZoneScope("reader_w_bcast");
        if (wmi_piece != WMI_NONE) {
            constexpr uint32_t rb = block_k_tiles + rs_bias;
            for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                const uint32_t lo = wmi_r0 > kb * rb ? wmi_r0 - kb * rb : 0;
                const uint32_t hi = wmi_r1 < (kb + 1) * rb ? wmi_r1 - kb * rb : rb;
                if (wmi_r1 > kb * rb && wmi_r0 < (kb + 1) * rb) {
                    load_weight_rows(w_acc, b_acc, kb, 0, 0, w_cb_base + kb * weight_block_bytes, lo, hi);
                }
            }
            noc_async_read_barrier();
        }
        finish_weight_step(0, w_cb_base, true);
    } else if constexpr (weight_bcast) {
        // Slots 0..num_k_blocks-1 are free (nothing pushed yet): the whole resident weight lands in one
        // multicast round; the unit loop then only reserves / pushes them.
        MaybeDeviceZoneScope("reader_w_bcast");
        if (w_injector) {
            for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                load_weight_block(w_acc, b_acc, kb, 0, 0, w_cb_base + kb * weight_block_bytes);
            }
            noc_async_read_barrier();
            w_sender->send(w_cb_base, w_cb_base, num_k_blocks * weight_block_bytes);
        } else {
            w_receiver->receive(0);
        }
    }

    uint32_t cached_m_block = 0xFFFFFFFFu, cached_band = 0xFFFFFFFFu;
    [[maybe_unused]] uint32_t prefetched_step = 0xFFFFFFFFu;  // weight step whose DRAM read was prefetched

    for (uint32_t u = 0; u < num_units; ++u) {
        MaybeDeviceZoneScope("reader_unit");
        const uint32_t unit = first_unit + u;
        const uint32_t n_block = unit % num_n_blocks;
        const uint32_t mb_band = unit / num_n_blocks;
        const uint32_t band = mb_band % num_bands;
        const uint32_t m_block = mb_band / num_bands;
        const conv2d_nhwc::MBlock mb = conv2d_nhwc::decode_m_block(m_block);
        // Matmul rows per block row: valid_w (flat) or the fixed row_pitch (TILE output). Rows
        // [valid_w, pitch) of a block row are padding positions no output pixel maps to.
        const uint32_t pitch = row_pitch != 0 ? row_pitch : mb.valid_w;
        const uint32_t valid_px = mb.valid_h * pitch;
        const uint32_t lead = band_lead(band);
        const uint32_t c_lo = band * band_cin;
        const uint32_t vcin = (c_in - c_lo) < band_cin ? (c_in - c_lo) : band_cin;
        const int32_t ih_base = static_cast<int32_t>(mb.h0 * s_h) - pad_t;
        const int32_t iw_base = static_cast<int32_t>(mb.w0 * s_w) - pad_l;
        const uint32_t img_page0 = mb.n * img_h * img_w;

        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
            const bool is_bias_block = has_bias && kb >= num_main_k_blocks;
            const uint32_t tap_group = is_bias_block ? 0 : kb / chunks_per_tap;
            const uint32_t chunk = is_bias_block ? 0 : kb - tap_group * chunks_per_tap;
            const uint32_t taps_left = num_taps - tap_group * k_block_taps;
            const uint32_t real_taps = taps_left < k_block_taps ? taps_left : k_block_taps;
            const uint32_t chunk_left = tap_tiles - chunk * k_block_chunk_tiles;
            const uint32_t real_chunk = chunk_left < k_block_chunk_tiles ? chunk_left : k_block_chunk_tiles;

            // ---- load_weight_block: issued first (independent of the window fill) ----------------
            // fill_before_weight (host: a single weight slot): issued AFTER the window fill instead. (1) The fill's
            // barriers would otherwise also wait on this weight block (a whole-K block is the full
            // weight: 110 cores x 78 KB from DRAM at once on conv2d-009, ~21 us before the first
            // fill could start). (2) With one K-block per unit the slot of unit u+1 frees only after
            // unit u's matmul, while compute untilizes unit u+1's fill before that matmul: reserving
            // it before the fill deadlocks with a single resident slot.
            const uint32_t w_step = u * num_k_blocks + kb;
            uint32_t w_base = 0;
            auto issue_weight = [&]() {
                {
                    ConvKBlockZone("reader_w_reserve");  // back-pressure: compute still holds the slot
                    cb_reserve_back(cb_weight_tiles, weight_block_pages);
                }
                w_base = get_write_ptr(cb_weight_tiles);
                // With prefetch, step s may have been read during step s-1 (it lands before this barrier).
                if (!(weight_prefetch && prefetched_step == w_step) && injects(w_step) &&
                    !(weight_resident && w_step >= weight_depth)) {
                    if constexpr (wmi || wmi_hm || wmi_fm) {
                        load_weight_rows(w_acc, b_acc, kb, n_block, band, w_base, wmi_r0, wmi_r1);
                    } else {
                        load_weight_block(w_acc, b_acc, kb, n_block, band, w_base);
                    }
                }
                if constexpr (weight_bcast && weight_depth > num_k_blocks) {
                    if (w_step >= num_k_blocks && w_step < weight_depth) {
                        // Extra resident slot: copy slot w_step % nkb (already received) locally.
                        noc_async_read(
                            get_noc_addr(w_cb_base + (w_step % num_k_blocks) * weight_block_bytes),
                            w_base,
                            weight_block_bytes);
                    }
                }
                if constexpr (weight_mcast) {
                    ASSERT(w_base == w_cb_base + (w_step % weight_depth) * weight_block_bytes);
                }
            };
            if constexpr (!fill_before_weight) {
                issue_weight();
            }

            // ---- fill_window_block (R1): once per (m_block, band) change -----------------------
            if constexpr (is_window) {
                if (kb == 0 && (m_block != cached_m_block || band != cached_band)) {
                    MaybeDeviceZoneScope("reader_fill");  // window fill (TILE input: incl. waits on the untilize)
                    if constexpr (tfw) {
                        cb_reserve_back(cb_window_cache, 1);  // compute released the window window_pages fills back
                        win_base = get_write_ptr(cb_window_cache);
                    }
                    const conv2d_nhwc::FillExtent fx = conv2d_nhwc::fill_extent(mb);
                    const uint32_t need_rows = fx.need_rows;
                    const uint32_t need_cols = fx.need_cols;
                    const uint32_t c_a = fx.c_a;
                    const uint32_t c_b = fx.c_b;
                    // RM interleaved: bank-run fill. In a DRAM-interleaved RM tensor pages p, p+B, p+2B, ...
                    // (B = DRAM banks) are contiguous in one bank, so each window-row segment of
                    // window_staging_px sticks is fetched with B bank-run reads (instead of one small read
                    // per stick) into a double-buffered staging area, then placed into the slots with
                    // local L1 copies.
                    // TILE input: per in-image row and input tile-row wt, the writer has read the band's
                    // in_ct_block tiles (a whole unit ahead, conv2d_nhwc_writer.cpp fill_tiles_of) and
                    // compute untilizes them; the reader only places the untilized rows into the slots.
                    [[maybe_unused]] const conv2d_nhwc::FillTiles ft = conv2d_nhwc::fill_tiles(fx);
                    [[maybe_unused]] const uint32_t ct0 = c_lo / 32;
                    // Blocks queue in pq_* in the writer's read order; the oldest batch is placed when
                    // the queue (sized like the tiles ring) is full, and the rest at the end of the fill.
                    [[maybe_unused]] uint32_t pq_head = 0, pq_n = 0;
                    [[maybe_unused]] uint32_t pq_slot_row[fill_tiles_ring], pq_wt[fill_tiles_ring];
                    [[maybe_unused]] auto place_rows = [&](uint32_t slot_row, uint32_t wt, uint32_t rows_base) {
                        const int32_t t0 = static_cast<int32_t>(wt * 32);
                        const int32_t a = fx.iw_base + static_cast<int32_t>(c_a);
                        const int32_t b = fx.iw_base + static_cast<int32_t>(c_b);
                        const int32_t p_lo = t0 > a ? t0 : a;
                        const int32_t p_hi = (t0 + 32) < b ? (t0 + 32) : b;
                        // One untilized pixel (tile column p - t0) -> one window slot.
                        auto place_px = [&](uint32_t col, uint32_t dst_slot) {
                            const uint32_t src = rows_base + col * rows_row_bytes;
                            if constexpr (whole_row_copy) {
                                noc_async_read(get_noc_addr(src), dst_slot, rows_row_bytes);
                            } else {
                                noc_async_read(
                                    get_noc_addr(src + (c_lo - ct0 * 32) * e_act),
                                    dst_slot + lead * e_act,
                                    vcin * e_act);
                            }
                        };
                        if (p_lo < p_hi) {
                            const uint32_t dst0 = slot_row + static_cast<uint32_t>(p_lo - fx.iw_base) * slot_bytes;
                            if constexpr (whole_row_copy) {
                                noc_async_read(
                                    get_noc_addr(rows_base + static_cast<uint32_t>(p_lo - t0) * rows_row_bytes),
                                    dst0,
                                    static_cast<uint32_t>(p_hi - p_lo) * rows_row_bytes);
                            } else {
                                for (int32_t p = p_lo; p < p_hi; ++p) {
                                    place_px(
                                        static_cast<uint32_t>(p - t0),
                                        dst0 + static_cast<uint32_t>(p - p_lo) * slot_bytes);
                                }
                            }
                        }
                        if constexpr (pad_mode != conv2d_nhwc::PAD_ZEROS) {
                            // Out-of-bounds columns whose mapped pixel lies in this tile column.
                            for (uint32_t c = 0; c < fx.need_cols; ++c) {
                                if (c >= c_a && c < c_b) {
                                    continue;
                                }
                                const int32_t m = static_cast<int32_t>(
                                    conv2d_nhwc::map_coord(fx.iw_base + static_cast<int32_t>(c), img_w));
                                if (m >= t0 && m < t0 + 32) {
                                    place_px(static_cast<uint32_t>(m - t0), slot_row + c * slot_bytes);
                                }
                            }
                        }
                    };
                    // Place the oldest queued batch: wait for its untilized blocks, copy them into the
                    // slots (one barrier), pop per block (a pop never crosses the CB end).
                    [[maybe_unused]] auto place_oldest_batch = [&]() {
                        const uint32_t n = pq_n < fill_batch ? pq_n : fill_batch;
                        cb_wait_front(cb_input_rows, n * in_ct_block);
                        for (uint32_t i = 0; i < n; ++i) {
                            const uint32_t q =
                                pq_head + i < fill_tiles_ring ? pq_head + i : pq_head + i - fill_tiles_ring;
                            place_rows(pq_slot_row[q], pq_wt[q], fill_rows_base + fill_rows_rd * rows_block_bytes);
                            fill_rows_rd = fill_rows_rd + 1 == fill_rows_ring ? 0 : fill_rows_rd + 1;
                        }
                        noc_async_read_barrier();
                        for (uint32_t i = 0; i < n; ++i) {
                            cb_pop_front(cb_input_rows, in_ct_block);
                        }
                        pq_head = pq_head + n < fill_tiles_ring ? pq_head + n : pq_head + n - fill_tiles_ring;
                        pq_n -= n;
                    };
                    // Padding modes (RM input): one mapped image pixel (page px) -> one window slot.
                    // Interleaved: one DRAM read of the band's channels. Sharded: per channel slice,
                    // from the own shard in place or a remote L1 read (a mapped pixel can live in a
                    // non-neighbour shard: circular wrap, reflect at a band edge).
                    [[maybe_unused]] auto read_pixel = [&](uint32_t px, uint32_t dst_slot) {
                        if constexpr (is_sharded) {
                            const uint32_t px_row = px / shard_px;
                            const uint32_t px_local = px - px_row * shard_px;
                            const uint32_t s_hi = (c_lo + vcin - 1) / shard_ch;
                            for (uint32_t sl = c_lo / shard_ch; sl <= s_hi; ++sl) {
                                const uint32_t ch0 = sl * shard_ch;
                                const uint32_t a = ch0 > c_lo ? ch0 : c_lo;
                                const uint32_t b = (ch0 + shard_ch) < (c_lo + vcin) ? (ch0 + shard_ch) : (c_lo + vcin);
                                const uint64_t src = (px_row == own_shard_row && sl == own_slice)
                                                         ? get_noc_addr(shard_base + px_local * in_page_bytes)
                                                         : in_acc.get_noc_addr(px * num_slices + sl);
                                noc_async_read(
                                    src + (a - ch0) * e_act, dst_slot + (lead - c_lo + a) * e_act, (b - a) * e_act);
                            }
                        } else {
                            noc_async_read(
                                in_acc.get_noc_addr(px, c_lo * e_act), dst_slot + lead * e_act, vcin * e_act);
                        }
                    };
                    for (uint32_t r = 0; r < need_rows; ++r) {
                        const int32_t ih = ih_base + static_cast<int32_t>(r);
                        // zeros: out-of-image rows are zero slots. Other padding modes: every window row
                        // reads its mapped image row ih_src, and out-of-image columns their mapped pixel.
                        const bool row_in = pad_mode == conv2d_nhwc::PAD_ZEROS
                                                ? (ih >= 0 && ih < static_cast<int32_t>(img_h) && c_a < c_b)
                                                : true;
                        const uint32_t ih_src = conv2d_nhwc::map_coord(ih, img_h);
                        const uint32_t slot_row = win_base + (r * win_pitch + win_origin) * slot_bytes;
                        // out-of-bounds slots: explicit zero copy (or mapped-pixel read) on every fill (they
                        // face real weights). TILE input places mapped pixels from the untilized rows.
                        for (uint32_t c = 0; c < need_cols; ++c) {
                            if (!row_in || c < c_a || c >= c_b) {
                                if constexpr (pad_mode == conv2d_nhwc::PAD_ZEROS) {
                                    noc_async_read(get_noc_addr(zero_row), slot_row + c * slot_bytes, slot_bytes);
                                } else if constexpr (!in_tiled) {
                                    read_pixel(
                                        img_page0 + ih_src * img_w +
                                            conv2d_nhwc::map_coord(iw_base + static_cast<int32_t>(c), img_w),
                                        slot_row + c * slot_bytes);
                                }
                            }
                        }
                        if (!row_in) {
                            continue;
                        }
                        if constexpr (uiw) {
                            continue;  // compute packs this row's tiles into the window itself
                        }
                        if constexpr (in_tiled) {
                            for (uint32_t wt = ft.wt_lo; wt <= ft.wt_hi; ++wt) {
                                if (pq_n == fill_tiles_ring) {
                                    place_oldest_batch();
                                }
                                uint32_t q = pq_head + pq_n;
                                q = q < fill_tiles_ring ? q : q - fill_tiles_ring;
                                pq_slot_row[q] = slot_row;
                                pq_wt[q] = wt;
                                ++pq_n;
                            }
                            continue;
                        }
                        if (c_a >= c_b) {
                            continue;  // no in-image column (padding modes: every slot was a mapped read)
                        }
                        const uint32_t row_page = img_page0 + ih_src * img_w;
                        if constexpr (is_sharded) {
                            // Row gather, pixel-outer / slice-inner: consecutive reads target different
                            // source cores, so the many small slice reads are served in parallel. A
                            // slice's intersection with the band is the same for every pixel, and
                            // consecutive pixels of one pixel-row shard sit at in_page_bytes stride, so
                            // the per-slice source base is resolved once per shard run (no per-read
                            // accessor walk).
                            const uint32_t s_lo = c_lo / shard_ch;
                            const uint32_t n_sl = (c_lo + vcin - 1) / shard_ch - s_lo + 1;
                            uint32_t px = row_page + static_cast<uint32_t>(iw_base + static_cast<int32_t>(c_a));
                            uint32_t dst_px = slot_row + c_a * slot_bytes + (lead - c_lo) * e_act;
                            uint32_t left = c_b - c_a;
                            while (left > 0) {
                                const uint32_t px_row = px / shard_px;
                                const uint32_t px_local = px - px_row * shard_px;
                                uint32_t run = shard_px - px_local;
                                if (run > left) {
                                    run = left;
                                }
                                for (uint32_t si = 0; si < n_sl; ++si) {
                                    const uint32_t sl = s_lo + si;
                                    const uint32_t ch0 = sl * shard_ch;
                                    const uint32_t a = ch0 > c_lo ? ch0 : c_lo;
                                    const uint32_t b =
                                        (ch0 + shard_ch) < (c_lo + vcin) ? (ch0 + shard_ch) : (c_lo + vcin);
                                    sl_src[si] = (px_row == own_shard_row && sl == own_slice)
                                                     ? get_noc_addr(shard_base + px_local * in_page_bytes)
                                                     : in_acc.get_noc_addr(px * num_slices + sl);
                                    sl_src[si] += (a - ch0) * e_act;
                                    sl_dst[si] = a * e_act;
                                    sl_bytes[si] = (b - a) * e_act;
                                }
                                for (uint32_t k = 0; k < run; ++k) {
                                    for (uint32_t si = 0; si < n_sl; ++si) {
                                        noc_async_read(sl_src[si], dst_px + sl_dst[si], sl_bytes[si]);
                                        sl_src[si] += in_page_bytes;
                                    }
                                    dst_px += slot_bytes;
                                }
                                px += run;
                                left -= run;
                            }
                            continue;
                        }
                        for (uint32_t seg0 = c_a; seg0 < c_b; seg0 += window_staging_px) {
                            const uint32_t n = (c_b - seg0) < window_staging_px ? (c_b - seg0) : window_staging_px;
                            const uint32_t stage = staging_base + stage_sel * staging_buf_bytes;
                            stage_sel ^= 1;
                            const uint32_t page0 =
                                row_page + static_cast<uint32_t>(iw_base + static_cast<int32_t>(seg0));
                            const uint32_t nb = n < NUM_DRAM_BANKS ? n : NUM_DRAM_BANKS;
                            for (uint32_t k = 0; k < nb; ++k) {
                                const uint32_t cnt = (n - k + NUM_DRAM_BANKS - 1) / NUM_DRAM_BANKS;
                                ASSERT(
                                    cnt < 2 || in_acc.get_noc_addr(page0 + k + NUM_DRAM_BANKS) ==
                                                   in_acc.get_noc_addr(page0 + k) + in_page_bytes);
                                noc_async_read(
                                    in_acc.get_noc_addr(page0 + k),
                                    stage + k * staging_run_pages * in_page_bytes,
                                    cnt * in_page_bytes);
                            }
                            // DRAM data must land before the local copies read it; this barrier also
                            // retires the previous segment's local copies out of the other staging half.
                            noc_async_read_barrier();
                            for (uint32_t idx = 0; idx < n; ++idx) {
                                const uint32_t k = idx % NUM_DRAM_BANKS;
                                const uint32_t m = idx / NUM_DRAM_BANKS;
                                noc_async_read(
                                    get_noc_addr(stage + (k * staging_run_pages + m) * in_page_bytes + c_lo * e_act),
                                    slot_row + (seg0 + idx) * slot_bytes + lead * e_act,
                                    vcin * e_act);
                            }
                        }
                    }
                    if constexpr (uiw) {
                        {
                            MaybeDeviceZoneScope("reader_uiw_token");  // compute's untilize into this page
                            cb_wait_front(cb_input_rows, 1);
                        }
                        if constexpr (pad_mode != conv2d_nhwc::PAD_ZEROS) {
                            // reflect / replicate: each out-of-image column is a slot-to-slot copy of its
                            // mapped column, an in-image slot of the same window row (host
                            // _uiw_mapped_cols_in_window). Also overwrites the packed W padding at [c_b, ...).
                            for (uint32_t r = 0; r < need_rows; ++r) {
                                const uint32_t slot_row = win_base + (r * win_pitch + win_origin) * slot_bytes;
                                for (uint32_t c = 0; c < need_cols; ++c) {
                                    if (c >= c_a && c < c_b) {
                                        continue;
                                    }
                                    const uint32_t m = conv2d_nhwc::map_coord(iw_base + static_cast<int32_t>(c), img_w);
                                    noc_async_read(
                                        get_noc_addr(
                                            slot_row +
                                            static_cast<uint32_t>(static_cast<int32_t>(m) - iw_base) * slot_bytes),
                                        slot_row + c * slot_bytes,
                                        slot_bytes);
                                }
                            }
                        } else if constexpr (img_w % 32 != 0) {
                            // The last input tile-column's W padding was packed over columns [c_b, ...).
                            if (c_b < need_cols) {
                                for (uint32_t r = 0; r < need_rows; ++r) {
                                    const int32_t ih = ih_base + static_cast<int32_t>(r);
                                    if (ih < 0 || ih >= static_cast<int32_t>(img_h) || c_a >= c_b) {
                                        continue;
                                    }
                                    const uint32_t slot_row = win_base + (r * win_pitch + win_origin) * slot_bytes;
                                    for (uint32_t c = c_b; c < need_cols; ++c) {
                                        noc_async_read(get_noc_addr(zero_row), slot_row + c * slot_bytes, slot_bytes);
                                    }
                                }
                            }
                        }
                        noc_async_read_barrier();
                        cb_pop_front(cb_input_rows, 1);
                    } else if constexpr (in_tiled) {
                        while (pq_n > 0) {
                            place_oldest_batch();
                        }
                    }
                    // One barrier for the whole fill: every window read lands before the first gather
                    // copy reads a slot.
                    noc_async_read_barrier();
                    if constexpr (tfw) {
                        cb_push_back(cb_window_cache, 1);
                    }
                    cached_m_block = m_block;
                    cached_band = band;
                }
            }
            if constexpr (fill_before_weight) {
                issue_weight();
            }

            // ---- gather_im2col_block: block_m_tiles x k_block_taps panels -------------------------
            // One reservation, one barrier and one push per K-block (the block factor sets the
            // synchronization grouping); panels sit at (mt * k_block_taps + lt) * panel_pages.
            if constexpr (!tfw) {
                ConvKBlockZone("reader_a_reserve");  // back-pressure: compute has not freed an A slot
                cb_reserve_back(cb_a_block, k_block_pages);
            }
            [[maybe_unused]] const uint32_t k_block_base = tfw ? 0 : get_write_ptr(cb_a_block);
            if constexpr (!tfw) {
                ConvKBlockZone("reader_gather_issue");  // im2col gather (or tile-direct copy) issue
                if constexpr (tile_direct) {
                    // M-tile mt = output tile-row (h0 + r, w0 / 32 + wl) = input tile-row tr; its K-block
                    // tiles are channel tiles [ct0, ct0 + real_chunk) at (mt * block_k_tiles + c). Runs of
                    // channel tiles inside one shard are contiguous: one read per run.
                    const uint32_t ct0 = chunk * k_block_chunk_tiles;
                    for (uint32_t mt = 0; mt < block_m_tiles; ++mt) {
                        const uint32_t r = mt / a_tiles_per_row;
                        const uint32_t wl = mt - r * a_tiles_per_row;
                        if (r >= mb.valid_h || wl * 32 >= mb.valid_w) {
                            continue;  // padding tile-row: its output tile-row is never stored
                        }
                        const uint32_t tr = (mb.n * img_h + mb.h0 + r) * in_wt + mb.w0 / 32 + wl;
                        const uint32_t dst = k_block_base + mt * block_k_tiles * in_tile_bytes;
                        for (uint32_t c = 0; c < real_chunk;) {
                            const uint32_t ct = ct0 + c;
                            uint32_t n = 1;
                            uint64_t src;
                            if constexpr (is_sharded) {
                                const uint32_t sh_row = tr / shard_px;
                                const uint32_t sh_col = ct / shard_ch;
                                n = (sh_col + 1) * shard_ch - ct;
                                if (n > real_chunk - c) {
                                    n = real_chunk - c;
                                }
                                src = (sh_row == own_shard_row && sh_col == own_slice)
                                          ? get_noc_addr(
                                                shard_base +
                                                ((tr - sh_row * shard_px) * shard_ch + (ct - sh_col * shard_ch)) *
                                                    in_tile_bytes)
                                          : in_acc.get_noc_addr(tr * in_ct + ct);
                            } else {
                                src = in_acc.get_noc_addr(tr * in_ct + ct);
                            }
                            noc_async_read(src, dst + c * in_tile_bytes, n * in_tile_bytes);
                            c += n;
                        }
                    }
                }
                for (uint32_t mt = 0; mt < (tile_direct ? 0 : block_m_tiles); ++mt) {
                    const uint32_t q0 = mt * 32;
                    const uint32_t q1 = (q0 + 32) < valid_px ? (q0 + 32) : valid_px;
                    for (uint32_t lt = 0; lt < k_block_taps; ++lt) {
                        const uint32_t panel = k_block_base + (mt * k_block_taps + lt) * panel_bytes;
                        const uint32_t t = tap_group * k_block_taps + lt;
                        if (is_bias_block) {
                            if (lt == 0) {
                                noc_async_read(get_noc_addr(ones_panel), panel, ones_panel_bytes);
                            }
                        } else if (!bank_run && t < num_taps && q0 < q1) {
                            const uint32_t i = t / k_w;
                            const uint32_t j = t - i * k_w;
                            const uint32_t chunk_off = chunk * k_block_chunk_tiles * 32 * e_act;
                            const uint32_t copy_bytes = real_chunk * 32 * e_act;
                            uint32_t q = q0;
                            uint32_t r = q / pitch;
                            uint32_t c = q - r * pitch;
                            if (c >= mb.valid_w) {  // tile-row starts in a block row's padding
                                q += pitch - c;
                                c = 0;
                                ++r;
                            }
                            if constexpr (packet_copy) {
                                // Every per-pixel copy of this panel has the same size and source core.
                                noc_async_read_one_packet_set_state(get_noc_addr(win_base), copy_bytes);
                            }
                            while (q < q1) {
                                const uint32_t dst = panel + (q - q0) * panel_row_bytes;
                                if constexpr (packet_copy) {
                                    // The rest of this block row: sources s_w slots apart, one panel row each.
                                    uint32_t run = mb.valid_w - c;
                                    if (run > q1 - q) {
                                        run = q1 - q;
                                    }
                                    uint32_t src =
                                        win_base +
                                        ((r * s_h + i * d_h) * cache_cols + (c * s_w + j * d_w)) * slot_bytes +
                                        chunk_off;
                                    uint32_t d = dst;
                                    for (uint32_t k = 0; k < run; ++k) {
                                        noc_async_read_one_packet_with_state(src, d);
                                        src += s_w * slot_bytes;
                                        d += panel_row_bytes;
                                    }
                                    q += run;
                                    c += run;
                                } else if constexpr (is_window) {
                                    const uint32_t slot_idx = (r * s_h + i * d_h) * cache_cols + (c * s_w + j * d_w);
                                    const uint32_t src = win_base + slot_idx * slot_bytes + chunk_off;
                                    if constexpr (run_copy) {
                                        uint32_t run = mb.valid_w - c;
                                        if (run > q1 - q) {
                                            run = q1 - q;
                                        }
                                        noc_async_read(get_noc_addr(src), dst, run * slot_bytes);
                                        q += run;
                                        c += run;
                                    } else {
                                        noc_async_read(get_noc_addr(src), dst, copy_bytes);
                                        ++q;
                                        ++c;
                                    }
                                } else {
                                    int32_t ih = static_cast<int32_t>((mb.h0 + r) * s_h + i * d_h) - pad_t;
                                    int32_t iw = static_cast<int32_t>((mb.w0 + c) * s_w + j * d_w) - pad_l;
                                    if constexpr (pad_mode != conv2d_nhwc::PAD_ZEROS) {
                                        ih = static_cast<int32_t>(conv2d_nhwc::map_coord(ih, img_h));
                                        iw = static_cast<int32_t>(conv2d_nhwc::map_coord(iw, img_w));
                                    }
                                    if (ih >= 0 && ih < static_cast<int32_t>(img_h) && iw >= 0 &&
                                        iw < static_cast<int32_t>(img_w)) {
                                        // Intersect the chunk's slot positions with the band's channels.
                                        const uint32_t p0 = chunk * k_block_chunk_tiles * 32;
                                        const uint32_t p1 = p0 + real_chunk * 32;
                                        const uint32_t a = p0 > lead ? p0 : lead;
                                        const uint32_t b = p1 < lead + vcin ? p1 : lead + vcin;
                                        if (a < b) {
                                            const uint32_t page = img_page0 + static_cast<uint32_t>(ih) * img_w + iw;
                                            noc_async_read(
                                                in_acc.get_noc_addr(page, (c_lo + a - lead) * e_act),
                                                dst + (a - p0) * e_act,
                                                (b - a) * e_act);
                                        }
                                    } else {
                                        noc_async_read(get_noc_addr(zero_row), dst, copy_bytes);
                                    }
                                    ++q;
                                    ++c;
                                }
                                if (c == mb.valid_w) {
                                    q += pitch - mb.valid_w;  // skip the row's padding (0 when flat)
                                    c = 0;
                                    ++r;
                                }
                            }
                        }
                    }
                }
                if constexpr (bank_run) {
                    if (!is_bias_block) {
                        // One DRAM read per bank group (bank_stagger: each unit starts at a different bank
                        // so the grid's concurrent reads spread over the banks).
                        const uint32_t page0 = img_page0 + mb.h0 * img_w + mb.w0;
                        const uint32_t max_count = (valid_px + NUM_DRAM_BANKS - 1) / NUM_DRAM_BANKS;
                        for (uint32_t k0 = 0; k0 < max_count; k0 += bank_run_piece) {
                            for (uint32_t i = 0; i < NUM_DRAM_BANKS; ++i) {
                                const uint32_t g = (unit + i) % NUM_DRAM_BANKS;
                                const conv2d_nhwc::BankGroup bg = conv2d_nhwc::bank_group<NUM_DRAM_BANKS>(valid_px, g);
                                if (bg.count > k0) {
                                    const uint32_t n =
                                        (bg.count - k0) < bank_run_piece ? (bg.count - k0) : bank_run_piece;
                                    noc_async_read(
                                        in_acc.get_noc_addr(page0 + g + k0 * NUM_DRAM_BANKS),
                                        k_block_base + (bg.row0 + k0) * panel_row_bytes,
                                        n * in_page_bytes);
                                }
                            }
                        }
                    }
                }
            }
            {
                ConvKBlockZone("reader_kb_barrier");
                noc_async_read_barrier();  // weight block + every panel of the K-block have landed
            }
            if constexpr (weight_prefetch) {
                // Opportunistic: only when the s+1 slot is already free (compute has released it), so
                // the multicast of step s never waits on this core's own compute.
                if (w_step + 1 < total_w_steps && injects(w_step + 1) &&
                    cb_pages_reservable_at_back(cb_weight_tiles, 2 * weight_block_pages)) {
                    cb_reserve_back(cb_weight_tiles, 2 * weight_block_pages);
                    prefetch_weight_step(w_step + 1);
                    prefetched_step = w_step + 1;
                }
            }
            {
                ConvKBlockZone("reader_w_mcast");  // multicast send / ack + receive (no-op unless mcast)
                finish_weight_step(w_step, w_base);
            }
            cb_push_back(cb_weight_tiles, weight_block_pages);
            if constexpr (!tfw) {
                cb_push_back(cb_a_block, k_block_pages);
            }
        }
    }

    // Receive-only padding steps: keep the lockstep weight stream going until every core has walked
    // mcast_units units. Nothing is pushed (compute has no unit here); the full-CB reservation waits
    // until compute has drained every slot, so the landing slot is never one still being read.
    if constexpr (weight_mcast) {
        for (uint32_t u = num_units; u < mcast_units; ++u) {
            for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                cb_reserve_back(cb_weight_tiles, weight_depth * weight_block_pages);
                const uint32_t w_step = u * num_k_blocks + kb;
                const uint32_t w_base = w_cb_base + (w_step % weight_depth) * weight_block_bytes;
                if (weight_prefetch && prefetched_step == w_step) {
                    noc_async_read_barrier();  // this step's block was prefetched during the previous step
                } else if (injects(w_step)) {
                    if constexpr (wmi || wmi_hm || wmi_fm) {
                        load_weight_rows(w_acc, b_acc, kb, 0, 0, w_base, wmi_r0, wmi_r1);
                    } else {
                        load_weight_block(w_acc, b_acc, kb, 0, 0, w_base);
                    }
                    noc_async_read_barrier();
                }
                if constexpr (weight_prefetch) {
                    if (w_step + 1 < total_w_steps && injects(w_step + 1)) {
                        prefetch_weight_step(w_step + 1);  // the whole CB is reserved: its slot is free
                        prefetched_step = w_step + 1;
                    }
                }
                finish_weight_step(w_step, w_base);
            }
        }
    }
    if constexpr (wmi) {
        noc_async_atomic_barrier();
    }
}
