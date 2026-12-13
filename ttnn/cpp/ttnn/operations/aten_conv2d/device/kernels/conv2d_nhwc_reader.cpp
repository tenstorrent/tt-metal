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
#include "ttnn/cpp/ttnn/operations/aten_conv2d/device/kernels/aten_conv2d_args.hpp"
#include "ttnn/cpp/ttnn/operations/aten_conv2d/device/kernels/conv2d_nhwc_common.hpp"
#include "ttnn/cpp/ttnn/operations/aten_conv2d/device/kernels/l1_alias.hpp"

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
// n-grouped multicast (host WEIGHT_MCAST_N_GROUP_STAGGER): n-group g walks its rotating injector ring from phase
// g * weight_mcast_stagger (0 = no stagger). The groups run their locksteps side by side, so unstaggered their step-s
// injectors sit in ONE grid column and every group's DRAM weight responses (NoC0: x first, then y) funnel down that
// column through the other groups' multicast bands (unet_l2_3x3: DRAM barrier 4-5 us instead of 0.5 us per step, the
// weight steps delivery-bound). Every core of a group derives g from its n-block (its first unit names it), so the
// group's lockstep stays consistent: the round passed to should_send / receive is the step + this offset.
constexpr uint32_t weight_mcast_stagger = get_named_compile_time_arg_val("weight_mcast_stagger");
static_assert(!weight_prefetch || weight_depth >= 2, "weight prefetch needs a second weight slot");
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
constexpr bool whole_row_copy = in_tiled && num_bands == 1 && rows_row_bytes == conv2d_nhwc::c_win_slot * e_act;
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
// Refinement 7 fallback plans (sparse window rows, channel-chunked windows) run on the one-band
// untilize_into_window path only (the window fill walk all three kernels share; either entry).
static_assert(
    !(conv2d_nhwc::c_win_sparse || conv2d_nhwc::c_chunk_major) ||
        (get_named_compile_time_arg_val("untilize_into_window") != 0 && num_bands == 1),
    "sparse / chunked windows: the untilize_into_window path");
static_assert(!conv2d_nhwc::c_chunk_major || conv2d_nhwc::c_win_slot == k_block_chunk_tiles * 32, "chunk slot");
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
// One window slot (= the zero row): a whole tap slot, or one channel chunk (chunk-major, Refinement 7).
constexpr uint32_t slot_bytes = conv2d_nhwc::c_win_slot * e_act;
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
// aten_conv2d NCHW entry (Refinement 1, conv2d_nhwc_common.hpp c_nchw): phase A this RISC takes units (a counter
// semaphore) and reads x's channel slices for compute to reorganize into the NHWC scratch; phase C it reads the output
// scratch's tiles for compute to reorganize into NCHW tiles. It also builds the bias K-tile from row 0 of the caller's
// [O] bias tiles.
constexpr bool nchw = conv2d_nhwc::c_nchw;
constexpr uint32_t cb_phase_scratch = get_named_compile_time_arg_val("cb_phase_scratch");
constexpr uint32_t cb_phase_in = get_named_compile_time_arg_val("cb_phase_in");
constexpr uint32_t cb_phase_tok_c = get_named_compile_time_arg_val("cb_phase_tok_c");
constexpr uint32_t cb_phase_tok_w = get_named_compile_time_arg_val("cb_phase_tok_w");
constexpr uint32_t nchw_in_ring = get_named_compile_time_arg_val("nchw_in_ring");
// l1_alias: cb_phase_in may live inside cb_weight_tiles' allocation (alias_off_in = its byte offset there); then the
// weight CB is written only after the writer's A -> B grid barrier token (cb_phase_go).
constexpr bool phase_alias = get_named_compile_time_arg_val("phase_alias") != 0;
constexpr uint32_t cb_phase_go = get_named_compile_time_arg_val("cb_phase_go");
constexpr uint32_t alias_off_in = get_named_compile_time_arg_val("alias_off_in");
constexpr uint32_t in_ht = get_named_compile_time_arg_val("in_ht");
constexpr uint32_t out_ht = get_named_compile_time_arg_val("out_ht");
constexpr uint32_t out_wt = get_named_compile_time_arg_val("out_wt");
constexpr uint32_t out_ct = get_named_compile_time_arg_val("out_ct");
constexpr uint32_t img_n = get_named_compile_time_arg_val("img_n");
constexpr uint32_t nchw_k_in = get_named_compile_time_arg_val("nchw_k_in");  // unit = nchw_k_in half-tiles
constexpr uint32_t nchw_k_out = get_named_compile_time_arg_val("nchw_k_out");
constexpr uint32_t c_out = get_named_compile_time_arg_val("c_out");
constexpr uint32_t band_cout = get_named_compile_time_arg_val("band_cout");
constexpr uint32_t bias_tiles = get_named_compile_time_arg_val("bias_tiles");
constexpr uint32_t face_row_bytes = 16 * e_act;  // one face row (16 elements)
constexpr uint32_t face_bytes = 256 * e_act;     // one 16 x 16 face
static_assert(!nchw || (in_tiled && in_tile_bytes == 4 * face_bytes), "NCHW entry: 32x32 TILE scratch");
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

// Zero an L1 range with local copies from the hardware zero region (async; the caller's barrier retires them).
FORCE_INLINE void zero_copy(uint32_t dst, uint32_t bytes) {
    for (uint32_t done = 0; done < bytes; done += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - done) < MEM_ZEROS_SIZE ? (bytes - done) : MEM_ZEROS_SIZE;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + done, n);
    }
}

// NCHW entry: the core's bias row of every (band, N-tile), 32 elements each (cb_fill_constants tail, built once;
// multi-band only).
uint32_t nchw_bias_rows = 0;
// NCHW entry: the staged row 0 of the caller's bias tiles (face 0 at +0, face 1 at +64; 128 B per tile).
uint32_t nchw_bias_stage = 0;
// One band covering C_out (every groups == 1 conv): N-tile nt IS caller bias tile nt, so place_bias_tile copies face 0
// / face 1 row 0 straight from the staged tile rows (already at the DRAM-read congruence, 16-B L1 aligned) — no
// per-element RISC moves (num_bands x n_band_tiles x 32 volatile load / store pairs: ~20 us on unet_l2_3x3). Several
// bands (grouped): band b's columns start mid-tile, so the band rows are built element by element (nchw_bias_rows).
constexpr bool bias_direct = num_bands == 1 && band_cout == c_out;

// NCHW entry: the bias K-tile of (band, nt) in a weight slot — row 0 from the staged rows (faces 0 / 1), rows 1..31
// zero (they face the ones panel's zero columns; the caller's tile rows 1..31 hold garbage). Async local copies.
FORCE_INLINE void place_bias_tile(uint32_t band, uint32_t nt, uint32_t dst) {
    uint32_t src0, src1;
    if constexpr (bias_direct) {
        src0 = nchw_bias_stage + nt * 128;
        src1 = src0 + 64;
    } else {
        src0 = nchw_bias_rows + (band * n_band_tiles + nt) * 32 * e_act;
        src1 = src0 + face_row_bytes;
    }
    noc_async_read(get_noc_addr(src0), dst, face_row_bytes);
    noc_async_read(get_noc_addr(src1), dst + face_bytes, face_row_bytes);
    zero_copy(dst + face_row_bytes, face_bytes - face_row_bytes);
    zero_copy(dst + face_bytes + face_row_bytes, face_bytes - face_row_bytes);
    zero_copy(dst + 2 * face_bytes, 2 * face_bytes);
}

// load_weight_block: issue the DRAM reads of K-block kb's weight (or bias) tiles for n_block of band
// into w_base (K-block-local tile-row-major, row stride block_n_tiles). No barrier.
template <typename WAcc, typename BAcc>
FORCE_INLINE void load_weight_block(
    const WAcc& w_acc, const BAcc& b_acc, uint32_t kb, uint32_t n_block, uint32_t band, uint32_t w_base) {
    const bool is_bias_block = has_bias && kb >= num_main_k_blocks;
    const conv2d_nhwc::KBlockPos pos = conv2d_nhwc::kblock_pos(is_bias_block ? 0 : kb);
    const uint32_t tap_group = pos.tap_group;
    const uint32_t chunk = pos.chunk;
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
            const uint32_t dst = w_base + (block_k_tiles * block_n_tiles + nl) * w_tile_bytes;
            if constexpr (nchw) {
                place_bias_tile(band, nt, dst);
            } else {
                noc_async_read(b_acc.get_noc_addr(band * n_band_tiles + nt), dst, w_tile_bytes);
            }
        }
        if (is_bias_block) {
            if constexpr (has_bias) {
                if constexpr (nchw) {
                    place_bias_tile(band, nt, w_base + nl * w_tile_bytes);
                } else {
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
                    noc_async_read(
                        w_acc.get_noc_addr((band * k_band_tiles + kt) * n_band_tiles + nt),
                        w_base + (local_k * block_n_tiles + nl) * w_tile_bytes,
                        w_tile_bytes);
                }
            }
        }
    }
}

FORCE_INLINE uint32_t band_lead(uint32_t band) { return ((band * band_cin * e_act) % gather_align) / e_act; }

}  // namespace

void kernel_main() {
    // Buffer addresses: common runtime args (conv2d_nhwc_common.hpp ADDR_*). Per-core RT: 0 first unit, 1 unit count,
    // 2 / 3 own shard row / slice, 4 / 5 core index / count (NCHW entry), 6 / 7 the grid-barrier core (NCHW entry).
    const uint32_t in_addr = get_common_arg_val<uint32_t>(aten_conv2d::common_arg::ADDR_IN);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(aten_conv2d::common_arg::ADDR_WEIGHT);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(aten_conv2d::common_arg::ADDR_BIAS);
    const uint32_t first_unit = get_arg_val<uint32_t>(aten_conv2d::reader_rt::FIRST_UNIT);
    const uint32_t num_units = get_arg_val<uint32_t>(aten_conv2d::reader_rt::NUM_UNITS);
    [[maybe_unused]] const uint32_t own_shard_row = get_arg_val<uint32_t>(aten_conv2d::reader_rt::OWN_SHARD_ROW);
    [[maybe_unused]] const uint32_t own_slice = get_arg_val<uint32_t>(aten_conv2d::reader_rt::OWN_SLICE);
    if constexpr (nchw) {
        l1_alias::maybe_rebase<alias_off_in>(cb_phase_in, nchw_in_ring, in_tile_bytes);
    }

    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto x_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto ys_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto in_acc = TensorAccessor(in_args, in_addr);
    const auto w_acc = TensorAccessor(w_args, w_addr, w_tile_bytes);
    [[maybe_unused]] const auto b_acc = TensorAccessor(b_args, b_addr, w_tile_bytes);

    // Weight multicast channel (absent unless weight_mcast): attached after the reader's own args.
    constexpr auto w_mcast = dataflow_kernel_lib::McastArgs<
        get_named_compile_time_arg_val("weight_mcast_ct_offset"),
        get_named_compile_time_arg_val("weight_mcast_rt_offset")>();
    static_assert(
        w_mcast.active == (weight_mcast || weight_bcast), "weight_mcast CT flag and the attached channel disagree");
    Noc noc;
    auto w_sender = w_mcast.optional_sender(noc);
    auto w_receiver = w_mcast.optional_receiver(noc);
    const uint32_t w_cb_base = get_write_ptr(cb_weight_tiles);
    [[maybe_unused]] const bool w_injector = weight_bcast && w_mcast.should_send(0);
    const uint32_t w_round0 =
        weight_mcast ? (conv2d_nhwc::unit_at(first_unit, 0) % num_n_blocks) * weight_mcast_stagger : 0;
    // Weight step s (global, identical on every core) lands in slot s % weight_depth. Its injector —
    // a fixed core, or the rotating sender whose phase is s — reads the K-block from DRAM into that
    // slot; finish_weight_step broadcasts it (every core's slot has the same address), every other
    // core acks + waits for it.
    auto injects = [&](uint32_t step) -> bool {
        if constexpr (weight_mcast) {
            return w_mcast.should_send(w_round0 + step);
        } else if constexpr (weight_bcast) {
            return false;  // the prologue broadcast already delivered every resident block
        } else {
            return true;  // no multicast: every core reads its own weights
        }
    };
    constexpr bool weight_wl = get_named_compile_time_arg_val("weight_wl") != 0;
    constexpr uint32_t cb_wl_token = get_named_compile_time_arg_val("cb_wl_token");
    bool in_unit_loop = false;
    auto finish_weight_step = [&](uint32_t step, uint32_t w_base) {
        if constexpr (weight_mcast) {
            if (w_mcast.should_send(w_round0 + step)) {
                if constexpr (weight_wl) {
                    cb_wait_front(cb_wl_token, 1);  // the writer has read this step into its slot
                    cb_pop_front(cb_wl_token, 1);
                }
#ifdef ABL_NO_W_MCAST_DATA
                w_sender->send(w_base, w_base, 64);
#else
                w_sender->send(w_base, w_base, weight_block_bytes);
#endif
            } else if (!in_unit_loop) {  // in the unit loop the receiver acks early (after its A reads)
                w_receiver->receive(w_round0 + step);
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
                load_weight_block(
                    w_acc,
                    b_acc,
                    next_step % num_k_blocks,
                    conv2d_nhwc::unit_at(first_unit, next_step / num_k_blocks) % num_n_blocks,
                    0,
                    slot);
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
        MaybeDeviceZoneScope("reader_init_window_zero");  // one-time: zero the window page(s) (local NoC copies)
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
    // NCHW entry: stage the caller's [O] bias rows. Called after phase A (below): the bias rows are first read by phase
    // B's last K-block, and after phase A this RISC only waits on the grid barrier / the first window fill. Before
    // phase A it held every core's phase-A start back by 25-37 us on unet_l2_3x3 (perf_experiments/prologue).
    auto stage_bias = [&]() {
        if constexpr (nchw && has_bias) {
            MaybeDeviceZoneScope("reader_init_bias");  // one-time: stage the caller's [O] bias rows (NCHW entry)
            // The caller's bias is [O] TILE: element co is row 0, column co % 32 of tile co / 32 (rows 1..31 garbage).
            // Stage row 0 of the tiles (face 0 at +0, face 1 at +64: the DRAM-read congruence); several bands: then
            // place each (band, N-tile)'s 32 bias values (zero past band_cout / C_out) — 32 element moves per N-tile.
            const uint32_t stage = ones_panel + ones_panel_bytes;
            nchw_bias_stage = stage;
            nchw_bias_rows = stage + bias_tiles * 128;
            auto stage_tile = [&](uint32_t t) {
                const uint64_t src = b_acc.get_noc_addr(t);
                noc_async_read(src, stage + t * 128, face_row_bytes);
                noc_async_read(src + face_bytes, stage + t * 128 + 64, face_row_bytes);
            };
            if constexpr (bias_direct) {
                // Only the tiles of the n-blocks this core walks: its units (multicast: every lockstep unit — a padding
                // step's injector places that step's bias too; resident broadcast: the one n-block). Two tiny DRAM
                // reads per tile on every core (8800 on unet_l2_3x3) are served at the DRAM's per-request rate, not its
                // bandwidth.
                const uint32_t walk = weight_mcast ? mcast_units : (weight_bcast ? 1u : num_units);
                const uint32_t nb0 = conv2d_nhwc::unit_at(first_unit, 0) % num_n_blocks;
                for (uint32_t i = 0; i < walk; ++i) {
                    const uint32_t nb = conv2d_nhwc::unit_at(first_unit, i) % num_n_blocks;
                    if (i > 0 && nb == nb0) {
                        break;  // the n-block sequence repeats from here (unit stride 1 or num_n_blocks)
                    }
                    for (uint32_t nl = 0; nl < block_n_tiles && nb * block_n_tiles + nl < bias_tiles; ++nl) {
                        stage_tile(nb * block_n_tiles + nl);
                    }
                }
            } else {
                for (uint32_t t = 0; t < bias_tiles; ++t) {
                    stage_tile(t);
                }
            }
            noc_async_read_barrier();
            if constexpr (bias_direct) {
                // The staged rows are used in place: only the last tile's columns past C_out (its tile padding) become
                // 0.
                constexpr uint32_t tail = c_out % 32;
                if constexpr (tail != 0) {
                    const uint32_t base = stage + (bias_tiles - 1) * 128;
                    for (uint32_t j = tail; j < 32; ++j) {
                        const uint32_t a = base + (j < 16 ? j * e_act : 64 + (j - 16) * e_act);
                        if constexpr (e_act == 4) {
                            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a) = 0u;
                        } else {
                            *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(a) = uint16_t{0};
                        }
                    }
                }
                return;
            }
            for (uint32_t b = 0; b < num_bands; ++b) {
                for (uint32_t nt = 0; nt < n_band_tiles; ++nt) {
                    for (uint32_t q = 0; q < 32; ++q) {
                        const uint32_t qb = nt * 32 + q;
                        const uint32_t co = b * band_cout + qb;
                        const uint32_t dst = nchw_bias_rows + ((b * n_band_tiles + nt) * 32 + q) * e_act;
                        const uint32_t j = co & 31;
                        const uint32_t src = stage + (co / 32) * 128 + (j < 16 ? j * e_act : 64 + (j - 16) * e_act);
                        const bool real = qb < band_cout && co < c_out;
                        if constexpr (e_act == 4) {
                            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst) =
                                real ? *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src) : 0u;
                        } else {
                            *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst) =
                                real ? *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src) : uint16_t{0};
                        }
                    }
                }
            }
        }
    };

    // ---- NCHW entry, phase A (conv2d_nhwc_common.hpp): x's channel tiles for compute's reorganization ----
    // Per unit: the 32 channels' rows of the unit (one contiguous half-tile / tile read each) land in one cb_phase_in
    // page per channel (the slice at the page start; channels past C zeroed), one barrier, one push of 32 pages.
    // Compute turns them into the NHWC scratch tiles (untilize -> tilize -> transpose: no RISC gather).
    [[maybe_unused]] uint32_t phase_wr = 0;
    [[maybe_unused]] uint32_t nchw_core = 0, nchw_cores = 1;
    [[maybe_unused]] const uint32_t phase_ring_base = nchw ? get_write_ptr(cb_phase_in) : 0;
    [[maybe_unused]] const uint32_t phase_scratch = nchw ? get_write_ptr(cb_phase_scratch) : 0;
    // Zero an L1 range by local copies from the hardware zero region (no barrier: the caller's covers it).
    [[maybe_unused]] auto zero_async = [&](uint32_t dst, uint32_t bytes) {
        for (uint32_t done = 0; done < bytes; done += MEM_ZEROS_SIZE) {
            const uint32_t n = (bytes - done) < MEM_ZEROS_SIZE ? (bytes - done) : MEM_ZEROS_SIZE;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + done, n);
        }
    };
    // Conversion units are split statically: core i takes units i, i + cores, i + 2 * cores, ... of each phase (fix,
    // 2026-12-07). Each taken unit's index goes to compute and to the writer as a token page (cb_phase_tok_c /
    // cb_phase_tok_w); NCHW_UNIT_END ends the phase.
    // Refinement 5's dynamic dispenser (an atomic increment of the phase's counter semaphore on the grid-barrier core,
    // its previous value read back from the atomic return slot) lost units now and then on Blackhole: one core read a
    // stale return value, so one unit ran twice and another never ran (one 32-channel tile of the NHWC input or the
    // NCHW output left stale). It showed as rare nondeterminism in whole models (SDXL VAE about 1 decode in 10 to 20,
    // ResNet-50 1-3 replays of 27), never in a conv repeated alone (the stale tile then held the previous call's equal
    // output). A private return word with a pending value hung, so the return does not reliably land where the take's
    // command buffer points. Static units: 160 of 160 VAE decodes and every ResNet-50 determinism check identical;
    // device kernel time -3.8 % .. +3.6 % per SDXL conv, -0.4 % weighted per image (repro/conv_devtime_ab.py). The
    // dispenser stays behind CONV_TAKE_DYNAMIC (debug; TT_CONV2D_NHWC_DEFINES) to reproduce the race.
#if !defined(CONV_TAKE_DYNAMIC)
    [[maybe_unused]] uint32_t static_next = 0;  // reset to nchw_core at each phase's first take
    [[maybe_unused]] auto take_issue = [&](uint64_t) {};
    [[maybe_unused]] auto take_result = [&]() -> uint32_t {
        const uint32_t k = static_next;
        static_next += nchw_cores;
        return k;
    };
#else
    [[maybe_unused]] auto take_issue = [&](uint64_t counter) {
        noc_fast_atomic_increment<noc_mode, true>(
            noc_index,
            write_at_cmd_buf,
            counter,
            NOC_UNICAST_WRITE_VC,
            1,
            31 /*wrap*/,
            false /*linked*/,
            false /*posted*/,
            MEM_NOC_ATOMIC_RET_VAL_ADDR);
    };
    [[maybe_unused]] auto take_result = [&]() -> uint32_t {
        noc_async_atomic_barrier();
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_NOC_ATOMIC_RET_VAL_ADDR);
    };
#endif
    [[maybe_unused]] auto push_token = [&](uint32_t cb, uint32_t value) {
        cb_reserve_back(cb, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb)) = value;
        cb_push_back(cb, 1);
    };
    if constexpr (nchw) {
        nchw_core = get_arg_val<uint32_t>(aten_conv2d::reader_rt::CORE_INDEX);
        nchw_cores = get_common_arg_val<uint32_t>(aten_conv2d::common_arg::NUM_CORES);
#if !defined(CONV_TAKE_DYNAMIC)
        static_next = nchw_core;
#endif
        MaybeDeviceZoneScope("reader_nchw_in");
        const auto x_acc =
            TensorAccessor(x_args, get_common_arg_val<uint32_t>(aten_conv2d::common_arg::ADDR_NCHW_X), in_tile_bytes);
        const uint64_t counter = get_noc_addr(
            get_common_arg_val<uint32_t>(aten_conv2d::common_arg::MASTER_X),
            get_common_arg_val<uint32_t>(aten_conv2d::common_arg::MASTER_Y),
            get_semaphore(get_named_compile_time_arg_val("nchw_take_a_sem")));
        constexpr uint32_t half_tile = 2 * face_bytes;
        constexpr uint32_t slice = nchw_k_in * half_tile;  // one channel's rows of the unit
        const uint32_t units = conv2d_nhwc::nchw_units(img_n, in_ht, in_wt, in_ct, nchw_k_in);
        take_issue(counter);
        uint32_t k = take_result();
        while (k < units) {
            const conv2d_nhwc::NchwUnit u = conv2d_nhwc::nchw_unit(k, in_ht, in_wt, in_ct, nchw_k_in);
            if (conv2d_nhwc::nchw_unit_rows(u, img_h, nchw_k_in) == 0) {
                take_issue(counter);
                k = take_result();
                continue;
            }
            const uint32_t c0 = u.tc * 32;
            const uint32_t nc = (c_in - c0) < 32 ? (c_in - c0) : 32;
            cb_reserve_back(cb_phase_in, 32);
            for (uint32_t p = 0; p < 32; ++p) {
                const uint32_t dst = phase_ring_base + phase_wr * in_tile_bytes;
                phase_wr = phase_wr + 1 == nchw_in_ring ? 0 : phase_wr + 1;
                if (p < nc) {
                    noc_async_read(
                        x_acc.get_noc_addr(((u.n * c_in + c0 + p) * in_ht + u.th) * in_wt + u.tw) + u.hf * half_tile,
                        dst,
                        slice);
                } else {
                    zero_async(dst, slice);
                }
            }
            take_issue(counter);  // the next unit's take overlaps this unit's reads
            noc_async_read_barrier();
            cb_push_back(cb_phase_in, 32);
            push_token(cb_phase_tok_c, k);
            push_token(cb_phase_tok_w, k);
            k = take_result();
        }
        push_token(cb_phase_tok_c, conv2d_nhwc::NCHW_UNIT_END);
        push_token(cb_phase_tok_w, conv2d_nhwc::NCHW_UNIT_END);
    }
    stage_bias();  // after phase A (see stage_bias); before any load_weight_block / place_bias_tile
    if constexpr (nchw && phase_alias) {
        // l1_alias fence: phase CBs live in cb_weight_tiles' bytes. No weight-CB write (own DRAM reads, multicast ack /
        // receive, the resident broadcast) before every core's phase A has drained: the writer passed the A -> B grid
        // barrier (every core's writer wrote its last phase-A tile, so every core's compute packed it and stopped
        // touching its phase CBs). The multicast injectors fence the same way, so no remote write lands early either.
        // (The bias staging above writes cb_fill_constants only, so it overlaps the barrier wait.)
        MaybeDeviceZoneScope("reader_alias_go");
        cb_wait_front(cb_phase_go, 1);
        cb_pop_front(cb_phase_go, 1);
    }

    // Sharded row gather: per-slice source / destination offset / size of the current shard run.
    [[maybe_unused]] uint64_t sl_src[is_sharded ? num_slices : 1];
    [[maybe_unused]] uint32_t sl_dst[is_sharded ? num_slices : 1];
    [[maybe_unused]] uint32_t sl_bytes[is_sharded ? num_slices : 1];

    // fill_on_reader (conv2d_nhwc_common.hpp c_fill_on_reader): this RISC reads every window fill's band tiles (the
    // writer's fill_tiles_of walk, plain path: in-image window rows, then input tile-columns; edge tile-columns by face
    // rows) and is cb_input_tiles' sole producer. fill_batch blocks per reservation / barrier; the ring index wraps at
    // fill_tiles_ring like the writer's. A reservation waits only on compute's untilize of the previous fill.
    [[maybe_unused]] uint32_t fr_wr = 0;
    [[maybe_unused]] const uint32_t fr_base = conv2d_nhwc::c_fill_on_reader ? get_write_ptr(cb_input_tiles) : 0;
    auto reader_fill_tiles_of = [&](uint32_t local) {
        if constexpr (conv2d_nhwc::c_fill_on_reader) {
            constexpr uint32_t wfb = get_named_compile_time_arg_val("fill_batch");
            const uint32_t unit = conv2d_nhwc::unit_at(first_unit, local);
            if (local >= num_units || !conv2d_nhwc::unit_fills_window(unit, local)) {
                return;
            }
            MaybeDeviceZoneScope("reader_fill_reads");
            const uint32_t ct0 = ((unit / num_n_blocks) % num_bands) * band_cin / 32;
            const conv2d_nhwc::MBlock mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(unit));
            const conv2d_nhwc::FillExtent fx = conv2d_nhwc::fill_extent(mb);
            const conv2d_nhwc::FillTiles ft = conv2d_nhwc::fill_tiles(fx);
            uint32_t left = ft.count, cur = 0, batch = 0;
            for (uint32_t r = 0; r < fx.need_rows && left > 0; ++r) {
                const int32_t ih = conv2d_nhwc::win_row_ih(fx, r);
                const bool row_in = pad_mode == conv2d_nhwc::PAD_ZEROS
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
                        cb_reserve_back(cb_input_tiles, batch * in_ct_block);
                    }
                    const uint32_t dst = fr_base + fr_wr * tiles_block_bytes;
                    fr_wr = fr_wr + 1 == fill_tiles_ring ? 0 : fr_wr + 1;
                    uint32_t rlo = 0, rhi = 31;
                    if constexpr (pad_mode == conv2d_nhwc::PAD_ZEROS) {
                        const int32_t t0 = static_cast<int32_t>(wt * 32);
                        const int32_t lo_s = fx.iw_base + static_cast<int32_t>(fx.c_a) - t0;
                        const int32_t hi_s = fx.iw_base + static_cast<int32_t>(fx.c_b) - 1 - t0;
                        rlo = lo_s < 0 ? 0 : static_cast<uint32_t>(lo_s);
                        rhi = hi_s > 31 ? 31 : static_cast<uint32_t>(hi_s);
                    }
                    constexpr uint32_t face_b = in_tile_bytes / 4, row_b = face_b / 16;
                    for (uint32_t i = 0; i < in_ct_block; ++i) {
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
                    --left;
                    if (++cur == batch) {
                        noc_async_read_barrier();
                        for (uint32_t i = 0; i < cur; ++i) {
                            cb_push_back(cb_input_tiles, in_ct_block);
                        }
                        cur = 0;
                    }
                }
            }
        }
    };

    if constexpr (weight_bcast) {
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

    // (After the weight broadcast: its multicast waits on every receiver's ack, so a receiver's split reads before
    // its receive() would hold every core's weights until the slowest core's half had landed.)
    // First-fill split (conv2d_nhwc_common.hpp c_fill_split): this RISC is idle until compute untilizes the
    // first fill, so it reads that fill's second half on its own NoC (same walk as the writer's fill_tiles_of)
    // and pushes one cb_split_token page per writer-sized batch. Measured on conv2d-008: first fill max
    // 29.6 -> 13.8 us, 154 -> 141 us (perf_experiments/fill_reads).
    // Split every fill (c_split_every, reader-idle plans): the same for each later fill, issued once this unit's pushes
    // are done (compute has then untilized the current fill, so the next one's ring slots are free); split_start tracks
    // the writer's ring index (tiles_wr) over the fills.
    [[maybe_unused]] uint32_t split_start = 0;
    [[maybe_unused]] const uint32_t split_tiles_base =
        conv2d_nhwc::c_fill_split && in_tiled && is_window ? get_write_ptr(cb_input_tiles) : 0;
    auto reader_split_half = [&](uint32_t local) {
    if constexpr (conv2d_nhwc::c_fill_split && in_tiled && is_window) {
        if (local < num_units && conv2d_nhwc::unit_fills_window(conv2d_nhwc::unit_at(first_unit, local), local)) {
            MaybeDeviceZoneScope("reader_split_reads");
            constexpr uint32_t wfb = get_named_compile_time_arg_val("fill_batch");
            constexpr uint32_t cb_tok = get_named_compile_time_arg_val("cb_split_token");
            const uint32_t unit = conv2d_nhwc::unit_at(first_unit, local);
            const uint32_t ct0 = ((unit / num_n_blocks) % num_bands) * band_cin / 32;
            const conv2d_nhwc::MBlock mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(unit));
            const conv2d_nhwc::FillExtent fx = conv2d_nhwc::fill_extent(mb);
            const conv2d_nhwc::FillTiles ft = conv2d_nhwc::fill_tiles(fx);
            const uint32_t start = split_start;
            split_start = (split_start + ft.count) % fill_tiles_ring;
            if (ft.count <= fill_tiles_ring) {
                const uint32_t half = conv2d_nhwc::split_half(ft.count, wfb);
                const uint32_t tiles_base = split_tiles_base;
                const bool whole_block =
                    ct0 + in_ct_block <= in_ct && (!is_sharded || ct0 / shard_ch == (ct0 + in_ct_block - 1) / shard_ch);
                uint32_t idx = 0, cur = 0;
                for (uint32_t r = 0; r < fx.need_rows; ++r) {
                    const int32_t ih = conv2d_nhwc::win_row_ih(fx, r);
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
                        const uint32_t slot = start + idx < fill_tiles_ring ? start + idx
                                                                         : start + idx - fill_tiles_ring;
                        const uint32_t dst = tiles_base + slot * tiles_block_bytes;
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
                            // Edge tile-columns: only the face rows of the pixels the window covers (the writer's
                            // fill_tiles_of, edge_rows); the other rows untilize into the window rows' spill slots.
                            uint32_t rlo = 0, rhi = 31;
                            if constexpr (!is_sharded && pad_mode == conv2d_nhwc::PAD_ZEROS && (nchw || uiw)) {
                                const int32_t t0 = static_cast<int32_t>(wt * 32);
                                const int32_t lo_s = fx.iw_base + static_cast<int32_t>(fx.c_a) - t0;
                                const int32_t hi_s = fx.iw_base + static_cast<int32_t>(fx.c_b) - 1 - t0;
                                rlo = lo_s < 0 ? 0 : static_cast<uint32_t>(lo_s);
                                rhi = hi_s > 31 ? 31 : static_cast<uint32_t>(hi_s);
                            }
                            constexpr uint32_t face_b = in_tile_bytes / 4, row_b = face_b / 16;
                            for (uint32_t i = 0; i < in_ct_block; ++i) {
                                const uint32_t ct = (ct0 + i) < in_ct ? (ct0 + i) : (in_ct - 1);
                                const uint64_t src = src_of(ct);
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
    };
    reader_split_half(0);

    uint32_t cached_m_block = 0xFFFFFFFFu, cached_band = 0xFFFFFFFFu;
    [[maybe_unused]] uint32_t prefetched_step = 0xFFFFFFFFu;  // weight step whose DRAM read was prefetched

    reader_fill_tiles_of(0);  // fill_on_reader: the first fill (no-op otherwise)

    in_unit_loop = true;
    for (uint32_t u = 0; u < num_units; ++u) {
        MaybeDeviceZoneScope("reader_unit");
        const uint32_t unit = conv2d_nhwc::unit_at(first_unit, u);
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
        [[maybe_unused]] const int32_t ih_base = static_cast<int32_t>(mb.h0 * s_h) - pad_t;
        const int32_t iw_base = static_cast<int32_t>(mb.w0 * s_w) - pad_l;
        const uint32_t img_page0 = mb.n * img_h * img_w;

        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
            const bool is_bias_block = has_bias && kb >= num_main_k_blocks;
            const conv2d_nhwc::KBlockPos pos = conv2d_nhwc::kblock_pos(is_bias_block ? 0 : kb);
            const uint32_t tap_group = pos.tap_group;
            const uint32_t chunk = pos.chunk;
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
                    !(weight_resident && w_step >= weight_depth) && !weight_wl) {
#ifndef ABL_NO_W_DRAM
                    load_weight_block(w_acc, b_acc, kb, n_block, band, w_base);
#endif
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
                // Chunk-major (Refinement 7): every chunk's first K-block refills the window (the chunk's channels).
                const bool fill_now = conv2d_nhwc::c_chunk_major
                                          ? conv2d_nhwc::kblock_opens_fill(kb)
                                          : (kb == 0 && (m_block != cached_m_block || band != cached_band));
                if (fill_now) {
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
                        const int32_t ih = conv2d_nhwc::win_row_ih(fx, r);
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
                                    const int32_t ih = conv2d_nhwc::win_row_ih(fx, r);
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
            // Early ack (Perf 1, tournament 3): a receiver acks + waits for the step right after issuing its A
            // reads (before their barrier), so the injector's pre-handshake is not held by every receiver's
            // A-read latency (017 15.6 -> 14.5 us).
            if constexpr (weight_mcast) {
                if (!w_mcast.should_send(w_round0 + w_step)) {
                    ConvKBlockZone("reader_w_recv_early");
                    w_receiver->receive(w_round0 + w_step);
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
        // fill_on_reader: the next unit's fill, after every push compute needs for this unit (compute untilizes it
        // after this unit's last tilize, so a ring smaller than the fill only paces these reads; no-op otherwise).
        reader_fill_tiles_of(u + 1);
        if constexpr (conv2d_nhwc::c_split_every) {
            reader_split_half(u + 1);
        }
    }

    in_unit_loop = false;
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
                    load_weight_block(w_acc, b_acc, kb, conv2d_nhwc::unit_at(first_unit, u) % num_n_blocks, 0, w_base);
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
    // ---- NCHW entry, phase C: once every core's output scratch is written (grid barrier), its tiles for compute ----
    if constexpr (nchw) {
        MaybeDeviceZoneScope("reader_nchw_out");
        const uint64_t master_sem = get_noc_addr(
            get_common_arg_val<uint32_t>(aten_conv2d::common_arg::MASTER_X),
            get_common_arg_val<uint32_t>(aten_conv2d::common_arg::MASTER_Y),
            get_semaphore(get_named_compile_time_arg_val("nchw_sem")));
        const uint32_t poll = phase_scratch + get_named_compile_time_arg_val("nchw_scratch_bytes");
        volatile tt_l1_ptr uint32_t* poll_word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(poll);
        do {
            noc_async_read(master_sem, poll, 4);
            noc_async_read_barrier();
        } while (*poll_word < 2 * nchw_cores);
        // ys sits ys_offset bytes into the scratch tensor (the host's ADDR_OUT is the scratch base).
        const auto ys_acc = TensorAccessor(
            ys_args,
            get_common_arg_val<uint32_t>(aten_conv2d::common_arg::ADDR_OUT) +
                get_named_compile_time_arg_val("ys_offset"),
            in_tile_bytes);
        // Per unit (taken from the phase-C counter): its 16 * k output rows' scratch tiles (pixel x channel; rows past
        // H_out a zero tile, pixels past W_out zeroed after the read lands), one push, then its token to compute and
        // the writer. A unit wholly past H_out goes to the writer only (it writes zeros). Compute transposes +
        // untilizes the tiles and tilizes the output channels' tiles (no RISC gather).
        constexpr uint32_t unit_rows = 16 * nchw_k_out;
        const uint64_t counter = get_noc_addr(
            get_common_arg_val<uint32_t>(aten_conv2d::common_arg::MASTER_X),
            get_common_arg_val<uint32_t>(aten_conv2d::common_arg::MASTER_Y),
            get_semaphore(get_named_compile_time_arg_val("nchw_take_c_sem")));
        const uint32_t units = conv2d_nhwc::nchw_units(img_n, out_ht, out_wt, out_ct, nchw_k_out);
#if !defined(CONV_TAKE_DYNAMIC)
        static_next = nchw_core;
#endif
        take_issue(counter);
        uint32_t k = take_result();
        while (k < units) {
            const conv2d_nhwc::NchwUnit u = conv2d_nhwc::nchw_unit(k, out_ht, out_wt, out_ct, nchw_k_out);
            const uint32_t nr = conv2d_nhwc::nchw_unit_rows(u, out_h, nchw_k_out);
            if (nr == 0) {
                push_token(cb_phase_tok_w, k);
                take_issue(counter);
                k = take_result();
                continue;
            }
            const uint32_t vw = (out_w - u.tw * 32) < 32 ? (out_w - u.tw * 32) : 32;
            cb_reserve_back(cb_phase_in, unit_rows);
            const uint32_t wr0 = phase_wr;
            for (uint32_t hr = 0; hr < unit_rows; ++hr) {
                const uint32_t dst = phase_ring_base + phase_wr * in_tile_bytes;
                phase_wr = phase_wr + 1 == nchw_in_ring ? 0 : phase_wr + 1;
                if (hr < nr) {
                    const uint32_t ho = u.th * 32 + u.hf * 16 * nchw_k_out + hr;
                    noc_async_read(
                        ys_acc.get_noc_addr(((u.n * out_h + ho) * out_wt + u.tw) * out_ct + u.tc), dst, in_tile_bytes);
                } else {
                    zero_async(dst, in_tile_bytes);
                }
            }
            take_issue(counter);  // the next unit's take overlaps this unit's reads
            noc_async_read_barrier();
            if (vw < 32) {
                // Tile rows are pixels: zero rows [vw, 32) (faces 0 / 1 rows vw..15 and faces 2 + 3, or faces 2 / 3
                // rows vw - 16..15) so the output's tile padding columns are zeros.
                uint32_t q = wr0;
                for (uint32_t hr = 0; hr < nr; ++hr) {
                    const uint32_t t = phase_ring_base + q * in_tile_bytes;
                    q = q + 1 == nchw_in_ring ? 0 : q + 1;
                    if (vw < 16) {
                        zero_async(t + vw * face_row_bytes, (16 - vw) * face_row_bytes);
                        zero_async(t + face_bytes + vw * face_row_bytes, (16 - vw) * face_row_bytes);
                        zero_async(t + 2 * face_bytes, 2 * face_bytes);
                    } else {
                        zero_async(t + 2 * face_bytes + (vw - 16) * face_row_bytes, (32 - vw) * face_row_bytes);
                        zero_async(t + 3 * face_bytes + (vw - 16) * face_row_bytes, (32 - vw) * face_row_bytes);
                    }
                }
                noc_async_read_barrier();
            }
            cb_push_back(cb_phase_in, unit_rows);
            push_token(cb_phase_tok_c, k);
            push_token(cb_phase_tok_w, k);
            k = take_result();
        }
        push_token(cb_phase_tok_c, conv2d_nhwc::NCHW_UNIT_END);
        push_token(cb_phase_tok_w, conv2d_nhwc::NCHW_UNIT_END);
    }
}
