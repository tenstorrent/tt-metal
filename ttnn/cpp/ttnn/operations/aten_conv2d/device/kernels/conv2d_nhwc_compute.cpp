// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d_nhwc — compute kernel.
//
// Per unit (m_block, band, n_block):
//   for each K-block:  tilize_im2col_block  (tilize helper, run as matmul_block's PreKBlockFn)
//                      accumulate_matmul_block (matmul_block, LastBlockTarget::Interm, SubblockMajor,
//                                               InitMode::ShortAfterPreKBlock, KBlockInnerDimFn for
//                                               ragged tap groups / chunks / the bias block)
//   finish_output_block: reblock_and_untilize(cb_matmul_partials -> cb_output_rows)
//
// RM output: cb_matmul_partials is passed as both the matmul's out_buf and interm_buf (share-buffer
// layout, capacity one output block), then reblock_and_untilize -> cb_output_rows.
// TILE output: LastBlockTarget::Out + TileRowMajor straight into cb_output_rows (tile pages, output
// format), cb_matmul_partials stays the spill/reload interm; no untilize.
// TILE input (R12): on a unit that refills the R1 window, the K-block-0 pre-hook first untilizes
// the fill's input tile-blocks (cb_input_tiles -> cb_input_rows, window format) for the reader to
// place into the window; the block count comes from conv2d_nhwc_common.hpp (shared with the reader).
// Packer L1 accumulation (lamp L1, PACKER_L1_ACC): K-blocks accumulate in place in
// cb_matmul_partials (fp32 under fp32 DEST) instead of spill + reload; the helper arms the packer's
// L1 acc only at its own packs and never disarms it, so the pre-K-block hook and the unit tail
// disarm it before any non-matmul pack (tilize / untilize / reblock_and_untilize).
// ReLU: packer ReLU on the final pack only — the K-block spills, the input untilize and the im2col
// tilize must not be clamped, so it is not LastBlockTarget::OutWithRelu (which arms the packer ReLU
// before the last K-block's pre-hook tilize and never disarms it). TILE out: armed from the
// last-block post-compute hook (just before each output pack), disarmed after the unit. RM out:
// armed around reblock_and_untilize. All CB lifecycles are owned by the helpers.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reblock_untilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/aten_conv2d/device/kernels/aten_conv2d_args.hpp"
#include "ttnn/cpp/ttnn/operations/aten_conv2d/device/kernels/conv2d_nhwc_common.hpp"
#include "ttnn/cpp/ttnn/operations/aten_conv2d/device/kernels/conv2d_nhwc_sfpu_matmul.h"
#include "ttnn/cpp/ttnn/operations/aten_conv2d/device/kernels/l1_alias.hpp"

namespace {

constexpr uint32_t cb_im2col_rows = get_named_compile_time_arg_val("cb_im2col_rows");
constexpr uint32_t cb_im2col_tiles = get_named_compile_time_arg_val("cb_im2col_tiles");
constexpr uint32_t cb_weight_tiles = get_named_compile_time_arg_val("cb_weight_tiles");
constexpr uint32_t cb_matmul_partials = get_named_compile_time_arg_val("cb_matmul_partials");
constexpr uint32_t cb_output_rows = get_named_compile_time_arg_val("cb_output_rows");

constexpr uint32_t block_m_tiles = get_named_compile_time_arg_val("block_m_tiles");
constexpr uint32_t block_n_tiles = get_named_compile_time_arg_val("block_n_tiles");
constexpr uint32_t block_k_tiles = get_named_compile_time_arg_val("block_k_tiles");
constexpr uint32_t k_block_taps = get_named_compile_time_arg_val("k_block_taps");
constexpr uint32_t k_block_chunk_tiles = get_named_compile_time_arg_val("k_block_chunk_tiles");
constexpr uint32_t num_taps = get_named_compile_time_arg_val("num_taps");
constexpr uint32_t tap_tiles = get_named_compile_time_arg_val("tap_tiles");
constexpr uint32_t chunks_per_tap = get_named_compile_time_arg_val("chunks_per_tap");
constexpr uint32_t num_tap_groups = get_named_compile_time_arg_val("num_tap_groups");
constexpr uint32_t num_k_blocks = get_named_compile_time_arg_val("num_k_blocks");
constexpr uint32_t out_subblock_h = get_named_compile_time_arg_val("out_subblock_h");
constexpr uint32_t out_subblock_w = get_named_compile_time_arg_val("out_subblock_w");
constexpr bool packer_l1_acc = get_named_compile_time_arg_val("packer_l1_acc") != 0;
constexpr bool in_tiled = get_named_compile_time_arg_val("in_tiled") != 0;
constexpr bool out_tiled = get_named_compile_time_arg_val("out_tiled") != 0;
constexpr bool fuse_relu = get_named_compile_time_arg_val("fuse_relu") != 0;
constexpr uint32_t cb_input_tiles = get_named_compile_time_arg_val("cb_input_tiles");
constexpr uint32_t cb_input_rows = get_named_compile_time_arg_val("cb_input_rows");
constexpr uint32_t in_ct_block = get_named_compile_time_arg_val("in_ct_block");
// Tile-direct (host regime "tiles"): the reader delivers the A tiles themselves; no untilize / tilize.
constexpr bool tile_direct = get_named_compile_time_arg_val("tile_direct") != 0;

constexpr uint32_t in0_num_subblocks = block_m_tiles / out_subblock_h;
constexpr uint32_t in1_num_subblocks = block_n_tiles / out_subblock_w;
constexpr uint32_t num_main_k_blocks = num_tap_groups * chunks_per_tap;

// ---- tilize_from_window (Perf 1; measured conv2d-009 134.2 -> 128.1 us, conv2d-013 43.7 -> 28.0 us) ----
// Each A panel (one M-tile = 32 consecutive output pixels of one output row, x one tap) is a run of 32
// window slots at slot stride: exactly the RM block the tilize unpacker reads (row stride = the
// panel width). So compute tilizes it in place from the window instead of from a reader-gathered copy
// in cb_im2col_rows. Raw LLK bypass of compute_kernel_lib::tilize: the helper only tilizes from the
// FRONT of its input CB (wait / pop per block, the unpack address is the CB read pointer); here the
// source is an arbitrary offset inside a resident CB page (the window) that must not be popped per
// panel. The block itself is the helper's own tilize_block / fast_tilize_block body; only the unpack
// source address is moved (the window CB's read pointer, UNPACK thread only, restored afterwards).
constexpr bool tfw = get_named_compile_time_arg_val("tilize_from_window") != 0;
constexpr uint32_t cb_window_cache = get_named_compile_time_arg_val("cb_window_cache");
constexpr uint32_t cb_fill_constants = get_named_compile_time_arg_val("cb_fill_constants");
constexpr uint32_t tfw_e_act = get_named_compile_time_arg_val("e_act");
// One window slot (a whole tap slot, or one channel chunk on a chunk-major plan: conv2d_nhwc_common.hpp c_win_slot).
constexpr uint32_t tfw_slot16 = conv2d_nhwc::c_win_slot * tfw_e_act / 16;
// Unpack row stride of a window panel, in tiles: consecutive matmul rows are s_w slots apart.
constexpr uint32_t tfw_stride_tiles = conv2d_nhwc::c_s_w * conv2d_nhwc::c_win_slot / 32;
// Window row pitch / row origin in slots (HEAD: cache_cols / 0; untilize_into_window: cache_cols + 31 / 31).
constexpr uint32_t tfw_win_pitch = get_named_compile_time_arg_val("win_pitch");
constexpr uint32_t tfw_win_origin = get_named_compile_time_arg_val("win_origin");
constexpr uint32_t tfw_row_pitch = get_named_compile_time_arg_val("row_pitch");
constexpr bool tfw_has_bias = get_named_compile_time_arg_val("has_bias") != 0;
constexpr uint32_t tfw_k_block_pages = block_m_tiles * block_k_tiles;
static_assert(!tfw || get_named_compile_time_arg_val("tap_stride") % 32 == 0, "tfw: tile-multiple window slots");

struct TfwUnit {
    bool wait_window = false;     // this unit starts a new window (reader pushed it)
    bool release_window = false;  // the next unit refills (or there is none): pop after the last K-block
    uint32_t valid_h = 0, valid_w = 0, pitch = 0;
};

ALWI void tilize_from_window_block(uint32_t block, const TfwUnit& wu) {
    // Same tilize flavour the helper would pick for this CB pair. BH fast tilize needs >= 2-tile
    // blocks (a 1-wide block falls back to the plain tilize, as in the helper).
    constexpr bool use_fast =
        compute_kernel_lib::can_use_fast_tilize<k_block_chunk_tiles, cb_window_cache, cb_im2col_tiles>() &&
        k_block_chunk_tiles >= 2;
    const bool is_bias = tfw_has_bias && block >= num_main_k_blocks;
    // Bias block: the ones panel in cb_fill_constants is a dense panel (row stride = chunk width).
    const uint32_t stride_tiles = is_bias ? k_block_chunk_tiles : tfw_stride_tiles;
    reconfig_data_format_srca(cb_window_cache);
    pack_reconfig_data_format(cb_im2col_tiles);
    if constexpr (use_fast) {
        fast_tilize_init(cb_window_cache, stride_tiles, cb_im2col_tiles);
    } else {
        tilize_init(cb_window_cache, stride_tiles, cb_im2col_tiles);
    }
    cb_reserve_back(cb_im2col_tiles, tfw_k_block_pages);
    [[maybe_unused]] uint32_t win16 = 0, ones16 = 0;
    UNPACK((win16 = get_local_cb_interface(cb_window_cache).fifo_rd_ptr));
    UNPACK((ones16 = get_local_cb_interface(cb_fill_constants).fifo_rd_ptr + tfw_slot16));
    const conv2d_nhwc::KBlockPos pos = conv2d_nhwc::kblock_pos(is_bias ? 0 : block);
    const uint32_t tap_group = pos.tap_group;
    // The chunk's offset inside a whole-tap-slot window (a chunk-major window holds just the chunk).
    const uint32_t chunk16 = conv2d_nhwc::c_chunk_major ? 0 : pos.chunk * k_block_chunk_tiles * 32 * tfw_e_act / 16;
    const uint32_t taps_left = num_taps - tap_group * k_block_taps;
    const uint32_t real_taps = is_bias ? 1 : (taps_left < k_block_taps ? taps_left : k_block_taps);
    for (uint32_t mt = 0; mt < block_m_tiles; ++mt) {
        const uint32_t q0 = mt * 32;
        const uint32_t r = q0 / wu.pitch;
        const uint32_t c0 = q0 - r * wu.pitch;
        if (r >= wu.valid_h || c0 >= wu.valid_w) {
            continue;  // padding tile-row: its output tile-row is never stored
        }
        for (uint32_t lt = 0; lt < real_taps; ++lt) {
            [[maybe_unused]] uint32_t src16 = ones16;
            if (!is_bias) {
                const uint32_t t = tap_group * k_block_taps + lt;
                const uint32_t i = t / conv2d_nhwc::c_k_w;
                const uint32_t j = t - i * conv2d_nhwc::c_k_w;
                const uint32_t slot = (r * conv2d_nhwc::c_s_h + i * conv2d_nhwc::c_win_d_h) * tfw_win_pitch +
                                      tfw_win_origin + c0 * conv2d_nhwc::c_s_w + j * conv2d_nhwc::c_d_w;
                src16 = win16 + slot * tfw_slot16 + chunk16;
            }
            UNPACK((get_local_cb_interface(cb_window_cache).fifo_rd_ptr = src16));
            const uint32_t out_idx = (mt * k_block_taps + lt) * k_block_chunk_tiles;
#ifndef ABL_NO_TILIZE
            if constexpr (use_fast) {
                fast_tilize_block(cb_window_cache, k_block_chunk_tiles, cb_im2col_tiles, 0, out_idx);
            } else {
                tilize_block(cb_window_cache, k_block_chunk_tiles, cb_im2col_tiles, 0, out_idx);
            }
#endif
        }
    }
    UNPACK((get_local_cb_interface(cb_window_cache).fifo_rd_ptr = win16));
    cb_push_back(cb_im2col_tiles, tfw_k_block_pages);
    if constexpr (use_fast) {
        fast_tilize_uninit(cb_window_cache, cb_im2col_tiles, stride_tiles);
    } else {
        tilize_uninit(cb_window_cache, cb_im2col_tiles);
    }
}

// ---- untilize_into_window ----
// TILE input: each fill input tile-block (one input tile-row = 32 image columns x the band's in_ct_block
// channel tiles) untilizes into 32 consecutive window slots (untilized row == one slot), so the packer
// writes it straight into the window page at window column 32*wt - iw_base of its row: no cb_input_rows
// round trip and no reader placement copies. The first / last tile-column of a row is partial; its
// out-of-window rows spill at most 31 slots left / right of the row, into the inter-row gap
// (row pitch = cache_cols + 31, row origin 31 slots into the page; host _uiw_applies).
// Raw-LLK bypass of compute_kernel_lib::untilize: the helper packs each block at its output CB's write
// pointer and reserves / pushes it per block (capability: no destination-address / in-place-into-another-
// CB's-page mode). The init / uninit are the helper's own (untilize_init / untilize_uninit); the block body
// is the helper's per-dispatch block call; only the PACK thread's cb_input_rows write pointer is moved to
// the window slot (restored after the fill), and cb_input_rows carries one token page per fill to the
// reader (pack -> reader: the reader then pushes the window, so compute's tilize sees every packed byte).
constexpr bool uiw = get_named_compile_time_arg_val("untilize_into_window") != 0;
constexpr uint32_t uiw_window_depth = get_named_compile_time_arg_val("tfw_window_depth");
static_assert(!uiw || (tfw && in_tiled && conv2d_nhwc::c_pad_mode != conv2d_nhwc::PAD_CIRCULAR), "uiw domain");
// Progressive first fill (host UIW_PROGRESSIVE, CT uiw_progressive): the core's first window fill is untilized in
// stages, stage s = the window rows tap row s first needs, each right before the first K-block that reads tap row s
// (taps are summed kh-major, so this reorders work, not the sum). Stage 0 goes through the reader token + window push
// as a whole fill does; a later stage's packed rows are fenced for the unpacker by a compute-internal token
// (cb_window_stage: pack pushes after its packs, unpack waits). Only zeros padding with W % 32 == 0: the reader's
// post-token window fix-ups (W padding, mapped columns) cover stage 0 rows only.
constexpr bool uiw_progressive = get_named_compile_time_arg_val("uiw_progressive") != 0;
constexpr uint32_t cb_window_stage = get_named_compile_time_arg_val("cb_window_stage");
static_assert(
    !uiw_progressive || (uiw && conv2d_nhwc::c_pad_mode == conv2d_nhwc::PAD_ZEROS && conv2d_nhwc::c_img_w % 32 == 0),
    "progressive fill domain");

// Window rows [0, stage_rows(mb, s)) hold every pixel tap row s reads for the block's output rows.
ALWI uint32_t stage_rows(const conv2d_nhwc::MBlock& mb, uint32_t s) {
    return (mb.valid_h - 1) * conv2d_nhwc::c_s_h + s * conv2d_nhwc::c_win_d_h + 1;
}

// Tap row of the last tap a main K-block reads (the stage it needs).
ALWI uint32_t block_stage(uint32_t block) {
    const uint32_t first = conv2d_nhwc::kblock_pos(block).tap_group * k_block_taps;
    const uint32_t end = first + k_block_taps < num_taps ? first + k_block_taps : num_taps;
    return (end - 1) / conv2d_nhwc::c_k_w;
}

// Untilize the fill's in-image window rows [r_lo, r_hi) of `unit` into window page `page`, then push one token page
// to token_cb (the push stalls on the packer: every packed byte has landed).
ALWI void untilize_into_window(
    uint32_t unit, uint32_t page, uint32_t r_lo = 0, uint32_t r_hi = 0xFFFFFFFFu, uint32_t token_cb = cb_input_rows) {
    using dispatch = compute_kernel_lib::UntilizeDispatchConfig<in_ct_block, cb_input_tiles, cb_input_rows>;
    const auto mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(unit));
    const auto fx = conv2d_nhwc::fill_extent(mb);
    const auto ft = conv2d_nhwc::fill_tiles(fx);
    const uint32_t row_end = r_hi < fx.need_rows ? r_hi : fx.need_rows;
    if (ft.count > 0 && r_lo < row_end) {
        reconfig_data_format_srca(cb_input_tiles);
        pack_reconfig_data_format(cb_input_rows);
        compute_kernel_lib::untilize_init<in_ct_block, cb_input_tiles, cb_input_rows>();
        [[maybe_unused]] uint32_t saved16 = 0, page16 = 0;
        PACK((saved16 = get_local_cb_interface(cb_input_rows).fifo_wr_ptr));
        PACK(
            (page16 = get_local_cb_interface(cb_window_cache).fifo_limit -
                      get_local_cb_interface(cb_window_cache).fifo_size +
                      page * get_local_cb_interface(cb_window_cache).fifo_page_size));
        for (uint32_t r = r_lo; r < row_end; ++r) {
            const int32_t ih = conv2d_nhwc::win_row_ih(fx, r);
            // zeros: out-of-image rows are zero slots (the reader writes them). reflect / replicate:
            // every window row gets its mapped image row's tiles (the writer reads them in this order).
            if (conv2d_nhwc::c_pad_mode == conv2d_nhwc::PAD_ZEROS &&
                !(ih >= 0 && ih < static_cast<int32_t>(conv2d_nhwc::c_img_h) && fx.c_a < fx.c_b)) {
                continue;
            }
            for (uint32_t wt = ft.wt_lo; wt <= ft.wt_hi; ++wt) {
                [[maybe_unused]] const uint32_t slot = static_cast<uint32_t>(
                    static_cast<int32_t>(r * tfw_win_pitch + tfw_win_origin + wt * 32) - fx.iw_base);
                PACK((get_local_cb_interface(cb_input_rows).fifo_wr_ptr = page16 + slot * tfw_slot16));
                if constexpr (dispatch::use_fast) {
                    cb_wait_front(cb_input_tiles, in_ct_block);
                    fast_untilize_block<in_ct_block>(cb_input_tiles, cb_input_rows);
                    cb_pop_front(cb_input_tiles, in_ct_block);
                } else if constexpr (dispatch::use_block_based_pack_path) {
                    for (uint32_t b = 0; b < dispatch::num_sub_blocks; ++b) {
                        cb_wait_front(cb_input_tiles, dispatch::sub_block_width);
                        pack_untilize_block<dispatch::sub_block_width, in_ct_block>(
                            cb_input_tiles, 1, cb_input_rows, b);
                        cb_pop_front(cb_input_tiles, dispatch::sub_block_width);
                    }
                } else {
                    cb_wait_front(cb_input_tiles, in_ct_block);
                    pack_untilize_block<in_ct_block, in_ct_block>(cb_input_tiles, 1, cb_input_rows, 0);
                    cb_pop_front(cb_input_tiles, in_ct_block);
                }
            }
        }
        PACK((get_local_cb_interface(cb_input_rows).fifo_wr_ptr = saved16));
        compute_kernel_lib::untilize_uninit<in_ct_block, cb_input_tiles, cb_input_rows>();
    }
    // Token: every packed byte of this fill has landed (push stalls on the packer).
    cb_reserve_back(token_cb, 1);
    cb_push_back(token_cb, 1);
}

// tilize_im2col_block: block_m_tiles * k_block_taps panels of k_block_chunk_tiles tiles each, in
// (tile-row, tap) order, so the tilized K-block is tile-row-major with row stride block_k_tiles.
// With TILE input, K-block 0 of a window-refilling unit first runs untilize_window_tiles.
// Lookahead: the fill of the NEXT unit is untilized before this unit's last K-block (the reader issues
// that fill right after pushing this unit's last gather, so its placement and the next unit's first
// gather then overlap this unit's last matmul instead of following it).
struct TilizeIm2colBlock {
    uint32_t window_tile_blocks = 0;  // this unit's own fill (first unit of the core only)
    uint32_t next_tile_blocks = 0;    // the next unit's fill, untilized before the last K-block
    TfwUnit tfw_unit{};
    // untilize_into_window: global unit index of this unit's own fill / the next unit's fill (NONE: no
    // fill) and the window page it lands in.
    static constexpr uint32_t NONE = 0xFFFFFFFFu;
    uint32_t uiw_cur_unit = NONE, uiw_cur_page = 0, uiw_next_unit = NONE, uiw_next_page = 0;
    // Chunk-major (Refinement 7): this unit (global index) and the window page of its chunk 0; chunk c's fill lands in
    // page (uiw_page0 + c) % depth (one page per fill, in fill order: the reader's reservations agree).
    uint32_t uiw_unit = NONE, uiw_page0 = 0;
    // uiw_progressive: the stages of uiw_cur_unit's fill untilized so far (k_h = all; the hook is const).
    mutable uint32_t stages_done = conv2d_nhwc::c_k_h;
    ALWI void operator()(uint32_t block, uint32_t /*num_blocks*/, bool /*is_last*/) const {
        before(block);
        if constexpr (tfw) {
            {
                ConvKBlockZone("compute_tilize");  // tilize payload (from the resident window)
                tilize_from_window_block(block, tfw_unit);
            }
            after(block);
        } else if constexpr (!tile_direct) {
            ConvKBlockZone("compute_tilize");  // incl. the wait on the reader's gathered K-block
            compute_kernel_lib::tilize<k_block_chunk_tiles, cb_im2col_rows, cb_im2col_tiles>(
                block_m_tiles * k_block_taps);
        }
    }
    // Everything before the K-block reads its A operand: the fill untilizes, the window wait, the progressive stages.
    // (Split from the tilize so the float32 SFPU path, which reads A from the window during the K-block itself, can
    // run after() once it has finished reading: fp32_sfpu_unit.)
    ALWI void before(uint32_t block) const {
        if constexpr (packer_l1_acc) {
            // The helper leaves the packer's L1 accumulation armed after a K-block's spill (it
            // only re-sets it at its own packs), so the tilize / untilize packs below would add
            // onto stale CB contents. Disarm it; the helper re-arms it for the next spill.
            pack_reconfig_l1_acc(0);
        }
        if constexpr (uiw) {
            if (block == 0 && uiw_cur_unit != NONE) {
                MaybeDeviceZoneScope("compute_untilize_fill");
                if constexpr (uiw_progressive) {
                    const auto mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(uiw_cur_unit));
                    untilize_into_window(uiw_cur_unit, uiw_cur_page, 0, stage_rows(mb, 0));
                    stages_done = 1;
                } else {
                    untilize_into_window(uiw_cur_unit, uiw_cur_page);
                }
            }
        } else if constexpr (in_tiled && !tile_direct) {
            if (block == 0 && window_tile_blocks > 0) {
                MaybeDeviceZoneScope("compute_untilize_fill");  // incl. waits on the reader's tile reads
                compute_kernel_lib::untilize<in_ct_block, cb_input_tiles, cb_input_rows>(window_tile_blocks);
            }
            if (!tfw && block == num_k_blocks - 1 && next_tile_blocks > 0) {
                MaybeDeviceZoneScope("compute_untilize_fill");  // lookahead: next unit's fill
                compute_kernel_lib::untilize<in_ct_block, cb_input_tiles, cb_input_rows>(next_tile_blocks);
            }
        }
        if constexpr (tfw) {
            // Chunk-major: every chunk's first K-block waits on its own window (the reader pushes one per fill).
            const bool opens = conv2d_nhwc::c_chunk_major ? conv2d_nhwc::kblock_opens_fill(block)
                                                          : (block == 0 && tfw_unit.wait_window);
            if (opens) {
                MaybeDeviceZoneScope("compute_window_wait");  // starved: the reader has not pushed the window
                cb_wait_front(cb_window_cache, 1);
            }
            if constexpr (uiw_progressive) {
                if (stages_done < conv2d_nhwc::c_k_h && !(tfw_has_bias && block >= num_main_k_blocks)) {
                    const uint32_t need = block_stage(block) + 1;
                    if (stages_done < need) {
                        MaybeDeviceZoneScope("compute_untilize_stage");  // incl. waits on the writer's tile reads
                        const auto mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(uiw_cur_unit));
                        for (; stages_done < need; ++stages_done) {
                            untilize_into_window(
                                uiw_cur_unit,
                                uiw_cur_page,
                                stage_rows(mb, stages_done - 1),
                                stage_rows(mb, stages_done),
                                cb_window_stage);
                            cb_wait_front(cb_window_stage, 1);  // unpack: this stage's packed rows have landed
                            cb_pop_front(cb_window_stage, 1);
                        }
                    }
                }
            }
        }
    }
    // After the K-block's A reads (tfw only): release the window on the unit's last K-block, then untilize the next
    // unit's fill (lookahead) — into the next window page, or for the reader to place once this window is free.
    ALWI void after(uint32_t block) const {
        if constexpr (tfw) {
            if constexpr (conv2d_nhwc::c_chunk_major) {
                // Chunk-major: a chunk's last K-block (but the unit's last chunk, released below) releases its window
                // and untilizes the next chunk's fill (lookahead, into the next page or this one once released).
                if (conv2d_nhwc::kblock_closes_fill(block) && block + 1 < num_main_k_blocks) {
                    cb_pop_front(cb_window_cache, 1);
                    if constexpr (uiw) {
                        MaybeDeviceZoneScope("compute_untilize_fill");
                        const uint32_t c = block / conv2d_nhwc::c_num_tap_groups + 1;
                        untilize_into_window(uiw_unit, (uiw_page0 + c) % uiw_window_depth);
                    }
                }
            }
            if (block == num_k_blocks - 1 && tfw_unit.release_window) {
                cb_pop_front(cb_window_cache, 1);
            }
            if constexpr (uiw) {
                if (block == num_k_blocks - 1 && uiw_next_unit != NONE) {
                    MaybeDeviceZoneScope("compute_untilize_fill");  // lookahead, straight into the next page
                    untilize_into_window(uiw_next_unit, uiw_next_page);
                }
            } else if constexpr (in_tiled) {
                // Lookahead untilize of the next unit's fill AFTER this window is released: with a
                // single window the reader can only place that fill once the window is free.
                if (block == num_k_blocks - 1 && next_tile_blocks > 0) {
                    MaybeDeviceZoneScope("compute_untilize_fill");
                    compute_kernel_lib::untilize<in_ct_block, cb_input_tiles, cb_input_rows>(next_tile_blocks);
                }
            }
        }
    }
};

// Last-K-block hook (runs before each output-subblock pack; the PACK() bodies execute in order on
// the packer thread). TILE output only: arms the packer ReLU, and with a 16-bit DEST re-points the
// packer at the output format — the helper's last-block swap from the interm format to out_buf's
// is gated on fp32 DEST / L1 acc, and here out (e.g. bfloat8_b) may differ from the bf16 partials.
struct TileOutputPackPrep {
    ALWI void operator()(uint32_t /*out_subblock_num_tiles*/) const {
        if constexpr (!compute_kernel_lib::get_fp32_dest_acc_enabled()) {
            pack_reconfig_data_format(cb_output_rows);
        }
        if constexpr (fuse_relu) {
            pack_relu_config(ReluConfig::zero());
        }
    }
};

// Real FMA steps of K-block `block`: ragged last tap group / last chunk; 1 for the bias block.
struct ConvKBlockInnerDim {
    ALWI uint32_t operator()(uint32_t block, uint32_t /*block_k*/) const {
        if (block >= num_main_k_blocks) {
            return 1;  // bias K-block: ones column x bias tile-row
        }
        const conv2d_nhwc::KBlockPos pos = conv2d_nhwc::kblock_pos(block);
        const uint32_t tap_group = pos.tap_group;
        const uint32_t chunk = pos.chunk;
        const uint32_t taps_left = num_taps - tap_group * k_block_taps;
        const uint32_t real_taps = taps_left < k_block_taps ? taps_left : k_block_taps;
        const uint32_t chunk_left = tap_tiles - chunk * k_block_chunk_tiles;
        const uint32_t real_chunk = chunk_left < k_block_chunk_tiles ? chunk_left : k_block_chunk_tiles;
        return real_taps * real_chunk;
    }
};

// ---- rowstream (Perf tournament 2) ----------------------------------------------------------------
// Whole K accumulated in DEST per output subblock: each output tile is packed exactly once (no fp32
// partial spill / packer-L1-acc round trips: conv2d-008 spilled 9 K-blocks x 40 tiles per unit).
// Weights are resident (one whole-K slot, broadcast once at startup by the reader). Per unit, the
// UNIQUE window panels (window row rho, M-tile column wl, tap column j) are tilized once each, to A page
// ((rho * nwl + wl) * k_w + j) * tap_tiles; M-tile (r, wl)'s K tile (i, j, c) is then panel
// (r * s_h + i * d_h, wl, j) tile c, so vertically overlapping taps (s_h < k_h) share one tilize
// (conv2d-008: 168 tilized panels per unit instead of 360).
// Raw-LLK bypass of compute_kernel_lib::matmul_block (capability): the helper reads in0 at consecutive
// tile indices from the CB front (in0_index++ per K step, no per-step in0 index / offset hook), so it
// cannot express the gathered in0 indices into the resident panel set. The LLK call is the helper's own
// ckernel::matmul_block body with an explicit in0 tile index.
// Measured conv2d-008 (bit-identical outputs): HEAD (helper, 9 K-blocks) 153.5-154.2 us; per-M-tile
// dense A block (the helper-expressible shape) 136.0 us; deduplicated panel set (raw in0 index)
// 122.2-124.8 us.
constexpr uint32_t rowstream = get_named_compile_time_arg_val("rowstream");
constexpr uint32_t rs_a_pages = get_named_compile_time_arg_val("rs_a_pages");  // A pages per push
constexpr uint32_t rs_k_tiles = num_taps * tap_tiles;                          // whole K (no bias)
constexpr uint32_t rs_sbw = out_subblock_w;
constexpr uint32_t rs_nsb = block_n_tiles / rs_sbw;
static_assert(!rowstream || (tfw && k_block_chunk_tiles == tap_tiles && block_k_tiles == rs_k_tiles), "rs shape");
static_assert(!rowstream || out_subblock_h == 1, "rs: one M-tile per subblock");

template <uint32_t width>
struct RsTilize {
    static constexpr bool use_fast =
        compute_kernel_lib::can_use_fast_tilize<width, cb_window_cache, cb_im2col_tiles>() && width >= 2;
    ALWI static void init(uint32_t stride) {
        reconfig_data_format_srca(cb_window_cache);
        pack_reconfig_data_format(cb_im2col_tiles);
        if constexpr (use_fast) {
            fast_tilize_init(cb_window_cache, stride, cb_im2col_tiles);
        } else {
            tilize_init(cb_window_cache, stride, cb_im2col_tiles);
        }
    }
    ALWI static void block(uint32_t src16, uint32_t out_idx) {
        UNPACK((get_local_cb_interface(cb_window_cache).fifo_rd_ptr = src16));
        if constexpr (use_fast) {
            fast_tilize_block(cb_window_cache, width, cb_im2col_tiles, 0, out_idx);
        } else {
            tilize_block(cb_window_cache, width, cb_im2col_tiles, 0, out_idx);
        }
    }
    ALWI static void uninit(uint32_t stride) {
        if constexpr (use_fast) {
            fast_tilize_uninit(cb_window_cache, cb_im2col_tiles, stride);
        } else {
            tilize_uninit(cb_window_cache, cb_im2col_tiles);
        }
    }
};

ALWI uint32_t rs_win16() {
    uint32_t w = 0;
    UNPACK((w = get_local_cb_interface(cb_window_cache).fifo_rd_ptr));
    return w;
}

// Bias: the ones panel (dense, chunk wide) tilized to A page `out_idx` (tile 0 = ones column).
ALWI void rs_tilize_ones(uint32_t win16, uint32_t out_idx) {
    if constexpr (tfw_has_bias) {
        uint32_t ones16 = 0;
        UNPACK((ones16 = get_local_cb_interface(cb_fill_constants).fifo_rd_ptr + tfw_slot16));
        RsTilize<tap_tiles>::init(tap_tiles);
        RsTilize<tap_tiles>::block(ones16, out_idx);
        UNPACK((get_local_cb_interface(cb_window_cache).fifo_rd_ptr = win16));
        RsTilize<tap_tiles>::uninit(tap_tiles);
    }
}

ALWI bool rs_row_used(uint32_t rho, uint32_t valid_h) {
    for (uint32_t i = 0; i < conv2d_nhwc::c_k_h; ++i) {
        const uint32_t off = i * conv2d_nhwc::c_d_h;
        if (rho >= off && (rho - off) % conv2d_nhwc::c_s_h == 0 && (rho - off) / conv2d_nhwc::c_s_h < valid_h) {
            return true;
        }
    }
    return false;
}

// Tilize the unit's unique panel set to A pages ((rho * nwl + wl) * k_w + j) * tap_tiles (+ ones last).
ALWI void rs_tilize_panels(const TfwUnit& wu, uint32_t nwl) {
    cb_reserve_back(cb_im2col_tiles, rs_a_pages);
    const uint32_t win16 = rs_win16();
    const uint32_t rows = (wu.valid_h - 1) * conv2d_nhwc::c_s_h + (conv2d_nhwc::c_k_h - 1) * conv2d_nhwc::c_d_h + 1;
    RsTilize<tap_tiles>::init(tfw_stride_tiles);
    for (uint32_t rho = 0; rho < rows; ++rho) {
        if (!rs_row_used(rho, wu.valid_h)) {
            continue;
        }
        for (uint32_t wl = 0; wl < nwl; ++wl) {
            const uint32_t c0 = wl * 32;
            if (c0 >= wu.valid_w) {
                break;
            }
            for (uint32_t j = 0; j < conv2d_nhwc::c_k_w; ++j) {
                const uint32_t slot =
                    rho * tfw_win_pitch + tfw_win_origin + c0 * conv2d_nhwc::c_s_w + j * conv2d_nhwc::c_d_w;
                RsTilize<tap_tiles>::block(
                    win16 + slot * tfw_slot16, ((rho * nwl + wl) * conv2d_nhwc::c_k_w + j) * tap_tiles);
            }
        }
    }
    UNPACK((get_local_cb_interface(cb_window_cache).fifo_rd_ptr = win16));
    RsTilize<tap_tiles>::uninit(tfw_stride_tiles);
    rs_tilize_ones(win16, rs_a_pages - tap_tiles);
    cb_push_back(cb_im2col_tiles, rs_a_pages);
}

ALWI void rs_matmul_init() {
    reconfig_data_format(cb_weight_tiles, cb_im2col_tiles);  // matmul: in1 -> SrcA, in0 -> SrcB
    ckernel::matmul_block_init(cb_im2col_tiles, cb_weight_tiles, false, rs_sbw, 1, block_k_tiles);
}

// One output tile-row: block_n_tiles tiles, whole K (+ bias) in DEST per subblock, packed once.
// in0 tile of K step (t = (i, j), c): panel (r * s_h + i * d_h, wl, j) tile c of the unit's panel set.
ALWI void rs_matmul_row(uint32_t r, uint32_t wl, uint32_t nwl) {
    if constexpr (out_tiled) {
        cb_reserve_back(cb_output_rows, block_n_tiles);
        pack_reconfig_data_format(cb_output_rows);
        if constexpr (fuse_relu) {
            pack_relu_config(ReluConfig::zero());
        }
    }
    for (uint32_t nsb = 0; nsb < rs_nsb; ++nsb) {
        tile_regs_acquire();
        const uint32_t n0 = nsb * rs_sbw;
        for (uint32_t t = 0; t < num_taps; ++t) {
            const uint32_t i = t / conv2d_nhwc::c_k_w;
            const uint32_t j = t - i * conv2d_nhwc::c_k_w;
            const uint32_t a0 =
                (((r * conv2d_nhwc::c_s_h + i * conv2d_nhwc::c_d_h) * nwl + wl) * conv2d_nhwc::c_k_w + j) * tap_tiles;
            uint32_t w_idx = t * tap_tiles * block_n_tiles + n0;
            for (uint32_t c = 0; c < tap_tiles; ++c) {
                ckernel::matmul_block(
                    cb_im2col_tiles, cb_weight_tiles, a0 + c, w_idx, 0, false, rs_sbw, 1, block_k_tiles);
                w_idx += block_n_tiles;
            }
        }
        if constexpr (tfw_has_bias) {
            const uint32_t ones = rs_a_pages - tap_tiles;
            ckernel::matmul_block(
                cb_im2col_tiles,
                cb_weight_tiles,
                ones,
                rs_k_tiles * block_n_tiles + n0,
                0,
                false,
                rs_sbw,
                1,
                block_k_tiles);
        }
        tile_regs_commit();
        if constexpr (!out_tiled) {
            cb_reserve_back(cb_matmul_partials, rs_sbw);
        }
        tile_regs_wait();
        if constexpr (out_tiled) {
            for (uint32_t d = 0; d < rs_sbw; ++d) {
                pack_tile<true>(d, cb_output_rows, n0 + d);
            }
        } else {
            pack_reconfig_data_format(cb_matmul_partials);
            for (uint32_t d = 0; d < rs_sbw; ++d) {
                pack_tile(d, cb_matmul_partials);
            }
        }
        tile_regs_release();
        if constexpr (!out_tiled) {
            cb_push_back(cb_matmul_partials, rs_sbw);
        }
    }
    if constexpr (out_tiled) {
        if constexpr (fuse_relu) {
            pack_relu_config(ReluConfig::none());
        }
        cb_push_back(cb_output_rows, block_n_tiles);
    } else {
        CircularBuffer partials_buf(cb_matmul_partials);
        CircularBuffer output_rows_buf(cb_output_rows);
        if constexpr (fuse_relu) {
            pack_relu_config(ReluConfig::zero());
        }
        compute_kernel_lib::reblock_and_untilize<rs_sbw, block_n_tiles>(
            1, rs_nsb, rs_sbw, 1, partials_buf, output_rows_buf);
        if constexpr (fuse_relu) {
            pack_relu_config(ReluConfig::none());
        }
        rs_matmul_init();  // reblock_and_untilize left copy / untilize state
    }
}

// Padding tile-row (never stored by the writer): keep the output CB page count of the unit.
ALWI void rs_skip_row() {
    if constexpr (out_tiled) {
        cb_reserve_back(cb_output_rows, block_n_tiles);
        cb_push_back(cb_output_rows, block_n_tiles);
    } else {
        cb_reserve_back(cb_output_rows, block_n_tiles);  // reblock_and_untilize pushes one tile-row per row
        cb_push_back(cb_output_rows, block_n_tiles);
    }
}

ALWI void rs_unit(uint32_t u, uint32_t num_units, uint32_t first_unit, uint32_t& uiw_fills) {
    const uint32_t unit = conv2d_nhwc::unit_at(first_unit, u);
    const uint32_t next_unit = conv2d_nhwc::unit_at(first_unit, u + 1);
    const auto mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(unit));
    TfwUnit wu;
    wu.wait_window = conv2d_nhwc::unit_fills_window(unit, u);
    wu.release_window = u + 1 >= num_units || conv2d_nhwc::unit_fills_window(next_unit, u + 1);
    wu.valid_h = mb.valid_h;
    wu.valid_w = mb.valid_w;
    wu.pitch = tfw_row_pitch != 0 ? tfw_row_pitch : mb.valid_w;
    const uint32_t nwl = wu.pitch / 32;
    const bool next_fills = u + 1 < num_units && conv2d_nhwc::unit_fills_window(next_unit, u + 1);
    auto fill_blocks = [&](uint32_t local) -> uint32_t {
        const uint32_t lu = conv2d_nhwc::unit_at(first_unit, local);
        if (local >= num_units || !conv2d_nhwc::unit_fills_window(lu, local)) {
            return 0;
        }
        const auto m = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(lu));
        return conv2d_nhwc::fill_tiles(conv2d_nhwc::fill_extent(m)).count;
    };
    // This unit's own fill (first unit of the core), as the K-block-0 pre-hook does.
    if constexpr (uiw) {
        if (u == 0) {
            MaybeDeviceZoneScope("compute_untilize_fill");
            untilize_into_window(first_unit, uiw_fills++ % uiw_window_depth);
        }
    } else if constexpr (in_tiled) {
        if (u == 0) {
            const uint32_t nb = fill_blocks(0);
            if (nb > 0) {
                MaybeDeviceZoneScope("compute_untilize_fill");
                compute_kernel_lib::untilize<in_ct_block, cb_input_tiles, cb_input_rows>(nb);
            }
        }
    }
    if (wu.wait_window) {
        MaybeDeviceZoneScope("compute_window_wait");
        cb_wait_front(cb_window_cache, 1);
    }
    // After the unit's last tilize: free the window and untilize the next unit's fill (lookahead).
    auto release = [&]() {
        if (wu.release_window) {
            cb_pop_front(cb_window_cache, 1);
        }
    };
    auto lookahead = [&]() {
        if constexpr (uiw) {
            if (next_fills) {
                MaybeDeviceZoneScope("compute_untilize_fill");
                untilize_into_window(next_unit, uiw_fills++ % uiw_window_depth);
            }
        } else if constexpr (in_tiled) {
            const uint32_t nb = fill_blocks(u + 1);
            if (nb > 0) {
                MaybeDeviceZoneScope("compute_untilize_fill");
                compute_kernel_lib::untilize<in_ct_block, cb_input_tiles, cb_input_rows>(nb);
            }
        }
    };
    constexpr uint32_t w_pages = (rs_k_tiles + (tfw_has_bias ? 1 : 0)) * block_n_tiles;
    {
        MaybeDeviceZoneScope("compute_rs_tilize");
        rs_tilize_panels(wu, nwl);
    }
    // The window is free once the panel set is tilized: release it and untilize the next unit's fill
    // into the other page / the freed page before the matmul (measured: deferring it to the middle or
    // the end of the matmul rows was flat on conv2d-008 and slower on conv2d-009).
    release();
    lookahead();
    {
        MaybeDeviceZoneScope("compute_rs_weight_wait");  // the one-shot resident-weight broadcast
        cb_wait_front(cb_weight_tiles, w_pages);
    }
    cb_wait_front(cb_im2col_tiles, rs_a_pages);
    rs_matmul_init();
    {
        MaybeDeviceZoneScope("compute_rs_matmul");  // whole-K matmul + single output pack per tile
        for (uint32_t mt = 0; mt < block_m_tiles; ++mt) {
            const uint32_t r = mt / nwl;
            const uint32_t wl = mt - r * nwl;
            if (r >= wu.valid_h || wl * 32 >= wu.valid_w) {
                rs_skip_row();
                continue;
            }
            rs_matmul_row(r, wl, nwl);
        }
    }
    cb_pop_front(cb_im2col_tiles, rs_a_pages);
    cb_pop_front(cb_weight_tiles, w_pages);
}

// ---- float32 on the SFPU (aten_conv2d Refinement 4; conv2d_nhwc_sfpu_matmul.h) ----------------------------------
// tilize_from_window + matmul_block carry float32 through SrcA / SrcB's 19 bits (~2^-11 relative: the float32 bound is
// 2^-20 T). With fp32_sfpu (host: aten_conv2d's NCHW entry with float32, always the window regime with
// tilize_from_window and TILE output) each K-block is one SFPU block operation per subblock = one M-tile x q <= 2
// output-channel tiles: C (pixel rows x channels, float32 in DEST) += A (read by the MATH RISC straight from the
// window slots tilize_from_window would tilize) x B (the weight K-tiles, unpacked to DEST: cb_weight_tiles is
// UnpackToDestFp32). Everything else is the FPU path's own: the window hook (before / after, run once the K-block
// has finished reading the window), the weight CB (one wait / pop per K-block), the partials spill / reload ring
// (Float32, UnpackToDestFp32: lossless) and the TileRowMajor output (block_n tiles pushed per M-tile row).
// Raw LLK bypass of compute_kernel_lib::matmul_block (capability: an FPU matmul, no float32 / SFPU path; no
// kernel_lib helper computes a matmul on the SFPU). The CB traffic below (weight wait / pop, partials wait / pop /
// reserve / push, output reserve / push) is this block operation's own, as matmul_block's is.
constexpr bool fp32_sfpu = get_named_compile_time_arg_val("fp32_sfpu") != 0;
// Used channel positions of a tap slot (max band lead + band_cin): the slot's later positions are zero in A and in
// the weight rows facing them, so their K steps are skipped (exact).
constexpr uint32_t sfpu_tap_used = get_named_compile_time_arg_val("sfpu_tap_used");
static_assert(
    !fp32_sfpu || (tfw && out_tiled && !rowstream && !packer_l1_acc && !tile_direct && !fuse_relu && tfw_e_act == 4),
    "fp32_sfpu domain: float32 window, tilize_from_window, TILE output");
#ifndef ARCH_BLACKHOLE
static_assert(!fp32_sfpu, "the float32 SFPU matmul is Blackhole-only (no SFPNOPs between dependent SFPU ops)");
#endif

// Output-channel tiles per subblock (host SFPU_MAX_Q): its C tiles and the K-tile's weight tiles share DEST (the host
// runs this path with a full-sync DEST: 8 float32 tiles).
constexpr uint32_t sfpu_max_q = get_named_compile_time_arg_val("sfpu_max_q");
static_assert(
    !fp32_sfpu ||
        (sfpu_max_q >= 1 && sfpu_max_q <= conv2d_sfpu::MAX_Q && 2 * sfpu_max_q <= compute_kernel_lib::get_dest_limit()),
    "fp32_sfpu: q output tiles + q weight tiles must fit DEST");

constexpr uint32_t SFPU_WINDOW_RELEASED = 0x46335752;  // 'F3WR'

// UNPACK -> MATH: the current window page's L1 byte address, sent once UNPACK has passed this K-block's waits on the
// window (and the progressive-stage fences), so MATH reads only landed window rows.
ALWI uint32_t sfpu_window_to_math() {
    uint32_t addr = 0;
    UNPACK((addr = get_local_cb_interface(cb_window_cache).fifo_rd_ptr << 4));
    UNPACK((ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, addr)));
    MATH((addr = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    MATH((invalidate_l1_cache()));  // the window was rewritten (packer / NoC) since MATH last read it
    return addr;
}

// MATH -> UNPACK: every L1 read of the window for this K-block has returned (MATH consumed each value before it
// posts), so UNPACK may pop the window and the lookahead untilize / the reader may rewrite it.
ALWI void sfpu_window_release() {
    MATH((ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, SFPU_WINDOW_RELEASED)));
    UNPACK(((void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId)));
}

// The A operand of one weight K-tile for M-tile pixel 0: L1 word pointer and K-step count (0: nothing to do).
struct SfpuKTile {
    uint32_t a_word = 0;  // L1 word address of A[pixel 0, k = 0]
    uint32_t kn = 0;      // used k of the tile
};

ALWI SfpuKTile sfpu_ktile_a(uint32_t win_addr, uint32_t block, uint32_t kt, uint32_t r, uint32_t c0) {
    static_assert(
        !fp32_sfpu || (!conv2d_nhwc::c_win_sparse && !conv2d_nhwc::c_chunk_major), "the SFPU path: dense tap slots");
    const uint32_t tap_group = block / chunks_per_tap;
    const uint32_t chunk = block - tap_group * chunks_per_tap;
    const uint32_t lt = kt / k_block_chunk_tiles;
    const uint32_t ct = (chunk * k_block_chunk_tiles) + (kt - lt * k_block_chunk_tiles);  // tile within the tap slot
    const uint32_t t = tap_group * k_block_taps + lt;
    const uint32_t i = t / conv2d_nhwc::c_k_w;
    const uint32_t j = t - i * conv2d_nhwc::c_k_w;
    const uint32_t slot = (r * conv2d_nhwc::c_s_h + i * conv2d_nhwc::c_d_h) * tfw_win_pitch + tfw_win_origin +
                          c0 * conv2d_nhwc::c_s_w + j * conv2d_nhwc::c_d_w;
    SfpuKTile kt_a;
    const uint32_t k0 = ct * 32;
    kt_a.kn = k0 >= sfpu_tap_used ? 0 : (sfpu_tap_used - k0 < 32 ? sfpu_tap_used - k0 : 32);
    kt_a.a_word = win_addr / 4 + slot * (tfw_slot16 * 4) + k0;
    return kt_a;
}

// One subblock (M-tile at block row r, column c0, n_px valid pixels; output-channel tiles [n0, n0 + Q)) through
// K-block `block`. C lives in DEST [0, Q), the K-tile's weight tiles in [Q, 2Q) (Q <= sfpu_max_q).
template <uint32_t Q>
ALWI void sfpu_subblock(
    uint32_t block,
    uint32_t inner,
    bool is_bias,
    uint32_t win_addr,
    uint32_t r,
    uint32_t c0,
    uint32_t n_px,
    uint32_t n0) {
    const bool first = block == 0;
    const bool last = block + 1 == num_k_blocks;
    [[maybe_unused]] constexpr uint32_t px_stride = conv2d_nhwc::c_s_w * tfw_slot16 * 4;  // words between pixels
    tile_regs_acquire();
    if (!first) {
        copy_init(cb_matmul_partials);
        cb_wait_front(cb_matmul_partials, Q);
        for (uint32_t n = 0; n < Q; ++n) {
            copy_tile(cb_matmul_partials, n, n);
        }
        cb_pop_front(cb_matmul_partials, Q);
    }
    copy_init(cb_weight_tiles);
    [[maybe_unused]] bool zero = first;  // MATH: C rows start at zero (first K-tile of K-block 0)
    for (uint32_t kt = 0; kt < inner; ++kt) {
        SfpuKTile a{};
        if (!is_bias) {
            a = sfpu_ktile_a(win_addr, block, kt, r, c0);
            if (a.kn == 0) {
                continue;  // channel positions past the band's channels: zero A, zero weight rows
            }
        }
        for (uint32_t n = 0; n < Q; ++n) {
            copy_tile(cb_weight_tiles, kt * block_n_tiles + n0 + n, Q + n);
        }
        MATH((conv2d_sfpu::ktile<Q>(
            reinterpret_cast<const volatile uint32_t*>(a.a_word * 4), px_stride, n_px, a.kn, zero, is_bias)));
        zero = false;
    }
    if (last) {
        MATH((conv2d_sfpu::finish_c(Q)));  // back to standard tile layout
    }
    tile_regs_commit();
    if (!last) {
        cb_reserve_back(cb_matmul_partials, Q);
    }
    tile_regs_wait();
    for (uint32_t n = 0; n < Q; ++n) {
        if (last) {
            pack_tile<true>(n, cb_output_rows, n0 + n);  // TileRowMajor: column n0 + n of the M-tile's row
        } else {
            pack_tile(n, cb_matmul_partials);  // row-oriented spill, reloaded as is
        }
    }
    tile_regs_release();
    if (!last) {
        cb_push_back(cb_matmul_partials, Q);
    }
}

// The SFPU path's unit: num_k_blocks K-blocks, each over every subblock of the block_m x block_n output block.
ALWI void fp32_sfpu_unit(const TilizeIm2colBlock& hook) {
    const TfwUnit& wu = hook.tfw_unit;
    for (uint32_t block = 0; block < num_k_blocks; ++block) {
        hook.before(block);
        const bool is_bias = tfw_has_bias && block >= num_main_k_blocks;
        const bool first = block == 0;
        const bool last = block + 1 == num_k_blocks;
        const uint32_t inner = ConvKBlockInnerDim{}(block, block_k_tiles);
        const uint32_t win_addr = sfpu_window_to_math();
        reconfig_data_format_srca(cb_weight_tiles);
        pack_reconfig_data_format(last ? cb_output_rows : cb_matmul_partials);
        pack_init(last ? cb_output_rows : cb_matmul_partials);  // tile packing (the fill untilize left pack-untilize)
        cb_wait_front(cb_weight_tiles, block_k_tiles * block_n_tiles);
        {
            ConvKBlockZone("compute_sfpu_matmul");
            for (uint32_t mt = 0; mt < block_m_tiles; ++mt) {
                const uint32_t q0 = mt * 32;
                const uint32_t r = q0 / wu.pitch;
                const uint32_t c0 = q0 - r * wu.pitch;
                const uint32_t n_px =
                    (r < wu.valid_h && c0 < wu.valid_w) ? (wu.valid_w - c0 < 32 ? wu.valid_w - c0 : 32) : 0;
                if (last) {
                    cb_reserve_back(cb_output_rows, block_n_tiles);
                }
                for (uint32_t n0 = 0; n0 < block_n_tiles; n0 += sfpu_max_q) {
                    const uint32_t q = block_n_tiles - n0 < sfpu_max_q ? block_n_tiles - n0 : sfpu_max_q;
                    if (n_px == 0) {
                        // padding tile-row: never stored; keep the partials ring's counts (garbage pages)
                        if (!first) {
                            cb_wait_front(cb_matmul_partials, q);
                            cb_pop_front(cb_matmul_partials, q);
                        }
                        if (!last) {
                            cb_reserve_back(cb_matmul_partials, q);
                            cb_push_back(cb_matmul_partials, q);
                        }
                        continue;
                    }
                    switch (q) {
                        case 1: sfpu_subblock<1>(block, inner, is_bias, win_addr, r, c0, n_px, n0); break;
                        case 2: sfpu_subblock<2>(block, inner, is_bias, win_addr, r, c0, n_px, n0); break;
                        case 3:
                            if constexpr (sfpu_max_q >= 3) {
                                sfpu_subblock<3>(block, inner, is_bias, win_addr, r, c0, n_px, n0);
                            }
                            break;
                        default:
                            if constexpr (sfpu_max_q >= 4) {
                                sfpu_subblock<4>(block, inner, is_bias, win_addr, r, c0, n_px, n0);
                            }
                            break;
                    }
                }
                if (last) {
                    cb_push_back(cb_output_rows, block_n_tiles);
                }
            }
        }
        sfpu_window_release();
        cb_pop_front(cb_weight_tiles, block_k_tiles * block_n_tiles);
        hook.after(block);
    }
}

// ---- aten_conv2d NCHW entry (Refinement 1, conv2d_nhwc_common.hpp c_nchw): phases A / C ----
// Both reorganize a 32 x 32 x 32 cube (Refinement 5: in compute, no RISC face-row gather):
//   A  x -> xs, per unit: cb_phase_in holds the 32 channels' tiles of the unit (rows h x columns w; channel p in page
//      p). untilize<32> of that tile-row gives row h = [channel 0 row h | ... | channel 31 row h] = the channel x pixel
//      block G_h in row-major form, one page per h (cb_phase_rm); tilize<1> of page h is G_h's tile, transpose_tile
//      makes it the NHWC scratch tile (pixel x channel) of image row h (cb_phase_out).
//   C  ys -> out, per unit: cb_phase_in holds the unit's 16 * k output rows' scratch tiles (pixel x channel; zeros past
//      H_out / W_out, the reader's). transpose_tile puts row ho's tile into DEST as channel x pixel and
//      pack_untilize_dest<1, 32> packs it as column block ho of a 32-tile-wide row-major block, so page o of
//      cb_phase_rm = output channel o's rows x pixels; tilize<1> of page o is the NCHW output tile (cb_phase_out).
// Raw-LLK bypass (phase C pass 1 only): compute_kernel_lib::untilize packs whole tile-rows at its output's write
// pointer; it cannot place one transposed DEST tile at column block ho of a wider row (the permute op's
// transpose_init + pack_untilize_dest pattern, ttnn data_movement/permute transpose_xw_tiled.cpp).
// Exact float32 (fp32_sfpu): every phase CB compute unpacks is UnpackToDestFp32 (host SFPU_UNPACK_TO_DEST_CBS) and the
// tilizes take the lossless path; otherwise the fast tilize.
constexpr bool nchw = conv2d_nhwc::c_nchw;
constexpr uint32_t cb_phase_in = get_named_compile_time_arg_val("cb_phase_in");
constexpr uint32_t cb_phase_out = get_named_compile_time_arg_val("cb_phase_out");
constexpr uint32_t cb_phase_rm = get_named_compile_time_arg_val("cb_phase_rm");
constexpr uint32_t cb_phase_g = get_named_compile_time_arg_val("cb_phase_g");
constexpr uint32_t cb_phase_tok_c = get_named_compile_time_arg_val("cb_phase_tok_c");
constexpr uint32_t nchw_g_tiles = get_named_compile_time_arg_val("nchw_g_tiles");
// l1_alias: byte offsets of the phase CBs inside cb_weight_tiles' allocation (l1_alias::NONE: their own allocation).
constexpr uint32_t alias_off_in = get_named_compile_time_arg_val("alias_off_in");
constexpr uint32_t alias_off_out = get_named_compile_time_arg_val("alias_off_out");
constexpr uint32_t alias_off_rm = get_named_compile_time_arg_val("alias_off_rm");
constexpr uint32_t alias_off_g = get_named_compile_time_arg_val("alias_off_g");
constexpr uint32_t nchw_in_pages = get_named_compile_time_arg_val("nchw_in_ring");
constexpr uint32_t nchw_out_pages = get_named_compile_time_arg_val("nchw_out_ring");
constexpr uint32_t nchw_rm_pages = get_named_compile_time_arg_val("nchw_rm_pages");
constexpr uint32_t nchw_tile_bytes = get_named_compile_time_arg_val("in_tile_bytes");

// Re-point the aliased phase CBs (this thread's interface copy; UNPACK reads, PACK writes, MATH has none).
ALWI void l1_alias_rebase_phase_cbs() {
    l1_alias::maybe_rebase<alias_off_in>(cb_phase_in, nchw_in_pages, nchw_tile_bytes);
    l1_alias::maybe_rebase<alias_off_out>(cb_phase_out, nchw_out_pages, nchw_tile_bytes);
    l1_alias::maybe_rebase<alias_off_rm>(cb_phase_rm, nchw_rm_pages, nchw_tile_bytes);
    l1_alias::maybe_rebase<alias_off_g>(cb_phase_g, nchw_g_tiles, nchw_tile_bytes);
}
constexpr uint32_t nchw_img_n = get_named_compile_time_arg_val("img_n");
constexpr auto nchw_tilize_fp32 = get_named_compile_time_arg_val("fp32_sfpu") != 0
                                      ? compute_kernel_lib::tilize_config::Fp32Mode::Lossless
                                      : compute_kernel_lib::tilize_config::Fp32Mode::Fast;

// Ring positions of the batched transpose (Refinement 6): the tile index of cb_in's read pointer and of cb_phase_out's
// write pointer inside their rings (in_ring / nchw_out_pages pages). transpose_tile(cb, d) and an in-order pack_tile
// address tile d linearly from the CB pointer — they never wrap at the ring end — so a batch that straddles the end
// reads / writes past the CB. A unit moves nchw_unit_rows tiles through both rings, which is not a multiple of the
// batch when H % 16 is not 0 or 8 (14 x 14: 14 rows), so from a core's second unit on a batch can start mid-ring (the
// garbage rows of the small-plane cells). Each batch is cut at the nearer ring end. Every TRISC walks the same tiles
// (MATH has no CB interface), so all three track the same positions.
uint32_t nchw_ts_in_pos = 0;
uint32_t nchw_ts_out_pos = 0;

ALWI uint32_t nchw_ring_advance(uint32_t pos, uint32_t n, uint32_t ring) { return pos + n == ring ? 0 : pos + n; }

// Transpose num_tiles tiles cb_in (a ring of in_ring pages) -> cb_phase_out (the unpacker transposes; up to one DEST
// section per batch, never across either ring's end).
template <uint32_t cb_in, uint32_t in_ring>
ALWI void nchw_transpose_stream(uint32_t num_tiles) {
    constexpr uint32_t chunk = compute_kernel_lib::get_fp32_dest_acc_enabled() ? 4 : 8;  // half-sync DEST tiles
    reconfig_data_format_srca(cb_in);
    pack_reconfig_data_format(cb_phase_out);
    transpose_init(cb_in);
    for (uint32_t i = 0; i < num_tiles;) {
        uint32_t n = (num_tiles - i) < chunk ? (num_tiles - i) : chunk;
        n = (in_ring - nchw_ts_in_pos) < n ? (in_ring - nchw_ts_in_pos) : n;
        n = (nchw_out_pages - nchw_ts_out_pos) < n ? (nchw_out_pages - nchw_ts_out_pos) : n;
        nchw_ts_in_pos = nchw_ring_advance(nchw_ts_in_pos, n, in_ring);
        nchw_ts_out_pos = nchw_ring_advance(nchw_ts_out_pos, n, nchw_out_pages);
        cb_wait_front(cb_in, n);
        cb_reserve_back(cb_phase_out, n);
        tile_regs_acquire();
        for (uint32_t d = 0; d < n; ++d) {
            transpose_tile(cb_in, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < n; ++d) {
            pack_tile(d, cb_phase_out);
        }
        tile_regs_release();
        cb_push_back(cb_phase_out, n);
        cb_pop_front(cb_in, n);
        i += n;
    }
}

// The reader's token per taken unit (its index; NCHW_UNIT_END ends the phase): read by UNPACK, broadcast to MATH /
// PACK by read_tile_value's mailbox, so all three threads walk the same units.
ALWI uint32_t nchw_next_token() {
    cb_wait_front(cb_phase_tok_c, 1);
    const uint32_t k = read_tile_value(cb_phase_tok_c, 0, 0);
    cb_pop_front(cb_phase_tok_c, 1);
    return k;
}

ALWI void nchw_phase_a() {
    constexpr uint32_t ht = get_named_compile_time_arg_val("in_ht");
    constexpr uint32_t wt = get_named_compile_time_arg_val("in_wt");
    constexpr uint32_t ct = get_named_compile_time_arg_val("in_ct");
    constexpr uint32_t halves = get_named_compile_time_arg_val("nchw_k_in");
    using namespace compute_kernel_lib;
    for (uint32_t k = nchw_next_token(); k != conv2d_nhwc::NCHW_UNIT_END; k = nchw_next_token()) {
        const uint32_t nr =
            conv2d_nhwc::nchw_unit_rows(conv2d_nhwc::nchw_unit(k, ht, wt, ct, halves), conv2d_nhwc::c_img_h, halves);
        untilize<32, cb_phase_in, cb_phase_rm>(1);
        for (uint32_t h = 0; h < nr; h += nchw_g_tiles) {
            const uint32_t n = (nr - h) < nchw_g_tiles ? (nr - h) : nchw_g_tiles;
            tilize<
                1,
                cb_phase_rm,
                cb_phase_g,
                tilize_config::InitUninitMode::InitAndUninit,
                tilize_config::WaitMode::WaitBlock,
                tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure,
                nchw_tilize_fp32>(n);
            nchw_transpose_stream<cb_phase_g, nchw_g_tiles>(n);
        }
        if (nr < 32) {  // rows past the image (or the other half) of the untilized block: never tilized
            cb_wait_front(cb_phase_rm, 32 - nr);
            cb_pop_front(cb_phase_rm, 32 - nr);
        }
    }
}

ALWI void nchw_phase_c() {
    constexpr uint32_t ht = get_named_compile_time_arg_val("out_ht");
    constexpr uint32_t wt = get_named_compile_time_arg_val("out_wt");
    constexpr uint32_t ct = get_named_compile_time_arg_val("out_ct");
    constexpr uint32_t halves = get_named_compile_time_arg_val("nchw_k_out");
    constexpr uint32_t c_out = get_named_compile_time_arg_val("c_out");
    constexpr uint32_t unit_rows = 16 * halves;
    using namespace compute_kernel_lib;
    for (uint32_t k = nchw_next_token(); k != conv2d_nhwc::NCHW_UNIT_END; k = nchw_next_token()) {
        const conv2d_nhwc::NchwUnit u = conv2d_nhwc::nchw_unit(k, ht, wt, ct, halves);
        const uint32_t nc = (c_out - u.tc * 32) < 32 ? (c_out - u.tc * 32) : 32;
        reconfig_data_format_srca(cb_phase_in);
        transpose_init(cb_phase_in);
        pack_untilize_dest_init<1, 32>(cb_phase_rm);
        cb_reserve_back(cb_phase_rm, 32);
        for (uint32_t hr = 0; hr < unit_rows; ++hr) {
            cb_wait_front(cb_phase_in, 1);
            tile_regs_acquire();
            transpose_tile(cb_phase_in, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<1, 32>(cb_phase_rm, 1, hr);
            tile_regs_release();
            cb_pop_front(cb_phase_in, 1);
        }
        cb_push_back(cb_phase_rm, 32);
        pack_untilize_uninit(cb_phase_rm);
        tilize<
            1,
            cb_phase_rm,
            cb_phase_out,
            tilize_config::InitUninitMode::InitAndUninit,
            tilize_config::WaitMode::WaitBlock,
            tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure,
            nchw_tilize_fp32>(nc);
        if (nc < 32) {  // channels past C_out: never tilized
            cb_wait_front(cb_phase_rm, 32 - nc);
            cb_pop_front(cb_phase_rm, 32 - nc);
        }
    }
}

}  // namespace

void kernel_main() {
    const uint32_t num_units = get_arg_val<uint32_t>(aten_conv2d_args::compute_rt::NUM_UNITS);
    [[maybe_unused]] const uint32_t first_unit = get_arg_val<uint32_t>(aten_conv2d_args::compute_rt::FIRST_UNIT);
    if constexpr (nchw) {
        UNPACK((l1_alias_rebase_phase_cbs()));
        PACK((l1_alias_rebase_phase_cbs()));
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_im2col_tiles, cb_weight_tiles, cb_matmul_partials);

    CircularBuffer im2col_tiles_buf(cb_im2col_tiles);
    CircularBuffer weight_buf(cb_weight_tiles);
    CircularBuffer partials_buf(cb_matmul_partials);
    CircularBuffer output_rows_buf(cb_output_rows);

    using namespace compute_kernel_lib;
    constexpr auto shape = MatmulBlockShape::of(
        in0_num_subblocks, in1_num_subblocks, out_subblock_h, out_subblock_w, block_k_tiles, num_k_blocks);

    [[maybe_unused]] const uint32_t nchw_core = get_arg_val<uint32_t>(aten_conv2d_args::compute_rt::CORE_INDEX);
    [[maybe_unused]] const uint32_t nchw_cores =
        get_common_arg_val<uint32_t>(aten_conv2d_args::compute_common::CORE_COUNT);
    if constexpr (nchw) {
        MaybeDeviceZoneScope("compute_nchw_in");
        nchw_phase_a();
    }
    auto run_phase_c = [&]() {
        if constexpr (nchw) {
            MaybeDeviceZoneScope("compute_nchw_out");
            nchw_phase_c();
        }
    };

    uint32_t uiw_fills = 0;                   // fills untilized so far: fill f lands in window page f % depth
    [[maybe_unused]] uint32_t uiw_page0 = 0;  // window page of the current unit's first fill (chunk-major)
    if constexpr (rowstream != 0) {
        for (uint32_t u = 0; u < num_units; ++u) {
            MaybeDeviceZoneScope("compute_unit");
            rs_unit(u, num_units, first_unit, uiw_fills);
        }
        run_phase_c();
        return;
    }
    for (uint32_t u = 0; u < num_units; ++u) {
        MaybeDeviceZoneScope("compute_unit");  // tilize + matmul + output pack of one unit
        TilizeIm2colBlock pre_k_block{};
        if constexpr (uiw) {
            if (u == 0) {
                pre_k_block.uiw_cur_unit = first_unit;  // unit 0 always fills
                pre_k_block.uiw_cur_page = uiw_fills++ % uiw_window_depth;
                uiw_page0 = pre_k_block.uiw_cur_page;
            }
            pre_k_block.uiw_unit = conv2d_nhwc::unit_at(first_unit, u);
            pre_k_block.uiw_page0 = uiw_page0;
            uiw_fills += conv2d_nhwc::c_fills_per_unit - 1;  // chunk-major: this unit's chunks 1.. (0 otherwise)
            const uint32_t next_unit = conv2d_nhwc::unit_at(first_unit, u + 1);
            if (u + 1 < num_units && conv2d_nhwc::unit_fills_window(next_unit, u + 1)) {
                pre_k_block.uiw_next_unit = next_unit;
                pre_k_block.uiw_next_page = uiw_fills++ % uiw_window_depth;
                uiw_page0 = pre_k_block.uiw_next_page;
            }
        }
        if constexpr (in_tiled && !tile_direct) {
            auto fill_blocks = [&](uint32_t local) -> uint32_t {
                const uint32_t unit = conv2d_nhwc::unit_at(first_unit, local);
                if (local >= num_units || !conv2d_nhwc::unit_fills_window(unit, local)) {
                    return 0;
                }
                const auto mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(unit));
                return conv2d_nhwc::fill_tiles(conv2d_nhwc::fill_extent(mb)).count;
            };
            if (u == 0) {
                pre_k_block.window_tile_blocks = fill_blocks(0);
            }
            pre_k_block.next_tile_blocks = fill_blocks(u + 1);
        }
        if constexpr (tfw) {
            const uint32_t unit = conv2d_nhwc::unit_at(first_unit, u);
            const auto mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(unit));
            pre_k_block.tfw_unit.wait_window = conv2d_nhwc::unit_fills_window(unit, u);
            pre_k_block.tfw_unit.release_window =
                u + 1 >= num_units || conv2d_nhwc::unit_fills_window(conv2d_nhwc::unit_at(first_unit, u + 1), u + 1);
            pre_k_block.tfw_unit.valid_h = mb.valid_h;
            pre_k_block.tfw_unit.valid_w = mb.valid_w;
            pre_k_block.tfw_unit.pitch = tfw_row_pitch != 0 ? tfw_row_pitch : mb.valid_w;
        }
        if constexpr (fp32_sfpu) {
            fp32_sfpu_unit(pre_k_block);
        } else if constexpr (out_tiled) {
            matmul_block<
                /*transpose=*/false,
                packer_l1_acc,
                LastBlockTarget::Out,
                OutputCBLayout::TileRowMajor,
                matmul_config::InitMode::ShortAfterPreKBlock,
                InputPolicy::WaitAndPopPerKBlock,
                InputPolicy::WaitAndPopPerKBlock,
                TileOutputPackPrep,
                TilizeIm2colBlock,
                NoPostKBlock,
                0,
                ConvKBlockInnerDim>(
                im2col_tiles_buf,
                weight_buf,
                output_rows_buf,
                partials_buf,
                shape,
                TileOutputPackPrep{},
                pre_k_block,
                block_n_tiles,
                0,
                NoPostKBlock{},
                ConvKBlockInnerDim{});
            if constexpr (packer_l1_acc) {
                pack_reconfig_l1_acc(0);
            }
            if constexpr (fuse_relu) {
                pack_relu_config(ReluConfig::none());
            }
        } else {
            matmul_block<
                /*transpose=*/false,
                packer_l1_acc,
                LastBlockTarget::Interm,
                OutputCBLayout::SubblockMajor,
                matmul_config::InitMode::ShortAfterPreKBlock,
                InputPolicy::WaitAndPopPerKBlock,
                InputPolicy::WaitAndPopPerKBlock,
                NoPostCompute,
                TilizeIm2colBlock,
                NoPostKBlock,
                0,
                ConvKBlockInnerDim>(
                im2col_tiles_buf,
                weight_buf,
                partials_buf,
                partials_buf,
                shape,
                NoPostCompute{},
                pre_k_block,
                block_n_tiles,
                0,
                NoPostKBlock{},
                ConvKBlockInnerDim{});
            if constexpr (packer_l1_acc) {
                pack_reconfig_l1_acc(0);
            }

            if constexpr (fuse_relu) {
                pack_relu_config(ReluConfig::zero());
            }
            reblock_and_untilize<out_subblock_w, block_n_tiles>(
                in0_num_subblocks,
                in1_num_subblocks,
                out_subblock_h * out_subblock_w,
                out_subblock_h,
                partials_buf,
                output_rows_buf);
            if constexpr (fuse_relu) {
                pack_relu_config(ReluConfig::none());
            }
        }
    }
    run_phase_c();
}
