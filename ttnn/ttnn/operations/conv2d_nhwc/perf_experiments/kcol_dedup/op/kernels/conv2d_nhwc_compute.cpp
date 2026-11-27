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
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/kcol_dedup/op/kernels/kcol_matmul_block.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reblock_untilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/kcol_dedup/op/kernels/conv2d_nhwc_common.hpp"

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
constexpr uint32_t tfw_slot16 = get_named_compile_time_arg_val("tap_stride") * tfw_e_act / 16;
// Unpack row stride of a window panel, in tiles: consecutive matmul rows are s_w slots apart.
constexpr uint32_t tfw_stride_tiles = conv2d_nhwc::c_s_w * get_named_compile_time_arg_val("tap_stride") / 32;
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
    const uint32_t tap_group = is_bias ? 0 : block / chunks_per_tap;
    const uint32_t chunk = is_bias ? 0 : block - tap_group * chunks_per_tap;
    const uint32_t chunk16 = chunk * k_block_chunk_tiles * 32 * tfw_e_act / 16;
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
                const uint32_t t = conv2d_nhwc::kcol_tap(tap_group * k_block_taps + lt);
                const uint32_t i = t / conv2d_nhwc::c_k_w;
                const uint32_t j = t - i * conv2d_nhwc::c_k_w;
                const uint32_t slot = (r * conv2d_nhwc::c_s_h + i * conv2d_nhwc::c_d_h) * tfw_win_pitch +
                                      tfw_win_origin + c0 * conv2d_nhwc::c_s_w + j * conv2d_nhwc::c_d_w;
                src16 = win16 + slot * tfw_slot16 + chunk16;
            }
            UNPACK((get_local_cb_interface(cb_window_cache).fifo_rd_ptr = src16));
            const uint32_t out_idx = (mt * k_block_taps + lt) * k_block_chunk_tiles;
            if constexpr (use_fast) {
                fast_tilize_block(cb_window_cache, k_block_chunk_tiles, cb_im2col_tiles, 0, out_idx);
            } else {
                tilize_block(cb_window_cache, k_block_chunk_tiles, cb_im2col_tiles, 0, out_idx);
            }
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

// ---- kcol_dedup ----
// K-block = k_block_taps / k_h whole kernel columns (taps walked column-major, conv2d_nhwc::kcol_tap) x one
// channel chunk. Panel (window row rho, tile-col ct, column j, chunk) is shared by every (M-tile row r,
// tap row i) with r*s_h + i*d_h = rho, so it is tilized ONCE into the A strip [col][rho][ct][chunk] and the
// matmul reads M-tile (r, ct)'s K-slice (k = (col*k_h + i)*chunk + c) at
// col*col_tiles + ((r*s_h + i*d_h)*T + ct)*chunk + c  (KcolIn0Index). Rows no valid (r, i) reads are skipped.
constexpr bool kcol_dedup = get_named_compile_time_arg_val("kcol_dedup") != 0;
constexpr uint32_t kcol_a_pages = get_named_compile_time_arg_val("kcol_a_pages");
constexpr uint32_t kcol_col_tiles = get_named_compile_time_arg_val("kcol_col_tiles");
constexpr uint32_t kcol_rows = get_named_compile_time_arg_val("kcol_rows");
constexpr uint32_t kcol_in0_stride = get_named_compile_time_arg_val("kcol_in0_stride");
// tapwise (menu option c): 1-tap K-blocks in column-major order; the column's strip is tilized at its first
// tap's K-block and retained (not popped) through its last.
constexpr bool kcol_tapwise = get_named_compile_time_arg_val("kcol_tapwise") != 0;
constexpr uint32_t kcol_cols = kcol_tapwise ? 1 : k_block_taps / conv2d_nhwc::c_k_h;
static_assert(
    !kcol_dedup ||
        (tfw && conv2d_nhwc::c_kcol &&
         (kcol_tapwise ? (k_block_taps == 1 && chunks_per_tap == 1) : k_block_taps % conv2d_nhwc::c_k_h == 0)),
    "kcol domain");

// Iterator over M-tile mt's K-slice: idx = col*col_tiles + ((r*s_h + i*d_h)*T + ct)*chunk + c, advanced
// incrementally (no per-step division on the unpack thread).
struct KcolIn0Iter {
    uint32_t idx, col_base, step_i;
    uint32_t c = 0, i = 0;
    ALWI void next() {
        ++idx;
        if (++c == k_block_chunk_tiles) {
            c = 0;
            idx += step_i;
            if (++i == conv2d_nhwc::c_k_h) {
                i = 0;
                col_base += kcol_col_tiles;
                idx = col_base;
            }
        }
    }
};
struct KcolIn0Index {
    uint32_t tpr = 1;  // M-tiles per output row of this unit (row pitch / 32)
    ALWI bool pops(uint32_t block) const {
        if constexpr (kcol_tapwise) {
            return block >= num_main_k_blocks || block % conv2d_nhwc::c_k_h == conv2d_nhwc::c_k_h - 1;
        } else {
            return true;
        }
    }
    ALWI KcolIn0Iter begin(uint32_t block, uint32_t mt) const {
        const uint32_t r = mt / tpr;
        const uint32_t ct = mt - r * tpr;
        uint32_t base = (r * conv2d_nhwc::c_s_h * tpr + ct) * k_block_chunk_tiles;
        if constexpr (kcol_tapwise) {
            if (block < num_main_k_blocks) {
                base += (block % conv2d_nhwc::c_k_h) * conv2d_nhwc::c_d_h * tpr * k_block_chunk_tiles;
            }
        }
        return KcolIn0Iter{base, base, (conv2d_nhwc::c_d_h * tpr - 1) * k_block_chunk_tiles};
    }
};

ALWI bool kcol_row_used(uint32_t rho, uint32_t valid_h) {
    for (uint32_t i = 0; i < conv2d_nhwc::c_k_h; ++i) {
        const uint32_t off = i * conv2d_nhwc::c_d_h;
        if (rho < off) {
            break;
        }
        const uint32_t q = rho - off;
        if (q % conv2d_nhwc::c_s_h == 0 && q / conv2d_nhwc::c_s_h < valid_h) {
            return true;
        }
    }
    return false;
}

ALWI void tilize_kcol_block(uint32_t block, const TfwUnit& wu) {
    if constexpr (kcol_tapwise) {
        if (block < num_main_k_blocks && block % conv2d_nhwc::c_k_h != 0) {
            return;  // the column's strip (tilized at its first tap) is still at the CB front
        }
    }
    constexpr bool use_fast =
        compute_kernel_lib::can_use_fast_tilize<k_block_chunk_tiles, cb_window_cache, cb_im2col_tiles>() &&
        k_block_chunk_tiles >= 2;
    const bool is_bias = tfw_has_bias && block >= num_main_k_blocks;
    const uint32_t stride_tiles = is_bias ? k_block_chunk_tiles : tfw_stride_tiles;
    reconfig_data_format_srca(cb_window_cache);
    pack_reconfig_data_format(cb_im2col_tiles);
    if constexpr (use_fast) {
        fast_tilize_init(cb_window_cache, stride_tiles, cb_im2col_tiles);
    } else {
        tilize_init(cb_window_cache, stride_tiles, cb_im2col_tiles);
    }
    cb_reserve_back(cb_im2col_tiles, kcol_a_pages);
    [[maybe_unused]] uint32_t win16 = 0, ones16 = 0;
    UNPACK((win16 = get_local_cb_interface(cb_window_cache).fifo_rd_ptr));
    UNPACK((ones16 = get_local_cb_interface(cb_fill_constants).fifo_rd_ptr + tfw_slot16));
    const uint32_t tpr = wu.pitch / 32;
    const uint32_t vt = (wu.valid_w + 31) / 32;  // tile-columns holding a valid output pixel
    auto panel = [&](uint32_t src16, uint32_t out_idx) {
        UNPACK((get_local_cb_interface(cb_window_cache).fifo_rd_ptr = src16));
        if constexpr (use_fast) {
            fast_tilize_block(cb_window_cache, k_block_chunk_tiles, cb_im2col_tiles, 0, out_idx);
        } else {
            tilize_block(cb_window_cache, k_block_chunk_tiles, cb_im2col_tiles, 0, out_idx);
        }
    };
    if (is_bias) {
        for (uint32_t r = 0; r < wu.valid_h; ++r) {
            for (uint32_t ct = 0; ct < vt; ++ct) {
                panel(ones16, (r * conv2d_nhwc::c_s_h * tpr + ct) * k_block_chunk_tiles);
            }
        }
    } else {
        const uint32_t tap_group = kcol_tapwise ? block / conv2d_nhwc::c_k_h : block / chunks_per_tap;
        const uint32_t chunk = kcol_tapwise ? 0 : block - tap_group * chunks_per_tap;
        const uint32_t chunk16 = chunk * k_block_chunk_tiles * 32 * tfw_e_act / 16;
        const uint32_t taps_left = num_taps - tap_group * k_block_taps;
        const uint32_t real_cols =
            kcol_tapwise ? 1 : (taps_left < k_block_taps ? taps_left : k_block_taps) / conv2d_nhwc::c_k_h;
        // Row-major walk (rho outer, column inner): consecutive panels read the same window row at
        // adjacent shifts (the HEAD tilize's locality).
        for (uint32_t rho = 0; rho < kcol_rows; ++rho) {
            if (!kcol_row_used(rho, wu.valid_h)) {
                continue;
            }
            for (uint32_t col = 0; col < real_cols; ++col) {
                const uint32_t j = tap_group * kcol_cols + col;
                for (uint32_t ct = 0; ct < vt; ++ct) {
                    const uint32_t slot =
                        rho * tfw_win_pitch + tfw_win_origin + ct * 32 * conv2d_nhwc::c_s_w + j * conv2d_nhwc::c_d_w;
                    panel(
                        win16 + slot * tfw_slot16 + chunk16,
                        col * kcol_col_tiles + (rho * tpr + ct) * k_block_chunk_tiles);
                }
            }
        }
    }
    UNPACK((get_local_cb_interface(cb_window_cache).fifo_rd_ptr = win16));
    cb_push_back(cb_im2col_tiles, kcol_a_pages);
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

ALWI void untilize_into_window(uint32_t unit, uint32_t page) {
    using dispatch = compute_kernel_lib::UntilizeDispatchConfig<in_ct_block, cb_input_tiles, cb_input_rows>;
    const auto mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(unit));
    const auto fx = conv2d_nhwc::fill_extent(mb);
    const auto ft = conv2d_nhwc::fill_tiles(fx);
    if (ft.count > 0) {
        reconfig_data_format_srca(cb_input_tiles);
        pack_reconfig_data_format(cb_input_rows);
        compute_kernel_lib::untilize_init<in_ct_block, cb_input_tiles, cb_input_rows>();
        [[maybe_unused]] uint32_t saved16 = 0, page16 = 0;
        PACK((saved16 = get_local_cb_interface(cb_input_rows).fifo_wr_ptr));
        PACK(
            (page16 = get_local_cb_interface(cb_window_cache).fifo_limit -
                      get_local_cb_interface(cb_window_cache).fifo_size +
                      page * get_local_cb_interface(cb_window_cache).fifo_page_size));
        for (uint32_t r = 0; r < fx.need_rows; ++r) {
            const int32_t ih = fx.ih_base + static_cast<int32_t>(r);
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
    cb_reserve_back(cb_input_rows, 1);
    cb_push_back(cb_input_rows, 1);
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
    ALWI void operator()(uint32_t block, uint32_t /*num_blocks*/, bool /*is_last*/) const {
        if constexpr (packer_l1_acc) {
            // The helper leaves the packer's L1 accumulation armed after a K-block's spill (it
            // only re-sets it at its own packs), so the tilize / untilize packs below would add
            // onto stale CB contents. Disarm it; the helper re-arms it for the next spill.
            pack_reconfig_l1_acc(0);
        }
        if constexpr (uiw) {
            if (block == 0 && uiw_cur_unit != NONE) {
                MaybeDeviceZoneScope("compute_untilize_fill");
                untilize_into_window(uiw_cur_unit, uiw_cur_page);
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
            if (block == 0 && tfw_unit.wait_window) {
                MaybeDeviceZoneScope("compute_window_wait");  // starved: the reader has not pushed the window
                cb_wait_front(cb_window_cache, 1);
            }
            {
                ConvKBlockZone("compute_tilize");  // tilize payload (from the resident window)
                if constexpr (kcol_dedup) {
                    tilize_kcol_block(block, tfw_unit);
                } else {
                    tilize_from_window_block(block, tfw_unit);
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
        } else if constexpr (!tile_direct) {
            ConvKBlockZone("compute_tilize");  // incl. the wait on the reader's gathered K-block
            compute_kernel_lib::tilize<k_block_chunk_tiles, cb_im2col_rows, cb_im2col_tiles>(
                block_m_tiles * k_block_taps);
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
        const uint32_t tap_group = block / chunks_per_tap;
        const uint32_t chunk = block - tap_group * chunks_per_tap;
        const uint32_t taps_left = num_taps - tap_group * k_block_taps;
        const uint32_t real_taps = taps_left < k_block_taps ? taps_left : k_block_taps;
        const uint32_t chunk_left = tap_tiles - chunk * k_block_chunk_tiles;
        const uint32_t real_chunk = chunk_left < k_block_chunk_tiles ? chunk_left : k_block_chunk_tiles;
        return real_taps * real_chunk;
    }
};

}  // namespace

void kernel_main() {
    const uint32_t num_units = get_arg_val<uint32_t>(0);
    [[maybe_unused]] const uint32_t first_unit = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_im2col_tiles, cb_weight_tiles, cb_matmul_partials);

    CircularBuffer im2col_tiles_buf(cb_im2col_tiles);
    CircularBuffer weight_buf(cb_weight_tiles);
    CircularBuffer partials_buf(cb_matmul_partials);
    CircularBuffer output_rows_buf(cb_output_rows);

    using namespace compute_kernel_lib;
    constexpr auto shape = MatmulBlockShape::of(
        in0_num_subblocks, in1_num_subblocks, out_subblock_h, out_subblock_w, block_k_tiles, num_k_blocks);

    uint32_t uiw_fills = 0;  // fills untilized so far: fill f lands in window page f % depth
    for (uint32_t u = 0; u < num_units; ++u) {
        MaybeDeviceZoneScope("compute_unit");  // tilize + matmul + output pack of one unit
        TilizeIm2colBlock pre_k_block{};
        if constexpr (uiw) {
            if (u == 0) {
                pre_k_block.uiw_cur_unit = first_unit;  // unit 0 always fills
                pre_k_block.uiw_cur_page = uiw_fills++ % uiw_window_depth;
            }
            if (u + 1 < num_units && conv2d_nhwc::unit_fills_window(first_unit + u + 1, u + 1)) {
                pre_k_block.uiw_next_unit = first_unit + u + 1;
                pre_k_block.uiw_next_page = uiw_fills++ % uiw_window_depth;
            }
        }
        if constexpr (in_tiled && !tile_direct) {
            auto fill_blocks = [&](uint32_t local) -> uint32_t {
                const uint32_t unit = first_unit + local;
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
            const auto mb = conv2d_nhwc::decode_m_block(conv2d_nhwc::unit_m_block(first_unit + u));
            pre_k_block.tfw_unit.wait_window = conv2d_nhwc::unit_fills_window(first_unit + u, u);
            pre_k_block.tfw_unit.release_window =
                u + 1 >= num_units || conv2d_nhwc::unit_fills_window(first_unit + u + 1, u + 1);
            pre_k_block.tfw_unit.valid_h = mb.valid_h;
            pre_k_block.tfw_unit.valid_w = mb.valid_w;
            pre_k_block.tfw_unit.pitch = tfw_row_pitch != 0 ? tfw_row_pitch : mb.valid_w;
        }
        [[maybe_unused]] const KcolIn0Index kcol_idx{pre_k_block.tfw_unit.pitch / 32};
        if constexpr (out_tiled && kcol_dedup) {
            kcol_mm::matmul_block<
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
                ConvKBlockInnerDim,
                NoIn0Source,
                NoIn1BaseOffset,
                false,
                NoneActivation,
                matmul_config::DataFormatReconfig::INPUT_AND_OUTPUT,
                CircularBuffer,
                KcolIn0Index>(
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
                ConvKBlockInnerDim{},
                NoIn0Source{},
                NoIn1BaseOffset{},
                kcol_idx,
                kcol_a_pages,
                kcol_in0_stride);
            if constexpr (packer_l1_acc) {
                pack_reconfig_l1_acc(0);
            }
            if constexpr (fuse_relu) {
                pack_relu_config(ReluConfig::none());
            }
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
            if constexpr (kcol_dedup) {
                kcol_mm::matmul_block<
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
                    ConvKBlockInnerDim,
                    NoIn0Source,
                    NoIn1BaseOffset,
                    false,
                    NoneActivation,
                    matmul_config::DataFormatReconfig::INPUT_AND_OUTPUT,
                    CircularBuffer,
                    KcolIn0Index>(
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
                    ConvKBlockInnerDim{},
                    NoIn0Source{},
                    NoIn1BaseOffset{},
                    kcol_idx,
                    kcol_a_pages,
                    kcol_in0_stride);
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
            }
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
}
