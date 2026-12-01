// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_conv2d — compute kernel.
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
// place into the window; the block count comes from gen_conv2d_common.hpp (shared with the reader).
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
#include "ttnn/ttnn/operations/gen_conv2d/perf_experiments/centre_tap/kernels/gen_conv2d_zones.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reblock_untilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "ttnn/ttnn/operations/gen_conv2d/perf_experiments/centre_tap/kernels/gen_conv2d_common.hpp"
#include "ttnn/ttnn/operations/gen_conv2d/perf_experiments/centre_tap/kernels/gen_conv2d_activation.hpp"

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
constexpr uint32_t sfpu_act = get_named_compile_time_arg_val("sfpu_act");  // gen_conv2d_activation.hpp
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
constexpr uint32_t tfw_stride_tiles = gen_conv2d::c_s_w * get_named_compile_time_arg_val("tap_stride") / 32;
// Window row pitch / row origin in slots (HEAD: cache_cols / 0; untilize_into_window: cache_cols + 31 / 31).
constexpr uint32_t tfw_win_pitch = get_named_compile_time_arg_val("win_pitch");
constexpr uint32_t tfw_win_origin = get_named_compile_time_arg_val("win_origin");
constexpr uint32_t tfw_row_pitch = get_named_compile_time_arg_val("row_pitch");
constexpr bool tfw_has_bias = get_named_compile_time_arg_val("has_bias") != 0;
constexpr uint32_t tfw_k_block_pages = block_m_tiles * block_k_tiles;
static_assert(!tfw || get_named_compile_time_arg_val("tap_stride") % 32 == 0, "tfw: tile-multiple window slots");

constexpr uint32_t ctk_jc = get_named_compile_time_arg_val("ct_jc");
constexpr bool ctk_on = ctk_jc != 0xFFFF && get_named_compile_time_arg_val("ct_kblocked") != 0;
constexpr uint32_t ctk_req = get_named_compile_time_arg_val("cb_ct_req");
constexpr uint32_t ctk_done = get_named_compile_time_arg_val("cb_ct_done");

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
    if constexpr (ctk_on) {
        // The A block is free (reserve above, PACK): the reader may now place the centre-tap tiles.
        cb_reserve_back(ctk_req, 1);
        cb_push_back(ctk_req, 1);
    }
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
                const uint32_t t = tap_group * k_block_taps + lt;
                const uint32_t i = t / gen_conv2d::c_k_w;
                const uint32_t j = t - i * gen_conv2d::c_k_w;
                if (ctk_on && j == ctk_jc) {
                    continue;  // centre_tap: placed by the reader
                }
                const uint32_t slot = (r * gen_conv2d::c_s_h + i * gen_conv2d::c_d_h) * tfw_win_pitch + tfw_win_origin +
                                      c0 * gen_conv2d::c_s_w + j * gen_conv2d::c_d_w;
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
    if constexpr (ctk_on) {
        // UNPACK waits here, before the matmul unpacks the A block.
        ConvKBlockZone("compute_ct_done_wait");
        cb_wait_front(ctk_done, 1);
        cb_pop_front(ctk_done, 1);
    }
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
static_assert(
    !uiw || (tfw && in_tiled && !gen_conv2d::c_in_flat && gen_conv2d::c_pad_mode != gen_conv2d::PAD_CIRCULAR),
    "uiw domain");
static_assert(!gen_conv2d::c_win_compact || (!tfw && !uiw), "compact window: the reader gathers from it");

ALWI void untilize_into_window(uint32_t unit, uint32_t page) {
    using dispatch = compute_kernel_lib::UntilizeDispatchConfig<in_ct_block, cb_input_tiles, cb_input_rows>;
    const auto mb = gen_conv2d::decode_m_block(gen_conv2d::unit_m_block(unit));
    const auto fx = gen_conv2d::fill_extent(mb);
    const auto ft = gen_conv2d::fill_tiles(fx, mb.n);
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
            if (gen_conv2d::c_pad_mode == gen_conv2d::PAD_ZEROS &&
                !(ih >= 0 && ih < static_cast<int32_t>(gen_conv2d::c_img_h) && fx.c_a < fx.c_b)) {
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
                tilize_from_window_block(block, tfw_unit);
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
    ALWI void operator()(uint32_t out_subblock_num_tiles) const {
        gen_conv2d::apply_sfpu_activation<sfpu_act>(out_subblock_num_tiles);
        if constexpr (!compute_kernel_lib::get_fp32_dest_acc_enabled()) {
            pack_reconfig_data_format(cb_output_rows);
        }
        if constexpr (fuse_relu) {
            pack_relu_config(ReluConfig::zero());
        }
    }
};

// RM output: the last K-block's DEST (whole K + bias; no packer L1 acc with an SFPU activation, host) is
// final, so the activation runs on it before the partials pack that reblock_and_untilize reads unchanged.
struct RmOutputPostCompute {
    ALWI void operator()(uint32_t out_subblock_num_tiles) const {
        gen_conv2d::apply_sfpu_activation<sfpu_act>(out_subblock_num_tiles);
    }
};
static_assert(!(packer_l1_acc && !out_tiled && sfpu_act != gen_conv2d::ACT_NONE), "RM out: L1 acc keeps K in L1");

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

// ---- centre_tap (perf experiment) ----
// Tap column ct_jc (offset ct_jc * d_w - pad_l == 0, s_w == 1) of M-tile (r, wl) reads input pixels
// [w0 + 32 wl, +32) of window row rho x the band's channel tiles: exactly the input tiles of that row /
// tile-column, which the writer copies (from the fill ring) into cb_centre slot (rho * nwl + wl). Its A
// tiles are therefore never untilize -> tilize round-tripped: rowstream indexes them in place (raw
// in0 index into cb_centre, same format as the A CB); the K-blocked path has the reader copy them into
// the A block while compute tilizes the other taps.
constexpr uint32_t ct_jc = get_named_compile_time_arg_val("ct_jc");
constexpr bool ct_on = ct_jc != 0xFFFF;
constexpr uint32_t ct_nwl = get_named_compile_time_arg_val("ct_nwl");
constexpr uint32_t ct_set_pages = get_named_compile_time_arg_val("ct_set_pages");
constexpr bool ct_kblocked = get_named_compile_time_arg_val("ct_kblocked") != 0;
constexpr uint32_t cb_centre = get_named_compile_time_arg_val("cb_centre");
constexpr uint32_t cb_ct_req = get_named_compile_time_arg_val("cb_ct_req");
constexpr uint32_t cb_ct_done = get_named_compile_time_arg_val("cb_ct_done");
static_assert(!ct_on || ct_kblocked || rowstream, "ct: rowstream or K-blocked");
static_assert(!ct_on || k_block_chunk_tiles == tap_tiles, "ct: one chunk per tap");
// rowstream A set without the centre-tap panels: (k_w - 1) tap columns per (rho, wl).
constexpr uint32_t rs_kwa = (ct_on && rowstream) ? gen_conv2d::c_k_w - 1 : gen_conv2d::c_k_w;
ALWI constexpr uint32_t rs_jslot(uint32_t j) { return (ct_on && rowstream && j > ct_jc) ? j - 1 : j; }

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
    for (uint32_t i = 0; i < gen_conv2d::c_k_h; ++i) {
        const uint32_t off = i * gen_conv2d::c_d_h;
        if (rho >= off && (rho - off) % gen_conv2d::c_s_h == 0 && (rho - off) / gen_conv2d::c_s_h < valid_h) {
            return true;
        }
    }
    return false;
}

// Tilize the unit's unique panel set to A pages ((rho * nwl + wl) * k_w + j) * tap_tiles (+ ones last).
ALWI void rs_tilize_panels(const TfwUnit& wu, uint32_t nwl) {
    cb_reserve_back(cb_im2col_tiles, rs_a_pages);
    const uint32_t win16 = rs_win16();
    const uint32_t rows = (wu.valid_h - 1) * gen_conv2d::c_s_h + (gen_conv2d::c_k_h - 1) * gen_conv2d::c_d_h + 1;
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
            for (uint32_t j = 0; j < gen_conv2d::c_k_w; ++j) {
                if (ct_on && j == ct_jc) {
                    continue;  // centre_tap: fed from cb_centre
                }
                const uint32_t slot =
                    rho * tfw_win_pitch + tfw_win_origin + c0 * gen_conv2d::c_s_w + j * gen_conv2d::c_d_w;
                RsTilize<tap_tiles>::block(
                    win16 + slot * tfw_slot16, ((rho * nwl + wl) * rs_kwa + rs_jslot(j)) * tap_tiles);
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
ALWI void rs_matmul_row(uint32_t r, uint32_t wl, uint32_t nwl, int32_t ih_base) {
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
            const uint32_t i = t / gen_conv2d::c_k_w;
            const uint32_t j = t - i * gen_conv2d::c_k_w;
            const uint32_t a0 =
                (((r * gen_conv2d::c_s_h + i * gen_conv2d::c_d_h) * nwl + wl) * rs_kwa + rs_jslot(j)) * tap_tiles;
            uint32_t w_idx = t * tap_tiles * block_n_tiles + n0;
            if constexpr (ct_on) {
                if (j == ct_jc) {
                    const uint32_t rho = r * gen_conv2d::c_s_h + i * gen_conv2d::c_d_h;
                    const int32_t ih = ih_base + static_cast<int32_t>(rho);
                    if (gen_conv2d::c_pad_mode == gen_conv2d::PAD_ZEROS &&
                        !(ih >= 0 && ih < static_cast<int32_t>(gen_conv2d::c_img_h))) {
                        continue;  // zero panel: contributes exactly 0
                    }
                    const uint32_t c0 = (rho * ct_nwl + wl) * tap_tiles;
                    for (uint32_t c = 0; c < tap_tiles; ++c) {
                        ckernel::matmul_block(
                            cb_centre, cb_weight_tiles, c0 + c, w_idx, 0, false, rs_sbw, 1, block_k_tiles);
                        w_idx += block_n_tiles;
                    }
                    continue;
                }
            }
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
        gen_conv2d::apply_sfpu_activation<sfpu_act>(rs_sbw);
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
    const uint32_t unit = first_unit + u;
    const auto mb = gen_conv2d::decode_m_block(gen_conv2d::unit_m_block(unit));
    TfwUnit wu;
    wu.wait_window = gen_conv2d::unit_fills_window(unit, u);
    wu.release_window = u + 1 >= num_units || gen_conv2d::unit_fills_window(unit + 1, u + 1);
    wu.valid_h = mb.valid_h;
    wu.valid_w = mb.valid_w;
    wu.pitch = tfw_row_pitch != 0 ? tfw_row_pitch : mb.valid_w;
    const uint32_t nwl = wu.pitch / 32;
    const bool next_fills = u + 1 < num_units && gen_conv2d::unit_fills_window(unit + 1, u + 1);
    auto fill_blocks = [&](uint32_t local) -> uint32_t {
        if (local >= num_units || !gen_conv2d::unit_fills_window(first_unit + local, local)) {
            return 0;
        }
        const auto m = gen_conv2d::decode_m_block(gen_conv2d::unit_m_block(first_unit + local));
        return gen_conv2d::fill_tiles(gen_conv2d::fill_extent(m), m.n).count;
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
                untilize_into_window(unit + 1, uiw_fills++ % uiw_window_depth);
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
    if constexpr (ct_on) {
        if (wu.wait_window) {
            MaybeDeviceZoneScope("compute_ct_wait");
            cb_wait_front(cb_centre, ct_set_pages);
        }
    }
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
            rs_matmul_row(r, wl, nwl, gen_conv2d::fill_extent(mb).ih_base);
        }
    }
    if constexpr (ct_on) {
        if (wu.release_window) {
            cb_pop_front(cb_centre, ct_set_pages);
        }
    }
    cb_pop_front(cb_im2col_tiles, rs_a_pages);
    cb_pop_front(cb_weight_tiles, w_pages);
}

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
    if constexpr (rowstream != 0) {
        for (uint32_t u = 0; u < num_units; ++u) {
            MaybeDeviceZoneScope("compute_unit");
            rs_unit(u, num_units, first_unit, uiw_fills);
        }
        return;
    }
    for (uint32_t u = 0; u < num_units; ++u) {
        MaybeDeviceZoneScope("compute_unit");  // tilize + matmul + output pack of one unit
        TilizeIm2colBlock pre_k_block{};
        if constexpr (uiw) {
            if (u == 0) {
                pre_k_block.uiw_cur_unit = first_unit;  // unit 0 always fills
                pre_k_block.uiw_cur_page = uiw_fills++ % uiw_window_depth;
            }
            if (u + 1 < num_units && gen_conv2d::unit_fills_window(first_unit + u + 1, u + 1)) {
                pre_k_block.uiw_next_unit = first_unit + u + 1;
                pre_k_block.uiw_next_page = uiw_fills++ % uiw_window_depth;
            }
        }
        if constexpr (in_tiled && !tile_direct) {
            auto fill_blocks = [&](uint32_t local) -> uint32_t {
                const uint32_t unit = first_unit + local;
                if (local >= num_units || !gen_conv2d::unit_fills_window(unit, local)) {
                    return 0;
                }
                const auto mb = gen_conv2d::decode_m_block(gen_conv2d::unit_m_block(unit));
                return gen_conv2d::fill_tiles(gen_conv2d::fill_extent(mb), mb.n).count;
            };
            if (u == 0) {
                pre_k_block.window_tile_blocks = fill_blocks(0);
            }
            pre_k_block.next_tile_blocks = fill_blocks(u + 1);
        }
        if constexpr (tfw) {
            const auto mb = gen_conv2d::decode_m_block(gen_conv2d::unit_m_block(first_unit + u));
            pre_k_block.tfw_unit.wait_window = gen_conv2d::unit_fills_window(first_unit + u, u);
            pre_k_block.tfw_unit.release_window =
                u + 1 >= num_units || gen_conv2d::unit_fills_window(first_unit + u + 1, u + 1);
            pre_k_block.tfw_unit.valid_h = mb.valid_h;
            pre_k_block.tfw_unit.valid_w = mb.valid_w;
            pre_k_block.tfw_unit.pitch = tfw_row_pitch != 0 ? tfw_row_pitch : mb.valid_w;
        }
        if constexpr (out_tiled) {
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
                RmOutputPostCompute,
                TilizeIm2colBlock,
                NoPostKBlock,
                0,
                ConvKBlockInnerDim>(
                im2col_tiles_buf,
                weight_buf,
                partials_buf,
                partials_buf,
                shape,
                RmOutputPostCompute{},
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
}
