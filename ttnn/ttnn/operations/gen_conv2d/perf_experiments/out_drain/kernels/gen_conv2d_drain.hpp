// out_drain experiment: the per-unit output drain (moved verbatim from gen_conv2d_writer.cpp) so either
// data-movement RISC can run it (CT drain_on_reader).
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp"
#include "ttnn/ttnn/operations/gen_conv2d/perf_experiments/out_drain/kernels/gen_conv2d_common.hpp"
namespace od_drain {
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

// Store local unit `unit` (global index) of cb_output_rows: waits / pops every tile-row of the unit.
template <typename Acc>
FORCE_INLINE void drain_unit(const Acc& out_acc, const uint32_t unit) {
    constexpr uint32_t out_page_bytes = out_tiled ? out_tile_bytes : 0;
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
        return;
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
        return;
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
                    noc_async_write(src, out_acc.get_noc_addr(page * out_pages_per_row + pg, off * e_out), n * e_out);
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
}  // namespace od_drain
