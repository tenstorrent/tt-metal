// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_repeat tile_gather regime (TILE, a repeated H or W that carries tile padding).
//
// Out element (h, w) of an out slice is x element (h mod H, w mod W) of the mapped x slice. 32
// consecutive out rows wrap at most once (H >= 32) or stay in x's single tile row (H < 32), so
// they touch at most 3 x tile rows (two before the wrap, one after); likewise columns. An out
// tile thus draws from at most 3 x 3 x tiles. One data-movement
// kernel per core owns cb_gather_scratch as workspace (no CB handshake, only NoC barriers):
//   NUM_SRC_SLOTS x-tile slots, a page cache keyed by x page index, then 2 out slots used in turn.
// Per work unit (out tile, or a row band of it) of the core's contiguous range:
//   load_sources  the (<= 9) x tiles it needs, unless the slot already holds them
//   gather        element by element (face layout), padding positions zeroed
//   store         one page write (one per face column for a row band); the out slot is reused only after the write left
//   L1
//
// Block float (bfloat8_b): an out face row is one shared-exponent block. Its exponent is the
// largest exponent of its non-zero sources, and each mantissa is shifted right by the gap; a
// block whose sources all come from one x block (every move that keeps 16-column blocks whole)
// is copied bit for bit.
//
// Raw-API entries (page reads / writes, barriers) have no kernel_lib helper: kernel_lib has no
// element gather and no TensorAccessor page-streaming helper.

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TILE_HW = 32;
constexpr uint32_t FACE_HW = 16;
constexpr uint32_t MAX_SRC_SPAN = 3;
constexpr uint32_t NUM_SRC_SLOTS = MAX_SRC_SPAN * MAX_SRC_SPAN;
constexpr uint32_t NO_PAGE = 0xFFFFFFFFu;
constexpr uint32_t NO_TILE = 0xFFFFFFFFu;
constexpr uint32_t MAX_OUTER_DIMS = 8;

FORCE_INLINE uint32_t face_offset(uint32_t r, uint32_t c) {
    // Element offset of (r, c) in a 32x32 tile of 4 row-major 16x16 faces.
    return (((r >> 4) << 1) + (c >> 4)) * (FACE_HW * FACE_HW) + (r & 15) * FACE_HW + (c & 15);
}

void kernel_main() {
    constexpr uint32_t cb_gather_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t page_size = get_compile_time_arg_val(1);  // x and out share it
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t elem_size = get_compile_time_arg_val(3);  // 2 or 4; ignored for block float
    constexpr uint32_t is_bfp8 = get_compile_time_arg_val(4);
    constexpr uint32_t num_outer_dims = get_compile_time_arg_val(5);
    constexpr uint32_t bfp_exp_bytes = get_compile_time_arg_val(6);  // exponent section of a bfloat8_b tile
    // An out tile is split into row_parts row bands (1, 2 or 4), each a work unit: a band of a
    // face is one contiguous run of the page, so each band is stored by one write per face column.
    constexpr uint32_t row_parts = get_compile_time_arg_val(7);
    constexpr auto x_args = TensorAccessorArgs<8>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    static_assert(row_parts == 1 || row_parts == 2 || row_parts == 4, "row_parts must be 1, 2 or 4");
    static_assert(row_parts == 1 || !is_bfp8, "a bfloat8_b band would split the exponent section");
    constexpr uint32_t band_rows = TILE_HW / row_parts;
    static_assert(num_outer_dims >= 1 && num_outer_dims <= MAX_OUTER_DIMS, "num_outer_dims out of range");

    // Common args: x_addr, out_addr, H, W, H_out, W_out, Ht, Wt, Ht_out, Wt_out,
    // then per outer dim (D_k, R_k).
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t H = get_common_arg_val<uint32_t>(2);
    const uint32_t W = get_common_arg_val<uint32_t>(3);
    const uint32_t H_out = get_common_arg_val<uint32_t>(4);
    const uint32_t W_out = get_common_arg_val<uint32_t>(5);
    const uint32_t Ht = get_common_arg_val<uint32_t>(6);
    const uint32_t Wt = get_common_arg_val<uint32_t>(7);
    const uint32_t Ht_out = get_common_arg_val<uint32_t>(8);
    const uint32_t Wt_out = get_common_arg_val<uint32_t>(9);
    uint32_t outer_in[num_outer_dims], outer_rep[num_outer_dims];
    for (uint32_t k = 0; k < num_outer_dims; ++k) {
        outer_in[k] = get_common_arg_val<uint32_t>(10 + 2 * k);
        outer_rep[k] = get_common_arg_val<uint32_t>(11 + 2 * k);
    }

    const uint32_t unit_first = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);

    const auto x_accessor = TensorAccessor(x_args, x_addr, page_size);
    const auto out_accessor = TensorAccessor(out_args, out_addr, page_size);

    const uint32_t scratch = get_write_ptr(cb_gather_scratch);
    uint32_t cached_page[NUM_SRC_SLOTS];
    for (uint32_t s = 0; s < NUM_SRC_SLOTS; ++s) {
        cached_page[s] = NO_PAGE;
    }

    const uint32_t slice_tiles = Ht_out * Wt_out;
    uint32_t row_tile[TILE_HW], col_tile[TILE_HW];
    uint8_t row_in[TILE_HW], col_in[TILE_HW];
    uint8_t row_slot[TILE_HW], col_slot[TILE_HW];

    for (uint32_t n = 0; n < unit_count; ++n) {
        const uint32_t unit = unit_first + n;
        const uint32_t t = unit / row_parts;
        const uint32_t r_begin = (unit - t * row_parts) * band_rows;
        const uint32_t r_end = r_begin + band_rows;
        uint32_t outer_out = t / slice_tiles;
        const uint32_t in_slice = t - outer_out * slice_tiles;
        const uint32_t ht = in_slice / Wt_out;
        const uint32_t wt = in_slice - ht * Wt_out;

        // Outer out index -> outer x index (each digit mod its x dim).
        uint32_t outer_x = 0, x_stride = 1;
        for (int32_t k = num_outer_dims - 1; k >= 0; --k) {
            const uint32_t o_dim = outer_in[k] * outer_rep[k];
            const uint32_t q = outer_out / o_dim;
            const uint32_t digit = outer_out - q * o_dim;
            outer_out = q;
            outer_x += (digit % outer_in[k]) * x_stride;
            x_stride *= outer_in[k];
        }
        const uint32_t x_slice_base = outer_x * Ht * Wt;

        // Row / col maps of this out tile: x tile index, position in it and source-slot index
        // (rank of the x tile among the distinct ones), NO_TILE on padding.
        uint32_t row_tiles[MAX_SRC_SPAN], col_tiles[MAX_SRC_SPAN];
        uint32_t num_row_tiles = 0, num_col_tiles = 0;
        for (uint32_t r = r_begin; r < r_end; ++r) {
            const uint32_t h = ht * TILE_HW + r;
            if (h < H_out) {
                const uint32_t hx = h % H;
                row_tile[r] = hx / TILE_HW;
                row_in[r] = hx % TILE_HW;
                uint32_t idx = 0;
                while (idx < num_row_tiles && row_tiles[idx] != row_tile[r]) {
                    ++idx;
                }
                if (idx == num_row_tiles) {
                    row_tiles[num_row_tiles++] = row_tile[r];
                }
                row_slot[r] = idx * MAX_SRC_SPAN;
            } else {
                row_tile[r] = NO_TILE;
            }
        }
        for (uint32_t c = 0; c < TILE_HW; ++c) {
            const uint32_t w = wt * TILE_HW + c;
            if (w < W_out) {
                const uint32_t wx = w % W;
                col_tile[c] = wx / TILE_HW;
                col_in[c] = wx % TILE_HW;
                uint32_t idx = 0;
                while (idx < num_col_tiles && col_tiles[idx] != col_tile[c]) {
                    ++idx;
                }
                if (idx == num_col_tiles) {
                    col_tiles[num_col_tiles++] = col_tile[c];
                }
                col_slot[c] = idx;
            } else {
                col_tile[c] = NO_TILE;
            }
        }

        {
            DeviceZoneScopedN("load_sources");
            bool issued = false;
            for (uint32_t a = 0; a < num_row_tiles; ++a) {
                for (uint32_t b = 0; b < num_col_tiles; ++b) {
                    const uint32_t s = a * MAX_SRC_SPAN + b;
                    const uint32_t page = x_slice_base + row_tiles[a] * Wt + col_tiles[b];
                    if (cached_page[s] != page) {
                        cached_page[s] = page;
                        noc_async_read(x_accessor.get_noc_addr(page), scratch + s * slot_bytes, page_size);
                        issued = true;
                    }
                }
            }
            if (issued) {
                noc_async_read_barrier();
            }
            // The NoC wrote the slots: drop any stale cached line before the RISC reads them.
            invalidate_l1_cache();
        }

        const uint32_t out_slot = scratch + (NUM_SRC_SLOTS + (n & 1)) * slot_bytes;
        {
            DeviceZoneScopedN("gather");
            // The write that last used this out slot must have left L1 before it is rebuilt.
            if (n >= 2) {
                noc_async_writes_flushed();
            }
            if constexpr (is_bfp8) {
                volatile tt_l1_ptr uint8_t* dst = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(out_slot);
                for (uint32_t r = 0; r < TILE_HW; ++r) {
                    for (uint32_t fc = 0; fc < 2; ++fc) {
                        // One out face row: 16 elements sharing one exponent.
                        const uint32_t dst_face = ((r >> 4) << 1) + fc;
                        const uint32_t dst_exp_off = dst_face * FACE_HW + (r & 15);
                        const uint32_t dst_man_off = bfp_exp_bytes + dst_face * FACE_HW * FACE_HW + (r & 15) * FACE_HW;
                        uint8_t exps[FACE_HW], mans[FACE_HW];
                        uint8_t max_exp = 0;
                        for (uint32_t cc = 0; cc < FACE_HW; ++cc) {
                            const uint32_t c = fc * FACE_HW + cc;
                            exps[cc] = 0;
                            mans[cc] = 0;
                            if (row_tile[r] == NO_TILE || col_tile[c] == NO_TILE) {
                                continue;
                            }
                            const uint32_t s = row_slot[r] + col_slot[c];
                            volatile tt_l1_ptr uint8_t* src =
                                reinterpret_cast<volatile tt_l1_ptr uint8_t*>(scratch + s * slot_bytes);
                            const uint32_t sr = row_in[r], sc = col_in[c];
                            const uint32_t src_face = ((sr >> 4) << 1) + (sc >> 4);
                            const uint8_t e = src[src_face * FACE_HW + (sr & 15)];
                            const uint8_t m =
                                src[bfp_exp_bytes + src_face * FACE_HW * FACE_HW + (sr & 15) * FACE_HW + (sc & 15)];
                            exps[cc] = e;
                            mans[cc] = m;
                            if ((m & 0x7F) != 0 && e > max_exp) {
                                max_exp = e;
                            }
                        }
                        dst[dst_exp_off] = max_exp;
                        for (uint32_t cc = 0; cc < FACE_HW; ++cc) {
                            const uint8_t m = mans[cc];
                            const uint32_t gap = max_exp - exps[cc];
                            uint8_t mag = (m & 0x7F) == 0 ? 0 : (gap >= 7 ? 0 : ((m & 0x7F) >> gap));
                            dst[dst_man_off + cc] = mag == 0 ? 0 : static_cast<uint8_t>((m & 0x80) | mag);
                        }
                    }
                }
                // Unused tail of the exponent section (alignment padding).
                for (uint32_t b = 4 * FACE_HW; b < bfp_exp_bytes; ++b) {
                    dst[b] = 0;
                }
            } else {
                using elem_t = typename std::conditional<elem_size == 4, uint32_t, uint16_t>::type;
                constexpr uint32_t slot_elems =
                    slot_bytes / (elem_size == 0 ? 1 : elem_size);  // elem_size 0: bfloat8_b
                // Plain (cached) pointers: the slots were made coherent by invalidate_l1_cache()
                // above, and the stores are fenced below. Per-column source offsets (slot and
                // column part of the face layout) are computed once per out tile, so the inner
                // loop is one load and one store.
                const elem_t* src_base = reinterpret_cast<const elem_t*>(scratch);
                elem_t* dst = reinterpret_cast<elem_t*>(out_slot);
                uint32_t src_col_off[TILE_HW];
                for (uint32_t c = 0; c < TILE_HW; ++c) {
                    src_col_off[c] =
                        col_tile[c] == NO_TILE
                            ? NO_TILE
                            : col_slot[c] * slot_elems + (col_in[c] >> 4) * (FACE_HW * FACE_HW) + (col_in[c] & 15);
                }
                for (uint32_t r = r_begin; r < r_end; ++r) {
                    elem_t* dst_row = dst + ((r >> 4) << 1) * (FACE_HW * FACE_HW) + (r & 15) * FACE_HW;
                    if (row_tile[r] == NO_TILE) {
                        for (uint32_t c = 0; c < FACE_HW; ++c) {
                            dst_row[c] = 0;
                            dst_row[FACE_HW * FACE_HW + c] = 0;
                        }
                        continue;
                    }
                    const uint32_t sr = row_in[r];
                    const elem_t* src_row = src_base + row_slot[r] * slot_elems +
                                            ((sr >> 4) << 1) * (FACE_HW * FACE_HW) + (sr & 15) * FACE_HW;
                    for (uint32_t c = 0; c < TILE_HW; ++c) {
                        const uint32_t off = src_col_off[c];
                        // Out face 0/2 holds columns 0..15, face 1/3 columns 16..31.
                        dst_row[(c >> 4) * (FACE_HW * FACE_HW) + (c & 15)] = off == NO_TILE ? 0 : src_row[off];
                    }
                }
            }
            // The RISC stores must reach L1 before the NoC reads the slot.
            invalidate_l1_cache();
        }

        {
            DeviceZoneScopedN("store");
            if constexpr (row_parts == 1) {
                noc_async_write(out_slot, out_accessor.get_noc_addr(t), page_size);
            } else {
                constexpr uint32_t band_bytes = band_rows * FACE_HW * elem_size;
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    const uint32_t offset =
                        ((((r_begin >> 4) << 1) + fc) * FACE_HW * FACE_HW + (r_begin & 15) * FACE_HW) * elem_size;
                    noc_async_write(out_slot + offset, out_accessor.get_noc_addr(t, offset), band_bytes);
                }
            }
        }
    }

    {
        // The next program starts right after this one: no write may stay in flight.
        DeviceZoneScopedN("write_barrier");
        noc_async_write_barrier();
    }
}
