// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_gather writer (BRISC). Selects each output element with a RISC-V integer load/store (bits
// copied, never through unpacker/packer) and stores the result. Raw dataflow by design: no
// kernel_lib helper performs a data-dependent element select (op_design.md "Gap").
//   Regime A: extract_block (compact in place at the block head) + store_block
//   Regime B: select_row_group (in place over the idx page) + store_row_group

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_gather_common.hpp"

using namespace g6;

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    constexpr auto out_args = TensorAccessorArgs<num_common_ct_args>();
    const auto out_acc = TensorAccessor(out_args, out_addr, TILE_ELEMS * elem_bytes);

    if constexpr (regime == REGIME_WINDOW_LOOKUP) {
        for (uint32_t done = 0; done < num_units;) {
            const uint32_t nseg = (num_units - done) < segments_per_block ? (num_units - done) : segments_per_block;
            const uint32_t g0 = unit_start + done;
            const uint32_t g_end = g0 + nseg;
            cb_wait_front(cb_index, nseg);
            cb_wait_front(cb_x, nseg);
            const uint32_t win_l1 = get_read_ptr(cb_x);
            volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_index));

            // extract_block: element j moves from window j to byte j*e of the window area.
            // Ascending j is safe: dst j*e + e <= (j+1)*window_bytes, the next unread source.
            uint32_t j = 0;
            for (uint32_t g = g0; g < g_end; ++g) {
                const uint32_t p0 = (g % segs_per_tile) * segment_elems;
                for (uint32_t jj = 0; jj < segment_elems; ++jj, ++j) {
                    const uint32_t i = clamp_index(idx[j]);
                    const uint32_t off = x_elem_byte_off(p0 + jj, i) & (window_bytes - 1);
                    const elem_t v = *reinterpret_cast<volatile tt_l1_ptr elem_t*>(win_l1 + j * window_bytes + off);
                    *reinterpret_cast<volatile tt_l1_ptr elem_t*>(win_l1 + j * elem_bytes) = v;
                }
            }

            // store_block: one write per out tile the block touches.
            uint32_t l1 = win_l1;
            for (uint32_t g = g0; g < g_end;) {
                const uint32_t tile = g / segs_per_tile;
                const uint32_t seg = g % segs_per_tile;
                const uint32_t run = (segs_per_tile - seg) < (g_end - g) ? (segs_per_tile - seg) : (g_end - g);
                noc_async_write(l1, out_acc.get_noc_addr(tile, seg * out_seg_bytes), run * out_seg_bytes);
                l1 += run * out_seg_bytes;
                g += run;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_index, nseg);
            cb_pop_front(cb_x, nseg);
            done += nseg;
        }
    } else {
        constexpr uint32_t x_wt_elems = R * TILE_DIM;                    // elements of one tile column of the group
        constexpr uint32_t x_half_elems = 2 * rows_per_half * FACE_DIM;  // one face-row half (R = 32 only)
        constexpr uint32_t x_fc_elems = rows_per_half * FACE_DIM;        // one face column piece
        for (uint32_t u = 0; u < num_units; ++u) {
            const uint32_t unit = unit_start + u;
            const uint32_t row_tile = unit / units_per_tile_row;
            const uint32_t r0 = (unit % units_per_tile_row) * R;
            [[maybe_unused]] const uint32_t fh = r0 / FACE_DIM;
            [[maybe_unused]] const uint32_t rr0 = r0 % FACE_DIM;
            cb_wait_front(cb_x, 1);
            cb_wait_front(cb_index, 1);
            volatile tt_l1_ptr elem_t* x_rows = reinterpret_cast<volatile tt_l1_ptr elem_t*>(get_read_ptr(cb_x));
            const uint32_t idx_l1 = get_read_ptr(cb_index);
            volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);
            volatile tt_l1_ptr elem_t* out = reinterpret_cast<volatile tt_l1_ptr elem_t*>(idx_l1);

            // select_row_group: out[j] over idx[j] in place (j*e <= j*4; idx[j] read first).
            uint32_t j = 0;
            for (uint32_t kt = 0; kt < tensor_k_tiles; ++kt) {
                for (uint32_t half = 0; half < num_halves; ++half) {
                    for (uint32_t fc = 0; fc < 2; ++fc) {
                        for (uint32_t rr = 0; rr < rows_per_half; ++rr) {
                            const uint32_t row_base = half * x_half_elems + rr * FACE_DIM;
                            for (uint32_t c = 0; c < FACE_DIM; ++c, ++j) {
                                const uint32_t i = clamp_index(idx[j]);
                                const uint32_t ic = i % TILE_DIM;
                                out[j] = x_rows
                                    [(i / TILE_DIM) * x_wt_elems + (ic / FACE_DIM) * x_fc_elems + row_base +
                                     ic % FACE_DIM];
                            }
                        }
                    }
                }
            }

            // store_row_group
            uint32_t l1 = idx_l1;
            if constexpr (R == TILE_DIM) {
                for (uint32_t kt = 0; kt < tensor_k_tiles; ++kt) {
                    noc_async_write(l1, out_acc.get_noc_addr(row_tile * tensor_k_tiles + kt), TILE_ELEMS * elem_bytes);
                    l1 += TILE_ELEMS * elem_bytes;
                }
            } else {
                for (uint32_t kt = 0; kt < tensor_k_tiles; ++kt) {
                    for (uint32_t fc = 0; fc < 2; ++fc) {
                        noc_async_write(
                            l1,
                            out_acc.get_noc_addr(
                                row_tile * tensor_k_tiles + kt, piece_elem_off(fh, fc, rr0) * elem_bytes),
                            out_piece_bytes);
                        l1 += out_piece_bytes;
                    }
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_x, 1);
            cb_pop_front(cb_index, 1);
        }
    }
    noc_async_write_barrier();
}
