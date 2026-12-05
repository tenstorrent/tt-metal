// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_gather writer (BRISC). Selects each output element with a RISC-V integer load/store (bits
// copied, never through unpacker/packer) and stores the result. Raw dataflow by design: no
// kernel_lib helper performs a data-dependent element select (op_design.md "Gap").
//   Regime A: extract_block (compact in place at the block head) + store_block
//   Regime B: select_row_group (in place over the idx page) + store_row_group, writer's slot share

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
        // The reader selects and stores slots [0, reader_select_slots) of every group itself; the
        // writer owns [reader_select_slots, num_select_slots). Disjoint in place, so no hand-over.
        const uint32_t row_first = unit_start * Q;
        const uint32_t row_end = (unit_start + num_units) * Q;
        for (uint32_t row = row_first; row < row_end;) {
            const uint32_t rows = group_rows(row, row_end, row_first);
            cb_wait_front(cb_x, 1);
            cb_wait_front(cb_index, 1);
            invalidate_l1_cache();
            compiler_fence();  // the NoC-landed rows are read through plain pointers from here on
            const uint32_t idx_l1 = get_read_ptr(cb_index);
            select_slots(get_read_ptr(cb_x), idx_l1, rows, writer_select_first, num_select_slots);
            compiler_fence();  // every out[j] store is issued before the NoC reads the page
            store_slots(out_acc, idx_l1, row, rows, writer_select_first, num_select_slots);
            if constexpr (trisc_select_slots > 0) {
                // The select TRISCs' slots: store each once its TRISC reports the group done.
                for (uint32_t t = 0; t < NUM_SELECT_TRISCS; ++t) {
                    cb_wait_front(cb_select_done + t, 1);
                    const uint32_t s0 = reader_select_slots + t * trisc_select_slots;
                    store_slots(out_acc, idx_l1, row, rows, s0, s0 + trisc_select_slots);
                }
            }
            noc_async_writes_flushed();
            if constexpr (trisc_select_slots > 0) {
                for (uint32_t t = 0; t < NUM_SELECT_TRISCS; ++t) {
                    cb_pop_front(cb_select_done + t, 1);
                }
            }
            // Popping frees the page for the reader: the reader's own slots are done before it
            // refills it, and every TRISC's slots are done (waited above).
            cb_pop_front(cb_x, 1);
            cb_pop_front(cb_index, 1);
            row += rows;
        }
    }
    noc_async_write_barrier();
}
