// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_gather reader (NCRISC). Raw dataflow by design: no kernel_lib helper reads an index tensor
// and addresses another tensor from its values (op_design.md "Helpers considered and rejected").
//   Regime A (window_lookup):  load_index_block + issue_windows_block
//   Regime B (row_group_stream): load_row_group
// Index values are read here, on device, every call; only buffer addresses come from args.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "gen_gather_common.hpp"

using namespace g6;

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_arg_val<uint32_t>(1);
    const uint32_t unit_start = get_arg_val<uint32_t>(2);
    const uint32_t num_units = get_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_arg_val<uint32_t>(4);  // B: the reader stores its slot share

    constexpr auto x_args = TensorAccessorArgs<num_common_ct_args>();
    constexpr auto idx_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x_acc = TensorAccessor(x_args, x_addr, TILE_ELEMS * elem_bytes);
    const auto idx_acc = TensorAccessor(idx_args, idx_addr, TILE_ELEMS * INDEX_BYTES);
    [[maybe_unused]] constexpr auto out_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    [[maybe_unused]] const auto out_acc = TensorAccessor(out_args, out_addr, TILE_ELEMS * elem_bytes);

    if constexpr (regime == REGIME_WINDOW_LOOKUP) {
        static_assert(window_bytes % NOC_DRAM_READ_ALIGNMENT_BYTES == 0, "window must be a DRAM read window");
        static_assert(FACE_ELEMS % seg_div == 0, "a segment must lie within one face");
        for (uint32_t done = 0; done < num_units;) {
            const uint32_t nseg = (num_units - done) < segments_per_block ? (num_units - done) : segments_per_block;
            const uint32_t g0 = unit_start + done;
            const uint32_t g_end = g0 + nseg;
            cb_reserve_back(cb_index, nseg);
            cb_reserve_back(cb_x, nseg);
            const uint32_t idx_l1 = get_write_ptr(cb_index);
            const uint32_t win_l1 = get_write_ptr(cb_x);

            // load_index_block: one read per out tile the block touches (contiguous segment run).
            uint32_t l1 = idx_l1;
            for (uint32_t g = g0; g < g_end;) {
                const uint32_t tile = g / segs_per_tile;
                const uint32_t seg = g % segs_per_tile;
                const uint32_t run = (segs_per_tile - seg) < (g_end - g) ? (segs_per_tile - seg) : (g_end - g);
                noc_async_read(idx_acc.get_noc_addr(tile, seg * idx_seg_bytes), l1, run * idx_seg_bytes);
                l1 += run * idx_seg_bytes;
                g += run;
            }
            noc_async_read_barrier();

            // issue_windows_block: one window per lookup, read from the idx block in place.
            volatile tt_l1_ptr idx_t* idx = reinterpret_cast<volatile tt_l1_ptr idx_t*>(idx_l1);
            uint32_t win_dst = win_l1;
            uint32_t j = 0;
            for (uint32_t g = g0; g < g_end; ++g) {
                const uint32_t tile = g / segs_per_tile;
                const uint32_t p0 = (g % segs_per_tile) * segment_elems;
                const uint32_t x_page_base = (tile / tensor_k_tiles) * tensor_w_tiles;
                for (uint32_t jj = 0; jj < segment_elems; ++jj, ++j) {
                    const uint32_t i = clamp_index(idx[j]);
                    const uint32_t byte_off = x_elem_byte_off(p0 + jj, i);
                    noc_async_read(
                        x_acc.get_noc_addr(x_page_base + i / TILE_DIM, byte_off & ~(window_bytes - 1)),
                        win_dst,
                        window_bytes);
                    win_dst += window_bytes;
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_index, nseg);
            cb_push_back(cb_x, nseg);
            done += nseg;
        }
    } else {
        // split select: the reader selects and stores slots [0, reader_select_slots) of each group
        // (the writer the rest, disjoint in place). With >= 2 pages in flight it does that for the
        // previous group right after issuing this group's reads, so its select hides the read
        // latency; the page it selects from is only refilled `x_rows_depth` groups later, after the
        // reader itself is done with it. With one page it selects before reserving the next.
        constexpr bool reader_selects = reader_select_slots > 0;
        constexpr bool defer_select = x_rows_depth >= 2;
        uint32_t prev_x_l1 = 0, prev_idx_l1 = 0, prev_row = 0, prev_rows = 0;
        auto reader_select_prev = [&]() {
            if constexpr (reader_selects) {
                if (prev_rows != 0) {
                    invalidate_l1_cache();
                    compiler_fence();
                    select_slots(prev_x_l1, prev_idx_l1, prev_rows, 0, reader_select_slots);
                    compiler_fence();
                    store_slots(out_acc, prev_idx_l1, prev_row, prev_rows, 0, reader_select_slots);
                    prev_rows = 0;
                }
            }
        };
        const uint32_t row_first = unit_start * Q;
        const uint32_t row_end = (unit_start + num_units) * Q;
        for (uint32_t row = row_first; row < row_end;) {
            if constexpr (!defer_select) {
                reader_select_prev();
            }
            const uint32_t rows = group_rows(row, row_end, row_first);
            const uint32_t row_tile = row / TILE_DIM;
            [[maybe_unused]] const uint32_t fh = (row % TILE_DIM) / FACE_DIM;
            [[maybe_unused]] const uint32_t rr0 = row % FACE_DIM;
            cb_reserve_back(cb_x, 1);
            cb_reserve_back(cb_index, 1);
            uint32_t x_l1 = get_write_ptr(cb_x);
            uint32_t idx_l1 = get_write_ptr(cb_index);
            const uint32_t x_page = x_l1;
            const uint32_t idx_page = idx_l1;
            if constexpr (reader_selects) {
                noc_async_writes_flushed();  // the reader's stores out of this page have left L1
            }

            // load_row_group: x (rows x W) and idx (rows x K) issued back to back, one barrier.
            // One read per (tile, face column) of `rows` face rows, into that pair's R-row slot.
            if constexpr (R == TILE_DIM) {
                for (uint32_t wt = 0; wt < tensor_w_tiles; ++wt) {
                    noc_async_read(x_acc.get_noc_addr(row_tile * tensor_w_tiles + wt), x_l1, TILE_ELEMS * elem_bytes);
                    x_l1 += TILE_ELEMS * elem_bytes;
                }
                for (uint32_t kt = 0; kt < tensor_k_tiles; ++kt) {
                    noc_async_read(
                        idx_acc.get_noc_addr(row_tile * tensor_k_tiles + kt), idx_l1, TILE_ELEMS * INDEX_BYTES);
                    idx_l1 += TILE_ELEMS * INDEX_BYTES;
                }
            } else {
                const uint32_t x_bytes = rows * FACE_DIM * elem_bytes;
                const uint32_t idx_piece_bytes = rows * FACE_DIM * INDEX_BYTES;
                for (uint32_t wt = 0; wt < tensor_w_tiles; ++wt) {
                    for (uint32_t fc = 0; fc < 2; ++fc) {
                        noc_async_read(
                            x_acc.get_noc_addr(
                                row_tile * tensor_w_tiles + wt, piece_elem_off(fh, fc, rr0) * elem_bytes),
                            x_l1,
                            x_bytes);
                        x_l1 += x_slot_bytes;
                    }
                }
                for (uint32_t kt = 0; kt < tensor_k_tiles; ++kt) {
                    for (uint32_t fc = 0; fc < 2; ++fc) {
                        noc_async_read(
                            idx_acc.get_noc_addr(
                                row_tile * tensor_k_tiles + kt, piece_elem_off(fh, fc, rr0) * INDEX_BYTES),
                            idx_l1,
                            idx_piece_bytes);
                        idx_l1 += idx_slot_bytes;
                    }
                }
            }
            if constexpr (defer_select) {
                reader_select_prev();
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 1);
            cb_push_back(cb_index, 1);
            if constexpr (trisc_select_slots > 0) {
                // A counter, not a FIFO: the select TRISCs poll its received count (never pop), and
                // the page budget is enforced by cb_x / cb_index (the writer frees a page only after
                // every TRISC reported that group done), so no reserve is needed.
                cb_push_back(cb_select_go, 1);
            }
            prev_x_l1 = x_page;
            prev_idx_l1 = idx_page;
            prev_row = row;
            prev_rows = rows;
            row += rows;
        }
        reader_select_prev();
        noc_async_write_barrier();  // BB-03: the reader's stores complete before it returns
    }
}
