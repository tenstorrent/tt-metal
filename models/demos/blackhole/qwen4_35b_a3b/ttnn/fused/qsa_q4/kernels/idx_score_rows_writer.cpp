// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// K-H (D-759 / K-D D-713 lever 3): the MULTI-ROW index scorer, writer. PROVENANCE: idx_score_lane_writer.cpp (S1.v2)
// with the work item (USER u, band) of idx_score_rows_reader.cpp: the item's chunk count is the MAX over the user's
// ROWS lanes (u * ROWS + r) of the lane's own live chunks (the reader / compute use the same count); per chunk the
// writer keeps rows 0 .. ROWS - 1 of each of the KC out tiles (row r = the scores of lane (u, r); two 32-byte face
// pieces per row), masks EVERY row with its own valid_rows (columns of a chunk at or beyond the lane's bound -> the
// finite NEG 0xFF7F, a row whose own live chunks end earlier is NEG in the chunks it shares with a longer row of the
// same user), and writes row r to page (u * ROWS + r) * segs_per_user + segment.
//
// compile-time args: [KC, ROWS] + TensorAccessorArgs(out) + [seg_cols, segs_per_user] + TensorAccessorArgs(valid)
// runtime args: [item0, n_items, stride, out_addr, out_page_bytes, n_bands, band_chunks (unused), total_chunks,
// valid_addr, valid_page_bytes]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "idx_score_bound.hpp"

void kernel_main() {
    constexpr uint32_t KC = get_compile_time_arg_val(0);
    constexpr uint32_t ROWS = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();
    constexpr uint32_t v2_base = out_args.next_compile_time_args_offset();
    constexpr uint32_t seg_cols = get_compile_time_arg_val(v2_base);
    constexpr uint32_t segs_per_user = get_compile_time_arg_val(v2_base + 1);
    constexpr auto valid_args = TensorAccessorArgs<v2_base + 2>();
    constexpr uint32_t cb_out = 4, cb_line = 5, cb_valid = 7;
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t face_bytes = 512;
    constexpr uint32_t piece_words = 8;  // 32 bytes
    constexpr uint32_t row_words = 8;    // one face row = 16 bf16 = 8 words
    constexpr uint32_t line_bytes = KC * 64;
    constexpr uint32_t chunk_cols = KC * 32;
    constexpr uint16_t NEG_INF_BF16 = 0xFF7F;

    const uint32_t item0 = get_arg_val<uint32_t>(0);
    const uint32_t n_items = get_arg_val<uint32_t>(1);
    const uint32_t stride = get_arg_val<uint32_t>(2);
    const uint32_t out_addr = get_arg_val<uint32_t>(3);
    const uint32_t out_page_bytes = get_arg_val<uint32_t>(4);
    const uint32_t n_bands = get_arg_val<uint32_t>(5);
    const uint32_t total_chunks = get_arg_val<uint32_t>(7);
    const uint32_t valid_addr = get_arg_val<uint32_t>(8);
    const uint32_t valid_page_bytes = get_arg_val<uint32_t>(9);

    const auto out_acc = TensorAccessor(out_args, out_addr, out_page_bytes);
    const auto valid_acc = TensorAccessor(valid_args, valid_addr, valid_page_bytes);
    const uint32_t line_base = get_write_ptr(cb_line);  // 2 * ROWS lines: chunk parity * ROWS + row
    const uint32_t valid_l1 = get_write_ptr(cb_valid);  // ROWS words (the pages land at 64 B strides, word 0 each)
    constexpr uint32_t valid_stride = 16;               // words per 64 B page

    uint32_t n = 0;
    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t item = item0 + it * stride;
        const uint32_t u = item / n_bands;
        const uint32_t band = item % n_bands;
        uint32_t live = 1;
        for (uint32_t r = 0; r < ROWS; ++r) {
            noc_async_read(valid_acc.get_noc_addr(u * ROWS + r), valid_l1 + r * 64, valid_page_bytes);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* vw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_l1);
        for (uint32_t r = 0; r < ROWS; ++r) {
            const uint32_t l = index_score_live_chunks(vw[r * valid_stride], total_chunks * KC, KC);
            live = l > live ? l : live;
        }
        const uint32_t per_band = index_score_band_chunks(live, n_bands);
        uint32_t c_begin, c_end;
        index_score_item_range(band, per_band, live, c_begin, c_end);
        if (c_begin >= c_end) {
            continue;
        }
        for (uint32_t c0 = c_begin; c0 < c_end; ++c0) {
            cb_wait_front(cb_out, KC);
            if (n >= 2) {
                noc_async_write_barrier();  // the lines of the chunk two iterations ago have drained
            }
            const uint32_t src = get_read_ptr(cb_out);
            const uint32_t col0 = c0 * chunk_cols;
            for (uint32_t r = 0; r < ROWS; ++r) {
                const uint32_t line = line_base + ((n & 1u) * ROWS + r) * line_bytes;
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(line);
                for (uint32_t j = 0; j < KC; ++j) {
                    volatile tt_l1_ptr uint32_t* t =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + j * tile_bytes);
                    for (uint32_t w = 0; w < piece_words; ++w) {
                        dst[j * 16 + w] = t[r * row_words + w];  // face 0, row r: pools 0..15
                        dst[j * 16 + piece_words + w] =
                            t[face_bytes / 4 + r * row_words + w];  // face 1, row r: pools 16..31
                    }
                }
                const uint32_t valid = vw[r * valid_stride];
                if (valid < col0 + chunk_cols) {
                    volatile tt_l1_ptr uint16_t* h = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(line);
                    const uint32_t from = (valid > col0) ? (valid - col0) : 0;
                    for (uint32_t e = from; e < chunk_cols; ++e) {
                        h[e] = NEG_INF_BF16;
                    }
                }
                const uint32_t page = (u * ROWS + r) * segs_per_user + col0 / seg_cols;
                noc_async_write(line, out_acc.get_noc_addr(page, (col0 % seg_cols) * 2), line_bytes);
            }
            cb_pop_front(cb_out, KC);
            ++n;
        }
    }
    noc_async_write_barrier();
    noc_async_full_barrier();
}
