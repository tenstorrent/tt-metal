// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// K-H (D-759 / K-D D-713 lever 3): the MULTI-ROW index scorer, reader. PROVENANCE: idx_score_lane_reader.cpp (S1.v2)
// with ONE structural change: the work item is (USER u, band), not (lane, band), and
// ``ROWS`` consecutive lanes (u * ROWS + r, r < ROWS = the user's W query rows) are scored by ONE pass over the user's
// pooled keys:
//   * the query tile has ROWS * heads live rows: row r * heads + h = index head h of lane (u, r)  (ROWS * heads <= 32);
//   the rest is zero;
//   * the w tile is block diagonal: row r, column r * heads + h = head weight h (row 0 of the gate tile), so the
//   compute kernel's ``out = Wmat @ S`` gives row r = the head-weighted scores of lane (u, r);
//   * the item's chunk count is the MAX over the user's rows of the rows' own live chunks (rows of one user differ by <
//   ROWS tokens, i.e. by at most one block): the same count goes to the compute through the mailbox
//     CB 8 and is derived again by the writer, which masks every row with its own valid_rows (columns of a row at or
//     beyond its own bound are the finite NEG).
// The key stream (page table row of lane u * ROWS: every lane of a user maps the same pool pages) is read ONCE per user
// instead of once per lane-row: the shared scorer of DFLASH2_PLAN section 9 (key stream 1.4 of the 2.4 us / Ktok /
// lane-row). The compute kernel is idx_score_lane_compute.cpp UNCHANGED (its protocol: one mailbox page per item, Dt q
// tiles + 1 w tile per live item).
//
// compile-time args: [Dt, KC, Tt, k_tile_bytes, heads, ROWS, pool_pages] + TensorAccessorArgs(iqr, pool, gate, table,
// valid_rows) runtime args: [item0, n_items, stride, iqr_addr, pool_addr, gate_addr, n_bands, band_chunks (unused),
// total_chunks (unused), valid_addr, valid_page_bytes, table_addr, table_row_bytes, row0]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "idx_score_bound.hpp"

void kernel_main() {
    constexpr uint32_t Dt = get_compile_time_arg_val(0);
    constexpr uint32_t KC = get_compile_time_arg_val(1);
    constexpr uint32_t Tt = get_compile_time_arg_val(2);
    constexpr uint32_t k_tile_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t heads = get_compile_time_arg_val(4);
    constexpr uint32_t ROWS = get_compile_time_arg_val(5);
    constexpr uint32_t pool_pages = get_compile_time_arg_val(6);
    static_assert(ROWS >= 1 && ROWS * heads <= 32, "the multi-row query tile holds ROWS * heads rows");
    constexpr auto q_args = TensorAccessorArgs<7>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto valid_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_q = 0, cb_k = 1, cb_w = 2, cb_wfaces = 6, cb_bound = 8, cb_tab = 9;
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t face_bytes = 512;
    constexpr uint32_t row_bytes = 32;
    constexpr uint32_t pair_bytes = 2 * face_bytes;

    const uint32_t item0 = get_arg_val<uint32_t>(0);
    const uint32_t n_items = get_arg_val<uint32_t>(1);
    const uint32_t stride = get_arg_val<uint32_t>(2);
    const uint32_t q_addr = get_arg_val<uint32_t>(3);
    const uint32_t k_addr = get_arg_val<uint32_t>(4);
    const uint32_t w_addr = get_arg_val<uint32_t>(5);
    const uint32_t n_bands = get_arg_val<uint32_t>(6);
    const uint32_t valid_addr = get_arg_val<uint32_t>(9);
    const uint32_t valid_page_bytes = get_arg_val<uint32_t>(10);
    const uint32_t table_addr = get_arg_val<uint32_t>(11);
    const uint32_t table_row_bytes = get_arg_val<uint32_t>(12);
    const uint32_t row0 = get_arg_val<uint32_t>(13);

    const auto q_acc = TensorAccessor(q_args, q_addr, tile_bytes);
    const auto k_acc = TensorAccessor(k_args, k_addr, k_tile_bytes);
    const auto w_acc = TensorAccessor(w_args, w_addr, tile_bytes);
    const auto t_acc = TensorAccessor(t_args, table_addr, table_row_bytes);
    const auto valid_acc = TensorAccessor(valid_args, valid_addr, valid_page_bytes);

    const uint32_t faces = get_write_ptr(cb_wfaces);  // 2 groups * Dt * heads pairs for the query rows, then the w pair
    const uint32_t tab_l1 = get_write_ptr(cb_tab);
    volatile tt_l1_ptr uint32_t* entries = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab_l1);

    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t item = item0 + it * stride;
        const uint32_t u = item / n_bands;
        const uint32_t band = item % n_bands;
        const uint32_t lane0 = u * ROWS;
        // the item's live chunks = the max over the user's rows of the row's own count (one mailbox page per item, an
        // empty item too)
        cb_reserve_back(cb_bound, 1);
        const uint32_t vl1 = get_write_ptr(cb_bound);
        uint32_t live = 1;
        for (uint32_t r = 0; r < ROWS; ++r) {
            noc_async_read(valid_acc.get_noc_addr(lane0 + r), vl1, valid_page_bytes);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const uint32_t l = index_score_live_chunks(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vl1)[0], Tt, KC);
            live = l > live ? l : live;
        }
        volatile tt_l1_ptr uint32_t* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vl1);
        const uint32_t per_band = index_score_band_chunks(live, n_bands);
        word[0] = live;
        cb_push_back(cb_bound, 1);
        uint32_t c_begin, c_end;
        index_score_item_range(band, per_band, live, c_begin, c_end);
        if (c_begin >= c_end) {
            continue;
        }
        // the user's rows are the tile rows row0 + lane0 .. + ROWS - 1 of iqr: at most two 16-row face-row groups
        const uint32_t trow0 = row0 + lane0;
        const uint32_t g0 = trow0 / 16;
        const uint32_t g1 = (trow0 + ROWS - 1) / 16;
        for (uint32_t g = g0; g <= g1; ++g) {
            for (uint32_t i = 0; i < Dt; ++i) {
                for (uint32_t h = 0; h < heads; ++h) {
                    noc_async_read(
                        q_acc.get_noc_addr(h * Dt + i, g * pair_bytes),
                        faces + (((g - g0) * Dt + i) * heads + h) * pair_bytes,
                        pair_bytes);
                }
            }
        }
        const uint32_t wfaces = faces + 2 * Dt * heads * pair_bytes;
        noc_async_read(w_acc.get_noc_addr(0, 0), wfaces, pair_bytes);
        const uint32_t e_lo = (c_begin * KC) & ~15u;
        const uint32_t e_hi = ((c_end * KC) + 15u) & ~15u;
        // every lane of the user maps the same pool pages: the table row of the user's first lane
        noc_async_read(t_acc.get_noc_addr(trow0, e_lo * 4), tab_l1, (e_hi - e_lo) * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();

        cb_reserve_back(cb_q, Dt);
        cb_reserve_back(cb_w, 1);
        for (uint32_t i = 0; i < Dt; ++i) {
            volatile tt_l1_ptr uint32_t* z =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_q) + i * tile_bytes);
            for (uint32_t k = 0; k < tile_bytes / 4; ++k) {
                z[k] = 0;
            }
            for (uint32_t r = 0; r < ROWS; ++r) {
                const uint32_t trow = trow0 + r;
                const uint32_t g = trow / 16 - g0;
                const uint32_t rw = (trow % 16) * (row_bytes / 4);  // the row's first word inside a face
                for (uint32_t h = 0; h < heads; ++h) {
                    volatile tt_l1_ptr uint32_t* f =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(faces + ((g * Dt + i) * heads + h) * pair_bytes);
                    const uint32_t qr =
                        r * heads + h;  // the tile row of (row r, head h): qr < 16 -> faces 0 / 1, else 2 / 3
                    const uint32_t dst_row = (qr / 16) * 2 * (face_bytes / 4) + (qr % 16) * (row_bytes / 4);
                    for (uint32_t k = 0; k < row_bytes / 4; ++k) {
                        z[dst_row + k] = f[rw + k];                                    // cols 0..15 (face 0 / 2)
                        z[dst_row + face_bytes / 4 + k] = f[face_bytes / 4 + rw + k];  // cols 16..31 (face 1 / 3)
                    }
                }
            }
        }
        {
            // the block-diagonal w tile: row r, column r * heads + h = head weight h (bf16 element h of gate row 0,
            // face 0)
            volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_w));
            volatile tt_l1_ptr uint16_t* wh = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(wfaces);
            volatile tt_l1_ptr uint16_t* z16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(z);
            for (uint32_t k = 0; k < tile_bytes / 4; ++k) {
                z[k] = 0;
            }
            for (uint32_t r = 0; r < ROWS; ++r) {
                for (uint32_t h = 0; h < heads; ++h) {
                    const uint32_t c = r * heads + h;  // r < 16: tile row r is in faces 0 (c < 16) / 1 (c >= 16)
                    const uint32_t face = (r / 16) * 2 + c / 16;
                    z16[face * (face_bytes / 2) + (r % 16) * 16 + (c % 16)] = wh[h];
                }
            }
        }
        cb_push_back(cb_q, Dt);
        cb_push_back(cb_w, 1);
        for (uint32_t c0 = c_begin; c0 < c_end; ++c0) {
            cb_reserve_back(cb_k, KC * Dt);
            const uint32_t l1 = get_write_ptr(cb_k);
            for (uint32_t c = 0; c < KC; ++c) {
                uint32_t phys = entries[c0 * KC + c - e_lo];
                if (phys >= pool_pages) {
                    phys = 0;
                }
                for (uint32_t i = 0; i < Dt; ++i) {
                    noc_async_read(k_acc.get_noc_addr(phys * Dt + i), l1 + (i * KC + c) * k_tile_bytes, k_tile_bytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_k, KC * Dt);
        }
    }
    noc_async_full_barrier();
}
