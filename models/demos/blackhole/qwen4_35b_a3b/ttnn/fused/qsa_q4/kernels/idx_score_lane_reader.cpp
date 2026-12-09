// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// PROVENANCE: S1.v2 (per-lane chunk bound) = idx_score_reader.cpp of the audited S1 commit 979fb5bc3a7 plus the edits
// listed under S1.V2 below; that file is adapted from models/demos/glm53_flash/custom_ops/index_score_decode/kernels
// (34bbc9722bd)/reader_index_score_decode.cpp (sha256 e9b8439d...); IDX S1 edits (c-idx/IDX_DESIGN.md s2.5): (1) the
// pooled keys of work item (lane b, k-band) are read THROUGH A PAGE TABLE: key tile kt of the lane is pool page
// table[row0 + b][kt] (one pool page = 32 compressed blocks = Dt tiles = one k-tile; table entries >= pool_pages read
// page 0, the scratch page), instead of a static per-user slab; (2) the query block is built here from the index-query
// tensor iqr [1, H, 32, Dm] TILE (head h of lane row r = row r of tile (h, i)): the H heads become rows 0..H-1 of Dt
// tiles, rows H..31 zero (their scores are 0); (3) the w-row tile is row 0 of the gate tensor [1, 1, 32, H] (every row
// holds the same H head weights; columns >= H are the tile padding, zero). The compute kernel is idx_score_compute.cpp
// (verbatim), the writer idx_score_writer.cpp.
//
// S1.V2 (c-idx/IDX_S1V2.md): there is NO scalar bound tensor. Every lane is scored over its OWN live chunks: the
// per-lane
// ``valid_rows[b]`` (pools = blocks, the same tensor the writer masks with) gives lane b's live chunk count
// (``index_score_live_chunks``: whole chunks, at least one, capped at the capacity), and the lane's bands split THOSE
// chunks
// (``index_score_band_chunks(live_b, n_bands)``; a band that starts past live_b is empty). The reader reads
// valid_rows[b] once per item and hands the lane's live count to the compute through the mailbox CB 8, ONE page per
// item (also for an empty item: the compute pops one page per item); the writer derives the same count from the same
// page. Dead chunks of a short lane are never read, computed or written. The table fragment of an item is at most the
// static band_chunks span (live_b <= total).
//
// Work item = (lane b, k-band); the live bound (BOUNDED, idx_score_bound.hpp) works as in the GLM kernel: the per-chip
// [1, 1] uint32 bound is read once, the bands split the LIVE chunks, the chunk count goes to the compute through the
// mailbox CB 8. Per item the table fragment of the item's chunks is ONE read of an aligned span of 64 B groups into the
// scratch CB 9 (table row row0 + b, entries [e_lo, e_hi) with e_lo = c_begin * KC rounded down to 16, e_hi = c_end * KC
// rounded up to 16).
//
// compile-time args: [Dt, KC, Tt, k_tile_bytes (2048 bf16), heads, LANE_BOUND (always 1), pool_pages] +
// TensorAccessorArgs(iqr, pool, gate, table, valid_rows) runtime args: [item0, n_items, stride, iqr_addr, pool_addr,
// gate_addr, n_bands, band_chunks (unused), total_chunks (unused), valid_addr, valid_page_bytes,
//                table_addr, table_row_bytes, row0]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "idx_score_bound.hpp"

void kernel_main() {
    constexpr uint32_t Dt = get_compile_time_arg_val(0);
    constexpr uint32_t KC = get_compile_time_arg_val(1);
    constexpr uint32_t Tt = get_compile_time_arg_val(2);
    constexpr uint32_t k_tile_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t heads = get_compile_time_arg_val(4);  // index heads per chip: rows of the query tile
    constexpr uint32_t lane_bound = get_compile_time_arg_val(5);
    static_assert(lane_bound == 1, "S1.v2 scores every lane over its own live chunks");
    constexpr uint32_t pool_pages = get_compile_time_arg_val(6);
    constexpr auto q_args = TensorAccessorArgs<7>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto valid_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_q = 0, cb_k = 1, cb_w = 2, cb_wfaces = 6, cb_bound = 8, cb_tab = 9;
    constexpr uint32_t tile_bytes = 2048;  // bf16 32x32
    constexpr uint32_t face_bytes = 512;
    constexpr uint32_t row_bytes = 32;               // 16 bf16 of one face row
    constexpr uint32_t pair_bytes = 2 * face_bytes;  // the two faces of one row group, contiguous in a tile page

    const uint32_t item0 = get_arg_val<uint32_t>(0);
    const uint32_t n_items = get_arg_val<uint32_t>(1);
    const uint32_t stride = get_arg_val<uint32_t>(2);
    const uint32_t q_addr = get_arg_val<uint32_t>(3);
    const uint32_t k_addr = get_arg_val<uint32_t>(4);
    const uint32_t w_addr = get_arg_val<uint32_t>(5);
    const uint32_t n_bands = get_arg_val<uint32_t>(6);
    const uint32_t band_chunks = get_arg_val<uint32_t>(7);
    const uint32_t total_chunks = get_arg_val<uint32_t>(8);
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

    const uint32_t faces = get_write_ptr(cb_wfaces);  // Dt * heads pairs for the query rows, then the w pair
    const uint32_t tab_l1 = get_write_ptr(cb_tab);
    volatile tt_l1_ptr uint32_t* entries = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab_l1);

    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t item = item0 + it * stride;
        const uint32_t b = item / n_bands;
        const uint32_t band = item % n_bands;
        // the lane's own live chunks (S1.V2): valid_rows[b] -> live_b, one mailbox page per item for the compute (an
        // empty item too: the compute pops one page per item and skips the same items)
        cb_reserve_back(cb_bound, 1);
        const uint32_t vl1 = get_write_ptr(cb_bound);
        noc_async_read(valid_acc.get_noc_addr(b), vl1, valid_page_bytes);
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vl1);
        const uint32_t live = index_score_live_chunks(word[0], Tt, KC);
        const uint32_t per_band = index_score_band_chunks(live, n_bands);
        word[0] = live;
        cb_push_back(cb_bound, 1);
        uint32_t c_begin, c_end;
        index_score_item_range(band, per_band, live, c_begin, c_end);
        if (c_begin >= c_end) {
            continue;  // the compute / writer skip the same items
        }
        const uint32_t row = row0 + b;  // the lane's tile row in iqr, and its row of the page table
        // the lane's index-query block: Dt tiles; head h = row h of every tile, from row ``row`` of iqr tile (h, i)
        // (page h * Dt + i). The two faces of the row's face-row group (1 KB, contiguous) land in the scratch CB (all
        // Dt * heads reads in flight, one barrier) and the 32-byte row pieces are copied by the RISC.
        const uint32_t grp = (row / 16) * pair_bytes;
        for (uint32_t i = 0; i < Dt; ++i) {
            for (uint32_t h = 0; h < heads; ++h) {
                noc_async_read(q_acc.get_noc_addr(h * Dt + i, grp), faces + (i * heads + h) * pair_bytes, pair_bytes);
            }
        }
        // the w-row tile: row 0 of the gate tile (page 0), same two-face read
        const uint32_t wfaces = faces + Dt * heads * pair_bytes;
        noc_async_read(w_acc.get_noc_addr(0, 0), wfaces, pair_bytes);
        // the table span of the item's chunks
        const uint32_t e_lo = (c_begin * KC) & ~15u;
        const uint32_t e_hi = ((c_end * KC) + 15u) & ~15u;
        noc_async_read(t_acc.get_noc_addr(row, e_lo * 4), tab_l1, (e_hi - e_lo) * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();

        cb_reserve_back(cb_q, Dt);
        cb_reserve_back(cb_w, 1);
        const uint32_t rw = (row % 16) * (row_bytes / 4);  // the row's first word inside a face
        for (uint32_t i = 0; i < Dt; ++i) {
            volatile tt_l1_ptr uint32_t* z =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_q) + i * tile_bytes);
            for (uint32_t k = 0; k < tile_bytes / 4; ++k) {
                z[k] = 0;
            }
            for (uint32_t h = 0; h < heads; ++h) {
                volatile tt_l1_ptr uint32_t* f =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(faces + (i * heads + h) * pair_bytes);
                for (uint32_t k = 0; k < row_bytes / 4; ++k) {
                    z[h * (row_bytes / 4) + k] = f[rw + k];                                    // face 0, row h
                    z[face_bytes / 4 + h * (row_bytes / 4) + k] = f[face_bytes / 4 + rw + k];  // face 1, row h
                }
            }
        }
        {
            volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_w));
            volatile tt_l1_ptr uint32_t* f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wfaces);
            for (uint32_t k = 0; k < tile_bytes / 4; ++k) {
                z[k] = 0;
            }
            for (uint32_t k = 0; k < row_bytes / 4; ++k) {
                z[k] = f[k];                                    // face 0 row 0 <- gate row 0 (face 0)
                z[face_bytes / 4 + k] = f[face_bytes / 4 + k];  // face 1 row 0 <- gate row 0 (face 1)
            }
        }
        cb_push_back(cb_q, Dt);
        cb_push_back(cb_w, 1);
        // the band's pooled keys, KC k-tiles (= pool pages) per chunk, d-major in the CB, every page through the table
        for (uint32_t c0 = c_begin; c0 < c_end; ++c0) {
            cb_reserve_back(cb_k, KC * Dt);
            const uint32_t l1 = get_write_ptr(cb_k);
            for (uint32_t c = 0; c < KC; ++c) {
                uint32_t phys = entries[c0 * KC + c - e_lo];
                if (phys >= pool_pages) {
                    phys = 0;  // garbage / unmapped entry: the scratch page, never an out-of-bounds read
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
