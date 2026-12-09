// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_pool output drains (Perf 1), shared by the reader (NCRISC, NoC0) and the writer (BRISC, NoC1); dataflow only.
//
// With indices, the reader drains P3's values CB (cb_out_tiles) on NoC0 once its reads are issued, and the writer keeps
// the index CB (cb_out_idx_tiles) on NoC1: every P3 output leaves on both NoCs instead of NoC1 alone, which a 64-core
// P3 writing 3.5 MB in its last ~9 us could not sustain (perf_experiments/write_tail: stem 147 + indices 38.0 ->
// 34.9 us alone, 33.1 us with the rotation of aten_pool_common.hpp's out_rotation). Each CB keeps exactly one consumer,
// so the CB protocol is unchanged; only who pops cb_out_tiles moves. Values-only programs keep every write on the
// writer: the reader share measured slower there (vgg16_pool1 26.3 -> 31.3 us, inception avg 14.7 -> 16.4 us).
//
// Deadlock-free placement on multi-block cores: the reader issues read batch j once batch j - D (D = the cb_in_tiles
// ring depth, in batches) is popped by P1. If batch j - D belongs to a block after b, P1 pops it only after P3(b),
// which needs block b's values drained (cb_out_tiles holds 2 tiles). So before reserving batch j the reader drains
// every block b with j >= e(b) + D, e(b) the batches issued through block b; the rest after its last read.

#pragma once

#include "aten_pool_common.hpp"

namespace aten_pool {

constexpr bool reader_writes_values = with_indices;

// Visit one block's output tiles in P3's order (per output plane: row-major from out_rotation(...) on, cyclically),
// calling f(page) with the tile's page id in the output tensors (values and indices share page ids).
template <typename F>
inline void for_each_out_page(const Block& b, F&& f) {
    constexpr uint32_t plane_pages = tensor_out_h_tiles * tensor_out_w_tiles;
    for (uint32_t q = 0; q < b.n_out_planes; ++q) {
        const uint32_t plane_page0 = (b.out_plane0 + q) * plane_pages;
        const uint32_t n_tiles = b.h.out_tiles * b.w.out_tiles;
        const uint32_t rot = out_rotation(b.out_plane0 + q, n_tiles);
        uint32_t it = rot / b.w.out_tiles;
        uint32_t jt = rot % b.w.out_tiles;
        for (uint32_t k = 0; k < n_tiles; ++k) {
            f(plane_page0 + (b.h.out_tile0 + it) * tensor_out_w_tiles + b.w.out_tile0 + jt);
            if (++jt == b.w.out_tiles) {
                jt = 0;
                if (++it == b.h.out_tiles) {
                    it = 0;
                }
            }
        }
    }
}

// The reader's share of one block's outputs: its values tiles, each written on NoC0 and flushed before the pop (P3
// refills the slot).
template <typename OutAccessor>
inline void reader_write_block_values(const Block& b, const OutAccessor& out_acc) {
    for_each_out_page(b, [&](uint32_t page) {
        cb_wait_front(cb_out_tiles, 1);
#ifndef ATEN_POOL_SKIP_WRITE
        noc_async_write(get_read_ptr(cb_out_tiles), out_acc.get_noc_addr(page), out_page_bytes);
        noc_async_writes_flushed();
#endif
        cb_pop_front(cb_out_tiles, 1);
    });
}

}  // namespace aten_pool
