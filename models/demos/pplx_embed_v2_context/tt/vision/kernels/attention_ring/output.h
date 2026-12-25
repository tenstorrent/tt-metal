// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The end of attention_ring.
// gather_send: passes the outputs of the heads on to the next core of the group. The writer does it on the last core of a group, whose next core
// is one hop up on NOC 1; on NOC 0 that way goes down a whole grid column and blocks the hops of the other groups.
// send_output: this core's two tile columns of the output, each tile to the core that normalizes it (ln_split). Both data movement
// kernels run this; each sends the tiles that have the shorter way on its NOC.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "../ln_split/residual.hpp"
#include "layout.h"

inline volatile tt_l1_ptr uint32_t* semaphore(uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)); }

// next: NOC address 0 of the next core; stride, tiles: size of the part of a head in the region, tiles to send. Semaphore 6: the next core's region
// is free, 7: parts that arrived here
template <uint32_t H, typename F>
inline void gather_send(uint64_t next, uint32_t head, uint32_t stride, uint32_t tiles, F after_step) {
    const uint32_t gb = get_tile_size(layout::cb_g), region = get_write_ptr(layout::cb_g);
    noc_semaphore_wait_min(semaphore(layout::sem_own), 1);
    noc_semaphore_wait_min(semaphore(6), 1);
    for (uint32_t t = 1; t < H; ++t) {
        noc_semaphore_wait_min(semaphore(7), t - 1);
        const uint32_t at = region + ((head + H + 1 - t) % H) * stride * gb;
        noc_async_write(at, next | at, tiles * gb);
        *semaphore(layout::sem_step) = t;
        noc_semaphore_set_remote(get_semaphore(layout::sem_step), next | get_semaphore(7));
        noc_async_writes_flushed();
        after_step(t);
    }
}

// cb: `pages` pages of it announce 8 output tiles (4 rows); the tiles stay in place in buffer 16 until the end.
template <typename Out, uint32_t Kt, bool FORWARD>
inline void send_output(
    uint32_t cb, uint32_t pages, uint32_t addr, uint32_t row, uint32_t rows, uint32_t head, uint32_t grid_x, uint32_t grid_y) {
    constexpr uint32_t cb_y = 16;
    const uint32_t yb = get_tile_size(cb_y), from = get_write_ptr(cb_y);  // no data movement kernel moves the write pointer
    uint64_t to[32];
    for (uint32_t t = 0; t < 2 * rows; ++t) {
        const uint64_t a = Out::addr((row + t / 2) * Kt + 2 * head + t % 2, addr, yb);
        to[t] = Out::forward(grid_x, grid_y) == FORWARD ? a : 0;
    }
    for (uint32_t t = 0; t < 2 * rows; ++t) {
        if (t % 8 == 0) {
            cb_wait_front(cb, (t / 8 + 1) * pages);
        }
        if (to[t]) {
            noc_async_write(from + t * yb, to[t], yb);
        }
    }
}
