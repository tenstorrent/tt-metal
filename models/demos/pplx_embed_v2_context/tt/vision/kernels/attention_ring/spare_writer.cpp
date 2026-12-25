// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of a spare core of attention_ring (NOC 1): the values of its heads (each key: two tiles and one of ones), and the outputs to
// the cores that own the rows. See layout.h, spare.h.

#include "spare.h"

void kernel_main() {
    constexpr uint32_t cb_v = 2, cb_y = 16;
    const uint32_t b = get_tile_size(cb_v);
    uint32_t keep = 0;
    auto send = [&](uint32_t h) {
        cb_wait_front(cb_y, 2 * SPARE_ROWS);
        for (uint32_t i = 0; i < SPARE_ROWS; ++i) {
            noc_async_write(get_read_ptr(cb_y) + 2 * i * b, group_core(h, M - SPARE_ROWS + i, keep + P::OUT * b), 2 * b);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < SPARE_ROWS; ++i) {
            noc_semaphore_inc(group_core(h, M - SPARE_ROWS + i, get_semaphore(sem_result)), 1);
        }
        cb_pop_front(cb_y, 2 * SPARE_ROWS);
    };
    for (uint32_t h = 0; h < SPARE_HEADS; ++h) {
        keep = wait_kept(h);
        Keys keys;
        for (uint32_t c = 0; c < St; c += UNIT) {
            cb_reserve_back(cb_v, 3 * UNIT);
            const uint32_t dst = get_write_ptr(cb_v);
            keys.take(St - c < UNIT ? St - c : UNIT, [&](uint32_t j, uint32_t at, uint32_t n, uint32_t to) {
                noc_async_read(group_core(h, j, keep + (P::V + 3 * at) * b), dst + 3 * to * b, 3 * n * b);
            });
            noc_async_read_barrier();
            cb_push_back(cb_v, 3 * UNIT);
            if (c == 0 && h > 0) {
                send(h - 1);  // behind the first read for the next head, so that the compute kernel does not wait for that
            }
        }
    }
    send(SPARE_HEADS - 1);
    noc_async_atomic_barrier();
}
