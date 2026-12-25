// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of a spare core of attention_ring (NOC 0): the queries and keys of its heads, UNIT keys at a time. See layout.h, spare.h.

#include "spare.h"
#include "unit.h"

void kernel_main() {
#ifdef ROW_MAX
    fill_unit(26);
#endif
    constexpr uint32_t cb_q = 0, cb_k = 1;
    const uint32_t b = get_tile_size(cb_k);
    for (uint32_t h = 0; h < SPARE_HEADS; ++h) {
        const uint32_t keep = wait_kept(h);
        cb_reserve_back(cb_q, 2 * SPARE_ROWS);
        for (uint32_t i = 0; i < SPARE_ROWS; ++i) {
            noc_async_read(group_core(h, M - SPARE_ROWS + i, keep + P::Q * b), get_write_ptr(cb_q) + 2 * i * b, 2 * b);
        }
        Keys keys;
        for (uint32_t c = 0; c < St; c += UNIT) {
            cb_reserve_back(cb_k, 2 * UNIT);
            const uint32_t dst = get_write_ptr(cb_k);
            keys.take(St - c < UNIT ? St - c : UNIT, [&](uint32_t j, uint32_t at, uint32_t n, uint32_t to) {
                for (uint32_t d = 0; d < 2; ++d) {
                    noc_async_read(group_core(h, j, keep + (P::K + d * Kc + at) * b), dst + (d * UNIT + to) * b, n * b);
                }
            });
            noc_async_read_barrier();
            if (c == 0) {
                cb_push_back(cb_q, 2 * SPARE_ROWS);
            }
            cb_push_back(cb_k, 2 * UNIT);
        }
    }
}
