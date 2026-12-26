// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

inline void experts(uint32_t core) {
#ifdef ROUTE_UNION
    cb_wait_front(14, 1);
    const auto* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(14));
    for (uint32_t group = 0; group < plan[0]; group++) {
        const auto* ids = plan + 1 + group * 8;
#else
    for (uint32_t row = 0; row < BATCH_SIZE; ++row) {
        cb_wait_front(14, 1);
        const auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(14));
#endif
        for (uint32_t col = core; col < 120; col += 100) {
            uint32_t first = (ids[col / 15] < 130 ? ids[col / 15] : 129) * 1260 + col % 15;
            for (uint32_t k = 0; k < 84; k += 4) {
                fetch(3, get_arg_val<uint32_t>(16), first + k * 15, 4, 15);
            }
        }
        if (core < 84) {
            for (uint32_t e = 0; e < 8; e++) {
                const uint32_t first = (ids[e] < 130 ? ids[e] : 129) * 1260 + core;
                for (uint32_t k = 0; k < 15; k += 5) {
                    fetch(15, get_arg_val<uint32_t>(17), first + k * 84, 5, 84);
                }
            }
        }
#ifndef ROUTE_UNION
        cb_pop_front(14, 1);
#endif
    }
#ifdef ROUTE_UNION
    cb_pop_front(14, 1);
#endif
}
