// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_format.hpp"

inline void experts(uint32_t core) {
#ifdef ROUTE_UNION
#ifdef UNION_SHARED
    if (core >= shared_worker && core < shared_worker + 30) {
        const auto col = core - shared_worker;
        const auto first = (128 + col / 15) * 1260 + col % 15;
        for (uint32_t k = 0; k < 84; k += 12) {
            fetch<expert_up_bytes>(expert_up, get_arg_val<uint32_t>(16), first + 15 * k, 12, 15);
        }
    }
    if (core < 84) {
        for (uint32_t e = 128; e < 130; ++e) {
            fetch<expert_down_bytes>(51, get_arg_val<uint32_t>(17), e * 1260 + core, 15, 84);
        }
    }
#endif
    cb_wait_front(14, 1);
    const auto* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(14));
    for (uint32_t group = 0; group < plan[0]; group++) {
        const auto* ids = plan + 1 + group * union_slices;
#else
    for (uint32_t row = 0; row < BATCH_SIZE; ++row) {
        cb_wait_front(14, 1);
        const auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(14));
#endif
#ifdef TRIM_UNION
        const uint32_t slices = group + 1 == plan[0] ? plan[136] : union_slices;
#elif defined(EARLY_SHARED)
        constexpr uint32_t slices = 6;
#else
    constexpr uint32_t slices = union_slices;
#endif
        for (uint32_t col = core; col < slices * 15; col += 100) {
            uint32_t first = (ids[col / 15] < 130 ? ids[col / 15] : 129) * 1260 + col % 15;
#ifdef DUAL_DOWN
            constexpr uint32_t depth = 48;
            constexpr uint32_t span = 6;
#else
            constexpr uint32_t depth = 84;
            constexpr uint32_t span = 12;
#endif
            for (uint32_t k = 0; k < depth; k += span) {
                fetch<expert_up_bytes>(expert_up, get_arg_val<uint32_t>(16), first + k * 15, span, 15);
            }
        }
        if (core < 84) {
#ifdef DUAL_DOWN
            constexpr uint32_t early = slices - DUAL_DOWN / 15;
#else
            const uint32_t early = slices;
#endif
            for (uint32_t e = 0; e < early; e++) {
                const uint32_t first = (ids[e] < 130 ? ids[e] : 129) * 1260 + core;
                fetch<expert_down_bytes>(15, get_arg_val<uint32_t>(17), first, 15, 84);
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
