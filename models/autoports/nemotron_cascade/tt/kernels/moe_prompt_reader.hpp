// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_prompt_plan.hpp"

inline void prompt_reader(uint32_t core) {
    using namespace prompt_moe;
#ifdef BATCH_ROUTER
    // All four gate matmuls per row tile have a dedicated worker.
    // Keep gate weights resident until the last group of 128 rows.
    if (core >= 84) {
        fetch(3, get_arg_val<uint32_t>(3), (core - 84) % 4, 84, 4);
    } else {
        fetch(1, get_arg_val<uint32_t>(2), core, 1);
        for (uint32_t first = 0; first < blocks; first += 4) {
            if (core < 48) {
                fetch<input_tile_bytes>(0, get_arg_val<uint32_t>(1), first * 84 + core * 7, 7);
            }
            fetch<input_tile_bytes>(49, get_arg_val<uint32_t>(1), first * 84 + core, 4, 84);
        }
    }
#else
#ifdef PIPELINE_ROUTER
    const auto partial = core - 84;
    const auto router = core - 96;
#else
    const auto partial = core;
    const auto router = core;
#endif
    for (uint32_t b = 0; b < blocks; ++b) {
        if (partial < 12) {
            fetch<input_tile_bytes>(0, get_arg_val<uint32_t>(1), 84 * b + partial * 7, 7);
        }
        if (core < 84) {
            fetch<input_tile_bytes>(49, get_arg_val<uint32_t>(1), 84 * b + core, 1);
            fetch(1, get_arg_val<uint32_t>(2), core, 1);
        }
        if (router < 4) {
            for (uint32_t k = 0; k < 84; k += 12) {
                fetch(3, get_arg_val<uint32_t>(3), 4 * k + router, 12, 4);
            }
        }
    }
#endif
    cb_wait_front(14, 18);
    auto plan = words(get_read_ptr(14));
#ifdef LONG_PROMPT
    for (uint32_t begin = 0; begin < plan[0]; begin += 6) {
        uint32_t n = plan[0] - begin > 6 ? 6 : plan[0] - begin;
        auto list = plan + 1 + begin;
        if (core < n * 15
#if DENSE_TILES & 2
            && (!begin || (plan[begin + 1 + core / 15 - 6] >> 24) != (list[core / 15] >> 24))
#endif
        ) {
            const uint32_t first = (list[core / 15] >> 24) * 1260 + core % 15;
            for (uint32_t k = 0; k < 84; k += 12) {
                fetch<expert_up_bytes>(expert_up, get_arg_val<uint32_t>(16), first + k * 15, 12, 15);
            }
        }
        if (core < 84) {
            for (uint32_t i = 0; i < n; i++) {
#ifdef RETAIN_DOWN
                const uint32_t pos = begin + i;
                if (pos && (plan[pos] >> 24) == (list[i] >> 24)) {
                    continue;
                }
#endif
                fetch<expert_down_bytes>(15, get_arg_val<uint32_t>(17), (list[i] >> 24) * 1260 + core, 15, 84);
            }
        }
    }
#else
    for (uint32_t g = 0; g < plan[0]; ++g) {
        auto wave = plan + header + g * stride;
        if (core < wave[0] * 15) {
            const uint32_t first = wave[2 + core / 15] * 1260 + core % 15;
            for (uint32_t k = 0; k < 84; k += 12) {
                fetch<expert_up_bytes>(expert_up, get_arg_val<uint32_t>(16), first + k * 15, 12, 15);
            }
        }
        if (core < 84) {
            for (uint32_t i = 0; i < wave[0]; ++i) {
                fetch<expert_down_bytes>(15, get_arg_val<uint32_t>(17), wave[2 + i] * 1260 + core, 15, 84);
            }
        }
    }
#endif
    cb_pop_front(14, 18);
}
